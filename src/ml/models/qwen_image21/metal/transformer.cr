{% if flag?(:scene_pivot_trace) %}
  require "../../../../../scripts/scene_pivot_tap"
{% end %}
require "../transformer"
require "../../qwen35/metal/engine"
require "../../qwen4/metal/batch_projection"

# Hybrid reference backend for Qwen-Image 2.1 block admission.
#
# Projection matmuls use the established Qwen 3.5 Metal K-quant kernels while
# normalization, RoPE, attention, and elementwise math remain on the CPU. This
# deliberately narrow boundary supports exact one-block CPU/Metal parity before
# the full block is fused or made resident on-device.
module ML::GGUF
  {% unless flag?(:cpu_only) %}
    private QWEN_IMAGE21_METAL_SOURCE = {{ read_file("#{__DIR__}/../../../metal/kernels/qwen_image21/qwen_image21.metal") }}
  {% end %}

  module QwenImage21MetalBF16
    {% if flag?(:cpu_only) %}
      def self.matmul(qw : QuantWeight, input : Array(Float32), rows : Int32) : Array(Float32)?
        nil
      end

      def self.project_text_layers(
        input : Array(Float32), rows : Int32,
        input_weight : QuantWeight, output_weight : QuantWeight,
      ) : Array(Float32)?
        nil
      end

      def self.project_timestep_layers(
        input : Array(Float32), rows : Int32,
        first_weight : QuantWeight, second_weight : QuantWeight,
        modulation_weight : QuantWeight, scale_weight : QuantWeight,
      ) : {Array(Float32), Array(Float32)}?
        nil
      end

      def self.encode_matmul_to_buffer(
        encoder : ML::Metal::ComputeEncoder, qw : QuantWeight,
        input_buf : ML::MetalBuffer, output_buf : ML::MetalBuffer, rows : Int32,
      ) : Bool
        false
      end

      def self.encode_silu_to_buffer(
        encoder : ML::Metal::ComputeEncoder, buffer : ML::MetalBuffer, count : Int32,
      ) : Nil
        raise "Metal disabled (cpu_only)"
      end
    {% else %}
      SOURCE = QWEN_IMAGE21_METAL_SOURCE

      def self.matmul(qw : QuantWeight, input : Array(Float32), rows : Int32) : Array(Float32)?
        return nil unless qw.type.bf16? && rows > 0
        validate_input(input, rows, qw.in_dim)
        validate_weight(qw)
        ML::Metal::Device.init!
        buffers = [] of ML::MetalBuffer
        begin
          input_buf = upload(input, buffers)
          output_buf = allocate(rows.to_i64 * qw.out_dim * sizeof(Float32), buffers)
          command = ML::Metal::CommandBuffer.new
          encoder = ML::Metal::ComputeEncoder.new(command)
          encode_matmul(encoder, qw, input_buf, output_buf, rows)
          encoder.end_encoding
          command.commit
          command.wait
          output_buf.read(rows * qw.out_dim)
        ensure
          buffers.each(&.release)
        end
      end

      def self.project_text_layers(
        input : Array(Float32), rows : Int32,
        input_weight : QuantWeight, output_weight : QuantWeight,
      ) : Array(Float32)?
        return nil unless bf16_weights?(input_weight, output_weight)
        return [] of Float32 if rows == 0
        validate_input(input, rows, input_weight.in_dim)
        validate_chain(input_weight, output_weight)
        ML::Metal::Device.init!
        buffers = [] of ML::MetalBuffer
        begin
          input_buf = upload(input, buffers)
          hidden_buf = allocate(rows.to_i64 * input_weight.out_dim * sizeof(Float32), buffers)
          output_buf = allocate(rows.to_i64 * output_weight.out_dim * sizeof(Float32), buffers)
          command = ML::Metal::CommandBuffer.new
          encoder = ML::Metal::ComputeEncoder.new(command)
          encode_matmul(encoder, input_weight, input_buf, hidden_buf, rows)
          encode_activation(encoder, "qi21_gelu_inplace", hidden_buf, rows * input_weight.out_dim)
          encode_matmul(encoder, output_weight, hidden_buf, output_buf, rows)
          encoder.end_encoding
          command.commit
          command.wait
          output_buf.read(rows * output_weight.out_dim)
        ensure
          buffers.each(&.release)
        end
      end

      def self.project_timestep_layers(
        input : Array(Float32), rows : Int32,
        first_weight : QuantWeight, second_weight : QuantWeight,
        modulation_weight : QuantWeight, scale_weight : QuantWeight,
      ) : {Array(Float32), Array(Float32)}?
        return nil unless bf16_weights?(
                            first_weight, second_weight, modulation_weight, scale_weight
                          )
        return {[] of Float32, [] of Float32} if rows == 0
        validate_input(input, rows, first_weight.in_dim)
        validate_chain(first_weight, second_weight)
        unless second_weight.out_dim == modulation_weight.in_dim &&
               second_weight.out_dim == scale_weight.in_dim
          raise ArgumentError.new("BF16 timestep projection chain shape mismatch")
        end
        validate_weight(modulation_weight)
        validate_weight(scale_weight)
        ML::Metal::Device.init!
        buffers = [] of ML::MetalBuffer
        begin
          input_buf = upload(input, buffers)
          first_buf = allocate(rows.to_i64 * first_weight.out_dim * sizeof(Float32), buffers)
          second_buf = allocate(rows.to_i64 * second_weight.out_dim * sizeof(Float32), buffers)
          modulation_buf = allocate(rows.to_i64 * modulation_weight.out_dim * sizeof(Float32), buffers)
          scale_buf = allocate(rows.to_i64 * scale_weight.out_dim * sizeof(Float32), buffers)
          command = ML::Metal::CommandBuffer.new
          encoder = ML::Metal::ComputeEncoder.new(command)
          encode_matmul(encoder, first_weight, input_buf, first_buf, rows)
          encode_activation(encoder, "qi21_silu_inplace", first_buf, rows * first_weight.out_dim)
          encode_matmul(encoder, second_weight, first_buf, second_buf, rows)
          encode_activation(encoder, "qi21_silu_inplace", second_buf, rows * second_weight.out_dim)
          encode_matmul(encoder, modulation_weight, second_buf, modulation_buf, rows)
          encode_matmul(encoder, scale_weight, second_buf, scale_buf, rows)
          encoder.end_encoding
          command.commit
          command.wait
          {
            modulation_buf.read(rows * modulation_weight.out_dim),
            scale_buf.read(rows * scale_weight.out_dim),
          }
        ensure
          buffers.each(&.release)
        end
      end

      # Encode a BF16 batch projection into an existing command buffer. This is
      # the buffer-level contract used by resident Qwen-Image execution paths;
      # unsupported weights return false without committing partial work.
      def self.encode_matmul_to_buffer(
        encoder : ML::Metal::ComputeEncoder, qw : QuantWeight,
        input_buf : ML::MetalBuffer, output_buf : ML::MetalBuffer, rows : Int32,
      ) : Bool
        return false unless qw.type.bf16? && rows > 0
        validate_weight(qw)
        encode_matmul(encoder, qw, input_buf, output_buf, rows)
        true
      end

      def self.encode_silu_to_buffer(
        encoder : ML::Metal::ComputeEncoder, buffer : ML::MetalBuffer, count : Int32,
      ) : Nil
        encode_activation(encoder, "qi21_silu_inplace", buffer, count)
      end

      private def self.encode_matmul(
        encoder : ML::Metal::ComputeEncoder, qw : QuantWeight,
        input_buf : ML::MetalBuffer, output_buf : ML::MetalBuffer, rows : Int32,
      ) : Nil
        weight_buf, weight_offset = Qwen35Metal.weight_buffer_slot(qw)
        encoder.set_pipeline(matmul_pipeline)
        encoder.set_buffer(weight_buf, 0, offset: weight_offset)
        encoder.set_buffer(input_buf, 1)
        encoder.set_buffer(output_buf, 2, ML::Metal::BufferAccess::Write)
        encoder.set_value(qw.in_dim.to_u32, 3)
        encoder.set_value(qw.out_dim.to_u32, 4)
        encoder.set_value(rows.to_u32, 5)
        output_rows = rows * qw.out_dim
        encoder.dispatch_threadgroups({(output_rows + 1) // 2, 1, 1}, {64, 1, 1})
      end

      private def self.encode_activation(
        encoder : ML::Metal::ComputeEncoder, name : String,
        buffer : ML::MetalBuffer, count : Int32,
      ) : Nil
        encoder.set_pipeline(activation_pipeline(name))
        encoder.set_buffer(buffer, 0, ML::Metal::BufferAccess::ReadWrite)
        encoder.set_value(count.to_u32, 1)
        encoder.dispatch_1d(count, 256)
      end

      private def self.bf16_weights?(*weights : QuantWeight) : Bool
        weights.all?(&.type.bf16?)
      end

      private def self.validate_input(input : Array(Float32), rows : Int32, in_dim : Int32) : Nil
        unless input.size == rows * in_dim
          raise ArgumentError.new("BF16 projection input size mismatch")
        end
      end

      private def self.validate_chain(first : QuantWeight, second : QuantWeight) : Nil
        validate_weight(first)
        validate_weight(second)
        unless first.out_dim == second.in_dim
          raise ArgumentError.new("BF16 projection chain shape mismatch")
        end
      end

      private def self.validate_weight(qw : QuantWeight) : Nil
        expected_bytes = qw.out_dim.to_i64 * qw.in_dim * 2_i64
        unless qw.type.bf16? && qw.raw.size.to_i64 == expected_bytes
          raise ArgumentError.new("BF16 projection weight size mismatch")
        end
      end

      private def self.upload(values : Array(Float32), buffers : Array(ML::MetalBuffer)) : ML::MetalBuffer
        buffer = allocate(values.size.to_i64 * sizeof(Float32), buffers)
        buffer.write(values)
        buffer
      end

      private def self.allocate(bytes : Int64, buffers : Array(ML::MetalBuffer)) : ML::MetalBuffer
        buffer = ML::MetalBuffer.new(bytes)
        buffers << buffer
        buffer
      end

      private def self.matmul_pipeline : ML::Metal::ComputePipeline
        ML::Metal::PipelineCache.get("qi21_bf16_batch_matmul") do
          ML::Metal::ComputePipeline.new("qi21_bf16_batch_matmul", SOURCE)
        end
      end

      private def self.activation_pipeline(name : String) : ML::Metal::ComputePipeline
        ML::Metal::PipelineCache.get(name) do
          ML::Metal::ComputePipeline.new(name, SOURCE)
        end
      end
    {% end %}
  end

  # Experimental Q8_0 batch projection kept local to Qwen-Image. The general
  # Qwen 3.5 quantized route and all non-Q8_0 weights remain unchanged.
  module QwenImage21MetalQ8
    VEC4_BYTES = 4096_i64 * (4096 // 32) * 34

    def self.vec4_enabled?(long_tiles : Bool, shape : StaticArray(Int32, 3)?,
                           setting : String? = ENV["QWEN_IMAGE21_Q8_VEC4"]?) : Bool
      setting == "1" && long_tiles && shape == StaticArray[1, 64, 64]
    end

    # The prefix owner serializes cached steps and drains each stack before
    # invalidation. Only the first eligible projection allocates GPU storage.
    class Vec4Workspace
      @buffer : ML::MetalBuffer?

      def buffer : ML::MetalBuffer
        @buffer ||= begin
          scratch = ML::MetalBuffer.new(VEC4_BYTES, ML::StorageMode::Private)
          QwenImage21MetalAttentionRouteDiagnostics::TRACE.record_vec4_allocation
          scratch
        end
      end

      def close : Nil
        @buffer.try(&.release)
        @buffer = nil
      end
    end

    def self.register_reuse_enabled?(device_name : String, batch : Int32, override : String?) : Bool
      case override
      when "0"
        false
      when "1"
        true
      when nil
        device_name == "Apple M2 Max" && batch >= 256
      else
        false
      end
    end

    def self.kernel_name(device_name : String, batch : Int32, override : String?) : String
      register_reuse_enabled?(device_name, batch, override) ? "qi21_q8_0_register_reuse_matmul" : "qi21_q8_0_batch_matmul"
    end

    {% if flag?(:cpu_only) %}
      def self.encode_matmul_to_buffer(
        encoder : ML::Metal::ComputeEncoder, weight : QuantWeight,
        input : ML::MetalBuffer, output : ML::MetalBuffer, batch : Int32,
        *, fast_mma : Bool = false, route_batch : Int32? = nil, long_projection_tiles : Bool = false,
        vec4 : QwenImage21MetalQ8::Vec4Workspace? = nil,
      ) : Bool
        false
      end
    {% else %}
      SOURCE                       = QWEN_IMAGE21_METAL_SOURCE
      REGISTER4_KERNEL             = "qi21_q8_0_register_reuse4x4_matmul"
      STATIC_REGISTER4_KERNEL      = "qi21_q8_0_register_reuse4x4_static_matmul"
      STATIC_REGISTER8_ROWS_KERNEL = "qi21_q8_0_register_reuse4x8_static_matmul"
      PACK_KERNEL = "qi21_pack_q8_channels4"
      PACK_SOURCE = {{ read_file("#{__DIR__}/../../../metal/kernels/qwen_image21/q8_pack.metal") }}

      def self.encode_matmul_to_buffer(
        encoder : ML::Metal::ComputeEncoder, weight : QuantWeight,
        input : ML::MetalBuffer, output : ML::MetalBuffer, batch : Int32,
        *, fast_mma : Bool = false, route_batch : Int32? = nil, long_projection_tiles : Bool = false,
        vec4 : QwenImage21MetalQ8::Vec4Workspace? = nil,
      ) : Bool
        return false unless weight.type.q8_0? && batch > 0 && weight.out_dim > 0 && weight.in_dim > 0 && weight.in_dim % 32 == 0
        return false unless weight.raw.size.to_i64 == weight.out_dim.to_i64 * (weight.in_dim // 32) * 34_i64
        return false if input.size < batch.to_i64 * weight.in_dim * sizeof(Float32)
        return false if output.size < batch.to_i64 * weight.out_dim * sizeof(Float32)
        ML::Metal::Device.init!
        device_name = ML::Metal::Device.instance.name
        selection_batch = route_batch || batch
        name = kernel_name(device_name, selection_batch, ENV["QWEN_IMAGE21_Q8_REGISTER_REUSE"]?)
        if name == "qi21_q8_0_register_reuse_matmul" && device_name == "Apple M2 Max" &&
           selection_batch >= 256 && weight.in_dim == 4096 && weight.out_dim == 4096 &&
           ENV["QWEN_IMAGE21_Q8_REGISTER4"]? == "1"
          name = REGISTER4_KERNEL
          if ENV["QWEN_IMAGE21_Q8_STATIC_SLOTS"]? == "1"
            name = STATIC_REGISTER4_KERNEL
            if (long_projection_tiles || (1024..1536).includes?(selection_batch)) &&
               ENV["QWEN_IMAGE21_Q8_STATIC_8_ROWS"]? == "1"
              name = STATIC_REGISTER8_ROWS_KERNEL
            end
          end
        end
        weight_buffer, weight_offset = Qwen35Metal.weight_buffer_slot(weight)
        {% if flag?(:darwin) && flag?(:aarch64) %}
          if fast_mma && selection_batch == 1024 && weight.in_dim == 4096 && weight.out_dim == 4096 &&
             weight_offset % 4 == 0 && input != output
            view = Qwen4::Metal::ExpertProjection::View
            if Qwen4::Metal::BatchProjection.encode(
                 encoder, weight.type, view.new(weight_buffer, weight_offset, weight.raw.size.to_i64),
                 view.new(input), view.new(output), weight.in_dim, weight.out_dim, batch,
                 route_tokens: selection_batch,
               )
              QwenImage21MetalAttentionRouteDiagnostics.record_fast_q8
              return true
            end
          end
        {% end %}
        interleaved = false
        if vec4 && long_projection_tiles && batch == 4096 && selection_batch == 4096 &&
           name == STATIC_REGISTER8_ROWS_KERNEL && weight_offset.even?
          # The resident encoder is serial. Encode pack, consume and the next
          # overwrite in order, with no extra command buffer or CPU wait.
          scratch = vec4.buffer
          packer = ML::Metal::PipelineCache.get(PACK_KERNEL) do
            ML::Metal::ComputePipeline.new(PACK_KERNEL, PACK_SOURCE)
          end
          encoder.set_pipeline(packer)
          encoder.set_buffer(weight_buffer, 0, offset: weight_offset)
          encoder.set_buffer(scratch, 1, ML::Metal::BufferAccess::Write)
          encoder.dispatch_threadgroups({4096 * 4096 // (4 * 128), 1, 1}, {128, 1, 1})
          weight_buffer = scratch
          weight_offset = 0_i64
          interleaved = true
        end
        encoder.set_pipeline(pipeline(name, interleaved))
        encoder.set_buffer(weight_buffer, 0, offset: weight_offset)
        encoder.set_buffer(input, 1)
        encoder.set_buffer(output, 2, ML::Metal::BufferAccess::Write)
        encoder.set_value(weight.in_dim.to_u32, 3)
        encoder.set_value(weight.out_dim.to_u32, 4)
        encoder.set_value(batch.to_u32, 5)
        if name == STATIC_REGISTER8_ROWS_KERNEL
          encoder.dispatch_threadgroups({weight.out_dim // 16, (batch + 7) // 8, 1}, {128, 1, 1})
          QwenImage21MetalAttentionRouteDiagnostics::TRACE.record_vec4_q8 if interleaved
        elsif name == REGISTER4_KERNEL || name == STATIC_REGISTER4_KERNEL
          encoder.dispatch_threadgroups({weight.out_dim // 16, (batch + 3) // 4, 1}, {128, 1, 1})
        elsif name == "qi21_q8_0_register_reuse_matmul"
          encoder.dispatch_threadgroups({(weight.out_dim + 7) // 8, (batch + 7) // 8, 1}, {128, 1, 1})
        else
          encoder.dispatch_threadgroups({(weight.out_dim + 3) // 4, (batch + 7) // 8, 1}, {128, 1, 1})
        end
        true
      end

      private def self.pipeline(name : String, interleaved : Bool) : ML::Metal::ComputePipeline
        # A shared entry point with different weight ABIs must never alias.
        ML::Metal::PipelineCache.get(interleaved ? "#{name}_vec4" : name) do
          source = case name
                   when STATIC_REGISTER4_KERNEL
                     "#define QI21_Q8_STATIC_SLOTS 1\n" + SOURCE
                   when STATIC_REGISTER8_ROWS_KERNEL
                     flags = "#define QI21_Q8_STATIC_SLOTS 1\n#define QI21_Q8_STATIC_8_ROWS 1\n"
                     flags += "#define QI21_Q8_VEC4 1\n" if interleaved
                     flags + SOURCE
                   else
                     SOURCE
                   end
          ML::Metal::ComputePipeline.new(name, source)
        end
      end
    {% end %}
  end

  # The Qwen 3.5 host-array matmul may switch Q5/Q6 batches to a separate GEMM
  # kernel. Qwen-Image's resident stack uses the buffer-level GEMV encoder, so
  # its hybrid reference must use that same numerical route at every batch size.
  module QwenImage21MetalQuantized
    {% if flag?(:cpu_only) %}
      def self.matmul(qw : QuantWeight, input : Array(Float32), rows : Int32) : Array(Float32)?
        nil
      end
    {% else %}
      def self.matmul(qw : QuantWeight, input : Array(Float32), rows : Int32) : Array(Float32)?
        return nil unless rows > 0
        input_buf = ML::MetalBuffer.from_array(input)
        output_buf = ML::MetalBuffer.new(rows.to_i64 * qw.out_dim * sizeof(Float32))
        begin
          return nil unless Qwen35Metal.matmul_to_buffer(qw, input_buf, output_buf, rows)
          output_buf.read(rows * qw.out_dim)
        ensure
          input_buf.release
          output_buf.release
        end
      end
    {% end %}
  end

  class QwenImage21MetalProjectionBackend
    include ComputeBackend
    include QwenImage21FusedProjectionBackend
    include QwenImage21ResidentInputProjectionBackend

    getter metal_projection_count = 0
    getter bf16_projection_count = 0
    getter fused_outer_command_count = 0

    def initialize(@strict : Bool = true, @resident_input : Bool = true)
      @cpu = F32Backend.new
    end

    def resident_input? : Bool
      @resident_input
    end

    def strict? : Bool
      @strict
    end

    def self.available? : Bool
      {% if flag?(:cpu_only) %}
        false
      {% else %}
        Qwen35Metal.available?
      {% end %}
    end

    def matmul(x : Array(Float32), rows : Int32, qw : QuantWeight,
               bias : Array(Float32)) : Array(Float32)
      unless bias.size == qw.out_dim
        raise ArgumentError.new("bias size #{bias.size} does not match projection output #{qw.out_dim}")
      end
      unless x.size == rows * qw.in_dim
        raise ArgumentError.new("projection input size mismatch")
      end
      return [] of Float32 if rows == 0

      {% if flag?(:cpu_only) %}
        if @strict
          raise ArgumentError.new("Metal disabled (cpu_only)")
        else
          @cpu.matmul(x, rows, qw, bias)
        end
      {% else %}
        result = if qw.type.bf16?
                   QwenImage21MetalBF16.matmul(qw, x, rows)
                 else
                   QwenImage21MetalQuantized.matmul(qw, x, rows)
                 end
        if result
          @metal_projection_count += 1
          @bf16_projection_count += 1 if qw.type.bf16?
          add_bias!(result, rows, qw.out_dim, bias)
          result
        elsif @strict
          raise ArgumentError.new(
            "no Qwen-Image Metal projection route for #{qw.type.name} #{qw.in_dim}x#{qw.out_dim} batch=#{rows}"
          )
        else
          @cpu.matmul(x, rows, qw, bias)
        end
      {% end %}
    end

    def project_text_layers(
      input : Array(Float32), rows : Int32,
      input_weight : QuantWeight, output_weight : QuantWeight,
    ) : Array(Float32)?
      return [] of Float32 if rows == 0
      result = QwenImage21MetalBF16.project_text_layers(
        input, rows, input_weight, output_weight
      )
      if result
        @metal_projection_count += 2
        @bf16_projection_count += 2
        @fused_outer_command_count += 1
      end
      result
    end

    def project_timestep_layers(
      input : Array(Float32), rows : Int32,
      first_weight : QuantWeight, second_weight : QuantWeight,
      modulation_weight : QuantWeight, scale_weight : QuantWeight,
    ) : {Array(Float32), Array(Float32)}?
      result = QwenImage21MetalBF16.project_timestep_layers(
        input, rows, first_weight, second_weight, modulation_weight, scale_weight
      )
      if result
        @metal_projection_count += 4
        @bf16_projection_count += 4
        @fused_outer_command_count += 1
      end
      result
    end

    def layer_norm!(x : Array(Float32), n_pos : Int32, dim : Int32,
                    w : Array(Float32), b : Array(Float32)) : Nil
      @cpu.layer_norm!(x, n_pos, dim, w, b)
    end

    def softmax_row!(scores : Array(Float32), offset : Int32, len : Int32) : Nil
      @cpu.softmax_row!(scores, offset, len)
    end

    def gelu(x : Float32) : Float32
      @cpu.gelu(x)
    end

    def dot(a : Array(Float32), a_off : Int32, b : Array(Float32),
            b_off : Int32, len : Int32) : Float32
      @cpu.dot(a, a_off, b, b_off, len)
    end

    private def add_bias!(output : Array(Float32), rows : Int32, out_dim : Int32,
                          bias : Array(Float32)) : Nil
      return if bias.all?(&.zero?)
      rows.times do |row|
        offset = row * out_dim
        out_dim.times { |column| output[offset + column] += bias[column] }
      end
    end
  end

  struct QwenImage21MetalBlockStats
    getter command_buffers : Int32
    getter projection_dispatches : Int32
    getter intermediate_readbacks : Int32
    getter final_readbacks : Int32
    getter active_tokens : Int32
    getter image_projection_rows : Int32
    getter input_encode_ms : Float64?
    getter gpu_command_ms : Float64?
    getter phase_gpu_ms : Hash(String, Float64)?
    getter phase_wait_ms : Hash(String, Float64)?
    getter buffer_prepare_ms : Float64?
    getter readback_ms : Float64?

    def initialize(@command_buffers, @projection_dispatches,
                   @intermediate_readbacks, @final_readbacks, @active_tokens,
                   @image_projection_rows = 0, @input_encode_ms = nil,
                   @gpu_command_ms = nil,
                   @phase_gpu_ms = nil, @phase_wait_ms = nil,
                   @buffer_prepare_ms = nil, @readback_ms = nil)
    end
  end

  # Phase probes wait at every boundary. Long resident passes also use this
  # recorder to bound command size and sum completed GPU intervals.
  class QwenImage21MetalPhaseRecorder
    getter command_buffers = 0
    getter phase_wait_ms = Hash(String, Float64).new(0.0)

    @pending : Tuple(ML::Metal::CommandBuffer, String)? = nil

    def initialize(@lookahead : Bool = false)
      @phase_gpu_ms = Hash(String, Float64).new(0.0)
      @timestamps_available = true
    end

    def phase_gpu_ms : Hash(String, Float64)?
      @timestamps_available ? @phase_gpu_ms : nil
    end

    def gpu_total_ms : Float64?
      @timestamps_available ? @phase_gpu_ms.values.sum : nil
    end

    def rotate(
      command : ML::Metal::CommandBuffer, encoder : ML::Metal::ComputeEncoder,
      phase : String,
    ) : {ML::Metal::CommandBuffer, ML::Metal::ComputeEncoder}
      submit(command, encoder, phase)
      next_command = ML::Metal::CommandBuffer.new
      {next_command, ML::Metal::ComputeEncoder.new(next_command)}
    end

    def finish(
      command : ML::Metal::CommandBuffer, encoder : ML::Metal::ComputeEncoder,
      phase : String,
    ) : Nil
      submit(command, encoder, phase)
      drain
    end

    # Submit one group ahead on the same tracked queue. Metal can fault in
    # its weight windows while the preceding group uses the shared scratch.
    # Retain the new command before checking the previous completion status
    # so even a failed wait leaves the last submission available to drain.
    private def submit(command : ML::Metal::CommandBuffer, encoder : ML::Metal::ComputeEncoder, phase : String) : Nil
      previous = @pending
      if previous && previous[0].transport_identity != command.transport_identity
        raise ArgumentError.new("layer lookahead requires the same Metal queue")
      end
      encoder.end_encoding
      if @lookahead
        command.commit
        @pending = {command, phase}
        record(*previous) if previous
      else
        started = Time.instant
        command.commit
        record(command, phase, started)
      end
    end

    def drain : Nil
      if pending = @pending
        @pending = nil
        record(*pending)
      end
    end

    private def record(command : ML::Metal::CommandBuffer, phase : String, started = Time.instant) : Nil
      elapsed = command.wait_gpu_elapsed_seconds?
      @phase_wait_ms[phase] += (Time.instant - started).total_milliseconds
      @command_buffers += 1
      if gpu_ms = elapsed.try { |seconds| seconds * 1000.0 }
        @phase_gpu_ms[phase] += gpu_ms
      else
        @timestamps_available = false
      end
    end
  end

  class QwenImage21MetalBlockResult
    getter hidden : Array(Float32)
    getter stats : QwenImage21MetalBlockStats
    getter output_buffer : ML::MetalBuffer?

    def initialize(@hidden, @stats, @output_buffer = nil)
    end

    # Transfer the retained projected output to a caller that will consume it
    # on Metal. The ordinary Array-returning API never retains this buffer.
    def take_output_buffer : ML::MetalBuffer?
      output = @output_buffer
      @output_buffer = nil
      output
    end

    def release : Nil
      @output_buffer.try(&.release)
      @output_buffer = nil
    end

    def finalize
      release
    rescue
      nil
    end
  end

  class QwenImage21MetalProjectedResult
    getter output : Array(Float32)
    getter stats : QwenImage21MetalBlockStats
    getter output_buffer : ML::MetalBuffer?

    def initialize(@output, @stats, @output_buffer = nil)
    end

    def take_output_buffer : ML::MetalBuffer?
      output = @output_buffer
      @output_buffer = nil
      output
    end

    def release : Nil
      @output_buffer.try(&.release)
      @output_buffer = nil
    end

    def finalize
      release
    rescue
      nil
    end
  end

  class QwenImage21MetalResidentInput
    getter image_input : Array(Float32)
    getter projected_text : Array(Float32)
    getter time_input : Array(Float32)
    getter source_rows : Array(Int32)
    getter target_mask : Array(Bool)
    getter image_weight : QuantWeight
    getter timestep_linear_1 : QuantWeight
    getter timestep_linear_2 : QuantWeight
    getter modulation_weight : QuantWeight
    getter scale_weight : QuantWeight
    getter target_image_buffer : ML::MetalBuffer?
    getter target_image_rows : Int32
    getter single_image_shape : StaticArray(Int32, 3)?

    def initialize(@image_input, @projected_text, @time_input, @source_rows,
                   @target_mask, @image_weight, @timestep_linear_1,
                   @timestep_linear_2, @modulation_weight, @scale_weight,
                   @target_image_buffer : ML::MetalBuffer? = nil,
                   @target_image_rows : Int32 = 0,
                   @single_image_shape : StaticArray(Int32, 3)? = nil)
    end

    def image_rows : Int32
      @image_input.size // @image_weight.in_dim + @target_image_rows
    end

    def time_rows : Int32
      @time_input.size // @timestep_linear_1.in_dim
    end

    def image_target_suffix?(prefix_tokens : Int32) : Bool
      return false unless prefix_tokens > 0 && prefix_tokens < @source_rows.size
      return false unless @target_mask.first(prefix_tokens).none? &&
                          @target_mask[prefix_tokens..].all?
      prefix_image_rows = @source_rows.first(prefix_tokens).count { |row| row < 0 }
      @source_rows[prefix_tokens..].each_with_index.all? do |row, index|
        row == -(prefix_image_rows + index + 1)
      end
    end
  end

  # One side of a paired cached-target transformer call. The input and token
  # layout remain per-sample so raw prefix certification cannot alias across
  # the pair; only target rows are packed for the shared DiT layer schedule.
  class QwenImage21MetalCachedTargetPairInput
    getter resident_input : QwenImage21MetalResidentInput
    getter layout : QwenImage21TokenLayout
    getter condition_image_input : Array(Float32)
    getter encoder_hidden : Array(Float32)
    getter prefix_tokens : Int32

    def initialize(
      @resident_input, @layout, @condition_image_input,
      @encoder_hidden, @prefix_tokens,
    )
    end
  end

  # A prefix cache is reusable only when the raw inputs that produced its
  # hidden state and t=0 modulation are identical. Tensor objects are treated
  # as immutable for the lifetime of the loaded model.
  class QwenImage21MetalRawPrefixCertificate
    @encoder_hidden : Array(Float32)
    @projected_text : Array(Float32)
    @text_norm : Array(Float32)
    @source_rows : Array(Int32)
    @prefix_image_input : Array(Float32)
    @time_zero : Array(Float32)
    @target_mask : Array(Bool)
    @positions : Array(StaticArray(Int32, 3))
    @image_ids : Array(Int32)
    @key_valid : Array(Bool)

    def self.prefix_closed?(layout : QwenImage21TokenLayout, prefix_tokens : Int32) : Bool
      return false unless prefix_tokens > 0 && prefix_tokens < layout.token_count
      return false unless layout.image_ids.size == layout.token_count &&
                          layout.key_valid.size == layout.token_count
      layout.image_ids.first(prefix_tokens).none? do |prefix_id|
        prefix_id >= 0 && layout.image_ids[prefix_tokens..].each_with_index.any? do |target_id, index|
          layout.key_valid[prefix_tokens + index] && target_id == prefix_id
        end
      end
    end

    def initialize(
      image_input : Array(Float32), encoder_hidden : Array(Float32),
      input : QwenImage21MetalResidentInput,
      layout : QwenImage21TokenLayout,
      @weights : QwenImage21TransformerWeights, @prefix_tokens : Int32,
    )
      @encoder_hidden = encoder_hidden.dup
      @projected_text = input.projected_text.dup
      @text_norm = @weights.text_norm.dup
      @source_rows = input.source_rows.first(@prefix_tokens)
      image_rows = @source_rows.count { |row| row < 0 }
      @prefix_image_input = image_input.first(image_rows * input.image_weight.in_dim)
      time_width = input.timestep_linear_1.in_dim
      @time_zero = input.time_input.last(time_width)
      @target_mask = layout.target_token_mask.first(@prefix_tokens)
      @positions = layout.positions.first(@prefix_tokens)
      @image_ids = layout.image_ids.first(@prefix_tokens)
      @key_valid = layout.key_valid.first(@prefix_tokens)
    end

    def compatible?(
      image_input : Array(Float32), encoder_hidden : Array(Float32),
      input : QwenImage21MetalResidentInput,
      layout : QwenImage21TokenLayout,
      weights : QwenImage21TransformerWeights, prefix_tokens : Int32,
    ) : Bool
      return false unless prefix_tokens == @prefix_tokens
      return false unless {weights.img_in, weights.timestep_linear_1,
                           weights.timestep_linear_2, weights.modulation,
                           weights.norm_out_linear, weights.text_in_layer,
                           weights.text_out_layer, weights.proj_out}.zip({@weights.img_in, @weights.timestep_linear_1,
                                                                          @weights.timestep_linear_2, @weights.modulation,
                                                                          @weights.norm_out_linear, @weights.text_in_layer,
                                                                          @weights.text_out_layer, @weights.proj_out}).all? { |current, cached| current.same?(cached) }
      return false unless encoder_hidden == @encoder_hidden && weights.text_norm == @text_norm
      return false unless input.projected_text == @projected_text
      return false unless input.source_rows.first(prefix_tokens) == @source_rows
      return false unless image_input.first(@prefix_image_input.size) == @prefix_image_input
      return false unless input.time_rows == 2
      return false unless input.time_input.last(@time_zero.size) == @time_zero
      return false unless layout.target_token_mask.first(prefix_tokens) == @target_mask
      return false unless layout.positions.first(prefix_tokens) == @positions
      return false unless layout.image_ids.first(prefix_tokens) == @image_ids
      layout.key_valid.first(prefix_tokens) == @key_valid
    end
  end

  class QwenImage21MetalPrefixCache
    getter prefix_tokens : Int32
    getter total_tokens : Int32
    getter k_buffers : Array(ML::MetalBuffer)
    getter v_buffers : Array(ML::MetalBuffer)
    getter prefix_output_buffer : ML::MetalBuffer
    property prefix_output : Array(Float32)
    property raw_certificate : QwenImage21MetalRawPrefixCertificate?
    getter q8_workspace = QwenImage21MetalQ8::Vec4Workspace.new

    @closed = false

    def initialize(
      hidden : Array(Float32), modulation : Array(Float32),
      positions : Array(StaticArray(Int32, 3)), image_ids : Array(Int32),
      key_valid : Array(Bool), layers : Array(QwenImage21BlockWeights),
      config : QwenImage21BlockConfig, @prefix_tokens : Int32,
      @total_tokens : Int32,
    )
      @dim = config.hidden_dim
      @heads = config.heads
      @head_dim = config.head_dim
      @intermediate_dim = config.intermediate_dim
      @axes_dims = config.axes_dims
      @eps = config.eps
      @rope_theta = config.rope_theta
      @layer_refs = layers.dup
      @prefix_hidden = hidden.first(@prefix_tokens * @dim)
      @prefix_modulation = modulation.first(@prefix_tokens * 4 * @dim)
      @prefix_positions = positions.first(@prefix_tokens)
      @prefix_image_ids = image_ids.first(@prefix_tokens)
      @prefix_key_valid = key_valid.first(@prefix_tokens)
      @prefix_output = Array(Float32).new(@prefix_tokens * @dim, 0.0_f32)
      @raw_certificate = nil
      @k_buffers = [] of ML::MetalBuffer
      @v_buffers = [] of ML::MetalBuffer
      bytes = @prefix_tokens.to_i64 * @dim * sizeof(Float32)
      @prefix_output_buffer = ML::MetalBuffer.new(bytes)
      begin
        layers.size.times do
          @k_buffers << ML::MetalBuffer.new(bytes)
          @v_buffers << ML::MetalBuffer.new(bytes)
        end
      rescue ex
        close
        raise ex
      end
    end

    def compatible?(
      hidden : Array(Float32), token_count : Int32,
      modulation : Array(Float32),
      positions : Array(StaticArray(Int32, 3)), image_ids : Array(Int32),
      key_valid : Array(Bool), layers : Array(QwenImage21BlockWeights),
      config : QwenImage21BlockConfig, target_start : Int32,
    ) : Bool
      return false if @closed
      return false if @raw_certificate
      return false unless target_start == @prefix_tokens && token_count == @total_tokens
      return false unless config.hidden_dim == @dim && config.heads == @heads
      return false unless config.head_dim == @head_dim && config.intermediate_dim == @intermediate_dim
      return false unless config.axes_dims == @axes_dims && config.eps == @eps && config.rope_theta == @rope_theta
      return false unless layers.size == @layer_refs.size
      return false unless layers.each_with_index.all? { |layer, index| layer.same?(@layer_refs[index]) }
      return false unless prefix_matches?(hidden, @prefix_hidden)
      return false unless prefix_matches?(modulation, @prefix_modulation)
      return false unless positions.first(@prefix_tokens) == @prefix_positions
      return false unless image_ids.first(@prefix_tokens) == @prefix_image_ids
      key_valid.first(@prefix_tokens) == @prefix_key_valid
    end

    def compatible_raw?(
      image_input : Array(Float32), encoder_hidden : Array(Float32),
      input : QwenImage21MetalResidentInput,
      layout : QwenImage21TokenLayout,
      weights : QwenImage21TransformerWeights,
      config : QwenImage21BlockConfig, prefix_tokens : Int32,
    ) : Bool
      return false if @closed
      return false unless certificate = @raw_certificate
      return false unless prefix_tokens == @prefix_tokens && layout.token_count == @total_tokens
      return false unless QwenImage21MetalRawPrefixCertificate.prefix_closed?(layout, prefix_tokens)
      return false unless config.hidden_dim == @dim && config.heads == @heads
      return false unless config.head_dim == @head_dim && config.intermediate_dim == @intermediate_dim
      return false unless config.axes_dims == @axes_dims && config.eps == @eps && config.rope_theta == @rope_theta
      return false unless weights.layers.size == @layer_refs.size
      return false unless weights.layers.each_with_index.all? { |layer, index| layer.same?(@layer_refs[index]) }
      certificate.compatible?(image_input, encoder_hidden, input, layout, weights, prefix_tokens)
    end

    def close : Nil
      return if @closed
      @closed = true
      @k_buffers.each(&.release)
      @v_buffers.each(&.release)
      @prefix_output_buffer.release
      @q8_workspace.close
      @k_buffers.clear
      @v_buffers.clear
    end

    def finalize
      close
    rescue
      nil
    end

    private def prefix_matches?(values : Array(Float32), expected : Array(Float32)) : Bool
      return false if values.size < expected.size
      expected.each_with_index.all? { |value, index| values[index] == value }
    end
  end

  module QwenImage21MetalPrestepPolicy
    def self.windowed?(device : String, shapes : Array(StaticArray(Int32, 3)),
                       image_mask : Array(Bool), setting : String? = ENV["QWEN_IMAGE21_PRESTEP_FAST"]?) : Bool
      (setting == "1" || setting == "hybrid") && device == "Apple M2 Max" &&
        shapes.size == 1 && shapes.first == StaticArray[1, 64, 64] &&
        (1..512).includes?(image_mask.size) && image_mask.none?
    end
  end

  # Opt-in route policy for the experimental query/KV-tiled attention kernel.
  # The 8-key tile shares K/V across consecutive queries in the same head.
  module QwenImage21MetalAttentionPolicy
    LEGACY_KERNEL                   = "qi21_block_causal_attention"
    TILED_KERNEL                    = "qi21_block_causal_attention_tiled"
    VECTOR_TILED_KERNEL             = "qi21_block_causal_attention_tiled_vector"
    VECTOR_QUERY8_KERNEL            = "qi21_block_causal_attention_tiled_vector_query8"
    DENSE_SUFFIX_KERNEL             = "qi21_block_causal_attention_tiled_vector_query8_dense_suffix"
    DENSE_SUFFIX_QUERY16_KERNEL     = "qi21_block_causal_attention_tiled_vector_query16_dense_suffix"
    DENSE_SUFFIX_QUERY16_K16_KERNEL = "qi21_block_causal_attention_tiled_vector_query16_k16_dense_suffix"
    DIRECT_KERNEL                   = "qi21_block_causal_attention_direct"
    CACHED_UNIFORM_KERNEL           = "qi21_block_causal_attention_cached_uniform"
    BF16_STAGED_KERNEL              = "qi21_block_causal_attention_bf16_staged"
    BF16_STAGED_TOKENS              = 1254
    private LONG_IMAGE_TOKENS               = 4096
    private LONG_MAX_PREFIX_TOKENS          =  512

    def self.kernel_name(
      head_dim : Int32, total_tokens : Int32, query_tokens : Int32,
      setting : String? = ENV["QWEN_IMAGE21_ATTENTION_TILE"]?,
      bf16_stages_setting : String? = ENV["QWEN_IMAGE21_ATTENTION_BF16_STAGES"]?,
      query_offset : Int32 = 0,
    ) : String
      staged_shape = head_dim == 128 && total_tokens == BF16_STAGED_TOKENS &&
                     query_tokens > 0 && query_tokens <= total_tokens &&
                     query_offset >= 0 && query_offset <= total_tokens - query_tokens
      return BF16_STAGED_KERNEL if bf16_stages_setting == "1" && staged_shape
      return LEGACY_KERNEL unless setting == "1"
      return LEGACY_KERNEL unless head_dim == 128 && total_tokens >= 8 && query_tokens >= 4
      TILED_KERNEL
    end

    # Every prefix key precedes the first query. Every remaining key
    # belongs to the same image as every query, so future keys are visible.
    def self.dense_suffix?(image_ids : Array(Int32), key_valid : Array(Bool), prefix_tokens : Int32) : Bool
      return false unless 0 < prefix_tokens < image_ids.size && image_ids.size == key_valid.size
      image = image_ids[prefix_tokens]
      image >= 0 && key_valid.all? && (prefix_tokens...image_ids.size).all? { |index| image_ids[index] == image }
    end

    def self.cached_dense_suffix?(image_ids : Array(Int32), key_valid : Array(Bool), prefix_tokens : Int32,
                                  setting : String? = ENV["QWEN_IMAGE21_ATTENTION_DENSE_SUFFIX"]?) : Bool
      enabled = setting == "1" || (setting.nil? && image_ids.size - prefix_tokens == LONG_IMAGE_TOKENS)
      enabled && dense_suffix?(image_ids, key_valid, prefix_tokens)
    end

    # The long tiled route shares each K/V tile without changing the per-key
    # reduction or the order of the online softmax updates.
    def self.long_tiled_kernel(device : String, heads : Int32, total_tokens : Int32,
                               query_tokens : Int32, query_offset : Int32, dense_suffix : Bool,
                               setting : String? = ENV["QWEN_IMAGE21_ATTENTION_LONG_ORDERED"]?,
                               *, cached_shape : StaticArray(Int32, 3)? = nil,
                               split_shape : StaticArray(Int32, 3)? = nil,
                               direct : String? = ENV["QWEN_IMAGE21_ATTENTION_DIRECT"]?,
                               uniform : String? = ENV["QWEN_IMAGE21_ATTENTION_CACHED_UNIFORM"]?) : String?
      return unless setting.nil? || setting == "1"
      return unless device == "Apple M2 Max" && heads == 32
      prefix_tokens = total_tokens - LONG_IMAGE_TOKENS
      return unless (1..LONG_MAX_PREFIX_TOKENS).includes?(prefix_tokens)
      if query_offset == 0 && (query_tokens == total_tokens || (query_tokens == prefix_tokens && prefix_tokens >= 4))
        VECTOR_TILED_KERNEL
      elsif dense_suffix && query_tokens == LONG_IMAGE_TOKENS && query_offset == prefix_tokens
        # Only the validated single-image split and cache-hit paths supply
        # shapes. A paired suffix can have the same number of queries.
        if cached_shape == StaticArray[1, 64, 64] && (uniform.nil? || uniform == "1")
          return direct == "1" ? DIRECT_KERNEL : CACHED_UNIFORM_KERNEL
        end
        if direct == "1" && split_shape == StaticArray[1, 64, 64] && prefix_tokens >= 4
          return DIRECT_KERNEL
        end
        DENSE_SUFFIX_QUERY16_K16_KERNEL
      end
    end

    # Only the single resident denoiser supplies a target shape. Paired
    # warmups use the same cache builder and must retain the joint route.
    def self.split_first_attention?(
      device : String, heads : Int32, head_dim : Int32,
      shape : StaticArray(Int32, 3)?, image_ids : Array(Int32), key_valid : Array(Bool), prefix_tokens : Int32,
      setting : String? = ENV["QWEN_IMAGE21_ATTENTION_SPLIT_FIRST"]?,
      tile : String? = ENV["QWEN_IMAGE21_ATTENTION_TILE"]?,
      ordered : String? = ENV["QWEN_IMAGE21_ATTENTION_LONG_ORDERED"]?,
      dense : String? = ENV["QWEN_IMAGE21_ATTENTION_DENSE_SUFFIX"]?,
    ) : Bool
      return false unless setting == "1" && tile == "1" && head_dim == 128 && shape == StaticArray[1, 64, 64]
      return false unless prefix_tokens.in?(4..LONG_MAX_PREFIX_TOKENS) && image_ids.size - LONG_IMAGE_TOKENS == prefix_tokens
      return false unless long_tiled_kernel(device, heads, image_ids.size, prefix_tokens, 0, false, ordered) == VECTOR_TILED_KERNEL
      cached_dense_suffix?(image_ids, key_valid, prefix_tokens, dense) &&
        (0...prefix_tokens).all? { |row| image_ids[row] < 0 }
    end

    # Called only for a resident single image on a cache hit. A negative
    # image ID denotes a text token, so reference image prefixes stay on the
    # existing projection route.
    def self.long_cached_projection_tiles?(device : String, heads : Int32, head_dim : Int32,
                                           image_ids : Array(Int32), prefix_tokens : Int32, dense_suffix : Bool,
                                           setting : String? = ENV["QWEN_IMAGE21_LONG_ORDERED_PROJECTIONS"]?) : Bool
      return false unless setting == "1" && device == "Apple M2 Max" && heads == 32 && head_dim == 128 && dense_suffix
      return false unless (1..LONG_MAX_PREFIX_TOKENS).includes?(prefix_tokens) &&
                          image_ids.size - prefix_tokens == LONG_IMAGE_TOKENS
      (0...prefix_tokens).all? { |index| image_ids[index] < 0 }
    end

    # long_tiles already requires M2 Max and a dense, text-only cache hit.
    def self.q5_c64t16_enabled?(long_tiles : Bool, shape : StaticArray(Int32, 3)?,
                                setting : String? = ENV["QWEN_IMAGE21_MM128_Q5_C64T16"]?) : Bool
      setting == "1" && long_tiles && shape == StaticArray[1, 64, 64]
    end

    # The caller has already established a dense suffix and the M2 Max vector route.
    def self.dense_suffix_kernel(query_tokens : Int32, heads : Int32,
                                 setting : String? = ENV["QWEN_IMAGE21_ATTENTION_QUERY16"]?) : String
      return DENSE_SUFFIX_QUERY16_KERNEL if setting == "1" && query_tokens == 1024 && heads == 32
      DENSE_SUFFIX_KERNEL
    end

    # Match the block-causal predicate used by both attention Metal kernels.
    # Empty or length-mismatched masks are rejected rather than admitted as a
    # vacuously valid set of rows.
    def self.valid_rows?(image_ids : Array(Int32), key_valid : Array(Bool)) : Bool
      return false if image_ids.empty? || image_ids.size != key_valid.size

      image_ids.each_index.all? do |query|
        image_ids.each_index.any? do |key|
          key_valid[key] && (query >= key || (image_ids[query] >= 0 && image_ids[query] == image_ids[key]))
        end
      end
    end
  end

  # Approximate kernels are admitted only on cache hits with the measured
  # single-image layout. Reference prefixes and sparse masks keep exact math.
  module QwenImage21MetalFastMmaPolicy
    def self.routes(
      device : String, image_ids : Array(Int32), key_valid : Array(Bool), prefix_tokens : Int32,
      setting : String? = ENV["QWEN_IMAGE21_FAST_MMA"]?,
      q8_setting : String? = ENV["QWEN_IMAGE21_FAST_MMA_Q8"]?,
      attention_setting : String? = ENV["QWEN_IMAGE21_FAST_MMA_ATTENTION"]?,
    ) : {Bool, Bool}
      enabled = setting.nil? || setting == "1"
      q8 = q8_setting.nil? ? enabled : q8_setting == "1"
      attention = attention_setting.nil? ? enabled : attention_setting == "1"
      return {false, false} unless q8 || attention
      return {false, false} unless device == "Apple M2 Max" &&
                                   image_ids.size - prefix_tokens == 1024 && image_ids.size <= 1536 &&
                                   QwenImage21MetalAttentionPolicy.dense_suffix?(image_ids, key_valid, prefix_tokens) &&
                                   (0...prefix_tokens).all? { |index| image_ids[index] < 0 }
      {q8, attention}
    end
  end

  # Aggregates the kernel names observed at the Metal dispatch site. The
  # singleton caches its opt-in flag so disabled tracing is one branch per
  # attention dispatch and performs no allocation or I/O on that path.
  class QwenImage21MetalAttentionRouteTrace
    alias Dispatch = NamedTuple(
      kernel: String, head_dim: Int32, total_tokens: Int32, query_tokens: Int32)

    def initialize(@enabled : Bool)
      @dispatches = Hash(Dispatch, Int64).new(0_i64)
      @mutex = Mutex.new
      @fast_q8_dispatches = 0_i64
      @vec4_dispatches = 0_i64
      @vec4_allocations = 0_i64
      @q5_stock = 0_i64
      @q5_c64t16 = 0_i64
    end

    def record_q5_mm128(c64t16 : Bool) : Nil
      return unless @enabled
      @mutex.synchronize do
        if c64t16
          @q5_c64t16 += 1_i64
        else
          @q5_stock += 1_i64
        end
      end
    end

    def record_vec4_q8 : Nil
      return unless @enabled
      @mutex.synchronize { @vec4_dispatches += 1_i64 }
    end

    def record_vec4_allocation : Nil
      return unless @enabled
      @mutex.synchronize { @vec4_allocations += 1_i64 }
    end

    def record_selected(
      kernel_name : String, head_dim : Int32, total_tokens : Int32,
      query_tokens : Int32,
    ) : Nil
      return unless @enabled

      dispatch = {
        kernel: kernel_name, head_dim: head_dim,
        total_tokens: total_tokens, query_tokens: query_tokens,
      }
      @mutex.synchronize { @dispatches[dispatch] += 1_i64 }
    end

    def record_fast_q8 : Nil
      return unless @enabled
      @mutex.synchronize { @fast_q8_dispatches += 1_i64 }
    end

    def summary_lines(*, reset : Bool = false) : Array(String)
      return [] of String unless @enabled

      @mutex.synchronize do
        lines = @dispatches.map do |dispatch, count|
          "qwen_image21_attention_dispatch kernel=#{dispatch[:kernel]} " \
          "head_dim=#{dispatch[:head_dim]} total_tokens=#{dispatch[:total_tokens]} " \
          "query_tokens=#{dispatch[:query_tokens]} dispatches=#{count}"
        end.sort
        lines << "qwen_image21_fast_mma_q8_dispatches count=#{@fast_q8_dispatches}" if @fast_q8_dispatches > 0
        if @vec4_dispatches > 0 || @vec4_allocations > 0
          lines << "qwen_image21_q8_vec4_dispatches count=#{@vec4_dispatches} allocations=#{@vec4_allocations} scratch_bytes=#{QwenImage21MetalQ8::VEC4_BYTES}"
        end
        if @q5_stock > 0 || @q5_c64t16 > 0
          lines << "qwen_image21_q5_mm128_dispatches stock=#{@q5_stock} c64t16=#{@q5_c64t16}"
        end
        if reset
          @q5_stock = 0_i64
          @q5_c64t16 = 0_i64
          @dispatches.clear
          @fast_q8_dispatches = 0_i64
          @vec4_dispatches = 0_i64
          @vec4_allocations = 0_i64
        end
        lines
      end
    end
  end

  module QwenImage21MetalAttentionRouteDiagnostics
    TRACE = QwenImage21MetalAttentionRouteTrace.new(
      ENV["QWEN_IMAGE21_ATTENTION_ROUTE_TRACE"]? == "1"
    )

    Q5_TRACE = ->(c64t16 : Bool) { TRACE.record_q5_mm128(c64t16) }

    def self.record_selected(
      kernel_name : String, head_dim : Int32, total_tokens : Int32,
      query_tokens : Int32,
    ) : Nil
      TRACE.record_selected(kernel_name, head_dim, total_tokens, query_tokens)
    end

    def self.record_fast_q8 : Nil
      TRACE.record_fast_q8
    end

    def self.write_summary(io : IO = STDOUT, *, reset : Bool = false) : Nil
      TRACE.summary_lines(reset: reset).each { |line| io.puts(line) }
    end
  end

  # Exact single-command-buffer block-stack path. All normalization, Q/K RoPE,
  # segmented block-causal attention, projections, SwiGLU, and residual
  # updates remain in Metal buffers; only the final hidden state is read back.
  module QwenImage21MetalBlock
    def self.available? : Bool
      {% if flag?(:cpu_only) %}
        false
      {% else %}
        Qwen35Metal.available?
      {% end %}
    end

    {% if flag?(:cpu_only) %}
      def self.forward(
        hidden : Array(Float32), token_count : Int32,
        modulation : Array(Float32),
        positions : Array(StaticArray(Int32, 3)),
        image_ids : Array(Int32),
        weights : QwenImage21BlockWeights,
        config : QwenImage21BlockConfig,
        key_valid : Array(Bool)? = nil,
      ) : QwenImage21MetalBlockResult
        raise "Metal disabled (cpu_only)"
      end

      def self.forward_layers(
        hidden : Array(Float32), token_count : Int32,
        modulation : Array(Float32),
        positions : Array(StaticArray(Int32, 3)),
        image_ids : Array(Int32),
        layers : Array(QwenImage21BlockWeights),
        config : QwenImage21BlockConfig,
        key_valid : Array(Bool)? = nil,
      ) : QwenImage21MetalBlockResult
        raise "Metal disabled (cpu_only)"
      end

      def self.forward_layers_projected(
        hidden : Array(Float32), token_count : Int32,
        modulation : Array(Float32),
        positions : Array(StaticArray(Int32, 3)),
        image_ids : Array(Int32),
        layers : Array(QwenImage21BlockWeights),
        config : QwenImage21BlockConfig,
        scales : Array(Float32), output_weight : QuantWeight,
        key_valid : Array(Bool)? = nil,
      ) : QwenImage21MetalProjectedResult
        raise "Metal disabled (cpu_only)"
      end

      def self.forward_layers_resident(
        input : QwenImage21MetalResidentInput, token_count : Int32,
        positions : Array(StaticArray(Int32, 3)), image_ids : Array(Int32),
        layers : Array(QwenImage21BlockWeights), config : QwenImage21BlockConfig,
        output_weight : QuantWeight, key_valid : Array(Bool)?,
      ) : QwenImage21MetalProjectedResult
        raise "Metal disabled (cpu_only)"
      end

      def self.forward_layers_resident_capture_prefix(
        input : QwenImage21MetalResidentInput, token_count : Int32,
        positions : Array(StaticArray(Int32, 3)), image_ids : Array(Int32),
        layers : Array(QwenImage21BlockWeights), config : QwenImage21BlockConfig,
        output_weight : QuantWeight, key_valid : Array(Bool)?, prefix_tokens : Int32,
        certificate : QwenImage21MetalRawPrefixCertificate,
        *, retain_output_buffer : Bool = false,
      ) : Tuple(QwenImage21MetalProjectedResult, QwenImage21MetalPrefixCache)
        raise "Metal disabled (cpu_only)"
      end

      def self.forward_layers_resident_from_prefix_cache(
        input : QwenImage21MetalResidentInput, token_count : Int32,
        positions : Array(StaticArray(Int32, 3)), image_ids : Array(Int32),
        layers : Array(QwenImage21BlockWeights), config : QwenImage21BlockConfig,
        output_weight : QuantWeight, key_valid : Array(Bool)?,
        cache : QwenImage21MetalPrefixCache,
        image_input : Array(Float32), encoder_hidden : Array(Float32),
        layout : QwenImage21TokenLayout, weights : QwenImage21TransformerWeights,
        *, retain_output_buffer : Bool = false,
        before_final_submit : Proc(Nil)? = nil,
      ) : QwenImage21MetalProjectedResult
        raise "Metal disabled (cpu_only)"
      end

      def self.forward_layers_resident_cached_target_pair(
        sample_a : QwenImage21MetalCachedTargetPairInput,
        cache_a : QwenImage21MetalPrefixCache,
        sample_b : QwenImage21MetalCachedTargetPairInput,
        cache_b : QwenImage21MetalPrefixCache,
        layers : Array(QwenImage21BlockWeights), config : QwenImage21BlockConfig,
        output_weight : QuantWeight,
      ) : QwenImage21MetalProjectedResult
        raise "Metal disabled (cpu_only)"
      end

      def self.forward_layers_capture_prefix(
        hidden : Array(Float32), token_count : Int32,
        modulation : Array(Float32),
        positions : Array(StaticArray(Int32, 3)),
        image_ids : Array(Int32),
        layers : Array(QwenImage21BlockWeights),
        config : QwenImage21BlockConfig,
        key_valid : Array(Bool)?, prefix_tokens : Int32,
      ) : Tuple(QwenImage21MetalBlockResult, QwenImage21MetalPrefixCache)
        raise "Metal disabled (cpu_only)"
      end

      def self.forward_layers_projected_capture_prefix(
        hidden : Array(Float32), token_count : Int32,
        modulation : Array(Float32),
        positions : Array(StaticArray(Int32, 3)),
        image_ids : Array(Int32),
        layers : Array(QwenImage21BlockWeights),
        config : QwenImage21BlockConfig,
        scales : Array(Float32), output_weight : QuantWeight,
        key_valid : Array(Bool)?, prefix_tokens : Int32,
      ) : Tuple(QwenImage21MetalProjectedResult, QwenImage21MetalPrefixCache)
        raise "Metal disabled (cpu_only)"
      end

      def self.forward_layers_from_prefix_cache(
        hidden : Array(Float32), token_count : Int32,
        modulation : Array(Float32),
        positions : Array(StaticArray(Int32, 3)),
        image_ids : Array(Int32),
        layers : Array(QwenImage21BlockWeights),
        config : QwenImage21BlockConfig,
        key_valid : Array(Bool)?, cache : QwenImage21MetalPrefixCache,
      ) : QwenImage21MetalBlockResult
        raise "Metal disabled (cpu_only)"
      end

      def self.forward_layers_projected_from_prefix_cache(
        hidden : Array(Float32), token_count : Int32,
        modulation : Array(Float32),
        positions : Array(StaticArray(Int32, 3)),
        image_ids : Array(Int32),
        layers : Array(QwenImage21BlockWeights),
        config : QwenImage21BlockConfig,
        key_valid : Array(Bool)?, cache : QwenImage21MetalPrefixCache,
        scales : Array(Float32), output_weight : QuantWeight,
      ) : QwenImage21MetalProjectedResult
        raise "Metal disabled (cpu_only)"
      end
    {% else %}
      SOURCE = QWEN_IMAGE21_METAL_SOURCE

      private def self.phase_boundary(
        probe : QwenImage21MetalPhaseRecorder?,
        command : ML::Metal::CommandBuffer, encoder : ML::Metal::ComputeEncoder,
        phase : String,
      ) : {ML::Metal::CommandBuffer, ML::Metal::ComputeEncoder}
        probe ? probe.rotate(command, encoder, phase) : {command, encoder}
      end

      private LONG_CONTEXT_LAYERS_PER_COMMAND = 4
      private LONG_CONTEXT_ATTENTION_PAIRS    = 4096_i64 * 4096

      private def self.layer_batch_recorder(probe : QwenImage21MetalPhaseRecorder?,
                                            queries : Int32, keys : Int32) : QwenImage21MetalPhaseRecorder?
        # Bound the work submitted to the Metal command watchdog on long
        # passes, using the same kernels, data and order across commands.
        if probe.nil? && queries.to_i64 * keys >= LONG_CONTEXT_ATTENTION_PAIRS
          QwenImage21MetalPhaseRecorder.new
        end
      end

      private def self.q8_batch_enabled?(batch : Int32, route_batch : Int32? = nil) : Bool
        (route_batch || batch) >= 16 && ENV["QWEN_IMAGE21_Q8_BATCH"]? != "0"
      end

      private def self.encode_shared_projection(
        encoder : ML::Metal::ComputeEncoder, weight : QuantWeight,
        input : ML::MetalBuffer, output : ML::MetalBuffer, batch : Int32,
        *, route_batch : Int32? = nil, long_projection_tiles : Bool = false,
        q5_c64t16 : Bool = false,
      ) : Bool
        selection_batch = route_batch || batch
        wide_shape = if weight.type.q5_k?
                       weight.in_dim == 4096 && weight.out_dim == 24576
                     elsif weight.type.q6_k?
                       weight.out_dim == 4096 && (weight.in_dim == 4096 || weight.in_dim == 12288)
                     else
                       false
                     end
        # The paired and single resident routes both use 4096 rows per image.
        long_pair = selection_batch == 4096 && batch == 8192
        long_single = long_projection_tiles && selection_batch == 4096 && batch == 4096
        default_wide_flag = long_pair ? "1" : "0"
        wide = wide_shape && (long_pair || long_single || (1024..1152).includes?(selection_batch)) &&
               (ENV["QWEN_IMAGE21_Q56_WIDE"]? || default_wide_flag) == "1" &&
               ML::Metal::Device.instance.name == "Apple M2 Max"
        wide_128 = wide && (long_pair || long_single || selection_batch == 1024) &&
                   (ENV["QWEN_IMAGE21_Q56_WIDE_128"]? || default_wide_flag) == "1"
        Qwen35Metal.encode_matmul_to_buffer(encoder, weight, input, output, batch,
          q56_wide: wide, q56_wide_128: wide_128,
          q5_mm128_input_first: wide_128 && ENV["QWEN_IMAGE21_MM128_Q5_INPUT_FIRST"]? != "0",
          q5_mm128_c64t16: long_single && q5_c64t16,
          q5_mm128_trace: QwenImage21MetalAttentionRouteDiagnostics::Q5_TRACE,
          route_batch: selection_batch)
      end

      private def self.encode_quant_projection(
        encoder : ML::Metal::ComputeEncoder, weight : QuantWeight,
        input : ML::MetalBuffer, output : ML::MetalBuffer, batch : Int32,
        *, fast_mma : Bool = false, route_batch : Int32? = nil, long_projection_tiles : Bool = false,
        vec4 : QwenImage21MetalQ8::Vec4Workspace? = nil,
      ) : Bool
        if (fast_mma || q8_batch_enabled?(batch, route_batch)) && weight.type.q8_0?
          return true if QwenImage21MetalQ8.encode_matmul_to_buffer(
            encoder, weight, input, output, batch,
            fast_mma: fast_mma, route_batch: route_batch, long_projection_tiles: long_projection_tiles, vec4: vec4,
          )
        end
        encode_shared_projection(encoder, weight, input, output, batch,
          route_batch: route_batch, long_projection_tiles: long_projection_tiles)
      end

      private def self.encode_qkv_projection(
        encoder : ML::Metal::ComputeEncoder, weight : QuantWeight,
        input : ML::MetalBuffer, output : ML::MetalBuffer, batch : Int32,
        *, fast_mma : Bool = false, route_batch : Int32? = nil, long_projection_tiles : Bool = false,
        vec4 : QwenImage21MetalQ8::Vec4Workspace? = nil,
      ) : Bool
        if weight.type.bf16?
          return QwenImage21MetalBF16.encode_matmul_to_buffer(
            encoder, weight, input, output, batch,
          )
        end
        encode_quant_projection(
          encoder, weight, input, output, batch,
          fast_mma: fast_mma, route_batch: route_batch, long_projection_tiles: long_projection_tiles, vec4: vec4,
        )
      end

      private def self.encode_qkv(
        encoder : ML::Metal::ComputeEncoder, weights : QwenImage21BlockWeights,
        input : ML::MetalBuffer, q : ML::MetalBuffer, k : ML::MetalBuffer,
        v : ML::MetalBuffer, batch : Int32,
        *, fast_mma : Bool = false, route_batch : Int32? = nil, long_projection_tiles : Bool = false,
        vec4 : QwenImage21MetalQ8::Vec4Workspace? = nil,
      ) : Bool
        has_bf16 = weights.to_q.type.bf16? || weights.to_k.type.bf16? || weights.to_v.type.bf16?
        if has_bf16 || fast_mma || q8_batch_enabled?(batch, route_batch)
          return encode_qkv_projection(
                   encoder, weights.to_q, input, q, batch,
                   fast_mma: fast_mma, route_batch: route_batch, long_projection_tiles: long_projection_tiles, vec4: vec4,
                 ) &&
                 encode_qkv_projection(
                   encoder, weights.to_k, input, k, batch,
                   fast_mma: fast_mma, route_batch: route_batch, long_projection_tiles: long_projection_tiles, vec4: vec4,
                 ) &&
                 encode_qkv_projection(
                   encoder, weights.to_v, input, v, batch,
                   fast_mma: fast_mma, route_batch: route_batch, long_projection_tiles: long_projection_tiles, vec4: vec4,
                 )
        end
        Qwen35Metal.encode_matmul_many_to_buffers(
          encoder, [weights.to_q, weights.to_k, weights.to_v], input, [q, k, v], batch,
          route_batch: route_batch || batch,
        )
      end

      def self.forward(
        hidden : Array(Float32), token_count : Int32,
        modulation : Array(Float32),
        positions : Array(StaticArray(Int32, 3)),
        image_ids : Array(Int32),
        weights : QwenImage21BlockWeights,
        config : QwenImage21BlockConfig,
        key_valid : Array(Bool)? = nil,
      ) : QwenImage21MetalBlockResult
        forward_layers(
          hidden, token_count, modulation, positions, image_ids,
          [weights], config, key_valid,
        )
      end

      def self.forward_layers(
        hidden : Array(Float32), token_count : Int32,
        modulation : Array(Float32),
        positions : Array(StaticArray(Int32, 3)),
        image_ids : Array(Int32),
        layers : Array(QwenImage21BlockWeights),
        config : QwenImage21BlockConfig,
        key_valid : Array(Bool)? = nil,
      ) : QwenImage21MetalBlockResult
        forward_layers_impl(
          hidden, token_count, modulation, positions, image_ids,
          layers, config, key_valid, nil, nil, nil,
        )
      end

      def self.forward_layers_projected(
        hidden : Array(Float32), token_count : Int32,
        modulation : Array(Float32),
        positions : Array(StaticArray(Int32, 3)),
        image_ids : Array(Int32),
        layers : Array(QwenImage21BlockWeights),
        config : QwenImage21BlockConfig,
        scales : Array(Float32), output_weight : QuantWeight,
        key_valid : Array(Bool)? = nil,
      ) : QwenImage21MetalProjectedResult
        result = forward_layers_impl(
          hidden, token_count, modulation, positions, image_ids,
          layers, config, key_valid, nil, scales, output_weight,
        )
        QwenImage21MetalProjectedResult.new(result.hidden, result.stats)
      end

      def self.forward_layers_resident_capture_prefix(
        input : QwenImage21MetalResidentInput, token_count : Int32,
        positions : Array(StaticArray(Int32, 3)), image_ids : Array(Int32),
        layers : Array(QwenImage21BlockWeights), config : QwenImage21BlockConfig,
        output_weight : QuantWeight, key_valid : Array(Bool)?, prefix_tokens : Int32,
        certificate : QwenImage21MetalRawPrefixCertificate,
        *, retain_output_buffer : Bool = false,
      ) : Tuple(QwenImage21MetalProjectedResult, QwenImage21MetalPrefixCache)
        unless prefix_tokens > 0 && prefix_tokens < token_count
          raise ArgumentError.new("prefix_tokens must split a non-empty prefix and target")
        end
        valid = key_valid || Array(Bool).new(token_count, true)
        cache = QwenImage21MetalPrefixCache.new(
          [] of Float32, [] of Float32, positions, image_ids, valid,
          layers, config, prefix_tokens, token_count,
        )
        cache.raw_certificate = certificate
        begin
          result = forward_layers_impl(
            nil, token_count, nil, positions, image_ids,
            layers, config, valid, cache, nil, output_weight, input,
            retain_output_buffer: retain_output_buffer,
          )
          {QwenImage21MetalProjectedResult.new(
             result.hidden, result.stats, result.take_output_buffer,
           ), cache}
        rescue ex
          cache.close
          raise ex
        end
      end

      def self.forward_layers_resident_from_prefix_cache(
        input : QwenImage21MetalResidentInput, token_count : Int32,
        positions : Array(StaticArray(Int32, 3)), image_ids : Array(Int32),
        layers : Array(QwenImage21BlockWeights), config : QwenImage21BlockConfig,
        output_weight : QuantWeight, key_valid : Array(Bool)?,
        cache : QwenImage21MetalPrefixCache,
        image_input : Array(Float32), encoder_hidden : Array(Float32),
        layout : QwenImage21TokenLayout, weights : QwenImage21TransformerWeights,
        *, retain_output_buffer : Bool = false,
        before_final_submit : Proc(Nil)? = nil,
      ) : QwenImage21MetalProjectedResult
        unless cache.compatible_raw?(
                 image_input, encoder_hidden, input, layout, weights,
                 config, cache.prefix_tokens,
               )
          raise ArgumentError.new("raw prefix cache input mismatch")
        end
        result = forward_layers_from_prefix_cache_impl(
          nil, token_count, nil, positions, image_ids, layers, config,
          key_valid, cache, nil, output_weight, input,
          retain_output_buffer: retain_output_buffer,
          before_final_submit: before_final_submit,
        )
        QwenImage21MetalProjectedResult.new(
          result.hidden, result.stats, result.take_output_buffer,
        )
      end

      # One paired target pass shares every layer projection over the packed
      # target rows. Each sample retains its own full-sequence attention
      # metadata and dispatch, so query/key boundaries and route selection
      # remain identical to the corresponding single-sample call.
      def self.forward_layers_resident_cached_target_pair(
        sample_a : QwenImage21MetalCachedTargetPairInput,
        cache_a : QwenImage21MetalPrefixCache,
        sample_b : QwenImage21MetalCachedTargetPairInput,
        cache_b : QwenImage21MetalPrefixCache,
        layers : Array(QwenImage21BlockWeights), config : QwenImage21BlockConfig,
        output_weight : QuantWeight,
      ) : QwenImage21MetalProjectedResult
        input_a = sample_a.resident_input
        input_b = sample_b.resident_input
        layout_a = sample_a.layout
        layout_b = sample_b.layout
        tokens_a = layout_a.token_count
        tokens_b = layout_b.token_count
        prefix_a = sample_a.prefix_tokens
        prefix_b = sample_b.prefix_tokens
        active_a = tokens_a - prefix_a
        active_b = tokens_b - prefix_b

        raise ArgumentError.new("paired cached target requires equal non-empty target suffixes") unless active_a > 0 && active_a == active_b
        raise ArgumentError.new("paired cached target requires distinct prefix caches") if cache_a.same?(cache_b)
        raise ArgumentError.new("paired cached target prefix mismatch") unless cache_a.prefix_tokens == prefix_a && cache_b.prefix_tokens == prefix_b
        raise ArgumentError.new("paired cached target sequence mismatch") unless cache_a.total_tokens == tokens_a && cache_b.total_tokens == tokens_b
        raise ArgumentError.new("paired cached target prefix cache layer mismatch") unless cache_a.k_buffers.size == layers.size && cache_a.v_buffers.size == layers.size && cache_b.k_buffers.size == layers.size && cache_b.v_buffers.size == layers.size
        raise ArgumentError.new("paired cached target timestep mismatch") unless input_a.time_input == input_b.time_input
        raise ArgumentError.new("paired cached target timestep rows mismatch") unless input_a.time_rows == 2 && input_b.time_rows == 2
        raise ArgumentError.new("paired cached target masks mismatch") unless input_a.target_mask == layout_a.target_token_mask && input_b.target_mask == layout_b.target_token_mask
        raise ArgumentError.new("paired cached target route requires image-only target suffixes") unless input_a.image_target_suffix?(prefix_a) && input_b.image_target_suffix?(prefix_b)
        raise ArgumentError.new("paired cached target buffers are required") unless input_a.target_image_buffer && input_b.target_image_buffer

        validate_resident_input(
          input_a, tokens_a, layout_a.positions, layout_a.image_ids,
          layers, config, layout_a.key_valid, output_weight,
        )
        validate_resident_input(
          input_b, tokens_b, layout_b.positions, layout_b.image_ids,
          layers, config, layout_b.key_valid, output_weight,
        )
        validate_attention_rows(layout_a.image_ids, layout_a.key_valid)
        validate_attention_rows(layout_b.image_ids, layout_b.key_valid)
        unless output_weight.type.bf16? && output_weight.in_dim == config.hidden_dim
          raise ArgumentError.new("paired cached target route requires a BF16 final projection")
        end
        ML::Metal::Device.init!

        dim = config.hidden_dim
        intermediate = config.intermediate_dim
        paired_active = active_a * 2
        active_count = paired_active * dim
        active_values = active_count.to_i64
        total_values = (tokens_a.to_i64 + tokens_b) * dim
        image_width = input_a.image_weight.in_dim
        unless input_b.image_weight.in_dim == image_width && input_a.image_weight.out_dim == dim && input_b.image_weight.out_dim == dim
          raise ArgumentError.new("paired cached target image projection mismatch")
        end

        fast_q8_a, fast_attention_a = if config.head_dim == 128 && config.heads == 32
                                        QwenImage21MetalFastMmaPolicy.routes(
                                          ML::Metal::Device.instance.name, layout_a.image_ids,
                                          layout_a.key_valid, prefix_a,
                                        )
                                      else
                                        {false, false}
                                      end
        fast_q8_b, fast_attention_b = if config.head_dim == 128 && config.heads == 32
                                        QwenImage21MetalFastMmaPolicy.routes(
                                          ML::Metal::Device.instance.name, layout_b.image_ids,
                                          layout_b.key_valid, prefix_b,
                                        )
                                      else
                                        {false, false}
                                      end
        unless fast_q8_a == fast_q8_b
          raise ArgumentError.new("paired cached target Q8 projection routes differ")
        end
        fast_q8 = fast_q8_a
        dense_attention_a = QwenImage21MetalAttentionPolicy.cached_dense_suffix?(layout_a.image_ids, layout_a.key_valid, prefix_a)
        dense_attention_b = QwenImage21MetalAttentionPolicy.cached_dense_suffix?(layout_b.image_ids, layout_b.key_valid, prefix_b)
        # The two attention dispatches have the same query count, so the
        # command budget uses the sum of their key counts.
        layer_batches = layer_batch_recorder(nil, active_a, tokens_a + tokens_b)

        buffers = [] of ML::MetalBuffer
        output = nil.as(ML::MetalBuffer?)
        begin
          current_hidden = allocate(active_values * sizeof(Float32), buffers)
          next_hidden = allocate(active_values * sizeof(Float32), buffers)
          modulation = allocate(active_values * 4_i64 * sizeof(Float32), buffers)
          scales = allocate(active_values * sizeof(Float32), buffers)
          target_image_input = allocate(paired_active.to_i64 * image_width * sizeof(Float32), buffers)
          q_norm_weights = layers.map { |weights| upload_f32(weights.norm_q, buffers) }
          k_norm_weights = layers.map { |weights| upload_f32(weights.norm_k, buffers) }
          positions = upload_i32(
            layout_a.positions[prefix_a, active_a].concat(layout_b.positions[prefix_b, active_b]).flat_map(&.to_a),
            buffers,
          )
          image_ids_a = upload_i32(layout_a.image_ids, buffers)
          image_ids_b = upload_i32(layout_b.image_ids, buffers)
          key_valid_a = upload_u8(layout_a.key_valid.map { |value| value ? 1_u8 : 0_u8 }, buffers)
          key_valid_b = upload_u8(layout_b.key_valid.map { |value| value ? 1_u8 : 0_u8 }, buffers)

          norm1 = allocate(active_values * sizeof(Float32), buffers)
          gate1 = allocate(active_values * sizeof(Float32), buffers)
          q = allocate(active_values * sizeof(Float32), buffers)
          active_k = allocate(active_values * sizeof(Float32), buffers)
          active_v = allocate(active_values * sizeof(Float32), buffers)
          full_k = allocate(total_values * sizeof(Float32), buffers)
          full_v = allocate(total_values * sizeof(Float32), buffers)
          attended = allocate(active_values * sizeof(Float32), buffers)
          projected = allocate(active_values * sizeof(Float32), buffers)
          state = allocate(active_values * sizeof(Float32), buffers)
          norm2 = allocate(active_values * sizeof(Float32), buffers)
          gate2 = allocate(active_values * sizeof(Float32), buffers)
          fused = allocate(paired_active.to_i64 * 2_i64 * intermediate * sizeof(Float32), buffers)
          activated = allocate(paired_active.to_i64 * intermediate * sizeof(Float32), buffers)
          mlp = allocate(active_values * sizeof(Float32), buffers)

          time_input = upload_f32(input_a.time_input, buffers)
          time_first = allocate(input_a.time_rows.to_i64 * dim * sizeof(Float32), buffers)
          time_second = allocate(input_a.time_rows.to_i64 * dim * sizeof(Float32), buffers)
          modulation_rows = allocate(input_a.time_rows.to_i64 * 4_i64 * dim * sizeof(Float32), buffers)
          scale_rows = allocate(input_a.time_rows.to_i64 * dim * sizeof(Float32), buffers)
          target_mask = upload_u8(Array(UInt8).new(paired_active, 1_u8), buffers)

          output = allocate(paired_active.to_i64 * output_weight.out_dim * sizeof(Float32), buffers)
          normalized = allocate(active_values * sizeof(Float32), buffers)

          command = ML::Metal::CommandBuffer.new
          encoder = ML::Metal::ComputeEncoder.new(command)
          encode_copy_f32(
            encoder, input_a.target_image_buffer.not_nil!, target_image_input,
            active_a * image_width,
          )
          encode_copy_f32(
            encoder, input_b.target_image_buffer.not_nil!, target_image_input,
            active_b * image_width, destination_offset: active_a * image_width,
          )
          unless QwenImage21MetalBF16.encode_matmul_to_buffer(
                   encoder, input_a.image_weight, target_image_input, current_hidden, paired_active,
                 )
            raise ArgumentError.new("no resident Metal route for paired image input projection")
          end

          unless QwenImage21MetalBF16.encode_matmul_to_buffer(
                   encoder, input_a.timestep_linear_1, time_input, time_first, input_a.time_rows,
                 )
            raise ArgumentError.new("no resident Metal route for paired timestep projection")
          end
          QwenImage21MetalBF16.encode_silu_to_buffer(encoder, time_first, input_a.time_rows * dim)
          unless QwenImage21MetalBF16.encode_matmul_to_buffer(
                   encoder, input_a.timestep_linear_2, time_first, time_second, input_a.time_rows,
                 )
            raise ArgumentError.new("no resident Metal route for paired timestep projection")
          end
          QwenImage21MetalBF16.encode_silu_to_buffer(encoder, time_second, input_a.time_rows * dim)
          unless QwenImage21MetalBF16.encode_matmul_to_buffer(
                   encoder, input_a.modulation_weight, time_second, modulation_rows, input_a.time_rows,
                 ) && QwenImage21MetalBF16.encode_matmul_to_buffer(
                   encoder, input_a.scale_weight, time_second, scale_rows, input_a.time_rows,
                 )
            raise ArgumentError.new("no resident Metal route for paired timestep output projections")
          end
          encode_select_time_rows(
            encoder, modulation_rows, target_mask, modulation, paired_active,
            4 * dim, input_a.time_rows,
          )
          encode_select_time_rows(
            encoder, scale_rows, target_mask, scales, paired_active,
            dim, input_a.time_rows,
          )

          layers.each_with_index do |layer, layer_index|
            encode_layernorm_modulate_gate(
              encoder, current_hidden, modulation, norm1, gate1,
              paired_active, dim, config.eps,
            )
            unless encode_qkv(
                     encoder, layer, norm1, q, active_k, active_v, paired_active,
                     fast_mma: fast_q8, route_batch: active_a,
                   )
              raise ArgumentError.new("no resident Metal route for paired Q/K/V projections")
            end
            encode_qk_rms_rope(
              encoder, q, active_k, q_norm_weights[layer_index],
              k_norm_weights[layer_index], positions, paired_active, config,
            )

            full_offset_b = tokens_a * dim
            prefix_values_a = prefix_a * dim
            prefix_values_b = prefix_b * dim
            encode_copy_f32(encoder, cache_a.k_buffers[layer_index], full_k, prefix_values_a)
            encode_copy_f32(encoder, cache_a.v_buffers[layer_index], full_v, prefix_values_a)
            encode_copy_f32(
              encoder, cache_b.k_buffers[layer_index], full_k, prefix_values_b,
              destination_offset: full_offset_b,
            )
            encode_copy_f32(
              encoder, cache_b.v_buffers[layer_index], full_v, prefix_values_b,
              destination_offset: full_offset_b,
            )
            encode_copy_f32(
              encoder, active_k, full_k, active_a * dim,
              destination_offset: prefix_values_a,
            )
            encode_copy_f32(
              encoder, active_v, full_v, active_a * dim,
              destination_offset: prefix_values_a,
            )
            encode_copy_f32(
              encoder, active_k, full_k, active_b * dim,
              source_offset: active_a * dim,
              destination_offset: full_offset_b + prefix_values_b,
            )
            encode_copy_f32(
              encoder, active_v, full_v, active_b * dim,
              source_offset: active_a * dim,
              destination_offset: full_offset_b + prefix_values_b,
            )

            encode_attention(
              encoder, q, full_k, full_v, image_ids_a, key_valid_a, attended,
              tokens_a, active_a, prefix_a, config, dense_attention_a,
              fast_mma: fast_attention_a,
            )
            encode_attention(
              encoder, q, full_k, full_v, image_ids_b, key_valid_b, attended,
              tokens_b, active_b, prefix_b, config, dense_attention_b,
              fast_mma: fast_attention_b,
              q_token_offset: active_a,
              k_token_offset: tokens_a,
              v_token_offset: tokens_a,
              output_token_offset: active_a,
            )
            unless encode_quant_projection(
                     encoder, layer.to_out, attended, projected, paired_active,
                     fast_mma: fast_q8, route_batch: active_a,
                   )
              raise ArgumentError.new("no resident Metal route for paired attention output projection")
            end
            encode_residual_layernorm_modulate_gate(
              encoder, current_hidden, projected, gate1, modulation,
              state, norm2, gate2, paired_active, dim, config.eps,
            )
            unless encode_shared_projection(
                     encoder, layer.gate_up, norm2, fused, paired_active,
                     route_batch: active_a,
                   )
              raise ArgumentError.new("no resident Metal route for paired gate/up projection")
            end
            encode_swiglu(encoder, fused, activated, paired_active, intermediate)
            unless encode_shared_projection(
                     encoder, layer.mlp_out, activated, mlp, paired_active,
                     route_batch: active_a,
                   )
              raise ArgumentError.new("no resident Metal route for paired MLP output projection")
            end
            encode_residual_gate_add(encoder, state, gate2, mlp, next_hidden, active_count)
            current_hidden, next_hidden = next_hidden, current_hidden
            if batch = layer_batches
              next_layer = layer_index + 1
              if next_layer < layers.size && next_layer % LONG_CONTEXT_LAYERS_PER_COMMAND == 0
                command, encoder = batch.rotate(command, encoder, "layer_batch")
              end
            end
          end

          encode_final_layernorm_scale(
            encoder, current_hidden, scales, normalized, paired_active, dim, config.eps,
          )
          unless QwenImage21MetalBF16.encode_matmul_to_buffer(
                   encoder, output_weight, normalized, output.not_nil!, paired_active,
                 )
            raise ArgumentError.new("no resident Metal route for paired final projection")
          end

          if recorder = layer_batches
            recorder.finish(command, encoder, "final_head")
          else
            encoder.end_encoding
            command.commit
            command.wait
          end

          output_buffer = output.not_nil!
          buffers.delete(output_buffer)
          stats = QwenImage21MetalBlockStats.new(
            layer_batches.try(&.command_buffers) || 1, layers.size * 6 + 6, 0, 0, paired_active, paired_active,
          )
          QwenImage21MetalProjectedResult.new([] of Float32, stats, output_buffer)
        ensure
          buffers.each(&.release)
        end
      end

      def self.forward_layers_resident(
        input : QwenImage21MetalResidentInput, token_count : Int32,
        positions : Array(StaticArray(Int32, 3)), image_ids : Array(Int32),
        layers : Array(QwenImage21BlockWeights), config : QwenImage21BlockConfig,
        output_weight : QuantWeight, key_valid : Array(Bool)?,
      ) : QwenImage21MetalProjectedResult
        result = forward_layers_impl(
          nil, token_count, nil, positions, image_ids,
          layers, config, key_valid, nil, nil, output_weight, input,
        )
        QwenImage21MetalProjectedResult.new(result.hidden, result.stats)
      end

      def self.forward_layers_capture_prefix(
        hidden : Array(Float32), token_count : Int32,
        modulation : Array(Float32),
        positions : Array(StaticArray(Int32, 3)),
        image_ids : Array(Int32),
        layers : Array(QwenImage21BlockWeights),
        config : QwenImage21BlockConfig,
        key_valid : Array(Bool)? = nil, prefix_tokens : Int32 = 0,
      ) : Tuple(QwenImage21MetalBlockResult, QwenImage21MetalPrefixCache)
        unless prefix_tokens > 0 && prefix_tokens < token_count
          raise ArgumentError.new("prefix_tokens must split a non-empty prefix and target")
        end
        valid = key_valid || Array(Bool).new(token_count, true)
        cache = QwenImage21MetalPrefixCache.new(
          hidden, modulation, positions, image_ids, valid, layers, config,
          prefix_tokens, token_count,
        )
        begin
          result = forward_layers_impl(
            hidden, token_count, modulation, positions, image_ids,
            layers, config, valid, cache, nil, nil,
          )
          cache.prefix_output = result.hidden.first(prefix_tokens * config.hidden_dim)
          {result, cache}
        rescue ex
          cache.close
          raise ex
        end
      end

      def self.forward_layers_projected_capture_prefix(
        hidden : Array(Float32), token_count : Int32,
        modulation : Array(Float32),
        positions : Array(StaticArray(Int32, 3)),
        image_ids : Array(Int32),
        layers : Array(QwenImage21BlockWeights),
        config : QwenImage21BlockConfig,
        scales : Array(Float32), output_weight : QuantWeight,
        key_valid : Array(Bool)? = nil, prefix_tokens : Int32 = 0,
      ) : Tuple(QwenImage21MetalProjectedResult, QwenImage21MetalPrefixCache)
        unless prefix_tokens > 0 && prefix_tokens < token_count
          raise ArgumentError.new("prefix_tokens must split a non-empty prefix and target")
        end
        valid = key_valid || Array(Bool).new(token_count, true)
        cache = QwenImage21MetalPrefixCache.new(
          hidden, modulation, positions, image_ids, valid, layers, config,
          prefix_tokens, token_count,
        )
        begin
          result = forward_layers_impl(
            hidden, token_count, modulation, positions, image_ids,
            layers, config, valid, cache, scales, output_weight,
          )
          {
            QwenImage21MetalProjectedResult.new(result.hidden, result.stats),
            cache,
          }
        rescue ex
          cache.close
          raise ex
        end
      end

      def self.forward_layers_from_prefix_cache(
        hidden : Array(Float32), token_count : Int32,
        modulation : Array(Float32),
        positions : Array(StaticArray(Int32, 3)),
        image_ids : Array(Int32),
        layers : Array(QwenImage21BlockWeights),
        config : QwenImage21BlockConfig,
        key_valid : Array(Bool)?, cache : QwenImage21MetalPrefixCache,
      ) : QwenImage21MetalBlockResult
        forward_layers_from_prefix_cache_impl(
          hidden, token_count, modulation, positions, image_ids,
          layers, config, key_valid, cache, nil, nil,
        )
      end

      def self.forward_layers_projected_from_prefix_cache(
        hidden : Array(Float32), token_count : Int32,
        modulation : Array(Float32),
        positions : Array(StaticArray(Int32, 3)),
        image_ids : Array(Int32),
        layers : Array(QwenImage21BlockWeights),
        config : QwenImage21BlockConfig,
        key_valid : Array(Bool)?, cache : QwenImage21MetalPrefixCache,
        scales : Array(Float32), output_weight : QuantWeight,
      ) : QwenImage21MetalProjectedResult
        result = forward_layers_from_prefix_cache_impl(
          hidden, token_count, modulation, positions, image_ids,
          layers, config, key_valid, cache, scales, output_weight,
        )
        QwenImage21MetalProjectedResult.new(result.hidden, result.stats)
      end

      private def self.forward_layers_from_prefix_cache_impl(
        hidden : Array(Float32)?, token_count : Int32,
        modulation : Array(Float32)?,
        positions : Array(StaticArray(Int32, 3)),
        image_ids : Array(Int32),
        layers : Array(QwenImage21BlockWeights),
        config : QwenImage21BlockConfig,
        key_valid : Array(Bool)?, cache : QwenImage21MetalPrefixCache,
        final_scales : Array(Float32)?, output_weight : QuantWeight?,
        resident_input : QwenImage21MetalResidentInput? = nil,
        *, retain_output_buffer : Bool = false,
        before_final_submit : Proc(Nil)? = nil,
      ) : QwenImage21MetalBlockResult
        if input = resident_input
          validate_resident_input(input, token_count, positions, image_ids,
            layers, config, key_valid, output_weight)
          raise ArgumentError.new("raw prefix cache required") unless cache.raw_certificate
        else
          validate_inputs(hidden.not_nil!, token_count, modulation.not_nil!, positions, image_ids,
            layers, config, key_valid)
          validate_final_head(final_scales, output_weight, token_count, config.hidden_dim)
        end
        valid = key_valid || Array(Bool).new(token_count, true)
        unless resident_input
          unless cache.compatible?(
                   hidden.not_nil!, token_count, modulation.not_nil!, positions, image_ids,
                   valid, layers, config, cache.prefix_tokens,
                 )
            raise ArgumentError.new("prefix cache input mismatch")
          end
        end
        unless cache.total_tokens == token_count && cache.k_buffers.size == layers.size && cache.v_buffers.size == layers.size
          raise ArgumentError.new("prefix cache shape mismatch")
        end
        prefix_tokens = cache.prefix_tokens
        unless prefix_tokens > 0 && prefix_tokens < token_count
          raise ArgumentError.new("prefix cache must split a non-empty prefix and target")
        end
        if input = resident_input
          unless input.image_target_suffix?(prefix_tokens)
            raise ArgumentError.new("resident prefix cache requires an image-only target suffix")
          end
        end
        validate_attention_rows(image_ids, valid)
        ML::Metal::Device.init!

        dim = config.hidden_dim
        intermediate = config.intermediate_dim
        dense_attention = QwenImage21MetalAttentionPolicy.cached_dense_suffix?(image_ids, valid, prefix_tokens)
        cached_shape = if (input = resident_input) && input.target_image_buffer && dense_attention &&
                          (0...prefix_tokens).all? { |row| image_ids[row] < 0 }
                         input.single_image_shape
                       end
        long_projection_tiles = !!resident_input && QwenImage21MetalAttentionPolicy.long_cached_projection_tiles?(
          ML::Metal::Device.instance.name, config.heads, config.head_dim, image_ids, prefix_tokens, dense_attention,
        )
        q5_c64t16 = QwenImage21MetalAttentionPolicy.q5_c64t16_enabled?(long_projection_tiles, cached_shape)
        vec4 = cache.q8_workspace if QwenImage21MetalQ8.vec4_enabled?(long_projection_tiles, cached_shape)
        fast_q8, fast_attention = if resident_input && config.head_dim == 128 && config.heads == 32
                                    QwenImage21MetalFastMmaPolicy.routes(
                                      ML::Metal::Device.instance.name, image_ids, valid, prefix_tokens,
                                    )
                                  else
                                    {false, false}
                                  end
        active_tokens = token_count - prefix_tokens
        active_count = active_tokens * dim
        active_bytes = active_count.to_i64 * sizeof(Float32)
        full_hidden_bytes = token_count.to_i64 * dim * sizeof(Float32)
        active_hidden = hidden.try { |values| values[prefix_tokens * dim, active_count] }
        active_modulation = modulation.try { |values| values[prefix_tokens * 4 * dim, active_tokens * 4 * dim] }
        active_positions = positions[prefix_tokens, active_tokens]
        buffers = [] of ML::MetalBuffer
        profile_mode = ENV["QWEN_IMAGE21_PROFILE"]?
        profile = profile_mode == "1" || profile_mode == "phases"
        probe = profile_mode == "phases" ? QwenImage21MetalPhaseRecorder.new : nil
        layer_batches = layer_batch_recorder(probe, active_tokens, token_count)
        prepare_started = Time.instant if profile

        begin
          current_hidden_buf = if resident_input
                                 allocate(active_bytes, buffers)
                               else
                                 upload_f32(active_hidden.not_nil!, buffers)
                               end
          next_hidden_buf = allocate(active_bytes, buffers)
          modulation_buf = if resident_input
                             allocate(active_tokens.to_i64 * 4_i64 * dim * sizeof(Float32), buffers)
                           else
                             upload_f32(active_modulation.not_nil!, buffers)
                           end
          positions_buf = upload_i32(active_positions.flat_map(&.to_a), buffers)
          image_ids_buf = upload_i32(image_ids, buffers)
          key_valid_buf = upload_u8(valid.map { |value| value ? 1_u8 : 0_u8 }, buffers)
          q_norm_weight_bufs = layers.map { |weights| upload_f32(weights.norm_q, buffers) }
          k_norm_weight_bufs = layers.map { |weights| upload_f32(weights.norm_k, buffers) }

          norm1_buf = allocate(active_bytes, buffers)
          gate1_buf = allocate(active_bytes, buffers)
          q_buf = allocate(active_bytes, buffers)
          active_k_buf = allocate(active_bytes, buffers)
          active_v_buf = allocate(active_bytes, buffers)
          full_k_buf = allocate(full_hidden_bytes, buffers)
          full_v_buf = allocate(full_hidden_bytes, buffers)
          attended_buf = allocate(active_bytes, buffers)
          projected_buf = allocate(active_bytes, buffers)
          state_buf = allocate(active_bytes, buffers)
          norm2_buf = allocate(active_bytes, buffers)
          gate2_buf = allocate(active_bytes, buffers)
          fused_buf = allocate(active_tokens.to_i64 * 2_i64 * intermediate * sizeof(Float32), buffers)
          activated_buf = allocate(active_tokens.to_i64 * intermediate * sizeof(Float32), buffers)
          mlp_buf = allocate(active_bytes, buffers)
          final_hidden_buf = (final_scales || resident_input) ? allocate(full_hidden_bytes, buffers) : nil
          final_scales_buf = if resident_input
                               allocate(full_hidden_bytes, buffers)
                             else
                               final_scales.try { |values| upload_f32(values, buffers) }
                             end
          final_norm_buf = (final_scales || resident_input) ? allocate(full_hidden_bytes, buffers) : nil
          final_output_buf = if weight = output_weight
                               allocate(token_count.to_i64 * weight.out_dim * sizeof(Float32), buffers)
                             end
          buffer_prepare_ms = (Time.instant - prepare_started.not_nil!).total_milliseconds if profile

          command = ML::Metal::CommandBuffer.new
          encoder = ML::Metal::ComputeEncoder.new(command)
          input_encode_ms = nil.as(Float64?)
          if input = resident_input
            input_start = Time.instant if profile
            encode_resident_cached_target_input(
              encoder, input, current_hidden_buf, modulation_buf,
              final_scales_buf.not_nil!, prefix_tokens, token_count, dim, buffers,
            )
            input_encode_ms = (Time.instant - input_start.not_nil!).total_milliseconds if profile
            command, encoder = phase_boundary(probe, command, encoder, "input")
          end
          {% if flag?(:scene_pivot_trace) %}
            if tap = ScenePivotTap.active
              raise "scene tap requires 1024 targets" unless active_tokens == 1024
              tap.capture(encoder, current_hidden_buf, 0, 0, dim)
            end
          {% end %}
          prefix_values = prefix_tokens * dim
          layers.each_with_index do |weights, layer_index|
            encode_layernorm_modulate_gate(
              encoder, current_hidden_buf, modulation_buf, norm1_buf, gate1_buf,
              active_tokens, dim, config.eps,
            )
            command, encoder = phase_boundary(probe, command, encoder, "norm_qk")
            if probe
              { {weights.to_q, q_buf, "q_projection"},
                {weights.to_k, active_k_buf, "k_projection"},
                {weights.to_v, active_v_buf, "v_projection"} }.each do |weight, output, phase|
                unless encode_qkv_projection(
                         encoder, weight, norm1_buf, output, active_tokens,
                         fast_mma: fast_q8, long_projection_tiles: long_projection_tiles, vec4: vec4,
                       )
                  raise ArgumentError.new("no resident Metal route for #{phase}")
                end
                command, encoder = phase_boundary(probe, command, encoder, phase)
              end
            else
              unless encode_qkv(
                       encoder, weights, norm1_buf, q_buf, active_k_buf, active_v_buf, active_tokens,
                       fast_mma: fast_q8, long_projection_tiles: long_projection_tiles, vec4: vec4,
                     )
                raise ArgumentError.new("no resident Metal route for Q/K/V projections")
              end
            end
            encode_qk_rms_rope(
              encoder, q_buf, active_k_buf,
              q_norm_weight_bufs[layer_index], k_norm_weight_bufs[layer_index],
              positions_buf, active_tokens, config,
            )
            {% if flag?(:scene_pivot_trace) %}
              ScenePivotTap.active.try(&.qk(encoder, q_buf, active_k_buf, 0, layer_index, dim))
            {% end %}
            command, encoder = phase_boundary(probe, command, encoder, "rope")
            encode_copy_f32(encoder, cache.k_buffers[layer_index], full_k_buf, prefix_values)
            encode_copy_f32(encoder, cache.v_buffers[layer_index], full_v_buf, prefix_values)
            encode_copy_f32(
              encoder, active_k_buf, full_k_buf, active_count,
              destination_offset: prefix_values,
            )
            encode_copy_f32(
              encoder, active_v_buf, full_v_buf, active_count,
              destination_offset: prefix_values,
            )
            command, encoder = phase_boundary(probe, command, encoder, "cache_copy")
            encode_attention(
              encoder, q_buf, full_k_buf, full_v_buf, image_ids_buf, key_valid_buf,
              attended_buf, token_count, active_tokens, prefix_tokens, config, dense_attention,
              fast_mma: fast_attention, cached_shape: cached_shape,
            )
            command, encoder = phase_boundary(probe, command, encoder, "attention")
            unless encode_quant_projection(
                     encoder, weights.to_out, attended_buf, projected_buf, active_tokens,
                     fast_mma: fast_q8, long_projection_tiles: long_projection_tiles, vec4: vec4,
                   )
              raise ArgumentError.new("no resident Metal route for attention output projection")
            end
            command, encoder = phase_boundary(probe, command, encoder, "out_projection")
            {% if flag?(:scene_pivot_trace) %}
              if tap = ScenePivotTap.active
                tap.branch(encoder, projected_buf, 0, layer_index, "attn", dim)
                tap.capture(encoder, projected_buf, 0, 1 + 4 * layer_index, dim)
              end
            {% end %}
            encode_residual_layernorm_modulate_gate(
              encoder, current_hidden_buf, projected_buf, gate1_buf, modulation_buf,
              state_buf, norm2_buf, gate2_buf, active_tokens, dim, config.eps,
            )
            command, encoder = phase_boundary(probe, command, encoder, "norm_gate")
            {% if flag?(:scene_pivot_trace) %}
              ScenePivotTap.active.try(&.capture(encoder, state_buf, 0, 2 + 4 * layer_index, dim))
            {% end %}
            unless encode_shared_projection(
                     encoder, weights.gate_up, norm2_buf, fused_buf, active_tokens,
                     long_projection_tiles: long_projection_tiles, q5_c64t16: q5_c64t16,
                   )
              raise ArgumentError.new("no resident Metal route for gate/up projection")
            end
            command, encoder = phase_boundary(probe, command, encoder, "ffn_projection")
            encode_swiglu(encoder, fused_buf, activated_buf, active_tokens, intermediate)
            command, encoder = phase_boundary(probe, command, encoder, "swiglu")
            unless encode_shared_projection(
                     encoder, weights.mlp_out, activated_buf, mlp_buf, active_tokens,
                     long_projection_tiles: long_projection_tiles,
                   )
              raise ArgumentError.new("no resident Metal route for MLP output projection")
            end
            command, encoder = phase_boundary(probe, command, encoder, "ffn_out_projection")
            {% if flag?(:scene_pivot_trace) %}
              if tap = ScenePivotTap.active
                tap.branch(encoder, mlp_buf, 0, layer_index, "ffn", dim)
                tap.capture(encoder, mlp_buf, 0, 3 + 4 * layer_index, dim)
              end
            {% end %}
            encode_residual_gate_add(
              encoder, state_buf, gate2_buf, mlp_buf, next_hidden_buf, active_count
            )
            command, encoder = phase_boundary(probe, command, encoder, "residual")

            {% if flag?(:scene_pivot_trace) %}
              ScenePivotTap.active.try(&.capture(encoder, next_hidden_buf, 0, 4 + 4 * layer_index, dim))
            {% end %}
            previous_hidden_buf = current_hidden_buf
            current_hidden_buf = next_hidden_buf
            next_hidden_buf = previous_hidden_buf
            if batch = layer_batches
              next_layer = layer_index + 1
              if next_layer < layers.size && next_layer % LONG_CONTEXT_LAYERS_PER_COMMAND == 0
                command, encoder = batch.rotate(command, encoder, "layer_batch")
              end
            end
          end
          if scales_buf = final_scales_buf
            hidden_buf = final_hidden_buf.not_nil!
            normalized_buf = final_norm_buf.not_nil!
            output_buf = final_output_buf.not_nil!
            weight = output_weight.not_nil!
            encode_copy_f32(
              encoder, cache.prefix_output_buffer, hidden_buf, prefix_values
            )
            encode_copy_f32(
              encoder, current_hidden_buf, hidden_buf, active_count,
              destination_offset: prefix_values,
            )
            encode_final_layernorm_scale(
              encoder, hidden_buf, scales_buf, normalized_buf,
              token_count, dim, config.eps,
            )
            unless QwenImage21MetalBF16.encode_matmul_to_buffer(
                     encoder, weight, normalized_buf, output_buf, token_count
                   )
              raise ArgumentError.new("no resident Metal route for final output projection")
            end
          end
          # Earlier layer batches have drained. A cold decoder can now read
          # ahead while Metal executes the last target batch and final head.
          before_final_submit.try(&.call)
          gpu_command_ms = if recorder = probe || layer_batches
                             recorder.finish(command, encoder, "final_head")
                             recorder.gpu_total_ms if profile
                           else
                             encoder.end_encoding
                             command.commit
                             if profile
                               command.wait_gpu_elapsed_seconds?.try { |seconds| seconds * 1000.0 }
                             else
                               command.wait
                               nil
                             end
                           end

          readback_started = Time.instant if profile
          retained_output = if retain_output_buffer
                              final_output_buf || raise ArgumentError.new("retained output requires an output projection")
                            end
          values = if output_buf = final_output_buf
                     retain_output_buffer ? [] of Float32 : output_buf.read(token_count * output_weight.not_nil!.out_dim)
                   else
                     cache.prefix_output + current_hidden_buf.read(active_count)
                   end
          readback_ms = (Time.instant - readback_started.not_nil!).total_milliseconds if profile
          buffers.delete(retained_output) if retained_output
          projection_dispatches = layers.size * 6 + (final_output_buf ? 1 : 0) + (resident_input ? 5 : 0)
          QwenImage21MetalBlockResult.new(
            values,
            QwenImage21MetalBlockStats.new((probe || layer_batches).try(&.command_buffers) || 1,
              projection_dispatches, 0, retain_output_buffer ? 0 : 1, active_tokens,
              resident_input ? active_tokens : 0, input_encode_ms, gpu_command_ms,
              probe.try(&.phase_gpu_ms), probe.try(&.phase_wait_ms),
              buffer_prepare_ms, readback_ms), retained_output,
          )
        ensure
          buffers.each(&.release)
        end
      end

      private def self.forward_layers_impl(
        hidden : Array(Float32)?, token_count : Int32,
        modulation : Array(Float32)?,
        positions : Array(StaticArray(Int32, 3)),
        image_ids : Array(Int32),
        layers : Array(QwenImage21BlockWeights),
        config : QwenImage21BlockConfig,
        key_valid : Array(Bool)?, capture_cache : QwenImage21MetalPrefixCache?,
        final_scales : Array(Float32)?, output_weight : QuantWeight?,
        resident_input : QwenImage21MetalResidentInput? = nil,
        *, retain_output_buffer : Bool = false,
      ) : QwenImage21MetalBlockResult
        if input = resident_input
          validate_resident_input(input, token_count, positions, image_ids,
            layers, config, key_valid, output_weight)
        else
          validate_inputs(hidden.not_nil!, token_count, modulation.not_nil!, positions, image_ids,
            layers, config, key_valid)
          validate_final_head(final_scales, output_weight, token_count, config.hidden_dim)
        end
        valid = key_valid || Array(Bool).new(token_count, true)
        validate_attention_rows(image_ids, valid)
        ML::Metal::Device.init!

        dim = config.hidden_dim
        intermediate = config.intermediate_dim
        hidden_count = token_count * dim
        hidden_bytes = hidden_count.to_i64 * sizeof(Float32)
        buffers = [] of ML::MetalBuffer
        profile_mode = ENV["QWEN_IMAGE21_PROFILE"]?
        profile = profile_mode == "1" || profile_mode == "phases"
        probe = profile_mode == "phases" ? QwenImage21MetalPhaseRecorder.new : nil
        # Only the first resident pass needs cold DiT pages. Issue one layer
        # per command there, keeping the four-layer cache-hit path unchanged.
        stream_weights = !!(probe.nil? && resident_input && capture_cache &&
                            token_count >= 4096 && !layers.empty? && Qwen35Metal.windowed_mmap?(layers.first.to_q.raw))
        layer_batches = if stream_weights
                          QwenImage21MetalPhaseRecorder.new(lookahead: true)
                        else
                          layer_batch_recorder(probe, token_count, token_count)
                        end
        split_prefix = if (cache = capture_cache) && (input = resident_input) && input.single_image_shape &&
                          QwenImage21MetalAttentionPolicy.split_first_attention?(
                            ML::Metal::Device.instance.name, config.heads, config.head_dim,
                            input.single_image_shape, image_ids, valid, cache.prefix_tokens,
                          )
                         cache.prefix_tokens
                       end
        prepare_started = Time.instant if profile

        begin
          current_hidden_buf = if resident_input
                                 allocate(hidden_bytes, buffers)
                               else
                                 upload_f32(hidden.not_nil!, buffers)
                               end
          next_hidden_buf = allocate(hidden_bytes, buffers)
          modulation_buf = if resident_input
                             allocate(token_count.to_i64 * 4_i64 * dim * sizeof(Float32), buffers)
                           else
                             upload_f32(modulation.not_nil!, buffers)
                           end
          positions_buf = upload_i32(positions.flat_map(&.to_a), buffers)
          image_ids_buf = upload_i32(image_ids, buffers)
          key_valid_buf = upload_u8(valid.map { |value| value ? 1_u8 : 0_u8 }, buffers)
          q_norm_weight_bufs = layers.map { |weights| upload_f32(weights.norm_q, buffers) }
          k_norm_weight_bufs = layers.map { |weights| upload_f32(weights.norm_k, buffers) }

          norm1_buf = allocate(hidden_bytes, buffers)
          gate1_buf = allocate(hidden_bytes, buffers)
          q_buf = allocate(hidden_bytes, buffers)
          k_buf = allocate(hidden_bytes, buffers)
          v_buf = allocate(hidden_bytes, buffers)
          attended_buf = allocate(hidden_bytes, buffers)
          projected_buf = allocate(hidden_bytes, buffers)
          state_buf = allocate(hidden_bytes, buffers)
          norm2_buf = allocate(hidden_bytes, buffers)
          gate2_buf = allocate(hidden_bytes, buffers)
          fused_buf = allocate(token_count.to_i64 * 2_i64 * intermediate * sizeof(Float32), buffers)
          activated_buf = allocate(token_count.to_i64 * intermediate * sizeof(Float32), buffers)
          mlp_buf = allocate(hidden_bytes, buffers)
          final_scales_buf = if resident_input
                               allocate(hidden_bytes, buffers)
                             else
                               final_scales.try { |values| upload_f32(values, buffers) }
                             end
          final_norm_buf = final_scales_buf ? allocate(hidden_bytes, buffers) : nil
          final_output_buf = if weight = output_weight
                               allocate(token_count.to_i64 * weight.out_dim * sizeof(Float32), buffers)
                             end
          buffer_prepare_ms = (Time.instant - prepare_started.not_nil!).total_milliseconds if profile

          command = ML::Metal::CommandBuffer.new
          encoder = ML::Metal::ComputeEncoder.new(command)
          input_encode_ms = nil.as(Float64?)
          if input = resident_input
            input_start = Time.instant if profile
            encode_resident_input(
              encoder, input, current_hidden_buf, modulation_buf,
              final_scales_buf.not_nil!, token_count, dim, buffers,
            )
            input_encode_ms = (Time.instant - input_start.not_nil!).total_milliseconds if profile
            command, encoder = phase_boundary(probe, command, encoder, "input")
          end
          layers.each_with_index do |weights, layer_index|
            encode_layernorm_modulate_gate(
              encoder, current_hidden_buf, modulation_buf, norm1_buf, gate1_buf,
              token_count, dim, config.eps,
            )
            command, encoder = phase_boundary(probe, command, encoder, "norm_qk")
            if probe
              { {weights.to_q, q_buf, "q_projection"},
                {weights.to_k, k_buf, "k_projection"},
                {weights.to_v, v_buf, "v_projection"} }.each do |weight, output, phase|
                unless encode_qkv_projection(encoder, weight, norm1_buf, output, token_count)
                  raise ArgumentError.new("no resident Metal route for #{phase}")
                end
                command, encoder = phase_boundary(probe, command, encoder, phase)
              end
            else
              unless encode_qkv(encoder, weights, norm1_buf, q_buf, k_buf, v_buf, token_count)
                raise ArgumentError.new("no resident Metal route for Q/K/V projections")
              end
            end
            encode_qk_rms_rope(
              encoder, q_buf, k_buf,
              q_norm_weight_bufs[layer_index], k_norm_weight_bufs[layer_index],
              positions_buf, token_count, config,
            )
            command, encoder = phase_boundary(probe, command, encoder, "rope")
            if cache = capture_cache
              prefix_values = cache.prefix_tokens * dim
              encode_copy_f32(encoder, k_buf, cache.k_buffers[layer_index], prefix_values)
              encode_copy_f32(encoder, v_buf, cache.v_buffers[layer_index], prefix_values)
              command, encoder = phase_boundary(probe, command, encoder, "cache_copy")
            end
            # Text queries still need causal masking. Image queries can see
            # every key. Keep K/V at zero and move only Q and output views.
            encode_attention(
              encoder, q_buf, k_buf, v_buf, image_ids_buf, key_valid_buf,
              attended_buf, token_count, split_prefix || token_count, 0, config,
            )
            if prefix = split_prefix
              encode_attention(
                encoder, q_buf, k_buf, v_buf, image_ids_buf, key_valid_buf,
                attended_buf, token_count, token_count - prefix, prefix, config, true,
                split_shape: resident_input.try(&.single_image_shape),
                q_token_offset: prefix, output_token_offset: prefix,
              )
            end
            command, encoder = phase_boundary(probe, command, encoder, "attention")
            unless encode_quant_projection(
                     encoder, weights.to_out, attended_buf, projected_buf, token_count
                   )
              raise ArgumentError.new("no resident Metal route for attention output projection")
            end
            command, encoder = phase_boundary(probe, command, encoder, "out_projection")
            encode_residual_layernorm_modulate_gate(
              encoder, current_hidden_buf, projected_buf, gate1_buf, modulation_buf,
              state_buf, norm2_buf, gate2_buf, token_count, dim, config.eps,
            )
            command, encoder = phase_boundary(probe, command, encoder, "norm_gate")
            unless encode_shared_projection(
                     encoder, weights.gate_up, norm2_buf, fused_buf, token_count
                   )
              raise ArgumentError.new("no resident Metal route for gate/up projection")
            end
            command, encoder = phase_boundary(probe, command, encoder, "ffn_projection")
            encode_swiglu(encoder, fused_buf, activated_buf, token_count, intermediate)
            command, encoder = phase_boundary(probe, command, encoder, "swiglu")
            unless encode_shared_projection(
                     encoder, weights.mlp_out, activated_buf, mlp_buf, token_count
                   )
              raise ArgumentError.new("no resident Metal route for MLP output projection")
            end
            command, encoder = phase_boundary(probe, command, encoder, "ffn_out_projection")
            encode_residual_gate_add(
              encoder, state_buf, gate2_buf, mlp_buf, next_hidden_buf, hidden_count
            )
            command, encoder = phase_boundary(probe, command, encoder, "residual")

            previous_hidden_buf = current_hidden_buf
            current_hidden_buf = next_hidden_buf
            next_hidden_buf = previous_hidden_buf
            if batch = layer_batches
              next_layer = layer_index + 1
              if next_layer < layers.size && (stream_weights || next_layer % LONG_CONTEXT_LAYERS_PER_COMMAND == 0)
                command, encoder = batch.rotate(command, encoder, "layer_batch")
              end
            end
          end
          if cache = capture_cache
            encode_copy_f32(
              encoder,
              current_hidden_buf,
              cache.prefix_output_buffer,
              cache.prefix_tokens * dim,
            )
          end
          if scales_buf = final_scales_buf
            normalized_buf = final_norm_buf.not_nil!
            projected_buf = final_output_buf.not_nil!
            weight = output_weight.not_nil!
            encode_final_layernorm_scale(
              encoder, current_hidden_buf, scales_buf, normalized_buf,
              token_count, dim, config.eps,
            )
            unless QwenImage21MetalBF16.encode_matmul_to_buffer(
                     encoder, weight, normalized_buf, projected_buf, token_count
                   )
              raise ArgumentError.new("no resident Metal route for final output projection")
            end
          end
          gpu_command_ms = if recorder = probe || layer_batches
                             recorder.finish(command, encoder, "final_head")
                             recorder.gpu_total_ms if profile
                           else
                             encoder.end_encoding
                             command.commit
                             if profile
                               command.wait_gpu_elapsed_seconds?.try { |seconds| seconds * 1000.0 }
                             else
                               command.wait
                               nil
                             end
                           end

          readback_started = Time.instant if profile
          retained_output = if retain_output_buffer
                              final_output_buf || raise ArgumentError.new("retained output requires an output projection")
                            end
          values = if output_buf = final_output_buf
                     retain_output_buffer ? [] of Float32 : output_buf.read(token_count * output_weight.not_nil!.out_dim)
                   else
                     current_hidden_buf.read(hidden_count)
                   end
          readback_ms = (Time.instant - readback_started.not_nil!).total_milliseconds if profile
          buffers.delete(retained_output) if retained_output
          projection_dispatches = layers.size * 6 + (final_output_buf ? 1 : 0) + (resident_input ? 5 : 0)
          QwenImage21MetalBlockResult.new(
            values,
            QwenImage21MetalBlockStats.new((probe || layer_batches).try(&.command_buffers) || 1,
              projection_dispatches, 0, retain_output_buffer ? 0 : 1, token_count,
              resident_input.try(&.image_rows) || 0, input_encode_ms, gpu_command_ms,
              probe.try(&.phase_gpu_ms), probe.try(&.phase_wait_ms),
              buffer_prepare_ms, readback_ms), retained_output,
          )
        ensure
          # An encode failure may leave the previous layer in flight.
          begin
            layer_batches.try(&.drain)
          ensure
            buffers.each(&.release)
          end
        end
      end

      private def self.validate_inputs(
        hidden : Array(Float32), token_count : Int32,
        modulation : Array(Float32),
        positions : Array(StaticArray(Int32, 3)), image_ids : Array(Int32),
        layers : Array(QwenImage21BlockWeights), config : QwenImage21BlockConfig,
        key_valid : Array(Bool)?,
      ) : Nil
        dim = config.hidden_dim
        raise ArgumentError.new("token_count must be positive") unless token_count > 0
        raise ArgumentError.new("hidden size mismatch") unless hidden.size == token_count * dim
        raise ArgumentError.new("modulation size mismatch") unless modulation.size == token_count * 4 * dim
        raise ArgumentError.new("positions size mismatch") unless positions.size == token_count
        raise ArgumentError.new("image_ids size mismatch") unless image_ids.size == token_count
        raise ArgumentError.new("key_valid size mismatch") if key_valid && key_valid.size != token_count
        raise ArgumentError.new("Metal attention supports head_dim <= 256") unless config.head_dim <= 256
        raise ArgumentError.new("layer stack must not be empty") if layers.empty?
        layers.each { |weights| validate_layer_weights(weights, config) }
      end

      private def self.validate_resident_input(
        input : QwenImage21MetalResidentInput, token_count : Int32,
        positions : Array(StaticArray(Int32, 3)), image_ids : Array(Int32),
        layers : Array(QwenImage21BlockWeights), config : QwenImage21BlockConfig,
        key_valid : Array(Bool)?, output_weight : QuantWeight?,
      ) : Nil
        dim = config.hidden_dim
        raise ArgumentError.new("token_count must be positive") unless token_count > 0
        raise ArgumentError.new("resident image input dimension must be positive") unless input.image_weight.in_dim > 0
        raise ArgumentError.new("resident timestep input dimension must be positive") unless input.timestep_linear_1.in_dim > 0
        raise ArgumentError.new("positions size mismatch") unless positions.size == token_count
        raise ArgumentError.new("image_ids size mismatch") unless image_ids.size == token_count
        raise ArgumentError.new("key_valid size mismatch") if key_valid && key_valid.size != token_count
        raise ArgumentError.new("Metal attention supports head_dim <= 256") unless config.head_dim <= 256
        raise ArgumentError.new("layer stack must not be empty") if layers.empty?
        layers.each { |weights| validate_layer_weights(weights, config) }
        raise ArgumentError.new("resident source map size mismatch") unless input.source_rows.size == token_count
        raise ArgumentError.new("resident target mask size mismatch") unless input.target_mask.size == token_count
        raise ArgumentError.new("resident image input size mismatch") unless input.image_input.size.divisible_by?(input.image_weight.in_dim)
        if target_buffer = input.target_image_buffer
          raise ArgumentError.new("resident target row count must be positive") unless input.target_image_rows > 0
          expected_target_elements = input.target_image_rows.to_i64 * input.image_weight.in_dim
          unless target_buffer.valid? && target_buffer.element_count.to_i64 == expected_target_elements
            raise ArgumentError.new("resident target buffer size mismatch")
          end
        else
          raise ArgumentError.new("resident target rows require a target buffer") unless input.target_image_rows == 0
        end
        image_row = 0
        input.source_rows.each do |row|
          next unless row < 0
          raise ArgumentError.new("resident image source order mismatch") unless row == -(image_row + 1)
          image_row += 1
        end
        raise ArgumentError.new("resident image row count mismatch") unless image_row == input.image_rows
        raise ArgumentError.new("resident text input size mismatch") unless input.projected_text.size.divisible_by?(dim)
        text_rows = input.projected_text.size // dim
        input.source_rows.each do |row|
          raise ArgumentError.new("resident source map out of bounds") unless row < 0 ? -row - 1 < input.image_rows : row < text_rows
        end
        raise ArgumentError.new("resident timestep input size mismatch") unless input.time_input.size.divisible_by?(input.timestep_linear_1.in_dim)
        raise ArgumentError.new("resident timestep row count mismatch") unless input.time_rows == 1 || input.time_rows == 2
        weights = {input.image_weight, input.timestep_linear_1, input.timestep_linear_2,
                   input.modulation_weight, input.scale_weight, output_weight.not_nil!}
        raise ArgumentError.new("resident inputs require BF16 weights") unless weights.all?(&.type.bf16?)
        unless input.image_weight.out_dim == dim && input.timestep_linear_1.out_dim == dim &&
               input.timestep_linear_2.in_dim == dim && input.timestep_linear_2.out_dim == dim &&
               input.modulation_weight.in_dim == dim && input.modulation_weight.out_dim == 4 * dim &&
               input.scale_weight.in_dim == dim && input.scale_weight.out_dim == dim &&
               output_weight.not_nil!.in_dim == dim
          raise ArgumentError.new("resident projection shape mismatch")
        end
      end

      private def self.encode_resident_input(
        encoder : ML::Metal::ComputeEncoder,
        input : QwenImage21MetalResidentInput,
        hidden_buf : ML::MetalBuffer, modulation_buf : ML::MetalBuffer,
        scales_buf : ML::MetalBuffer, token_count : Int32, dim : Int32,
        buffers : Array(ML::MetalBuffer),
      ) : Nil
        image_input_buf = upload_f32(input.image_input, buffers)
        text_buf = input.projected_text.empty? ? allocate(sizeof(Float32).to_i64, buffers) : upload_f32(input.projected_text, buffers)
        source_rows_buf = upload_i32(input.source_rows, buffers)
        image_buf = allocate(input.image_rows.to_i64 * dim * sizeof(Float32), buffers)

        unless QwenImage21MetalBF16.encode_matmul_to_buffer(
                 encoder, input.image_weight, image_input_buf, image_buf, input.image_rows
               )
          raise ArgumentError.new("no resident Metal route for image input projection")
        end
        encoder.set_pipeline(pipeline("qi21_assemble_joint"))
        encoder.set_buffer(source_rows_buf, 0)
        encoder.set_buffer(text_buf, 1)
        encoder.set_buffer(image_buf, 2)
        encoder.set_buffer(hidden_buf, 3, ML::Metal::BufferAccess::Write)
        encoder.set_value(token_count.to_u32, 4)
        encoder.set_value(dim.to_u32, 5)
        encoder.dispatch_1d(token_count * dim, 256)

        encode_resident_time_input(
          encoder, input, modulation_buf, scales_buf, input.target_mask,
          input.target_mask, token_count, token_count, dim, buffers,
        )
      end

      private def self.encode_resident_cached_target_input(
        encoder : ML::Metal::ComputeEncoder,
        input : QwenImage21MetalResidentInput,
        hidden_buf : ML::MetalBuffer, modulation_buf : ML::MetalBuffer,
        scales_buf : ML::MetalBuffer, prefix_tokens : Int32,
        token_count : Int32, dim : Int32, buffers : Array(ML::MetalBuffer),
      ) : Nil
        active_tokens = token_count - prefix_tokens
        prefix_image_rows = input.source_rows.first(prefix_tokens).count { |row| row < 0 }
        image_width = input.image_weight.in_dim
        image_input_buf = if target_buffer = input.target_image_buffer
                            unless input.target_image_rows == active_tokens &&
                                   input.image_input.size == prefix_image_rows * image_width &&
                                   target_buffer.element_count == active_tokens * image_width
                              raise ArgumentError.new("resident target buffer shape mismatch")
                            end
                            target_buffer
                          else
                            image_input = input.image_input[
                              prefix_image_rows * image_width, active_tokens * image_width,
                            ]
                            upload_f32(image_input, buffers)
                          end
        unless QwenImage21MetalBF16.encode_matmul_to_buffer(
                 encoder, input.image_weight, image_input_buf, hidden_buf, active_tokens
               )
          raise ArgumentError.new("no resident Metal route for image input projection")
        end
        encode_resident_time_input(
          encoder, input, modulation_buf, scales_buf,
          input.target_mask[prefix_tokens, active_tokens], input.target_mask,
          active_tokens, token_count, dim, buffers,
        )
      end

      private def self.encode_resident_time_input(
        encoder : ML::Metal::ComputeEncoder,
        input : QwenImage21MetalResidentInput,
        modulation_buf : ML::MetalBuffer, scales_buf : ML::MetalBuffer,
        modulation_mask : Array(Bool), scale_mask : Array(Bool),
        modulation_tokens : Int32, scale_tokens : Int32, dim : Int32,
        buffers : Array(ML::MetalBuffer),
      ) : Nil
        time_input_buf = upload_f32(input.time_input, buffers)
        modulation_mask_buf = upload_u8(modulation_mask.map { |value| value ? 1_u8 : 0_u8 }, buffers)
        scale_mask_buf = modulation_mask.same?(scale_mask) ? modulation_mask_buf :
                         upload_u8(scale_mask.map { |value| value ? 1_u8 : 0_u8 }, buffers)
        first_buf = allocate(input.time_rows.to_i64 * dim * sizeof(Float32), buffers)
        second_buf = allocate(input.time_rows.to_i64 * dim * sizeof(Float32), buffers)
        modulation_rows_buf = allocate(input.time_rows.to_i64 * 4_i64 * dim * sizeof(Float32), buffers)
        scale_rows_buf = allocate(input.time_rows.to_i64 * dim * sizeof(Float32), buffers)

        unless QwenImage21MetalBF16.encode_matmul_to_buffer(
                 encoder, input.timestep_linear_1, time_input_buf, first_buf, input.time_rows
               )
          raise ArgumentError.new("no resident Metal route for timestep projection")
        end
        QwenImage21MetalBF16.encode_silu_to_buffer(encoder, first_buf, input.time_rows * dim)
        unless QwenImage21MetalBF16.encode_matmul_to_buffer(
                 encoder, input.timestep_linear_2, first_buf, second_buf, input.time_rows
               )
          raise ArgumentError.new("no resident Metal route for timestep projection")
        end
        QwenImage21MetalBF16.encode_silu_to_buffer(encoder, second_buf, input.time_rows * dim)
        unless QwenImage21MetalBF16.encode_matmul_to_buffer(
                 encoder, input.modulation_weight, second_buf, modulation_rows_buf, input.time_rows
               ) && QwenImage21MetalBF16.encode_matmul_to_buffer(
                 encoder, input.scale_weight, second_buf, scale_rows_buf, input.time_rows
               )
          raise ArgumentError.new("no resident Metal route for timestep output projections")
        end
        encode_select_time_rows(
          encoder, modulation_rows_buf, modulation_mask_buf, modulation_buf,
          modulation_tokens, 4 * dim, input.time_rows,
        )
        encode_select_time_rows(
          encoder, scale_rows_buf, scale_mask_buf, scales_buf,
          scale_tokens, dim, input.time_rows,
        )
      end

      private def self.encode_select_time_rows(
        encoder : ML::Metal::ComputeEncoder,
        rows : ML::MetalBuffer, target_mask : ML::MetalBuffer,
        output : ML::MetalBuffer, token_count : Int32, width : Int32,
        row_count : Int32,
      ) : Nil
        encoder.set_pipeline(pipeline("qi21_select_time_rows"))
        encoder.set_buffer(rows, 0)
        encoder.set_buffer(target_mask, 1)
        encoder.set_buffer(output, 2, ML::Metal::BufferAccess::Write)
        encoder.set_value(token_count.to_u32, 3)
        encoder.set_value(width.to_u32, 4)
        encoder.set_value(row_count.to_u32, 5)
        encoder.dispatch_1d(token_count * width, 256)
      end

      private def self.validate_final_head(
        scales : Array(Float32)?, output_weight : QuantWeight?,
        token_count : Int32, hidden_dim : Int32,
      ) : Nil
        if values = scales
          weight = output_weight || raise ArgumentError.new("output weight is required with final scales")
          unless values.size == token_count * hidden_dim
            raise ArgumentError.new("final scale size mismatch")
          end
          unless weight.type.bf16? && weight.in_dim == hidden_dim
            raise ArgumentError.new("resident final projection requires BF16 hidden_dim input")
          end
        elsif output_weight
          raise ArgumentError.new("final scales are required with output weight")
        end
      end

      private def self.validate_layer_weights(
        weights : QwenImage21BlockWeights, config : QwenImage21BlockConfig,
      ) : Nil
        dim = config.hidden_dim
        {weights.to_q, weights.to_k, weights.to_v, weights.to_out}.each do |weight|
          unless weight.in_dim == dim && weight.out_dim == dim
            raise ArgumentError.new("attention weight shape mismatch")
          end
        end
        unless weights.gate_up.in_dim == dim && weights.gate_up.out_dim == 2 * config.intermediate_dim
          raise ArgumentError.new("gate_up weight shape mismatch")
        end
        unless weights.mlp_out.in_dim == config.intermediate_dim && weights.mlp_out.out_dim == dim
          raise ArgumentError.new("MLP output weight shape mismatch")
        end
        raise ArgumentError.new("norm_q size mismatch") unless weights.norm_q.size == config.head_dim
        raise ArgumentError.new("norm_k size mismatch") unless weights.norm_k.size == config.head_dim
      end

      private def self.validate_attention_rows(image_ids : Array(Int32), key_valid : Array(Bool)) : Nil
        unless QwenImage21MetalAttentionPolicy.valid_rows?(image_ids, key_valid)
          raise ArgumentError.new("attention row has no valid keys")
        end
      end

      private def self.allocate(size : Int64, buffers : Array(ML::MetalBuffer)) : ML::MetalBuffer
        buffer = ML::MetalBuffer.new(size)
        buffers << buffer
        buffer
      end

      private def self.upload_f32(values : Array(Float32), buffers : Array(ML::MetalBuffer)) : ML::MetalBuffer
        buffer = ML::MetalBuffer.from_array(values)
        buffers << buffer
        buffer
      end

      private def self.upload_i32(values : Array(Int32), buffers : Array(ML::MetalBuffer)) : ML::MetalBuffer
        buffer = allocate(values.size.to_i64 * sizeof(Int32), buffers)
        buffer.write_bytes(values.to_unsafe.as(Pointer(UInt8)), values.size * sizeof(Int32))
        buffer
      end

      private def self.upload_u8(values : Array(UInt8), buffers : Array(ML::MetalBuffer)) : ML::MetalBuffer
        buffer = allocate(values.size.to_i64, buffers)
        buffer.write_bytes(values.to_unsafe, values.size)
        buffer
      end

      private ATTENTION_QUERY16_SOURCE = {{ read_file("#{__DIR__}/../../../metal/kernels/qwen_image21/attention_query16.metal") }}

      private def self.pipeline(name : String) : ML::Metal::ComputePipeline
        ML::Metal::PipelineCache.get(name) {
          source = case name
                   when QwenImage21MetalAttentionPolicy::DIRECT_KERNEL
                     "#define QI21_ATTENTION_DIRECT 1\n" + ATTENTION_QUERY16_SOURCE
                   when QwenImage21MetalAttentionPolicy::CACHED_UNIFORM_KERNEL
                     "#define QI21_ATTENTION_CACHED_UNIFORM 1\n" + ATTENTION_QUERY16_SOURCE
                   when QwenImage21MetalAttentionPolicy::DENSE_SUFFIX_QUERY16_K16_KERNEL
                     "#define QI21_ATTENTION_QUERY16_K16 1\n" + ATTENTION_QUERY16_SOURCE
                   when QwenImage21MetalAttentionPolicy::DENSE_SUFFIX_QUERY16_KERNEL
                     ATTENTION_QUERY16_SOURCE
                   when QwenImage21MetalAttentionPolicy::DENSE_SUFFIX_KERNEL
                     "#define QI21_ATTENTION_VECTOR_LOAD 1\n#define QI21_ATTENTION_DENSE_SUFFIX 1\n" + SOURCE
                   when QwenImage21MetalAttentionPolicy::VECTOR_QUERY8_KERNEL
                     "#define QI21_ATTENTION_VECTOR_LOAD 1\n#define QI21_ATTENTION_QUERY8 1\n" + SOURCE
                   when QwenImage21MetalAttentionPolicy::VECTOR_TILED_KERNEL
                     "#define QI21_ATTENTION_VECTOR_LOAD 1\n" + SOURCE
                   else
                     SOURCE
                   end
          ML::Metal::ComputePipeline.new(name, source)
        }
      end

      private def self.encode_layernorm_modulate_gate(
        encoder : ML::Metal::ComputeEncoder,
        input : ML::MetalBuffer, modulation : ML::MetalBuffer,
        normalized : ML::MetalBuffer, gate : ML::MetalBuffer,
        tokens : Int32, dim : Int32, eps : Float32,
      ) : Nil
        encoder.set_pipeline(pipeline("qi21_layernorm_modulate_gate"))
        encoder.set_buffer(input, 0)
        encoder.set_buffer(modulation, 1)
        encoder.set_buffer(normalized, 2, ML::Metal::BufferAccess::Write)
        encoder.set_buffer(gate, 3, ML::Metal::BufferAccess::Write)
        encoder.set_value(tokens.to_u32, 4)
        encoder.set_value(dim.to_u32, 5)
        encoder.set_value(eps, 6)
        encoder.dispatch_threadgroups({tokens, 1, 1}, {256, 1, 1})
      end

      private def self.encode_qk_rms_rope(
        encoder : ML::Metal::ComputeEncoder,
        q : ML::MetalBuffer, k : ML::MetalBuffer,
        q_weight : ML::MetalBuffer, k_weight : ML::MetalBuffer,
        positions : ML::MetalBuffer, tokens : Int32,
        config : QwenImage21BlockConfig,
      ) : Nil
        threads = head_threads(config.head_dim)
        encoder.set_pipeline(pipeline("qi21_qk_rms_rope"))
        encoder.set_buffer(q, 0, ML::Metal::BufferAccess::ReadWrite)
        encoder.set_buffer(k, 1, ML::Metal::BufferAccess::ReadWrite)
        encoder.set_buffer(q_weight, 2)
        encoder.set_buffer(k_weight, 3)
        encoder.set_buffer(positions, 4)
        encoder.set_value(tokens.to_u32, 5)
        encoder.set_value(config.heads.to_u32, 6)
        encoder.set_value(config.head_dim.to_u32, 7)
        encoder.set_value(config.axes_dims[0].to_u32, 8)
        encoder.set_value(config.axes_dims[1].to_u32, 9)
        encoder.set_value(config.axes_dims[2].to_u32, 10)
        encoder.set_value(config.eps, 11)
        encoder.set_value(config.rope_theta, 12)
        encoder.set_threadgroup_memory(2 * config.head_dim * sizeof(Float32), 0)
        encoder.dispatch_threadgroups({tokens * config.heads, 1, 1}, {threads, 1, 1})
      end

      private def self.encode_attention(
        encoder : ML::Metal::ComputeEncoder,
        q : ML::MetalBuffer, k : ML::MetalBuffer, v : ML::MetalBuffer,
        image_ids : ML::MetalBuffer, key_valid : ML::MetalBuffer,
        output : ML::MetalBuffer, total_tokens : Int32,
        query_tokens : Int32, query_offset : Int32,
        config : QwenImage21BlockConfig, dense_suffix : Bool = false,
        *, fast_mma : Bool = false, cached_shape : StaticArray(Int32, 3)? = nil,
        split_shape : StaticArray(Int32, 3)? = nil,
        q_token_offset : Int32 = 0, k_token_offset : Int32 = 0,
        v_token_offset : Int32 = 0,
        output_token_offset : Int32 = 0,
      ) : Nil
        if fast_mma
          encode_fast_mma_attention(encoder, q, k, v, image_ids, key_valid, output,
            total_tokens, query_tokens, query_offset, config,
            q_token_offset: q_token_offset, k_token_offset: k_token_offset,
            v_token_offset: v_token_offset,
            output_token_offset: output_token_offset)
          return
        end
        kernel_name = QwenImage21MetalAttentionPolicy.kernel_name(
          config.head_dim, total_tokens, query_tokens,
          query_offset: query_offset,
        )
        tiled = kernel_name == QwenImage21MetalAttentionPolicy::TILED_KERNEL
        staged = kernel_name == QwenImage21MetalAttentionPolicy::BF16_STAGED_KERNEL
        if tiled
          device = ML::Metal::Device.instance.name
          long_kernel = QwenImage21MetalAttentionPolicy.long_tiled_kernel(
            device, config.heads, total_tokens, query_tokens, query_offset, dense_suffix,
            cached_shape: cached_shape, split_shape: split_shape,
          )
          if long_kernel
            kernel_name = long_kernel
          elsif query_tokens >= 256 && total_tokens <= 1536 &&
                ENV["QWEN_IMAGE21_ATTENTION_VECTOR_LOAD"]? == "1" && device == "Apple M2 Max"
            kernel_name = if ENV["QWEN_IMAGE21_ATTENTION_QUERY8"]? == "1"
                            QwenImage21MetalAttentionPolicy::VECTOR_QUERY8_KERNEL
                          else
                            QwenImage21MetalAttentionPolicy::VECTOR_TILED_KERNEL
                          end
          end
        end
        query8 = kernel_name == QwenImage21MetalAttentionPolicy::VECTOR_QUERY8_KERNEL
        if query8 && dense_suffix
          kernel_name = QwenImage21MetalAttentionPolicy.dense_suffix_kernel(query_tokens, config.heads)
        end
        query16 = kernel_name.in?(QwenImage21MetalAttentionPolicy::DENSE_SUFFIX_QUERY16_KERNEL,
          QwenImage21MetalAttentionPolicy::DENSE_SUFFIX_QUERY16_K16_KERNEL,
          QwenImage21MetalAttentionPolicy::CACHED_UNIFORM_KERNEL,
          QwenImage21MetalAttentionPolicy::DIRECT_KERNEL)
        rows_per_group = query16 ? 16 : (query8 ? 8 : 4)
        threads = if tiled
                    query16 ? 256 : rows_per_group * 32
                  elsif staged
                    128
                  else
                    head_threads(config.head_dim)
                  end
        encoder.set_pipeline(pipeline(kernel_name))
        channels = config.heads * config.head_dim
        encoder.set_buffer(q, 0, offset: q_token_offset.to_i64 * channels * sizeof(Float32))
        encoder.set_buffer(k, 1, offset: k_token_offset.to_i64 * channels * sizeof(Float32))
        encoder.set_buffer(v, 2, offset: v_token_offset.to_i64 * channels * sizeof(Float32))
        encoder.set_buffer(image_ids, 3)
        encoder.set_buffer(key_valid, 4)
        encoder.set_buffer(output, 5, ML::Metal::BufferAccess::Write,
          offset: output_token_offset.to_i64 * channels * sizeof(Float32))
        encoder.set_value(total_tokens.to_u32, 6)
        encoder.set_value(query_tokens.to_u32, 7)
        encoder.set_value(query_offset.to_u32, 8)
        encoder.set_value(config.heads.to_u32, 9)
        encoder.set_value(config.head_dim.to_u32, 10)
        encoder.set_value((1.0_f64 / Math.sqrt(config.head_dim)).to_f32, 11)
        groups = if tiled
                   ((query_tokens + rows_per_group - 1) // rows_per_group) * config.heads
                 else
                   query_tokens * config.heads
                 end
        encoder.dispatch_threadgroups({groups, 1, 1}, {threads, 1, 1})
        QwenImage21MetalAttentionRouteDiagnostics.record_selected(
          kernel_name, config.head_dim, total_tokens, query_tokens,
        )
      end

      private FAST_MMA_ATTENTION_KERNEL = "qi21_fast_mma_attention_128"
      private FAST_MMA_DENSE_ATTENTION_KERNEL = "qi21_fast_mma_attention_dense_128"
      private FAST_MMA_ATTENTION_SOURCE = {{ read_file("#{__DIR__}/../../../metal/kernels/qwen_image21/fast_mma_attention.metal") }}

      private def self.encode_fast_mma_attention(
        encoder : ML::Metal::ComputeEncoder, q : ML::MetalBuffer, k : ML::MetalBuffer,
        v : ML::MetalBuffer, image_ids : ML::MetalBuffer, key_valid : ML::MetalBuffer,
        output : ML::MetalBuffer, total_tokens : Int32, query_tokens : Int32, query_offset : Int32,
        config : QwenImage21BlockConfig, *, q_token_offset : Int32 = 0,
        k_token_offset : Int32 = 0, v_token_offset : Int32 = 0,
        output_token_offset : Int32 = 0,
      ) : Nil
        # The FastMmaPolicy certifies that every suffix query sees every key.
        name = if query_tokens == 1024 && ENV["QWEN_IMAGE21_FAST_MMA_DENSE_ATTENTION"]? != "0"
                 FAST_MMA_DENSE_ATTENTION_KERNEL
               else
                 FAST_MMA_ATTENTION_KERNEL
               end
        pipeline = ML::Metal::PipelineCache.get(name) { ML::Metal::ComputePipeline.new(name, FAST_MMA_ATTENTION_SOURCE) }
        scale = (1.0_f64 / Math.sqrt(config.head_dim)).to_f32
        params = StaticArray[query_tokens.to_u32, total_tokens.to_u32, config.heads.to_u32,
          scale.unsafe_as(UInt32), query_offset.to_u32]
        encoder.set_pipeline(pipeline)
        channels = config.heads * config.head_dim
        encoder.set_buffer(q, 0, offset: q_token_offset.to_i64 * channels * sizeof(Float32))
        encoder.set_buffer(k, 1, offset: k_token_offset.to_i64 * channels * sizeof(Float32))
        encoder.set_buffer(v, 2, offset: v_token_offset.to_i64 * channels * sizeof(Float32))
        encoder.set_buffer(output, 3, ML::Metal::BufferAccess::Write,
          offset: output_token_offset.to_i64 * channels * sizeof(Float32))
        encoder.set_bytes(params.to_unsafe.as(Void*), 5 * sizeof(UInt32), 4)
        encoder.set_buffer(image_ids, 5)
        encoder.set_buffer(key_valid, 6)
        encoder.dispatch_threadgroups({((query_tokens + 7) // 8) * config.heads, 1, 1}, {32, 1, 1})
        QwenImage21MetalAttentionRouteDiagnostics.record_selected(name, config.head_dim, total_tokens, query_tokens)
      end

      private def self.encode_copy_f32(
        encoder : ML::Metal::ComputeEncoder,
        source : ML::MetalBuffer, destination : ML::MetalBuffer,
        count : Int32, source_offset : Int32 = 0, destination_offset : Int32 = 0,
      ) : Nil
        encoder.set_pipeline(pipeline("qi21_copy_f32"))
        encoder.set_buffer(source, 0, offset: source_offset.to_i64 * sizeof(Float32))
        encoder.set_buffer(
          destination, 1, ML::Metal::BufferAccess::Write,
          offset: destination_offset.to_i64 * sizeof(Float32),
        )
        encoder.set_value(count.to_u32, 2)
        encoder.dispatch_1d(count, 256)
      end

      private def self.encode_residual_layernorm_modulate_gate(
        encoder : ML::Metal::ComputeEncoder,
        hidden : ML::MetalBuffer, projected : ML::MetalBuffer,
        gate1 : ML::MetalBuffer, modulation : ML::MetalBuffer,
        state : ML::MetalBuffer, normalized : ML::MetalBuffer,
        gate2 : ML::MetalBuffer, tokens : Int32, dim : Int32, eps : Float32,
      ) : Nil
        encoder.set_pipeline(pipeline("qi21_residual_layernorm_modulate_gate"))
        encoder.set_buffer(hidden, 0)
        encoder.set_buffer(projected, 1)
        encoder.set_buffer(gate1, 2)
        encoder.set_buffer(modulation, 3)
        encoder.set_buffer(state, 4, ML::Metal::BufferAccess::Write)
        encoder.set_buffer(normalized, 5, ML::Metal::BufferAccess::Write)
        encoder.set_buffer(gate2, 6, ML::Metal::BufferAccess::Write)
        encoder.set_value(tokens.to_u32, 7)
        encoder.set_value(dim.to_u32, 8)
        encoder.set_value(eps, 9)
        encoder.dispatch_threadgroups({tokens, 1, 1}, {256, 1, 1})
      end

      private def self.encode_swiglu(
        encoder : ML::Metal::ComputeEncoder,
        fused : ML::MetalBuffer, output : ML::MetalBuffer,
        tokens : Int32, intermediate : Int32,
      ) : Nil
        encoder.set_pipeline(pipeline("qi21_swiglu"))
        encoder.set_buffer(fused, 0)
        encoder.set_buffer(output, 1, ML::Metal::BufferAccess::Write)
        encoder.set_value(tokens.to_u32, 2)
        encoder.set_value(intermediate.to_u32, 3)
        encoder.dispatch_1d(tokens * intermediate, 256)
      end

      private def self.encode_residual_gate_add(
        encoder : ML::Metal::ComputeEncoder,
        state : ML::MetalBuffer, gate : ML::MetalBuffer,
        projected : ML::MetalBuffer, output : ML::MetalBuffer,
        count : Int32,
      ) : Nil
        encoder.set_pipeline(pipeline("qi21_residual_gate_add"))
        encoder.set_buffer(state, 0)
        encoder.set_buffer(gate, 1)
        encoder.set_buffer(projected, 2)
        encoder.set_buffer(output, 3, ML::Metal::BufferAccess::Write)
        encoder.set_value(count.to_u32, 4)
        encoder.dispatch_1d(count, 256)
      end

      private def self.encode_final_layernorm_scale(
        encoder : ML::Metal::ComputeEncoder,
        hidden : ML::MetalBuffer, scales : ML::MetalBuffer,
        output : ML::MetalBuffer,
        tokens : Int32, dim : Int32, eps : Float32,
      ) : Nil
        encoder.set_pipeline(pipeline("qi21_final_layernorm_scale"))
        encoder.set_buffer(hidden, 0)
        encoder.set_buffer(scales, 1)
        encoder.set_buffer(output, 2, ML::Metal::BufferAccess::Write)
        encoder.set_value(tokens.to_u32, 3)
        encoder.set_value(dim.to_u32, 4)
        encoder.set_value(eps, 5)
        encoder.dispatch_threadgroups({tokens, 1, 1}, {256, 1, 1})
      end

      private def self.head_threads(head_dim : Int32) : Int32
        threads = 32
        while threads < head_dim
          threads *= 2
        end
        threads
      end
    {% end %}
  end

  class QwenImage21MetalLayerStackBackend
    include QwenImage21LayerStackBackend
    include QwenImage21FusedLayerStackBackend
    include QwenImage21ResidentInputStackBackend
    include QwenImage21PrefixCacheMetrics

    getter last_stats : QwenImage21MetalBlockStats?
    getter prefix_cache : QwenImage21MetalPrefixCache?
    getter invocations = 0
    getter prefix_cache_builds : Int32 = 0
    getter prefix_cache_hits : Int32 = 0
    getter resident_head_invocations = 0
    getter resident_input_invocations = 0

    def initialize
      @last_stats = nil
      @prefix_cache = nil.as(QwenImage21MetalPrefixCache?)
      @closed = false
    end

    def self.available? : Bool
      QwenImage21MetalBlock.available?
    end

    def forward_resident_input(
      image_input : Array(Float32), projected_text : Array(Float32),
      time_input : Array(Float32), img_mask : Array(Bool),
      layout : QwenImage21TokenLayout,
      weights : QwenImage21TransformerWeights,
      config : QwenImage21TransformerConfig,
    ) : Array(Float32)?
      raise ArgumentError.new("Qwen-Image Metal layer stack is closed") if @closed
      return nil unless QwenImage21MetalBlock.available?
      return nil unless {weights.img_in, weights.timestep_linear_1,
                         weights.timestep_linear_2, weights.modulation,
                         weights.norm_out_linear, weights.proj_out}.all?(&.type.bf16?)
      source_rows = [] of Int32
      image_row = 0
      img_mask.each_with_index do |is_image, base_row|
        if is_image
          QwenImage21TransformerCPU::IMG_TOKENS_PER_SLOT.times do
            source_rows << -(image_row + 1)
            image_row += 1
          end
        else
          source_rows << base_row
        end
      end
      input = QwenImage21MetalResidentInput.new(
        image_input, projected_text, time_input, source_rows,
        layout.target_token_mask, weights.img_in, weights.timestep_linear_1,
        weights.timestep_linear_2, weights.modulation, weights.norm_out_linear,
      )
      invalidate_prefix_cache
      result = QwenImage21MetalBlock.forward_layers_resident(
        input, layout.token_count, layout.positions, layout.image_ids,
        weights.layers, config.block, weights.proj_out, layout.key_valid,
      )
      @last_stats = result.stats
      @invocations += 1
      @resident_head_invocations += 1
      @resident_input_invocations += 1
      result.output
    end

    # Runs the initial full-row projection while retaining the projected output
    # on Metal. This call intentionally includes the initial target rows so the
    # raw prefix certificate is built from the same all-row route as ordinary
    # cached inference.
    def forward_resident_cached_input_buffer(
      image_input : Array(Float32), encoder_hidden : Array(Float32),
      projected_text : Array(Float32), time_input : Array(Float32),
      img_mask : Array(Bool), layout : QwenImage21TokenLayout,
      weights : QwenImage21TransformerWeights,
      config : QwenImage21TransformerConfig, prefix_tokens : Int32,
      *, single_image_shape : StaticArray(Int32, 3)? = nil,
    ) : ML::MetalBuffer
      ensure_resident_buffer_route!(weights)
      unless prefix_tokens > 0 && prefix_tokens < layout.token_count &&
             QwenImage21MetalRawPrefixCertificate.prefix_closed?(layout, prefix_tokens)
        raise ArgumentError.new("resident target buffer requires a closed non-empty prefix")
      end
      input = QwenImage21MetalResidentInput.new(
        image_input, projected_text, time_input, resident_source_rows(img_mask),
        layout.target_token_mask, weights.img_in, weights.timestep_linear_1,
        weights.timestep_linear_2, weights.modulation, weights.norm_out_linear,
        single_image_shape: single_image_shape,
      )
      raise ArgumentError.new("resident target buffer route requires causal timestep rows") unless input.time_rows == 2
      unless input.image_target_suffix?(prefix_tokens)
        raise ArgumentError.new("resident target buffer route requires an image-only target suffix")
      end

      invalidate_prefix_cache
      certificate = QwenImage21MetalRawPrefixCertificate.new(
        image_input, encoder_hidden, input, layout, weights, prefix_tokens,
      )
      built = nil.as(QwenImage21MetalProjectedResult?)
      begin
        built, cache = QwenImage21MetalBlock.forward_layers_resident_capture_prefix(
          input, layout.token_count, layout.positions, layout.image_ids,
          weights.layers, config.block, weights.proj_out, layout.key_valid,
          prefix_tokens, certificate, retain_output_buffer: true)
        @prefix_cache = cache
        @prefix_cache_builds += 1
        @last_stats = built.stats
        @invocations += 1
        @resident_head_invocations += 1
        @resident_input_invocations += 1
        built.take_output_buffer || raise ArgumentError.new("resident transformer did not retain its output")
      ensure
        built.try(&.release)
      end
    end

    # Continues from a GPU-resident target state. The cache must still match the
    # raw prefix certificate; a mismatch is an error because re-projecting a
    # private target through a host fallback would violate both parity and the
    # resident ownership contract.
    def forward_resident_cached_target_buffer(
      condition_image_input : Array(Float32), target_image_buffer : ML::MetalBuffer,
      target_image_rows : Int32, encoder_hidden : Array(Float32),
      projected_text : Array(Float32), time_input : Array(Float32),
      img_mask : Array(Bool), layout : QwenImage21TokenLayout,
      weights : QwenImage21TransformerWeights,
      config : QwenImage21TransformerConfig, prefix_tokens : Int32,
      *, single_image_shape : StaticArray(Int32, 3)? = nil,
      before_final_submit : Proc(Nil)? = nil,
    ) : ML::MetalBuffer
      ensure_resident_buffer_route!(weights)
      unless prefix_tokens > 0 && prefix_tokens < layout.token_count &&
             QwenImage21MetalRawPrefixCertificate.prefix_closed?(layout, prefix_tokens)
        raise ArgumentError.new("resident target buffer requires a closed non-empty prefix")
      end
      input = QwenImage21MetalResidentInput.new(
        condition_image_input, projected_text, time_input, resident_source_rows(img_mask),
        layout.target_token_mask, weights.img_in, weights.timestep_linear_1,
        weights.timestep_linear_2, weights.modulation, weights.norm_out_linear,
        target_image_buffer, target_image_rows, single_image_shape: single_image_shape)
      raise ArgumentError.new("resident target buffer route requires causal timestep rows") unless input.time_rows == 2
      unless input.image_target_suffix?(prefix_tokens)
        raise ArgumentError.new("resident target buffer route requires an image-only target suffix")
      end
      cache = @prefix_cache || raise ArgumentError.new("resident target buffer has no certified prefix cache")
      result = QwenImage21MetalBlock.forward_layers_resident_from_prefix_cache(
        input, layout.token_count, layout.positions, layout.image_ids,
        weights.layers, config.block, weights.proj_out, layout.key_valid,
        cache, condition_image_input, encoder_hidden, layout, weights,
        retain_output_buffer: true,
        before_final_submit: before_final_submit,
      )
      begin
        @last_stats = result.stats
        @prefix_cache_hits += 1
        @invocations += 1
        @resident_head_invocations += 1
        @resident_input_invocations += 1
        result.take_output_buffer || raise ArgumentError.new("resident transformer did not retain its output")
      ensure
        result.release
      end
    end

    # Runs two certified target suffixes through one shared layer schedule.
    # Prefix K/V remains owned by each stack and is copied into disjoint ranges
    # before each sample's existing attention route is dispatched.
    def forward_resident_cached_target_pair_buffer(
      other : QwenImage21MetalLayerStackBackend,
      sample_a : QwenImage21MetalCachedTargetPairInput,
      sample_b : QwenImage21MetalCachedTargetPairInput,
      weights : QwenImage21TransformerWeights,
      config : QwenImage21TransformerConfig,
    ) : ML::MetalBuffer
      raise ArgumentError.new("paired Qwen-Image Metal stacks must be distinct") if same?(other)
      raise ArgumentError.new("Qwen-Image Metal layer stack is closed") if @closed || other.closed?
      ensure_resident_buffer_route!(weights)

      cache_a = @prefix_cache || raise ArgumentError.new("paired cached target A has no prefix cache")
      cache_b = other.prefix_cache || raise ArgumentError.new("paired cached target B has no prefix cache")
      unless cache_a.compatible_raw?(
               sample_a.condition_image_input, sample_a.encoder_hidden,
               sample_a.resident_input, sample_a.layout, weights,
               config.block, sample_a.prefix_tokens,
             )
        raise ArgumentError.new("paired cached target A raw prefix certificate mismatch")
      end
      unless cache_b.compatible_raw?(
               sample_b.condition_image_input, sample_b.encoder_hidden,
               sample_b.resident_input, sample_b.layout, weights,
               config.block, sample_b.prefix_tokens,
             )
        raise ArgumentError.new("paired cached target B raw prefix certificate mismatch")
      end

      result = QwenImage21MetalBlock.forward_layers_resident_cached_target_pair(
        sample_a, cache_a, sample_b, cache_b,
        weights.layers, config.block, weights.proj_out,
      )
      begin
        record_paired_cached_target_invocation!(result.stats)
        other.record_paired_cached_target_invocation!(result.stats)
        result.take_output_buffer || raise ArgumentError.new("paired transformer did not retain its target output")
      ensure
        result.release
      end
    end

    def closed? : Bool
      @closed
    end

    protected def record_paired_cached_target_invocation!(stats : QwenImage21MetalBlockStats) : Nil
      @last_stats = stats
      @prefix_cache_hits += 1
      @invocations += 1
      @resident_head_invocations += 1
      @resident_input_invocations += 1
    end

    private def ensure_resident_buffer_route!(weights : QwenImage21TransformerWeights) : Nil
      raise ArgumentError.new("Qwen-Image Metal layer stack is closed") if @closed
      raise ArgumentError.new("Qwen-Image Metal route is unavailable") unless QwenImage21MetalBlock.available?
      unless {weights.img_in, weights.timestep_linear_1, weights.timestep_linear_2,
              weights.modulation, weights.norm_out_linear, weights.proj_out}.all?(&.type.bf16?)
        raise ArgumentError.new("resident target buffer route requires BF16 input and output weights")
      end
    end

    private def resident_source_rows(img_mask : Array(Bool)) : Array(Int32)
      source_rows = [] of Int32
      image_row = 0
      img_mask.each_with_index do |is_image, base_row|
        if is_image
          QwenImage21TransformerCPU::IMG_TOKENS_PER_SLOT.times do
            source_rows << -(image_row + 1)
            image_row += 1
          end
        else
          source_rows << base_row
        end
      end
      source_rows
    end

    def forward_resident_cached_input(
      image_input : Array(Float32), encoder_hidden : Array(Float32),
      projected_text : Array(Float32), time_input : Array(Float32),
      img_mask : Array(Bool), layout : QwenImage21TokenLayout,
      weights : QwenImage21TransformerWeights,
      config : QwenImage21TransformerConfig, prefix_tokens : Int32,
    ) : Array(Float32)?
      raise ArgumentError.new("Qwen-Image Metal layer stack is closed") if @closed
      return nil unless QwenImage21MetalBlock.available?
      return nil unless {weights.img_in, weights.timestep_linear_1,
                         weights.timestep_linear_2, weights.modulation,
                         weights.norm_out_linear, weights.proj_out}.all?(&.type.bf16?)
      return nil unless prefix_tokens > 0 && prefix_tokens < layout.token_count
      return nil unless layout.target_token_mask.first(prefix_tokens).none? &&
                        layout.target_token_mask[prefix_tokens..].all?
      unless QwenImage21MetalRawPrefixCertificate.prefix_closed?(layout, prefix_tokens)
        return forward_resident_input(
          image_input, projected_text, time_input, img_mask, layout, weights, config,
        )
      end
      source_rows = [] of Int32
      image_row = 0
      img_mask.each_with_index do |is_image, base_row|
        if is_image
          QwenImage21TransformerCPU::IMG_TOKENS_PER_SLOT.times do
            source_rows << -(image_row + 1)
            image_row += 1
          end
        else
          source_rows << base_row
        end
      end
      input = QwenImage21MetalResidentInput.new(
        image_input, projected_text, time_input, source_rows,
        layout.target_token_mask, weights.img_in, weights.timestep_linear_1,
        weights.timestep_linear_2, weights.modulation, weights.norm_out_linear,
      )
      return nil unless input.time_rows == 2
      unless input.image_target_suffix?(prefix_tokens)
        return forward_resident_input(
          image_input, projected_text, time_input, img_mask, layout, weights, config,
        )
      end
      valid_cache = @prefix_cache.try do |cache|
        cache.compatible_raw?(
          image_input, encoder_hidden, input, layout, weights,
          config.block, prefix_tokens,
        ) ? cache : nil
      end
      result = if cache = valid_cache
                 @prefix_cache_hits += 1
                 QwenImage21MetalBlock.forward_layers_resident_from_prefix_cache(
                   input, layout.token_count, layout.positions, layout.image_ids,
                   weights.layers, config.block, weights.proj_out,
                   layout.key_valid, cache, image_input, encoder_hidden,
                   layout, weights,
                 )
               else
                 invalidate_prefix_cache
                 certificate = QwenImage21MetalRawPrefixCertificate.new(
                   image_input, encoder_hidden, input, layout, weights, prefix_tokens,
                 )
                 built, cache = QwenImage21MetalBlock.forward_layers_resident_capture_prefix(
                   input, layout.token_count, layout.positions, layout.image_ids,
                   weights.layers, config.block, weights.proj_out,
                   layout.key_valid, prefix_tokens, certificate,
                 )
                 @prefix_cache = cache
                 @prefix_cache_builds += 1
                 built
               end
      @last_stats = result.stats
      @invocations += 1
      @resident_head_invocations += 1
      @resident_input_invocations += 1
      result.output
    end

    def forward_layers(
      hidden : Array(Float32), token_count : Int32,
      modulation : Array(Float32),
      positions : Array(StaticArray(Int32, 3)),
      image_ids : Array(Int32),
      layers : Array(QwenImage21BlockWeights),
      config : QwenImage21BlockConfig,
      key_valid : Array(Bool)?,
      target_start : Int32?,
    ) : Array(Float32)
      raise ArgumentError.new("Qwen-Image Metal layer stack is closed") if @closed
      valid = key_valid || Array(Bool).new(token_count, true)
      result = if prefix_tokens = target_start
                 if prefix_tokens > 0 && prefix_tokens < token_count
                   if cache = @prefix_cache
                     if cache.compatible?(
                          hidden, token_count, modulation, positions, image_ids,
                          valid, layers, config, prefix_tokens,
                        )
                       @prefix_cache_hits += 1
                       QwenImage21MetalBlock.forward_layers_from_prefix_cache(
                         hidden, token_count, modulation, positions, image_ids,
                         layers, config, valid, cache,
                       )
                     else
                       rebuild_prefix_cache(
                         hidden, token_count, modulation, positions, image_ids,
                         layers, config, valid, prefix_tokens,
                       )
                     end
                   else
                     rebuild_prefix_cache(
                       hidden, token_count, modulation, positions, image_ids,
                       layers, config, valid, prefix_tokens,
                     )
                   end
                 else
                   invalidate_prefix_cache
                   QwenImage21MetalBlock.forward_layers(
                     hidden, token_count, modulation, positions, image_ids,
                     layers, config, valid,
                   )
                 end
               else
                 invalidate_prefix_cache
                 QwenImage21MetalBlock.forward_layers(
                   hidden, token_count, modulation, positions, image_ids,
                   layers, config, valid,
                 )
               end
      @last_stats = result.stats
      @invocations += 1
      result.hidden
    end

    def forward_layers_projected(
      hidden : Array(Float32), token_count : Int32,
      modulation : Array(Float32),
      positions : Array(StaticArray(Int32, 3)),
      image_ids : Array(Int32),
      layers : Array(QwenImage21BlockWeights),
      config : QwenImage21BlockConfig,
      key_valid : Array(Bool)?, target_start : Int32?,
      scales : Array(Float32), output_weight : QuantWeight,
    ) : Array(Float32)?
      return nil unless output_weight.type.bf16?
      return nil unless output_weight.in_dim == config.hidden_dim
      return nil unless scales.size == token_count * config.hidden_dim
      raise ArgumentError.new("Qwen-Image Metal layer stack is closed") if @closed
      valid = key_valid || Array(Bool).new(token_count, true)
      result = if prefix_tokens = target_start
                 if prefix_tokens > 0 && prefix_tokens < token_count
                   if cache = @prefix_cache
                     if cache.compatible?(
                          hidden, token_count, modulation, positions, image_ids,
                          valid, layers, config, prefix_tokens,
                        )
                       @prefix_cache_hits += 1
                       QwenImage21MetalBlock.forward_layers_projected_from_prefix_cache(
                         hidden, token_count, modulation, positions, image_ids,
                         layers, config, valid, cache, scales, output_weight,
                       )
                     else
                       rebuild_prefix_cache_projected(
                         hidden, token_count, modulation, positions, image_ids,
                         layers, config, valid, prefix_tokens, scales, output_weight,
                       )
                     end
                   else
                     rebuild_prefix_cache_projected(
                       hidden, token_count, modulation, positions, image_ids,
                       layers, config, valid, prefix_tokens, scales, output_weight,
                     )
                   end
                 else
                   invalidate_prefix_cache
                   QwenImage21MetalBlock.forward_layers_projected(
                     hidden, token_count, modulation, positions, image_ids,
                     layers, config, scales, output_weight, valid,
                   )
                 end
               else
                 invalidate_prefix_cache
                 QwenImage21MetalBlock.forward_layers_projected(
                   hidden, token_count, modulation, positions, image_ids,
                   layers, config, scales, output_weight, valid,
                 )
               end
      @last_stats = result.stats
      @invocations += 1
      @resident_head_invocations += 1
      result.output
    end

    def close : Nil
      return if @closed
      invalidate_prefix_cache
      @closed = true
    end

    def finalize
      close
    rescue
      nil
    end

    private def rebuild_prefix_cache(
      hidden : Array(Float32), token_count : Int32,
      modulation : Array(Float32),
      positions : Array(StaticArray(Int32, 3)), image_ids : Array(Int32),
      layers : Array(QwenImage21BlockWeights), config : QwenImage21BlockConfig,
      key_valid : Array(Bool), prefix_tokens : Int32,
    ) : QwenImage21MetalBlockResult
      invalidate_prefix_cache
      result, cache = QwenImage21MetalBlock.forward_layers_capture_prefix(
        hidden, token_count, modulation, positions, image_ids,
        layers, config, key_valid, prefix_tokens,
      )
      @prefix_cache = cache
      @prefix_cache_builds += 1
      result
    end

    private def rebuild_prefix_cache_projected(
      hidden : Array(Float32), token_count : Int32,
      modulation : Array(Float32),
      positions : Array(StaticArray(Int32, 3)), image_ids : Array(Int32),
      layers : Array(QwenImage21BlockWeights), config : QwenImage21BlockConfig,
      key_valid : Array(Bool), prefix_tokens : Int32,
      scales : Array(Float32), output_weight : QuantWeight,
    ) : QwenImage21MetalProjectedResult
      invalidate_prefix_cache
      result, cache = QwenImage21MetalBlock.forward_layers_projected_capture_prefix(
        hidden, token_count, modulation, positions, image_ids,
        layers, config, scales, output_weight, key_valid, prefix_tokens,
      )
      @prefix_cache = cache
      @prefix_cache_builds += 1
      result
    end

    private def invalidate_prefix_cache : Nil
      @prefix_cache.try(&.close)
      @prefix_cache = nil
    end
  end
end
