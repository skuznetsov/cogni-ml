require "../vision_weights"
require "../../qwen3vl/vision"
require "./batch_projection"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
module ML::GGUF::Qwen4::Metal
  # Standalone single-image vision tower. All arrays are in 2x2 group order.
  # Diagnostic taps are post-residual block outputs, with -1 for the embedding.
  class Vision
    alias Weights = ML::GGUF::Qwen4VisionWeights
    alias Buffer = ML::MetalBuffer
    alias Encoder = ML::Metal::ComputeEncoder
    alias Access = ML::Metal::BufferAccess
    alias View = ExpertProjection::View
    alias Processor = ML::GGUF::Qwen3VLVision
    record Result, merged_features : Array(Float32), grid_height : Int32,
      grid_width : Int32, taps : Hash(Int32, Array(Float32)), gpu_ms : Float64?
    private record Pair, weight : Buffer, bias : Buffer
    private record Block, norm1 : Pair, qkv : Pair, proj : Pair, norm2 : Pair, fc1 : Pair, fc2 : Pair
    private record Merger, norm : Pair, fc1 : Pair, fc2 : Pair

    private SOURCE = {{ read_file("#{__DIR__}/../../../metal/kernels/qwen4/vision.metal") }}
    # Reserve at most 16 KiB per attention row (4096 patches). The
    # standalone vision tower does not need a slot for a text token.
    private MAX_IMAGE_SLOTS = 1024_i64
    private H = Weights::HIDDEN_SIZE
    # The MLP width is 4304. Zero padding the 16 missing columns keeps FC2
    # on the same K32 BF16 matrix kernel without changing the learned weights.
    private FF = ((Weights::INTERMEDIATE_SIZE + 31) // 32) * 32
    private M = Weights::MERGED_SIZE
    private D = Weights::OUTPUT_SIZE
    private PATCH = Qwen3VLVisionWeights::PATCH_INPUT_SIZE
    private enum Finish
      Bias
      Residual
      TanhGelu
      ErfGelu
    end

    private class Buffers
      @owned = [] of Buffer

      def allocate(elements : Int32, size = 4) : Buffer
        buf = Buffer.new(elements.to_i64 * size)
        @owned << buf
        buf
      end

      def upload(values : Array(Float32)) : Buffer
        buf = allocate(values.size)
        buf.contents.as(Float32*).copy_from(values.to_unsafe, values.size)
        buf
      end

      def norm(weight, bias)
        Pair.new(upload(weight), upload(bias))
      end

      def matrix(weight : Array(Float32), bias : Array(Float32), *, pad_in = 0, pad_out = 0) : Pair
        # The loader validates BF16. Recover the original bits losslessly.
        width = weight.size // bias.size
        stride = width + pad_in
        buf = allocate(stride * (bias.size + pad_out), 2)
        dst = buf.contents.as(UInt16*)
        src = weight.to_unsafe.as(UInt32*)
        bias.size.times do |row|
          width.times { |j| dst[row * stride + j] = (src[row * width + j] >> 16).to_u16 }
          (dst + row * stride + width).clear(pad_in) if pad_in > 0
        end
        if pad_out > 0
          (dst + bias.size * stride).clear(pad_out * stride)
          bias = bias + Array.new(pad_out, 0_f32)
        end
        Pair.new(buf, upload(bias))
      end

      def close
        @owned.each(&.release)
        @owned.clear
      end
    end

    @patch : Pair
    @position : Array(Float32)
    @blocks : Array(Block)
    @merger : Merger
    @resident = Buffers.new
    @guard = Mutex.new
    @closed = false

    def initialize(directory : String)
      raise "Qwen4 Vision requires Metal" unless ML::Metal::Device.init!
      reader = Weights.new(directory)
      @patch, @position, @blocks, @merger = begin
        patch = reader.patch_embed_weights
        embedding = @resident.matrix(patch[:weight], patch[:bias])
        position = reader.position_embeddings
        blocks = Array(Block).new(Weights::NUM_LAYERS) do |i|
          b = reader.block_weights(i)
          Block.new(@resident.norm(b.norm1_weight, b.norm1_bias),
            @resident.matrix(b.qkv_weight, b.qkv_bias), @resident.matrix(b.proj_weight, b.proj_bias),
            @resident.norm(b.norm2_weight, b.norm2_bias), @resident.matrix(b.fc1_weight, b.fc1_bias, pad_out: FF - Weights::INTERMEDIATE_SIZE),
            @resident.matrix(b.fc2_weight, b.fc2_bias, pad_in: FF - Weights::INTERMEDIATE_SIZE))
        end
        m = reader.merger_weights
        merger = Merger.new(@resident.norm(m.norm_weight, m.norm_bias),
          @resident.matrix(m.fc1_weight, m.fc1_bias), @resident.matrix(m.fc2_weight, m.fc2_bias))
        {embedding, position, blocks, merger}
      rescue error
        @resident.close
        raise error
      ensure
        reader.close
      end
    end

    def close : Nil
      @guard.synchronize do
        @closed = true
        @resident.close
      end
    end

    def encode(rgba : Bytes, width : Int32, height : Int32, *, capture : Bool = false, tap_layer : Int32? = nil) : Result
      @guard.synchronize do
        raise "Qwen4 Vision is closed" if @closed
        if tap_layer && !tap_layer.in?(0...Weights::NUM_LAYERS)
          raise ArgumentError.new("vision tap outside block range")
        end
        scratch = Buffers.new
        begin
          forward(Processor.prepare_rgba(rgba, width, height, max_image_slots: MAX_IMAGE_SLOTS), scratch, capture, tap_layer)
        ensure
          scratch.close
        end
      end
    end

    private def pipeline(name : String)
      p = ML::Metal::PipelineCache.get_or_compile(name, SOURCE)
      raise "unsupported SIMD geometry" unless p.thread_execution_width == 32 && p.max_total_threads_per_threadgroup >= 128
      p
    end

    private def norm(e : Encoder, x : Buffer, pair : Pair, dest : Buffer, rows : Int32)
      e.set_pipeline(pipeline("q4v_norm")).set_buffer(x, 0).set_buffer(pair.weight, 1)
        .set_buffer(pair.bias, 2).set_buffer(dest, 3, Access::Write)
        .dispatch_threadgroups({rows, 1, 1}, {32, 1, 1})
    end

    private def linear(e : Encoder, x : Buffer, pair : Pair, dest : Buffer, rows : Int32,
                       k : Int32, n : Int32, mode = Finish::Bias, skip : Buffer? = nil)
      # Only token-independent projections may be chunked. Attention always
      # sees the complete sequence, including keys across a chunk boundary.
      (0...rows).step(BatchProjection::MAX_TOKENS) do |start|
        count = Math.min(rows - start, BatchProjection::MAX_TOKENS)
        unless BatchProjection.encode(e, TensorType::BF16, View.new(pair.weight),
                 View.new(x, start.to_i64 * k * 4), View.new(dest, start.to_i64 * n * 4), k, n, count)
          raise "unsupported vision projection #{count}x#{k}x#{n}"
        end
      end
      raise "invalid residual" unless mode.residual? == !skip.nil?
      e.set_pipeline(pipeline("q4v_finish")).set_buffer(dest, 0, Access::ReadWrite)
        .set_buffer(pair.bias, 1).set_buffer(skip || pair.bias, 2)
        .set_value(n, 3).set_value(mode.value, 4).dispatch_1d(rows * n)
    end

    private def read(buf : Buffer, count : Int32) : Array(Float32)
      data = Array(Float32).new(count, 0_f32)
      data.to_unsafe.copy_from(buf.contents.as(Float32*), count)
      data
    end

    private def forward(pixels : Qwen3VLVisionPixels, mem : Buffers, capture : Bool, tap_layer : Int32?) : Result
      rows = pixels.spatial_positions.size
      slots = rows // 4
      input = mem.upload(pixels.patches)
      positions = mem.upload(Processor.interpolate_position_embeddings(@position, pixels.spatial_positions,
        pixels.grid_height, pixels.grid_width, round_bf16: false))
      cos, sin = Processor.vision_rope_embeddings(pixels.spatial_positions)
      cs, sn = mem.upload(cos), mem.upload(sin)
      hidden = mem.allocate(rows * H)
      tmp = mem.allocate(rows * H)
      normalized = mem.allocate(rows * H)
      attended = mem.allocate(rows * H)
      # QKV, expanded MLP and merger FC1 have disjoint lifetimes.
      wide = mem.allocate(rows * FF)
      merged = mem.allocate(slots * D)
      taps = {} of Int32 => Buffer
      command = ML::Metal::CommandBuffer.new
      begin
        e = Encoder.new(command.handle)
        begin
          linear(e, input, @patch, hidden, rows, PATCH, H, Finish::Residual, positions)
          taps[-1] = hidden if capture
          @blocks.each_with_index do |b, layer|
            norm(e, hidden, b.norm1, normalized, rows)
            linear(e, normalized, b.qkv, wide, rows, H, 3 * H)
            # The input normalization is consumed and the residual has not
            # yet been written. Reuse their storage for packed keys and values.
            e.set_pipeline(pipeline("q4v_rope")).set_buffer(wide, 0, Access::ReadWrite)
              .set_buffer(cs, 1).set_buffer(sn, 2).set_buffer(normalized, 3, Access::Write)
              .set_buffer(tmp, 4, Access::Write).set_value(rows, 5).dispatch_1d(rows * (H // 2))
            e.set_pipeline(pipeline("q4v_attention")).set_buffer(wide, 0)
              .set_buffer(attended, 1, Access::Write).set_value(rows, 2)
              .set_buffer(normalized, 3).set_buffer(tmp, 4)
              .set_threadgroup_memory(rows * 4, 0).dispatch_threadgroups({16, rows, 1}, {128, 1, 1})
            linear(e, attended, b.proj, tmp, rows, H, H, Finish::Residual, hidden)
            norm(e, tmp, b.norm2, normalized, rows)
            linear(e, normalized, b.fc1, wide, rows, H, FF, Finish::TanhGelu)
            # Allocate a fresh destination only when the previous hidden state
            # must survive this dispatch for analysis or a cached click.
            hidden = mem.allocate(rows * H) if capture || tap_layer == layer - 1
            linear(e, wide, b.fc2, hidden, rows, FF, H, Finish::Residual, tmp)
            taps[layer] = hidden if capture || tap_layer == layer
          end
          norm(e, hidden, @merger.norm, normalized, rows)
          # Four consecutive patch vectors already form one 4608-wide row.
          linear(e, normalized, @merger.fc1, wide, slots, M, M, Finish::ErfGelu)
          linear(e, wide, @merger.fc2, merged, slots, M, D)
        ensure
          e.end_encoding
        end
        command.commit
        gpu_ms = command.wait_gpu_elapsed_seconds?.try { |t| t * 1000.0 }
        Result.new(read(merged, slots * D), pixels.grid_height, pixels.grid_width,
          taps.transform_values { |buf| read(buf, rows * H) }, gpu_ms)
      ensure
        command.discard unless command.committed?
      end
    end
  end
end
{% end %}
