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
    record PrefixResult, hidden : Array(Float32), grid_height : Int32,
      grid_width : Int32, gpu_ms : Float64?
    private record Pair, weight : Buffer, bias : Buffer
    private record Block, norm1 : Pair, qkv : Pair, proj : Pair, norm2 : Pair, fc1 : Pair, fc2 : Pair
    private record Merger, norm : Pair, fc1 : Pair, fc2 : Pair

    private SOURCE = {{ read_file("#{__DIR__}/../../../metal/kernels/qwen4/vision.metal") }}
    # Preserve the standalone tower's validated 4096-patch input limit.
    private MAX_IMAGE_SLOTS = 1024_i64
    private H = Weights::HIDDEN_SIZE
    # Rounding 4304 up to a multiple of 64 channels gives FC1 and FC2
    # the same blocked BF16 path. Only zero columns enter the added K32 step.
    private FF = ((Weights::INTERMEDIATE_SIZE + 63) // 64) * 64
    # At most 32 MiB at 4096 patches, within the existing rows x FF buffer.
    private QUERY_PANEL = 2048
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
      run(rgba, width, height, capture, tap_layer, nil).as(Result)
    end

    # Stop immediately after the requested block's residual update. A prefix
    # carries no merged representation and cannot be used as an LLM input.
    def encode_until(rgba : Bytes, width : Int32, height : Int32, block : Int32) : PrefixResult
      run(rgba, width, height, false, nil, block).as(PrefixResult)
    end

    private def run(rgba : Bytes, width : Int32, height : Int32,
                    capture : Bool, tap_layer : Int32?, stop_at : Int32?) : Result | PrefixResult
      @guard.synchronize do
        raise "Qwen4 Vision is closed" if @closed
        layer = stop_at || tap_layer
        if layer && !layer.in?(0...Weights::NUM_LAYERS)
          raise ArgumentError.new("vision tap outside block range")
        end
        scratch = Buffers.new
        begin
          forward(Processor.prepare_rgba(rgba, width, height, max_image_slots: MAX_IMAGE_SLOTS), scratch, capture, tap_layer, stop_at)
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
      # Projection chunks are independent. The attention panels below
      # always see the complete sequence of keys across chunk boundaries.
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

    # Like Inkling's ordered prefill, reuse K/V across a panel of queries
    # while preserving all three reduction orders. Each query sees every key.
    private def attention(e : Encoder, query : Buffer, keys : Buffer, values : Buffer,
                          attended : Buffer, rows : Int32, scores : Buffer, denoms : Buffer)
      # Every head starts on an eight-query boundary, even for e.g. 34x34.
      query_count = 16 * ((rows + 7) // 8 * 8)
      (0...query_count).step(QUERY_PANEL) do |base|
        count = Math.min(query_count - base, QUERY_PANEL)
        e.set_pipeline(pipeline("q4v_scores")).set_buffer(query, 0).set_buffer(keys, 1)
          .set_buffer(scores, 2, Access::Write).set_value(rows, 3).set_value(base, 4)
          .dispatch_2d(rows // 4, count // 8, {64, 1})
        e.set_pipeline(pipeline("q4v_softmax")).set_buffer(scores, 0, Access::ReadWrite)
          .set_buffer(denoms, 1, Access::Write).set_value(rows, 2)
          .dispatch_threadgroups({count, 1, 1}, {128, 1, 1})
        e.set_pipeline(pipeline("q4v_mix")).set_buffer(scores, 0).set_buffer(denoms, 1)
          .set_buffer(values, 2).set_buffer(attended, 3, Access::Write).set_value(rows, 4)
          .set_value(base, 5).dispatch_2d(72, count // 8, {72, 1})
      end
    end

    private def read(buf : Buffer, count : Int32) : Array(Float32)
      data = Array(Float32).new(count, 0_f32)
      data.to_unsafe.copy_from(buf.contents.as(Float32*), count)
      data
    end

    private def forward(pixels : Qwen3VLVisionPixels, mem : Buffers, capture : Bool,
                        tap_layer : Int32?, stop_at : Int32?) : Result | PrefixResult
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
      # QKV, attention scores, expanded MLP and merger FC1 have disjoint lifetimes.
      wide = mem.allocate(rows * FF)
      merged = mem.allocate(slots * D) unless stop_at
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
            # The embedding and input norm are consumed. Pack Q, K and V
            # into three reusable buffers, freeing wide for the score panel.
            e.set_pipeline(pipeline("q4v_rope")).set_buffer(wide, 0)
              .set_buffer(cs, 1).set_buffer(sn, 2).set_buffer(normalized, 3, Access::Write)
              .set_buffer(tmp, 4, Access::Write).set_value(rows, 5)
              .set_buffer(positions, 6, Access::Write).dispatch_1d(rows * (H // 2))
            attention(e, positions, normalized, tmp, attended, rows, wide, input)
            linear(e, attended, b.proj, tmp, rows, H, H, Finish::Residual, hidden)
            norm(e, tmp, b.norm2, normalized, rows)
            linear(e, normalized, b.fc1, wide, rows, H, FF, Finish::TanhGelu)
            # Allocate a fresh destination only when the previous hidden state
            # must survive this dispatch for analysis or a cached click.
            hidden = mem.allocate(rows * H) if capture || tap_layer == layer - 1
            linear(e, wide, b.fc2, hidden, rows, FF, H, Finish::Residual, tmp)
            taps[layer] = hidden if capture || tap_layer == layer
            break if layer == stop_at
          end
          if merged
            norm(e, hidden, @merger.norm, normalized, rows)
            # Four consecutive patch vectors already form one 4608-wide row.
            linear(e, normalized, @merger.fc1, wide, slots, M, M, Finish::ErfGelu)
            linear(e, wide, @merger.fc2, merged, slots, M, D)
          end
        ensure
          e.end_encoding
        end
        command.commit
        gpu_ms = command.wait_gpu_elapsed_seconds?.try { |t| t * 1000.0 }
        if merged
          Result.new(read(merged, slots * D), pixels.grid_height, pixels.grid_width,
            taps.transform_values { |buf| read(buf, rows * H) }, gpu_ms)
        else
          PrefixResult.new(read(hidden, rows * H), pixels.grid_height, pixels.grid_width, gpu_ms)
        end
      ensure
        command.discard unless command.committed?
      end
    end
  end
end
{% end %}
