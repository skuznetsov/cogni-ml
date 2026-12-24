# Opt-in instrumentation for the offline scene response probes.
{% if flag?(:scene_pivot_trace) %}
  module ScenePivotTap
    extend self

    SOURCE = <<-METAL
      #include <metal_stdlib>
      using namespace metal;
      kernel void scene_rows(device const float *src [[buffer(0)]],
                             device float *dst [[buffer(1)]],
                             device const uint *rows [[buffer(2)]],
                             constant uint &dim [[buffer(3)]],
                             constant uint &count [[buffer(4)]],
                             uint i [[thread_position_in_grid]]) {
        if (i < count) dst[i] = src[rows[i / dim] * dim + i % dim];
      }
      kernel void scene_patch(device const float *src [[buffer(0)]],
                              device float *dst [[buffer(1)]],
                              device const uint *rows [[buffer(2)]],
                              constant uint &dim [[buffer(3)]],
                              constant uint &count [[buffer(4)]],
                              uint i [[thread_position_in_grid]]) {
        if (i < count) dst[rows[i / dim] * dim + i % dim] = src[i];
      }
      METAL

    class Session
      getter rows : Array(Int32)
      @buffers = [] of ML::MetalBuffer
      @trace : ML::MetalBuffer?
      @donor : ML::MetalBuffer?
      @stream : ML::MetalBuffer?
      @indices : ML::MetalBuffer
      @events = 0
      @qk_only : Bool
      @branches_only : Bool
      @slots : Int32
      @patched = 0
      @layer : Int32?
      @branch : String?
      @path : String?

      def initialize(job : JSON::Any, @dim : Int32, @layers : Int32)
        @path = job["trace"]?.try(&.as_s)
        patch = job["patch"]?.try(&.as_s)
        stream = job["branch_stream"]?.try(&.as_s)
        @qk_only = job["qk_only"]?.try(&.as_bool) || false
        @branches_only = job["branches_only"]?.try(&.as_bool) || false
        raise "invalid model dimensions" unless @dim > 0 && @layers > 0
        raise "Q/K capture requires a trace without interventions" if @qk_only && (!@path || patch || stream)
        raise "branch capture requires a trace and cannot be combined with Q/K capture" if @branches_only && (!@path || @qk_only)
        raise "patch and branch stream are mutually exclusive" if patch && stream
        @slots = (@qk_only || @branches_only) ? 2 * @layers : 1 + 4 * @layers
        raise "trace or intervention required" unless @path || patch || stream
        raise "trace path must be absolute" if @path.try { |p| !p.starts_with?("/") }
        raise "branch stream path must be absolute" if stream.try { |p| !p.starts_with?("/") }
        raise "trace must differ from intervention input" if @path && (@path == patch || @path == stream)
        @rows = job["rows"].as_a.map(&.as_i)
        raise "invalid target rows" if @rows.empty? || @rows.any? { |r| r < 0 || r >= 1024 } || @rows != @rows.sort.uniq
        @layer = job["layer"]?.try(&.as_i)
        @branch = job["branch"]?.try(&.as_s)
        if patch
          raise "patch path must be absolute" unless patch.starts_with?("/")
          raise "invalid patch site" unless (@layer.try { |l| (0...@layers).includes?(l) } || false) && @branch.in?({"attn", "ffn"})
        else
          raise "patch site without patch" if @layer || @branch
        end
        count = @rows.size.to_i64 * @dim
        raise "trace too large" if @path && count * @slots * sizeof(Float32) > Int32::MAX
        raise "branch stream too large" if stream && count * 2 * @layers * sizeof(Float32) > Int32::MAX
        @indices = alloc(@rows.size.to_i64 * 4)
        begin
          indices = @rows.map(&.to_u32)
          @indices.write_bytes(indices.to_unsafe.as(UInt8*), indices.size * 4)
          @trace = alloc(count * @slots * 4) if @path
          if patch
            @donor = read_buffer(patch, count * 4, "donor")
          end
          @stream = read_buffer(stream, count * 2 * @layers * 4, "branch stream") if stream
        rescue ex
          @buffers.each(&.release)
          raise ex
        end
      end

      private def alloc(size : Int64) : ML::MetalBuffer
        b = ML::MetalBuffer.new(size)
        @buffers << b
        b
      end

      # Shared Metal storage is directly CPU-accessible. Read into it without
      # creating another stream-sized host allocation.
      private def read_buffer(path : String, size : Int64, label : String) : ML::MetalBuffer
        raise "invalid #{label} size" unless size > 0 && size <= Int32::MAX && File.size(path) == size
        buffer = alloc(size)
        bytes = Bytes.new(buffer.contents.as(UInt8*), size.to_i)
        File.open(path, "rb") { |f| f.read_fully(bytes) }
        raise "nonfinite #{label}" unless Slice.new(buffer.contents.as(Float32*), (size // 4).to_i).all?(&.finite?)
        buffer
      end

      private def copy(encoder : ML::Metal::ComputeEncoder, src : ML::MetalBuffer,
                       dst : ML::MetalBuffer, src_offset : Int64, dst_offset : Int64, patch : Bool) : Nil
        kernel = ML::Metal::PipelineCache.get_or_compile(patch ? "scene_patch" : "scene_rows", SOURCE)
        encoder.set_pipeline(kernel)
        encoder.set_buffer(src, 0, offset: src_offset)
        encoder.set_buffer(dst, 1, ML::Metal::BufferAccess::Write, offset: dst_offset)
        encoder.set_buffer(@indices, 2)
        count = @rows.size * @dim
        encoder.set_value(@dim.to_u32, 3).set_value(count.to_u32, 4)
        encoder.dispatch_1d(count, 256)
      end

      # slot 0 is the input; each layer has four slots in execution order.
      def capture(encoder : ML::Metal::ComputeEncoder, buf : ML::MetalBuffer,
                  target_start : Int32, slot : Int32, dim : Int32) : Nil
        return if @qk_only
        if @branches_only
          # Existing hooks use 0 for input, then attn/state/ffn/output per layer.
          return if slot == 0 || slot % 2 == 0
          slot = (slot - 1) // 2
        end
        gather(encoder, buf, target_start, slot, dim)
      end

      # Read normalized, rotated Q and K before attention reuses their buffers.
      def qk(encoder : ML::Metal::ComputeEncoder, q : ML::MetalBuffer, k : ML::MetalBuffer,
             start : Int32, layer : Int32, dim : Int32) : Nil
        return unless @qk_only
        gather(encoder, q, start, 2 * layer, dim)
        gather(encoder, k, start, 2 * layer + 1, dim)
      end

      private def gather(encoder : ML::Metal::ComputeEncoder, buf : ML::MetalBuffer,
                         target_start : Int32, slot : Int32, dim : Int32) : Nil
        raise "invalid tap dimensions" unless dim == @dim && target_start >= 0 &&
                                              (target_start.to_i64 + 1024) * dim * 4 <= buf.size
        if trace = @trace
          raise "unexpected trace order" unless slot == @events && slot < @slots
          copy(encoder, buf, trace, target_start.to_i64 * dim * 4,
            slot.to_i64 * @rows.size * dim * 4, false)
          @events += 1
        end
      end

      def branch(encoder : ML::Metal::ComputeEncoder, buf : ML::MetalBuffer,
                 target_start : Int32, layer : Int32, name : String, dim : Int32) : Nil
        if stream = @stream
          raise "invalid stream branch" unless (0...@layers).includes?(layer) && name.in?({"attn", "ffn"})
          slot = 2 * layer + (name == "attn" ? 0 : 1)
          raise "unexpected stream order" unless slot == @patched
          validate_patch_dimensions(buf, target_start, dim)
          copy(encoder, stream, buf, slot.to_i64 * @rows.size * dim * 4, target_start.to_i64 * dim * 4, true)
          @patched += 1
        elsif layer == @layer && name == @branch
          raise "duplicate patch" unless @patched == 0
          validate_patch_dimensions(buf, target_start, dim)
          copy(encoder, @donor.not_nil!, buf, 0_i64, target_start.to_i64 * dim * 4, true)
          @patched += 1
        end
      end

      private def validate_patch_dimensions(buf : ML::MetalBuffer, target_start : Int32, dim : Int32) : Nil
        raise "invalid patch dimensions" unless dim == @dim && target_start >= 0 &&
                                                (target_start.to_i64 + 1024) * dim * 4 <= buf.size
      end

      # Called only after the model has waited for all its command buffers.
      def finish : Nil
        raise "trace hook not reached" if @trace && @events != @slots
        raise "patch hook not reached" if @donor && @patched != 1
        raise "stream hooks not reached" if @stream && @patched != 2 * @layers
        if trace = @trace
          count = @slots * @rows.size * @dim
          values = Slice.new(trace.contents.as(Float32*), count)
          raise "nonfinite trace" unless values.all?(&.finite?)
          File.open(@path.not_nil!, "wb") do |f|
            f.write(Bytes.new(values.to_unsafe.as(UInt8*), count * 4))
          end
        end
      end

      def close : Nil
        @buffers.each(&.release)
      end
    end

    class_property active : Session? = nil

    def run(job : JSON::Any, dim : Int32, layers : Int32, &)
      raise "nested scene tap" if @@active
      session = Session.new(job, dim, layers)
      @@active = session
      begin
        result = yield
        session.finish
        result
      ensure
        @@active = nil
        session.close
      end
    end

    def requested?(job : JSON::Any) : Bool
      !!(job["trace"]? || job["qk_only"]? || job["branches_only"]? || job["branch_stream"]? ||
        job["patch"]? || job["rows"]? || job["layer"]? || job["branch"]?)
    end
  end
{% end %}
