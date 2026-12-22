require "../core/buffer"
require "../metal/device"
{% unless flag?(:cpu_only) %}
  require "../metal/compute_graph"
{% end %}

module ML::Physics
  # Nonperiodic, geometry only. All distances use the input coordinates' unit.
  # Each row i owns only j > i. Row order within the device pool is unspecified.
  class SpatialIndex
    record Result, rebuilt : Bool, candidate_count : Int32, pair_count : Int32, gpu_seconds : Float64?

    class CapacityExceeded < Exception
    end

    private SOURCE = {{ read_file("#{__DIR__}/../metal/kernels/physics/spatial_index.metal") }}
    @lock = Mutex.new
    @buffers = {} of Symbol => MetalBuffer
    @closed = false
    @size = 0
    @published : Result?
    @side = 4
    @radius : Float32
    @cutoff : Float32
    @threshold : Float32

    {% unless flag?(:cpu_only) %}
      private alias Access = Metal::BufferAccess
      @graph = Metal::ComputeGraph.new
    {% end %}

    def initialize(@max_atoms : Int32, *, cutoff : Float64, skin : Float64, @capacity : Int32)
      unless 0 < @max_atoms <= Int32::MAX // 4 && @capacity > 0
        raise ArgumentError.new("invalid spatial index dimensions")
      end
      @cutoff = cutoff.to_f32
      @radius = (cutoff + skin).to_f32
      unless cutoff > 0 && skin >= 0 && @cutoff >= 1e-15_f32 && @radius <= 1e15_f32
        raise ArgumentError.new("invalid spatial index radii")
      end
      # Leave room for rounding at both spherical boundaries. Tiny or zero
      # effective skins safely degenerate to rebuilding on every update.
      @threshold = Math.max(0_f32, (@radius - @cutoff) * 0.5_f32 - @radius * 2e-6_f32)
      {% if flag?(:cpu_only) %}
        raise "Metal disabled (cpu_only)"
      {% else %}
        raise "Metal unavailable" unless Metal::Device.init!
        while @side < 64 && @side ** 3 < @max_atoms // 2
          @side *= 2
        end
        begin
          reserve(:x, 3 * @max_atoms)
          reserve(:reference, 3 * @max_atoms, StorageMode::Private)
          reserve(:bins, @side ** 3, StorageMode::Private)
          reserve(:blocks, @side ** 3 // 64, StorageMode::Private)
          reserve(:sites, 4 * @max_atoms, StorageMode::Private)
          reserve(:rows, 2 * @max_atoms)
          reserve(:candidates, @capacity, StorageMode::Private)
          reserve(:active, @capacity)
          reserve(:counts, @max_atoms)
          reserve(:status, 4)
        rescue ex
          close
          raise ex
        end
      {% end %}
    end

    def close : Nil
      @lock.synchronize do
        @closed = true
        @published = nil
        @buffers.each_value(&.release)
        @buffers.clear
      end
    end

    # The displacement decision and all list operations stay in one command
    # buffer. Read just four summary words unless the caller asks for rows.
    def update(x : Array(Float32), *, force_rebuild : Bool = false, profile_gpu : Bool = false) : Result
      {% if flag?(:cpu_only) %}
        raise "Metal disabled (cpu_only)"
      {% else %}
        @lock.synchronize do
          raise "spatial index closed" if @closed
          previous = @published
          @published = nil
          n = x.size // 3
          unless x.size % 3 == 0 && 0 < n <= @max_atoms
            raise ArgumentError.new("expected packed xyz within the index capacity")
          end
          if n != @size
            @graph = compile_graph(n)
            @size = n
            force_rebuild = true
          end
          @buffers[:x].write(x)
          status = words(:status)
          status[0] = (force_rebuild || !previous) ? 1 : 0
          status[1] = previous.try(&.candidate_count) || 0
          status[2] = status[3] = 0
          cmd = Metal::CommandBuffer.new
          begin
            @graph.encode(cmd)
            if profile_gpu
              gpu_seconds = cmd.commit_and_wait_gpu_elapsed_seconds
            else
              cmd.commit_and_wait
            end
          ensure
            cmd.discard unless cmd.committed?
          end
          raise ArgumentError.new("nonfinite or out-of-range spatial coordinates") if status[2].bit(1) == 1
          raise CapacityExceeded.new("candidate pair capacity exceeded") if status[2] != 0
          @published = Result.new(status[0] != 0, status[1], status[3], gpu_seconds)
        end
      {% end %}
    end

    # Borrow read-only Metal buffers while the index is locked. Finish GPU
    # work before returning; do not retain buffers or reenter the index.
    # IDs for i: ids[rows[i].x ... rows[i].x + counts[i]]; rows[i].y is
    # the padded span, NOT the active length.
    def with_active_rows(&)
      @lock.synchronize do
        raise "no valid spatial index result" unless @published
        yield @size, @buffers[:rows], @buffers[:counts], @buffers[:active]
      end
    end

    # Diagnostic copies; no allocation or readback of pair IDs in update.
    def active_counts : Array(Int32)
      @lock.synchronize do
        raise "no valid spatial index result" unless @published
        words(:counts).to_slice(@size).to_a
      end
    end

    def pairs : Array(Tuple(Int32, Int32))
      @lock.synchronize do
        result = @published || raise "no valid spatial index result"
        rows, counts, ids = words(:rows), words(:counts), words(:active)
        pairs = Array(Tuple(Int32, Int32)).new(result.pair_count)
        @size.times do |i|
          start = rows[2 * i]
          counts[i].times { |k| pairs << {i, ids[start + k]} }
        end
        pairs
      end
    end

    private def words(key)
      @buffers[key].contents.as(Int32*)
    end

    {% unless flag?(:cpu_only) %}
      private def reserve(key, words, mode = StorageMode::Shared)
        @buffers[key] = MetalBuffer.new(4_i64 * words, mode)
      end

      private def pipeline(name)
        Metal::PipelineCache.get_or_compile("spatial_#{name}", SOURCE)
      end

      private def compile_graph(n)
        g = Metal::ComputeGraph.new
        b = @buffers
        bins = @side ** 3
        inv = 1_f32 / (@radius * 1.01_f32)
        g.add_op(pipeline("check")) do |op|
          op.buffer(b[:x], 0).buffer(b[:reference], 1).buffer(b[:status], 2, Access::ReadWrite)
          op.value(@threshold * @threshold, 3).value(inv, 4)
          op.dispatch_1d(n)
        end
        g.add_op(pipeline("clear")) do |op|
          op.buffer(b[:bins], 0, Access::Write).buffer(b[:status], 1, Access::ReadWrite)
          op.dispatch_1d(bins)
        end
        g.add_op(pipeline("histogram")) do |op|
          op.buffer(b[:x], 0).buffer(b[:reference], 1, Access::Write).buffer(b[:status], 2)
          op.buffer(b[:bins], 3, Access::ReadWrite)
          op.value(inv, 4).value(@side.to_u32, 5)
          op.dispatch_1d(n)
        end
        g.add_op(pipeline("scan")) do |op|
          op.buffer(b[:bins], 0, Access::ReadWrite).buffer(b[:blocks], 1, Access::Write).buffer(b[:status], 2)
          op.dispatch_1d(bins // 64)
        end
        g.add_op(pipeline("scan_blocks")) do |op|
          op.buffer(b[:blocks], 0, Access::ReadWrite).buffer(b[:status], 1)
          op.value((bins // 64).to_u32, 2)
          op.dispatch_1d(1)
        end
        g.add_op(pipeline("scatter")) do |op|
          op.buffer(b[:x], 0).buffer(b[:status], 1).buffer(b[:bins], 2, Access::ReadWrite)
          op.buffer(b[:blocks], 3).buffer(b[:sites], 4, Access::Write)
          op.value(inv, 5).value(@side.to_u32, 6)
          op.dispatch_1d(n)
        end
        2.times do |pass|
          g.add_op(pipeline("build")) do |op|
            op.buffer(b[:sites], 0).buffer(b[:bins], 1).buffer(b[:blocks], 2)
            op.buffer(b[:status], 3, Access::ReadWrite).buffer(b[:rows], 4, Access::ReadWrite)
            op.buffer(b[:candidates], 5, Access::Write)
            op.value(inv, 6).value(@side.to_u32, 7).value(@radius * @radius, 8)
            op.value(@capacity.to_u32, 9).value(pass.to_u32, 10)
            op.dispatch_1d(n)
          end
        end
        filter = pipeline("filter")
        g.add_op(filter) do |op|
          op.buffer(b[:x], 0).buffer(b[:rows], 1).buffer(b[:candidates], 2)
          op.buffer(b[:status], 3, Access::ReadWrite)
          op.buffer(b[:active], 4, Access::Write).buffer(b[:counts], 5, Access::Write)
          op.value(@cutoff * @cutoff, 6)
          op.dispatch_threadgroups({n, 1, 1}, {filter.thread_execution_width, 1, 1})
        end
        g.compile!
        g
      end
    {% end %}
  end
end
