require "./harmonic_window"
require "./tree_dynamics"

module ML::Physics
  # Standalone nonperiodic Coulomb evaluator (nm, e, kJ/mol). Theta zero
  # enumerates all sources; positive theta uses a signed quadrupole tree.
  # Exception endpoints are always opened, never approximated or subtracted.
  class TreeCoulomb
    record Result, forces : Array(Float32), energy : Float64, gpu_seconds : Float64?,
      direct_interactions : Int64, accepted_cells : Int64, represented_interactions : Int64,
      command_buffers : Int32, rebuilt : Bool = false, replayed_cells : Int64 = 0_i64,
      rewalked_cells : Int64 = 0_i64

    private SOURCE      = {{ read_file("#{__DIR__}/../metal/kernels/physics/tree_coulomb.metal") }}
    private SYMMETRIC   = SOURCE + {{ read_file("#{__DIR__}/../metal/kernels/physics/tree_symmetric.metal") }}
    private HYBRID_IMPL = {{ read_file("#{__DIR__}/../metal/kernels/physics/tree_hybrid.metal") }}
    private HYBRID      = SYMMETRIC + HYBRID_IMPL
    private QUEUED      = SYMMETRIC + {{ read_file("#{__DIR__}/../metal/kernels/physics/tree_queues.metal") }} + HYBRID_IMPL
    private HYBRID_MIN  = 16
    private STRIPES     =  8
    private SCANS       = {{ read_file("#{__DIR__}/../metal/kernels/physics/spatial_index.metal") }}
    # Bound each dispatch on display GPUs. A batch changes only the target
    # range; every source stays visible, including across command boundaries.
    private TARGET_BATCH   = 8192
    private SHARED_TARGETS =    4
    private GROUPED_MODES  = {:morton_grouped => 0_u32, :morton_short => 2_u32,
                              :morton_ranked => 3_u32, :morton_fused => 4_u32}
    # A bounded cache, not a cutoff. On overflow the site kernel walks
    # the same tree again to recover every unresolved leaf.
    private NEAR_RANGES   = 160
    private MAX_RANGES    = 5 * 1024 * 1024  # 40 MiB of uint2, even at depth 6
    private MAX_FAR_WORDS = 20 * 1024 * 1024 # 80 MiB across all levels
    @cache_valid = false
    @lock = Mutex.new
    @buffers = {} of Symbol => MetalBuffer
    @closed = false
    @n : Int32
    {% unless flag?(:cpu_only) %}
      private alias Access = Metal::BufferAccess
      @graphs = [] of Metal::ComputeGraph
    {% end %}

    private def dense_groups
      case @near_mode
      when :queued_simd                     then 1
      when :queued_simd2                    then 2
      when :queued_simd4                    then 4
      when :queued_simd8                    then 8
      when :queued_simd16, :queued_adaptive then 16
      else                                       0
      end
    end

    # Stripe zero belongs to the sparse pass. No two dense groups share
    # a floating-point destination, including on short queues.
    private def near_stripes
      Math.max(STRIPES, 1 + dense_groups)
    end

    private def queued_near?
      @near_mode == :queued || dense_groups > 0
    end

    private def split_near?
      @near_mode == :hybrid || queued_near?
    end

    private def striped_near?
      @near_mode == :symmetric || split_near?
    end

    def initialize(charges : Array(Float32), *, @theta : Float64 = 0.35, @depth : Int32 = 5,
                   @mutual : Bool = false, @reuse_skin_nm : Float64 = 0.0,
                   @near_mode : Symbol = :baseline, group_targets : Int32? = nil,
                   exceptions : Array(HarmonicWindow::PairException) = [] of HarmonicWindow::PairException,
                   index_exceptions : Bool = false)
      @n = charges.size
      if index_exceptions && !(@mutual && @theta > 0)
        raise ArgumentError.new("exception index requires a positive mutual opening")
      end
      @index_exceptions = index_exceptions && !exceptions.empty?
      unless @near_mode == :baseline || (@mutual && @theta > 0 && (@near_mode.in?(:morton, :threadgroup) || striped_near? || GROUPED_MODES.has_key?(@near_mode)))
        raise ArgumentError.new("unknown near mode or packed mode without a positive mutual opening")
      end
      if striped_near? && @n > Int32::MAX // (4*near_stripes)
        raise ArgumentError.new("symmetric Coulomb scratch too large")
      end
      if group_targets && !(GROUPED_MODES.has_key?(@near_mode) && group_targets.in?(2, 4, 8, 16))
        raise ArgumentError.new("group_targets requires grouped Morton loads and 2, 4, 8 or 16 targets")
      end
      @group_targets = group_targets || SHARED_TARGETS
      unless @reuse_skin_nm.zero? || (@mutual && @theta > 0 && 1e-15 <= @reuse_skin_nm <= 1e6)
        raise ArgumentError.new("reuse requires a positive mutual opening and finite displacement skin in nm")
      end
      unless 0 < @n <= Int32::MAX // 4 && charges.all?(&.finite?) &&
             0 <= @theta <= 0.5 && 2 <= @depth <= 6 && exceptions.size <= Int32::MAX // 4
        raise ArgumentError.new("invalid Coulomb topology, charges or tree parameters")
      end
      offsets = Array.new(@n + 1, 0)
      seen = Set(Tuple(Int32, Int32)).new
      exceptions.each do |ex|
        a, b = Math.min(ex.a, ex.b), Math.max(ex.a, ex.b)
        unless 0 <= a < b < @n && ex.charge_product.to_f32.finite? &&
               (ex.charge_product.zero? || !ex.charge_product.to_f32.zero?) && seen.add?({a, b})
          raise ArgumentError.new("invalid or duplicate Coulomb exception")
        end
        offsets[a + 1] += 1
        offsets[b + 1] += 1
      end
      {% if flag?(:cpu_only) %}
        raise "Metal disabled (cpu_only)"
      {% else %}
        raise "Metal unavailable" unless Metal::Device.init!
        begin
          @n.times { |i| offsets[i + 1] += offsets[i] }
          reserve(:offsets, @n + 1).write_bytes(offsets.to_unsafe.as(UInt8*), 4_i64 * offsets.size)
          partners = reserve(:exceptions, Math.max(2, exceptions.size*4)).contents.as(UInt32*)
          exceptions.each do |ex|
            2.times do |orientation|
              i, j = orientation.zero? ? {ex.a, ex.b} : {ex.b, ex.a}
              at = 2 * offsets[i]
              partners[at] = j.to_u32
              partners[at + 1] = ex.charge_product.to_f32.unsafe_as(UInt32)
              offsets[i] += 1
            end
          end
          reserve(:x, 3*@n)
          reserve(:q, @n).write(charges)
          reserve(:out, 4*@n)
          reserve(:counts, 4*@n)
          0.step(to: @n - 1, by: TARGET_BATCH) do |base|
            graph = Metal::ComputeGraph.new
            clear_symmetric(graph) if base.zero? && @near_mode == :symmetric
            build_tree(graph) if base == 0 && !@theta.zero?
            if base.zero? && split_near?
              clear_symmetric(graph)
              build_queues(graph) if queued_near?
            end
            count = Math.min(TARGET_BATCH, @n - base)
            add_evaluation(graph, base, count)
            add_evaluation(graph, base, count, dense: true) if split_near?
            finish_symmetric(graph) if base + TARGET_BATCH >= @n && striped_near?
            graph.compile!
            @graphs << graph
          end
        rescue ex
          close
          raise ex
        end
      {% end %}
    end

    def close : Nil
      @lock.synchronize do
        @closed = true
        @buffers.each_value(&.release)
        @buffers.clear
      end
    end

    def evaluate(xyz : Array(Float32), *, profile_gpu : Bool = false, force_rebuild : Bool = false) : Result
      {% if flag?(:cpu_only) %}
        raise "Metal disabled (cpu_only)"
      {% else %}
        @lock.synchronize do
          raise "Coulomb evaluator closed" if @closed
          # Publish the cache only after every batch and output check succeeds.
          previous = @cache_valid
          @cache_valid = false
          raise ArgumentError.new("expected packed xyz per charge") unless xyz.size == 3*@n
          lo = StaticArray(Float32, 3).new(Float32::INFINITY)
          hi = StaticArray(Float32, 3).new(-Float32::INFINITY)
          xyz.each_with_index do |v, k|
            raise ArgumentError.new("invalid Coulomb coordinates") unless v.abs <= 1e6_f32
            axis = k % 3
            lo[axis] = Math.min(lo[axis], v)
            hi[axis] = Math.max(hi[axis], v)
          end
          unless @theta.zero?
            width = 3.times.max_of { |i| hi[i] - lo[i] }
            candidate = @buffers[@reuse_skin_nm.zero? ? :box : :candidate_box]
            candidate.write([lo[0], lo[1], lo[2], Math.max(width * 1.00001_f32, 1e-6_f32)])
            status = @buffers[:status].contents.as(UInt32*)
            status[0] = (force_rebuild || !previous) ? 1_u32 : 0_u32
            status[1] = status[2] = status[3] = 0_u32
          end
          @buffers[:x].write(xyz)
          gpu_seconds = 0.0
          @graphs.each do |graph|
            cmd = Metal::CommandBuffer.new
            begin
              graph.encode(cmd)
              if profile_gpu
                gpu_seconds += cmd.commit_and_wait_gpu_elapsed_seconds
              else
                cmd.commit_and_wait
              end
            ensure
              cmd.discard unless cmd.committed?
            end
          end
          result = read_result(profile_gpu ? gpu_seconds : nil)
          @cache_valid = !@reuse_skin_nm.zero?
          result
        end
      {% end %}
    end

    {% unless flag?(:cpu_only) %}
      private def read_result(gpu_seconds)
        counts = @buffers[:counts].contents.as(UInt32*)
        output = @buffers[:out].contents.as(Float32*)
        pairs = cells = represented = 0_i64
        energy = 0.0
        forces = Array(Float32).new(@n*3)
        @n.times do |i|
          k = i*4
          if counts[k + 3] != 0
            raise HarmonicWindow::SingularPair.new("coincident Coulomb endpoints")
          end
          unless counts[k + 2] == @n - 1 && counts[k].to_i64 + counts[k + 1] <= @n - 1
            raise "incomplete Coulomb traversal"
          end
          pairs += counts[k]
          cells += counts[k + 1]
          represented += counts[k + 2]
          4.times { |j| raise "nonfinite Coulomb result" unless output[k + j].finite? }
          forces << output[k] << output[k + 1] << output[k + 2]
          energy += output[k + 3].to_f64
        end
        status = @buffers[:status]?.try(&.contents.as(UInt32*))
        Result.new(forces, energy*0.5, gpu_seconds, pairs, cells, represented, @graphs.size,
          status ? status[0] != 0 : false, status ? status[3].to_i64 : 0_i64, status ? status[1].to_i64 : 0_i64)
      end

      private def reserve(key, words, mode = StorageMode::Shared)
        @buffers[key] = MetalBuffer.new(4_i64 * words, mode)
      end

      private def pipeline(name)
        source = case
                 when dense_groups > 1 && name == @near_mode.to_s
                   adaptive = @near_mode == :queued_adaptive ? "#define TC_DENSE_ADAPTIVE 1\n" : ""
                   adaptive + "#define TC_DENSE_GROUPS #{dense_groups}\n#define tc_queued_simd tc_#{name}\n" + QUEUED
                 when name.starts_with?("queue")     then QUEUED
                 when name.starts_with?("hybrid")    then HYBRID
                 when name.starts_with?("symmetric") then SYMMETRIC
                 else                                     SOURCE
                 end
        Metal::PipelineCache.get_or_compile("tc_#{name}", source)
      end

      private def spatial(name)
        Metal::PipelineCache.get_or_compile("spatial_#{name}", SCANS)
      end

      private def build_tree(graph)
        leaves = 1 << (3*@depth)
        reserve(:box, 4)
        # The spatial scans already honor status[0] (rebuild).
        reserve(:status, 4)
        reserve(:bins, leaves, StorageMode::Private)
        reserve(:blocks, leaves // 64, StorageMode::Private)
        [:keys, :ids, :ranks].each { |key| reserve(key, @n, StorageMode::Private) }
        reserve(:nodes, 16 * (leaves + (leaves - 1)//7), StorageMode::Private)
        b = @buffers
        reuse = !@reuse_skin_nm.zero?
        if reuse
          reserve(:candidate_box, 4)
          reserve(:reference, 3*@n, StorageMode::Private)
          graph.add_op(pipeline("check_motion")) do |op|
            op.buffer(b[:x], 0).buffer(b[:reference], 1).buffer(b[:status], 2, Access::ReadWrite)
            # Round the threshold inward for Float32 squared distances.
            op.value((@reuse_skin_nm**2 * 0.999999).to_f32, 3)
            op.dispatch_1d(@n)
          end
          graph.add_op(pipeline("save_build")) do |op|
            op.buffer(b[:candidate_box], 0).buffer(b[:box], 1, Access::ReadWrite).buffer(b[:status], 2)
            op.buffer(b[:x], 3).buffer(b[:reference], 4, Access::Write)
            op.dispatch_1d(@n)
          end
        end
        graph.add_op(spatial("clear")) do |op|
          op.buffer(b[:bins], 0, Access::Write).buffer(b[:status], 1, Access::ReadWrite)
          op.dispatch_1d(leaves)
        end
        graph.add_op(pipeline("histogram")) do |op|
          op.buffer(b[:x], 0).buffer(b[:box], 1).buffer(b[:bins], 2, Access::ReadWrite)
          op.buffer(b[:keys], 3, Access::Write).value(@depth.to_u32, 4)
          op.buffer(b[:status], 5)
          op.dispatch_1d(@n)
        end
        graph.add_op(spatial("scan")) do |op|
          op.buffer(b[:bins], 0, Access::ReadWrite).buffer(b[:blocks], 1, Access::Write).buffer(b[:status], 2)
          op.dispatch_1d(leaves // 64)
        end
        graph.add_op(spatial("scan_blocks")) do |op|
          op.buffer(b[:blocks], 0, Access::ReadWrite).buffer(b[:status], 1)
          op.value((leaves // 64).to_u32, 2)
          op.dispatch_1d(1)
        end
        graph.add_op(pipeline("scatter")) do |op|
          op.buffer(b[:keys], 0).buffer(b[:bins], 1, Access::ReadWrite).buffer(b[:blocks], 2)
          op.buffer(b[:ids], 3, Access::Write).buffer(b[:ranks], 4, Access::Write)
          op.buffer(b[:status], 5)
          op.dispatch_1d(@n)
        end
        # The partition survives a skin hit; the coordinates never do.
        unless @near_mode == :baseline
          reserve(:sources, 4*@n, StorageMode::Private)
          graph.add_op(pipeline("pack")) do |op|
            op.buffer(b[:x], 0).buffer(b[:q], 1).buffer(b[:ids], 2).buffer(b[:sources], 3, Access::Write)
            op.dispatch_1d(@n)
          end
        end
        @depth.downto(0) do |level|
          graph.add_op(pipeline("moments")) do |op|
            op.buffer(b[:x], 0).buffer(b[:q], 1).buffer(b[:box], 2)
            op.buffer(b[:bins], 3).buffer(b[:blocks], 4).buffer(b[:ids], 5)
            op.buffer(b[:nodes], 6, Access::ReadWrite).value(level.to_u32, 7).value(@depth.to_u32, 8)
            op.value((2*@reuse_skin_nm).to_f32, 9)
            op.dispatch_1d(1 << (3*level))
          end
        end
        build_local_fields(graph, leaves) if @mutual
      end

      private def near_capacity
        Math.min(NEAR_RANGES, MAX_RANGES // Math.min(@n, 1 << (3*@depth)))
      end

      private def build_local_fields(graph, leaves)
        # 20 coefficients, two coverage counters and one near count;
        # the Metal record is padded to a multiple of four words.
        reserve(:fields, 24 * (leaves + (leaves - 1)//7), StorageMode::Private)
        reserve(:near, 2 * near_capacity * Math.min(leaves, @n), StorageMode::Private)
        b = @buffers
        # Per-level slots use the smaller of a cell's Morton key and first
        # occupied rank. Only occupied cells read or write these slots.
        slots = (2..@depth).sum { |l| Math.min(@n, 1 << (3*l)) }
        capacity = @reuse_skin_nm.zero? ? 0 : Math.min(512, MAX_FAR_WORDS // slots)
        reserve(:far, Math.max(1, slots * capacity), StorageMode::Private)
        reserve(:far_counts, capacity.zero? ? 1 : slots, StorageMode::Private)
        # Index the same immutable partition as the near and far lists. A
        # skin hit keeps all three; an empty roster has no build dispatch.
        records = @index_exceptions ? leaves + (leaves - 1)//7 : 1
        reserve(:crossings, 4 * records, StorageMode::Private)
        if @index_exceptions
          kernel = pipeline("exception_index")
          graph.add_op(kernel) do |op|
            op.buffer(b[:nodes], 0).buffer(b[:keys], 1).buffer(b[:ids], 2)
            op.buffer(b[:offsets], 3).buffer(b[:exceptions], 4)
            op.buffer(b[:crossings], 5, Access::ReadWrite).buffer(b[:status], 6)
            op.value(@depth.to_u32, 7).value((@theta*@theta).to_f32, 8)
            op.dispatch_threadgroups({records, 1, 1}, {kernel.thread_execution_width, 1, 1})
          end
        end
        offset = 0
        # Same-level centers at level one cannot satisfy theta <= 0.5.
        2.upto(@depth) do |level|
          graph.add_op(pipeline("cell_fields")) do |op|
            op.buffer(b[:nodes], 0).buffer(b[:ids], 1).buffer(b[:ranks], 2)
            op.buffer(b[:offsets], 3).buffer(b[:exceptions], 4)
            op.buffer(b[:fields], 5, Access::ReadWrite).buffer(b[:near], 6, Access::Write)
            op.value(level.to_u32, 7).value(@depth.to_u32, 8).value((@theta*@theta).to_f32, 9)
            op.value(near_capacity.to_u32, 10)
            op.buffer(b[:far], 11, Access::ReadWrite).buffer(b[:far_counts], 12, Access::ReadWrite)
            op.buffer(b[:status], 13, Access::ReadWrite).value(capacity.to_u32, 14).value(offset.to_u32, 15)
            op.buffer(b[:crossings], 17).value(@index_exceptions ? 1_u32 : 0_u32, 18)
            op.dispatch_1d(1 << (3*level))
          end
          offset += Math.min(@n, 1 << (3*level))
        end
      end

      # Scratch is shared across all rank batches in a frame. Clear once,
      # then publish forces only after the last cross-batch reaction.
      private def clear_symmetric(graph)
        scratch = reserve(:partial, 4*near_stripes*@n, StorageMode::Private)
        reserve(:adaptive_widths, @n) if @near_mode == :queued_adaptive
        tallies = reserve(:tallies, 4*@n)
        hybrid = split_near?
        graph.add_op(pipeline(queued_near? ? "queued_clear" : "#{@near_mode}_clear")) do |op|
          op.buffer(scratch, 0, Access::Write).buffer(tallies, 1, Access::Write)
          op.value(near_stripes.to_u32, 2)
          if hybrid
            op.buffer(@buffers[:keys], 3).buffer(@buffers[:ids], 4).buffer(@buffers[:nodes], 5)
            op.value(@depth.to_u32, 6).value(HYBRID_MIN.to_u32, 7)
            queued = queued_near?
            op.buffer(reserve(:dense, @n, StorageMode::Private), 8, queued ? Access::ReadWrite : Access::Write)
            if queued
              # Lifetime builds/hits, current entries/runs/tiles/fallback/queued leaves.
              stats = reserve(:queue_stats, 7)
              stats.contents.as(UInt32*).to_slice(7).fill(0_u32)
              op.buffer(@buffers[:status], 9).buffer(stats, 10, Access::ReadWrite)
            end
          end
          op.dispatch_1d(@n)
        end
      end

      # Headers share the near-list slot map. Rebuild and hits use the same
      # GPU decision as the Morton partition, without a host queue-length read.
      private def build_queues(graph)
        leaves = 1 << (3*@depth)
        limit = Math.min(32_i64*@n, 8_i64*1024*1024)
        b = @buffers
        graph.add_op(pipeline("queue_build")) do |op|
          op.buffer(b[:status], 0).buffer(b[:keys], 1).buffer(b[:ids], 2)
          op.buffer(b[:nodes], 3).buffer(b[:fields], 4).buffer(b[:near], 5).buffer(b[:dense], 6)
          op.buffer(reserve(:queue_heads, 4*Math.min(leaves, @n), StorageMode::Private), 7, Access::ReadWrite)
          op.buffer(reserve(:queue_entries, 2*limit, StorageMode::Private), 8, Access::ReadWrite)
          op.buffer(b[:queue_stats], 9, Access::ReadWrite)
          op.value(@depth.to_u32, 10).value(near_capacity.to_u32, 11).value(limit.to_u32, 12)
          op.value(dense_groups > 0 ? 1_u32 : 0_u32, 13)
          op.dispatch_1d(leaves)
        end
      end

      private def finish_symmetric(graph)
        b = @buffers
        kernel = pipeline("symmetric_finish")
        raise "unsupported symmetric reduction width" if kernel.thread_execution_width < near_stripes
        graph.add_op(kernel) do |op|
          op.buffer(b[:partial], 0).buffer(b[:tallies], 1).buffer(b[:sources], 2)
          op.buffer(b[:ids], 3).buffer(b[:keys], 4).buffer(b[:nodes], 5).buffer(b[:fields], 6)
          op.buffer(b[:out], 7, Access::Write).buffer(b[:counts], 8, Access::Write)
          op.value(@depth.to_u32, 9).value(near_stripes.to_u32, 10)
          op.dispatch_threadgroups({@n, 1, 1}, {kernel.thread_execution_width, 1, 1})
        end
      end

      private def add_evaluation(graph, base, count, dense = false)
        b = @buffers
        packed = @near_mode != :baseline
        name = @theta.zero? ? "direct" : (@mutual ? "mutual" : "walk")
        hybrid = split_near?
        symmetric = striped_near?
        groups = dense_groups
        dense_threads = groups > 0 ? 32 : 128
        if hybrid
          kernel = pipeline(dense ? @near_mode.to_s : (queued_near? ? "queued_direct" : "hybrid_direct"))
          raise "unsupported hybrid SIMD layout" unless kernel.thread_execution_width == 32 && (!dense || kernel.max_total_threads_per_threadgroup >= dense_threads)
        else
          kernel = pipeline(symmetric ? "symmetric" : (packed ? "mutual_packed" : name))
        end
        graph.add_op(kernel) do |op|
          if packed
            op.buffer(b[:sources], 0).value((base + count).to_u32, 1)
          else
            op.buffer(b[:x], 0).buffer(b[:q], 1)
          end
          op.buffer(b[:offsets], 2).buffer(b[:exceptions], 3)
          if symmetric
            op.buffer(b[:partial], 4, Access::ReadWrite).buffer(b[:tallies], 5, Access::ReadWrite)
          else
            op.buffer(b[:out], 4, Access::Write).buffer(b[:counts], 5, Access::Write)
          end
          if @theta.zero?
            op.value(@n.to_u32, 6).value(base.to_u32, 7)
            op.dispatch_threadgroups({count, 1, 1}, {kernel.thread_execution_width, 1, 1})
          else
            op.buffer(b[:ids], 6).buffer(b[:ranks], 7).buffer(b[:nodes], 8)
            if @mutual
              op.value(@depth.to_u32, 9).buffer(b[:keys], 12).buffer(b[:fields], 13)
              op.buffer(b[:near], 14).value(near_capacity.to_u32, 15)
              op.buffer(b[:crossings], 17).value(@index_exceptions ? 1_u32 : 0_u32, 18)
            else
              op.value((((1 << (3*@depth)) - 1)//7).to_u32, 9)
            end
            op.value((@theta*@theta).to_f32, 10)
            op.value(base.to_u32, 11)
            if symmetric
              op.value(near_stripes.to_u32, 16)
              op.buffer(b[:dense], 19) if hybrid
              if queued_near?
                op.buffer(b[:queue_heads], 21).buffer(b[:queue_entries], 22)
              end
              if dense
                op.value(HYBRID_MIN.to_u32, 20)
                op.buffer(b[:adaptive_widths], 23, Access::Write) if @near_mode == :queued_adaptive
                op.threadgroup_memory(128 * 16) if groups.zero?
                blocks = (count + HYBRID_MIN - 1) // HYBRID_MIN
                op.dispatch_threadgroups({blocks * Math.max(1, groups), 1, 1}, {dense_threads, 1, 1})
              else
                op.dispatch_threadgroups({count, 1, 1}, {kernel.thread_execution_width, 1, 1})
              end
            elsif packed
              targets = @near_mode == :morton ? 1 : @group_targets
              threads = targets * kernel.thread_execution_width
              raise "unsupported packed near group size" if threads > kernel.max_total_threads_per_threadgroup
              # Use identical launch geometry and scratch at each width.
              strategy = @near_mode == :threadgroup ? 1_u32 : GROUPED_MODES.fetch(@near_mode, 0_u32)
              op.value(strategy, 16)
              op.threadgroup_memory(targets > 1 ? 16 * threads : 16)
              op.dispatch_threadgroups({(count + targets - 1) // targets, 1, 1}, {threads, 1, 1})
            elsif @mutual
              op.dispatch_threadgroups({count, 1, 1}, {kernel.thread_execution_width, 1, 1})
            else
              op.dispatch_1d(count)
            end
          end
        end
      end
    {% end %}
  end
end
