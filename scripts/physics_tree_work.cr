require "../src/ml/physics/tree_coulomb"

def read_direct_exclusions(sites)
  n = STDIN.read_bytes(UInt32, IO::ByteFormat::LittleEndian)
  raise "Invalid bonded pair count" if n > 4 * sites
  Array.new(n.to_i) do
    a = STDIN.read_bytes(UInt32, IO::ByteFormat::LittleEndian).to_i
    b = STDIN.read_bytes(UInt32, IO::ByteFormat::LittleEndian).to_i
    raise "Invalid bonded endpoints" unless 0 <= a < b < sites
    ML::Physics::HarmonicWindow::PairException.new(a, b, 0.0, 0.0, 0.0)
  end
end

# Inspect encoded launch parameters, not just the requested mode label.
class ML::Metal::ComputeGraph
  def verify_crossing_lookup(active, first)
    builds = @ops.count { |op| op.pipeline.name == "tc_exception_index" }
    raise "Unexpected exception-index build schedule" unless builds == (active && first ? 1 : 0)
    @ops.each do |op|
      next unless op.pipeline.name.in?("tc_cell_fields", "tc_mutual_packed", "tc_symmetric", "tc_hybrid_direct", "tc_hybrid", "tc_queued_direct", "tc_queued", "tc_queued_simd", "tc_queued_simd2", "tc_queued_simd4", "tc_queued_simd8", "tc_queued_simd16", "tc_queued_adaptive")
      value = op.values.find { |v| v.index == 18 }.not_nil!
      raise "Unexpected crossing lookup" unless IO::ByteFormat::LittleEndian.decode(UInt32, value.data) == (active ? 1 : 0)
    end
  end

  def hybrid_launch(first, last, count, lanes, queued = false, simd_groups = 0, adaptive = false)
    names = @ops.map(&.pipeline.name)
    clear = queued ? "tc_queued_clear" : "tc_hybrid_clear"
    direct_name = queued ? "tc_queued_direct" : "tc_hybrid_direct"
    dense_name = if adaptive
                   "tc_queued_adaptive"
                 else
                   case simd_groups
                   when  1 then "tc_queued_simd"
                   when  2 then "tc_queued_simd2"
                   when  4 then "tc_queued_simd4"
                   when  8 then "tc_queued_simd8"
                   when 16 then "tc_queued_simd16"
                   else         queued ? "tc_queued" : "tc_hybrid"
                   end
                 end
    raise "Unexpected hybrid clear" unless names.count(clear) == (first ? 1 : 0)
    raise "Unexpected queue build" unless names.count("tc_queue_build") == (queued && first ? 1 : 0)
    raise "Unexpected hybrid finish" unless names.count("tc_symmetric_finish") == (last ? 1 : 0)
    raise "Unexpected hybrid batch" unless names.count(direct_name) == 1 && names.count(dense_name) == 1
    raise "Missing final reduction" if last && names.last != "tc_symmetric_finish"
    direct = @ops[last ? -3 : -2]
    dense = @ops[last ? -2 : -1]
    raise "Unexpected hybrid order" unless direct.pipeline.name == direct_name && dense.pipeline.name == dense_name
    if queued && first
      raise "Unexpected queue build order" unless names.index(clear).not_nil! < names.index("tc_queue_build").not_nil! &&
                                                  names.index("tc_queue_build").not_nil! < names.index(direct_name).not_nil!
      clear_op = @ops[names.index(clear).not_nil!]
      build_op = @ops[names.index("tc_queue_build").not_nil!]
      directed = build_op.values.find { |v| v.index == 13 }
      raise "Unexpected queue direction" unless directed && IO::ByteFormat::LittleEndian.decode(UInt32, directed.data) == (simd_groups > 0 ? 1 : 0)
      binding_id = ->(op : ML::Metal::ComputeGraph::Op, index : Int32) { op.buffers.find { |b| b.index == index }.not_nil!.buffer_id }
      raise "Queue status binding mismatch" unless binding_id.call(clear_op, 10) == binding_id.call(build_op, 9)
      [direct, dense].each do |op|
        raise "Queue work binding mismatch" unless binding_id.call(op, 21) == binding_id.call(build_op, 7) &&
                                                   binding_id.call(op, 22) == binding_id.call(build_op, 8)
      end
    elsif queued
      [21, 22].each do |index|
        d = direct.buffers.find { |b| b.index == index }.not_nil!
        h = dense.buffers.find { |b| b.index == index }.not_nil!
        raise "Queue work binding mismatch" unless d.buffer_id == h.buffer_id
      end
    end
    [direct, dense].each do |op|
      stripes = op.values.find { |v| v.index == 16 }.not_nil!
      expected_stripes = simd_groups == 8 ? 9 : (simd_groups == 16 ? 17 : 8)
      raise "Unexpected hybrid stripes" unless IO::ByteFormat::LittleEndian.decode(UInt32, stripes.data) == expected_stripes
    end
    d, h = direct.dispatch.not_nil!, dense.dispatch.not_nil!
    raise "Unexpected hybrid direct dispatch" unless d.tg_size[0] == lanes && d.grid[0] == count && direct.tg_memory == 0
    multiplier = Math.max(simd_groups, 1)
    raise "Unexpected hybrid dense dispatch" unless h.tg_size[0] == (simd_groups > 0 ? 32 : 128) && h.grid[0] == (count + 15)//16 * multiplier && dense.tg_memory == (simd_groups > 0 ? 0 : 2048)
    if adaptive
      raise "Missing adaptive width binding" unless dense.buffers.any? { |b| b.index == 23 }
    end
    strategy = if adaptive
                 13
               else
                 case simd_groups
                 when  1 then 8
                 when  2 then 9
                 when  4 then 10
                 when  8 then 11
                 when 16 then 12
                 else         queued ? 7 : 6
                 end
               end
    {threads: h.tg_size[0], groups: h.grid[0], scratch: dense.tg_memory, strategy: strategy,
     direct_threads: d.tg_size[0], direct_groups: d.grid[0], direct_scratch: direct.tg_memory}
  end

  def symmetric_launch(first, last, stripes)
    names = @ops.map(&.pipeline.name)
    raise "Unexpected symmetric clear" unless names.count("tc_symmetric_clear") == (first ? 1 : 0)
    raise "Unexpected symmetric finish" unless names.count("tc_symmetric_finish") == (last ? 1 : 0)
    raise "Unexpected symmetric batches" unless names.count("tc_symmetric") == 1
    raise "Missing final reduction" if last && names.last != "tc_symmetric_finish"
    op = @ops[last ? -2 : -1]
    value = op.values.find { |v| v.index == 16 }.not_nil!
    raise "Unexpected stripe count" unless op.pipeline.name == "tc_symmetric" &&
                                           IO::ByteFormat::LittleEndian.decode(UInt32, value.data) == stripes
    dispatch = op.dispatch.not_nil!
    {threads: dispatch.tg_size[0], groups: dispatch.grid[0], scratch: op.tg_memory, strategy: 5_u32}
  end

  def packed_near_launch
    op = @ops.last
    raise "Unexpected final kernel" unless op.pipeline.name == "tc_mutual_packed"
    dispatch = op.dispatch.not_nil!
    strategy = op.values.find { |v| v.index == 16 }.not_nil!
    {threads: dispatch.tg_size[0], groups: dispatch.grid[0], scratch: op.tg_memory,
     strategy: IO::ByteFormat::LittleEndian.decode(UInt32, strategy.data)}
  end
end

# Untimed: inspect the actual lists retained by the last resident window.
# No replay of forces. Read only populated TCNode/TCLocal entries, then
# cross-check the raw word offsets against the solver's own site counters.
class ML::Physics::TreeCoulomb
  # Shared device counters are read only after the previous command has finished.
  def profile_queue
    q = @buffers[:queue_stats].contents.as(UInt32*)
    {builds: q[0], hits: q[1], used_entries: q[2], directed_spans: q[3],
     dense_tiles: q[4], fallback_dense_leaves: q[5], queued_dense_leaves: q[6]}
  end

  def profile_symmetry
    t = @buffers[:tallies].contents.as(UInt32*)
    {owned_pairs:    @n.times.sum(0_u64) { |i| t[4*i].to_u64 },
     incoming_pairs: @n.times.sum(0_u64) { |i| t[4*i + 1].to_u64 }}
  end

  # Reconstruct active SIMD widths from the original near ranges, not queue heads.
  def profile_adaptive_groups
    copies = {} of Symbol => ML::MetalBuffer
    begin
      [:nodes, :fields, :near].each do |key|
        copies[key] = ML::MetalBuffer.new(@buffers[key].size, ML::StorageMode::Shared)
      end
      ML::Metal::Dispatch.execute_blit do |enc|
        copies.each { |k, dst| enc.copy_buffer(@buffers[k], 0, dst, 0, dst.size.to_i32) }
      end
      nodes = copies[:nodes].contents.as(UInt32*)
      fields = copies[:fields].contents.as(UInt32*)
      ranges = copies[:near].contents.as(UInt32*)
      flags = @buffers[:adaptive_widths].contents.as(UInt32*)
      length = 1 << (3*@depth)
      first = (length - 1)//7
      prefix = Array.new(@n + 1, 0)
      cursor = 0
      length.times do |key|
        leaf = first + key
        lo, hi = nodes[16*leaf + 7].to_i, nodes[16*leaf + 11].to_i
        raise "Invalid adaptive partition" unless lo == cursor && lo <= hi <= @n
        (lo...hi).each { |rank| prefix[rank + 1] = prefix[rank] + ((16..32).includes?(hi - lo) && rank == lo ? 1 : 0) }
        cursor = hi
      end
      raise "Incomplete adaptive partition" unless cursor == @n
      histogram = Array.new(16, 0)
      length.times do |key|
        leaf = first + key
        lo, hi = nodes[16*leaf + 7].to_i, nodes[16*leaf + 11].to_i
        next unless (16..32).includes?(hi - lo)
        nr = fields[24*leaf + 22].to_i
        raise "Adaptive validation requires cached near ranges" if nr > near_capacity
        sources = 0
        nr.times do |r|
          at = 2*(Math.min(key, lo)*near_capacity + r)
          a, b = ranges[at].to_i, ranges[at + 1].to_i
          raise "Invalid adaptive span" unless 0 <= a < b <= @n
          sources += prefix[b] - prefix[a]
        end
        width = Math.min(16, (sources + 31)//32)
        raise "Invalid adaptive width" unless width > 0
        16.times do |part|
          raise "Adaptive part mismatch" unless flags[lo + part] == (part < width ? 1 : 0)
        end
        histogram[width - 1] += 1
      end
      raise "Adaptive histogram mismatch" unless histogram.sum == profile_queue[:queued_dense_leaves]
      histogram
    ensure
      copies.each_value(&.release)
    end
  end

  def profile_grouping(index_active = false)
    lanes = pipeline("mutual_packed").thread_execution_width
    @graphs.map_with_index do |graph, i|
      graph.verify_crossing_lookup(index_active, i.zero?)
      count = Math.min(TARGET_BATCH, @n - i*TARGET_BATCH)
      if @near_mode.in?(:hybrid, :queued, :queued_simd, :queued_simd2, :queued_simd4, :queued_simd8, :queued_simd16, :queued_adaptive)
        simd_groups = case @near_mode
                      when :queued_simd     then 1
                      when :queued_simd2    then 2
                      when :queued_simd4    then 4
                      when :queued_simd8    then 8
                      when :queued_simd16   then 16
                      when :queued_adaptive then 16
                      else                       0
                      end
        next graph.hybrid_launch(i.zero?, i == @graphs.size - 1, count, lanes, @near_mode != :hybrid, simd_groups, @near_mode == :queued_adaptive)
      end
      if @near_mode == :symmetric
        launch = graph.symmetric_launch(i.zero?, i == @graphs.size - 1, STRIPES)
        raise "Unexpected symmetric grid" unless launch[:groups] == count && launch[:threads] == lanes && launch[:scratch].zero?
        next launch
      end
      launch = graph.packed_near_launch
      raise "Unexpected group grid" unless launch[:groups] == (count + @group_targets - 1)//@group_targets
      raise "Unexpected group size" unless launch[:threads] == @group_targets * lanes
      raise "Unexpected scratch" unless launch[:scratch] == 16 * launch[:threads]
      raise "Unexpected dispatch strategy" unless launch[:strategy] == GROUPED_MODES[@near_mode]
      launch
    end.first
  end

  # Independent CPU reconstruction from the final leaf partition and near
  # ranges. Counts include excluded pairs, just as the resident work counters do.
  def profile_hybrid(direct_pairs : Int64)
    copies = {} of Symbol => ML::MetalBuffer
    begin
      [:nodes, :fields, :near].each do |key|
        copies[key] = ML::MetalBuffer.new(@buffers[key].size, ML::StorageMode::Shared)
      end
      ML::Metal::Dispatch.execute_blit do |enc|
        copies.each { |k, dst| enc.copy_buffer(@buffers[k], 0, dst, 0, dst.size.to_i32) }
      end
      nodes = copies[:nodes].contents.as(UInt32*)
      fields = copies[:fields].contents.as(UInt32*)
      ranges = copies[:near].contents.as(UInt32*)
      length = 1 << (3*@depth)
      first = (length - 1)//7
      prefix = Array.new(@n + 1, 0)
      cursor = 0
      length.times do |key|
        leaf = first + key
        lo, hi = nodes[16*leaf + 7].to_i, nodes[16*leaf + 11].to_i
        raise "Invalid hybrid leaf partition" unless lo == cursor && lo <= hi <= @n
        eligible = (16..32).includes?(hi - lo)
        (lo...hi).each { |rank| prefix[rank + 1] = prefix[rank] + (eligible ? 1 : 0) }
        cursor = hi
      end
      raise "Incomplete hybrid partition" unless cursor == @n
      dense = 0_i64
      dense_by_rank = Array.new(@n, 0_u32) if @near_mode.in?(:queued_simd, :queued_simd2, :queued_simd4, :queued_simd8, :queued_simd16, :queued_adaptive)
      length.times do |key|
        leaf = first + key
        lo, hi = nodes[16*leaf + 7].to_i, nodes[16*leaf + 11].to_i
        next if lo == hi
        nr = fields[24*leaf + 22].to_i
        raise "Hybrid validation requires cached near ranges" if nr > near_capacity
        next unless (16..32).includes?(hi - lo)
        sources = 0_i64
        self_seen = false
        nr.times do |r|
          at = 2*(Math.min(key, lo)*near_capacity + r)
          a, b = ranges[at].to_i, ranges[at + 1].to_i
          raise "Invalid hybrid span" unless 0 <= a < b <= @n
          sources += prefix[b] - prefix[a]
          self_seen ||= a <= lo && hi <= b
        end
        raise "Missing hybrid self leaf" unless self_seen
        dense += (hi - lo).to_i64 * (sources - 1)
        if expected = dense_by_rank
          (lo...hi).each { |rank| expected[rank] = (sources - 1).to_u32 }
        end
      end
      sparse = direct_pairs - dense
      t = @buffers[:tallies].contents.as(UInt32*)
      owned = @n.times.sum(0_u64) { |i| t[4*i].to_u64 }
      incoming = @n.times.sum(0_u64) { |i| t[4*i + 1].to_u64 }
      errors = @n.times.count { |i| t[4*i + 2] != 0 }
      directed = @n.times.sum(0_u64) { |i| t[4*i + 3].to_u64 }
      directed_dense = @near_mode.in?(:queued_simd, :queued_simd2, :queued_simd4, :queued_simd8, :queued_simd16, :queued_adaptive)
      if expected = dense_by_rank
        raise "Directed dense per-rank mismatch" unless @n.times.all? { |i| t[4*i] == expected[i] && t[4*i + 1] == 0 }
      end
      raise "Hybrid ownership mismatch" unless dense > 0 && dense.even? && sparse > 0 &&
                                               owned == (directed_dense ? dense : dense//2) &&
                                               incoming == (directed_dense ? 0 : dense//2) && directed == sparse && errors.zero?
      {dense_owned_pairs: owned, dense_incoming_pairs: incoming, sparse_directed_pairs: directed,
       errors: errors, expected_dense_directed_pairs: dense, expected_sparse_directed_pairs: sparse}
    ensure
      copies.each_value(&.release)
    end
  end

  def profile_work(replayed : Int64)
    copies = {} of Symbol => ML::MetalBuffer
    begin
      [:nodes, :fields, :near, :ids].each do |key|
        copies[key] = ML::MetalBuffer.new(@buffers[key].size, ML::StorageMode::Shared)
      end
      ML::Metal::Dispatch.execute_blit do |enc|
        copies.each { |k, dst| enc.copy_buffer(@buffers[k], 0, dst, 0, dst.size.to_i32) }
      end
      nodes = copies[:nodes].contents.as(UInt32*).to_slice(copies[:nodes].size.to_i // 4)
      fields = copies[:fields].contents.as(UInt32*).to_slice(copies[:fields].size.to_i // 4)
      ranges = copies[:near].contents.as(UInt32*).to_slice(copies[:near].size.to_i // 4)
      ids = copies[:ids].contents.as(UInt32*).to_slice(@n)
      offsets = @buffers[:offsets].contents.as(UInt32*)
      overrides = @buffers[:exceptions].contents.as(UInt32*)
      counts = @buffers[:counts].contents.as(UInt32*).to_slice(4*@n)
      lanes = pipeline(@near_mode == :baseline ? "mutual" : "mutual_packed").thread_execution_width
      # Eligible target-source slots, including self before the rank check.
      # TARGET_BATCH is aligned to whole groups. This is not a DRAM counter.
      group = SHARED_TARGETS
      tile = group * lanes
      eligible = 0_i64
      short_ranges = short_sources = visits = batches = 0_i64
      fusion_targets = fusion_slots = 0_i64
      pairs = Array.new(@graphs.size, 0_i64)
      slots = Array.new(@graphs.size, 0_i64)
      weighted = overflow = range_count = 0_i64
      max_ranges = 0
      levels = (2..@depth).map do |level|
        occupied = cursor = 0
        translations = 0_i64
        length = 1 << (3*level)
        length.times do |key|
          idx = (length - 1)//7 + key
          lo, hi = nodes[16*idx + 7].to_i, nodes[16*idx + 11].to_i
          raise "Invalid Morton partition" unless cursor == lo && lo <= hi <= @n
          cursor = hi
          next if lo == hi
          occupied += 1
          cells = fields[24*idx + 20].to_i64
          translations += cells
          weighted += cells * (hi - lo)
          next unless level == @depth
          nr = fields[24*idx + 22].to_i
          max_ranges = Math.max(max_ranges, nr)
          sources = padded = staged = 0
          if nr > near_capacity
            overflow += hi - lo
          else
            range_count += nr
            visits += (hi - lo).to_i64 * nr
            batches += (hi - lo).to_i64 * ((nr + lanes - 1)//lanes)
            nr.times do |r|
              at = 2*(Math.min(key, lo)*near_capacity + r)
              a, b = ranges[at].to_i, ranges[at + 1].to_i
              raise "Invalid near span" unless 0 <= a < b <= @n
              sources += b - a
              if b - a <= lanes
                short_ranges += 1
                short_sources += (hi - lo).to_i64 * (b - a)
              end
              padded += ((b - a + lanes - 1)//lanes)*lanes
              staged += (b - a)//tile * tile
            end
          end
          whole_groups = Math.max(0, hi//group - (lo + group - 1)//group)
          eligible += whole_groups.to_i64 * group * staged
          (lo...hi).each do |rank|
            id = ids[rank].to_i
            direct = counts[4*id].to_i64
            from_idx, until_idx = offsets[id].to_i, offsets[id + 1].to_i
            if nr <= near_capacity && until_idx - from_idx <= 4 &&
               (from_idx...until_idx).all? { |e| overrides[2*e + 1].unsafe_as(Float32).zero? }
              fusion_targets += 1
              fusion_slots += ((sources + lanes - 1)//lanes)*lanes
            else
              fusion_slots += padded
            end
            raise "Near list/count mismatch" if nr <= near_capacity && sources != direct + 1
            pairs[rank//TARGET_BATCH] += direct
            slots[rank//TARGET_BATCH] += padded
          end
        end
        raise "Incomplete partition" unless cursor == @n
        {level: level, occupied: occupied, translations: translations}
      end
      measured = read_result(nil)
      raise "Work counters disagree" unless levels.sum(&.[:occupied]) == replayed &&
                                            weighted == measured.accepted_cells && pairs.sum == measured.direct_interactions &&
                                            measured.represented_interactions == @n.to_i64 * (@n - 1)
      {levels: levels, lanes: lanes, max_ranges: max_ranges, near_capacity: near_capacity,
       cached_ranges: range_count, near_rewalk_sites: overflow, direct_pairs: pairs,
       padded_slots: overflow.zero? ? slots : nil, weighted_cells: weighted,
       short_ranges: short_ranges, short_source_slots: short_sources, range_visits: visits, simd_batches: batches,
       fusion_eligible_targets: fusion_targets, fused_slots: overflow.zero? ? fusion_slots : nil,
       represented: measured.represented_interactions, group_targets: group, tile_sources: tile,
       eligible_source_slots: eligible, source_slots: pairs.sum + @n}
    ensure
      copies.each_value(&.release)
    end
  end
end

def relative_l2(a, b)
  num = den = 0.0
  a.each_index do |i|
    num += (a[i].to_f64 - b[i].to_f64)**2
    den += b[i].to_f64**2
  end
  Math.sqrt(num / den)
end

def compare_frames(a, b)
  a.zip(b).map do |f, g|
    raise "Different replay counts" unless f.replayed_cells == g.replayed_cells
    {x: relative_l2(f.positions, g.positions), v: relative_l2(f.velocities, g.velocities),
     force: relative_l2(f.forces, g.forces), energy: (f.energy - g.energy).abs / g.energy.abs}
  end
end
