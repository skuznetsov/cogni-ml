require "../src/ml/physics/tree_coulomb"

# Untimed: inspect the actual lists retained by the last resident window.
# No replay of forces. Read only populated TCNode/TCLocal entries, then
# cross-check the raw word offsets against the solver's own site counters.
class ML::Physics::TreeCoulomb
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
      counts = @buffers[:counts].contents.as(UInt32*).to_slice(4*@n)
      lanes = pipeline(@near_mode == :baseline ? "mutual" : "mutual_packed").thread_execution_width
      # Eligible target-source slots, including self before the rank check.
      # TARGET_BATCH is aligned to whole groups. This is not a DRAM counter.
      group = SHARED_TARGETS
      tile = group * lanes
      eligible = 0_i64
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
            nr.times do |r|
              at = 2*(Math.min(key, lo)*near_capacity + r)
              a, b = ranges[at].to_i, ranges[at + 1].to_i
              raise "Invalid near span" unless 0 <= a < b <= @n
              sources += b - a
              padded += ((b - a + lanes - 1)//lanes)*lanes
              staged += (b - a)//tile * tile
            end
          end
          whole_groups = Math.max(0, hi//group - (lo + group - 1)//group)
          eligible += whole_groups.to_i64 * group * staged
          (lo...hi).each do |rank|
            direct = counts[4*ids[rank].to_i].to_i64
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
