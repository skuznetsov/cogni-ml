module ML::Dory2::Metal
  # CPU-only planner for one-page, fixed-quota K4-to-K6 interventions.
  module K6BudgetPagePlan
    def self.sweep(rows : Int32, baseline : Array(Array(UInt8)), scores : Array(Array(Tuple(Float32, Float32))), page : Int32) : NamedTuple(modes: Array(Array(UInt8)), swaps: Int32, target_four: Int32)
      pages = (rows + 63) // 64
      entries = pages * 8
      unless rows > 0 && baseline.size == 9 && scores.size == 9 && page.in?(0...pages)
        raise ArgumentError.new("Invalid Dory2 budget-page sweep shape")
      end

      modes = [] of Array(UInt8)
      swaps = 0
      target_four = 0
      first_target = page * 8
      last_target = first_target + 8

      baseline.each_with_index do |visit, slot|
        visit_scores = scores[slot]
        unless visit.size == entries && visit_scores.size == entries &&
               visit.all? { |mode| mode.in?(4_u8, 6_u8, 16_u8) } &&
               visit_scores.all? { |pair| pair[0].finite? && pair[1].finite? && pair[0] >= 0.0_f32 && pair[1] >= 0.0_f32 }
          raise ArgumentError.new("Invalid Dory2 budget-page visit")
        end

        changed = visit.dup
        target = (first_target...last_target).select { |index| visit[index] == 4_u8 }
        donors = (0...entries).reject { |index| index.in?(first_target...last_target) || visit[index] != 6_u8 }
        # Prefer target heads with the largest K4-to-K6 error reduction.
        target.sort_by! { |index| {-(visit_scores[index][0] - visit_scores[index][1]), index} }
        # Downgrade the outside K6 entries with the smallest lost reduction.
        donors.sort_by! { |index| {visit_scores[index][0] - visit_scores[index][1], index} }

        count = Math.min(target.size, donors.size)
        count.times do |offset|
          changed[target[offset]] = 6_u8
          changed[donors[offset]] = 4_u8
        end

        unless {4_u8, 6_u8, 16_u8}.all? { |mode| changed.count(mode) == visit.count(mode) } &&
               visit.each_with_index.all? { |mode, index| mode != 16_u8 || changed[index] == 16_u8 }
          raise "Dory2 budget-page sweep changed a quota or FP16 placement"
        end
        swaps += count
        target_four += (first_target...last_target).count { |index| changed[index] == 4_u8 }
        modes << changed
      end

      {modes: modes, swaps: swaps, target_four: target_four}
    end
  end
end
