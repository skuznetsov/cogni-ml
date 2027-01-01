module ML::Dory2::Metal
  record K6SignedSwap, visit : Int32, left : Int32, right : Int32

  # Proposes a small, deterministic set of reciprocal page swaps between the
  # paired early and late maps, then scores their signed top-two-gap effects.
  module K6SignedPlan
    private PAGE_ZERO_ENTRIES = 8
    private MAX_SWAPS         = 4
    private MODES             = {4_u8, 6_u8, 16_u8}
    private MODE_PAIRS        = { {4_u8, 6_u8}, {4_u8, 16_u8}, {6_u8, 16_u8} }

    def self.swaps(early : Array(Array(UInt8)), late : Array(Array(UInt8))) : Array(K6SignedSwap)
      validate_map_pair!(early, late)

      by_visit = Array(Array(K6SignedSwap)).new(early.size) do |visit|
        visit_swaps(visit.to_i32, early[visit], late[visit])
      end

      selected = [] of K6SignedSwap
      round = 0
      order = visit_order(early.size)
      loop do
        progressed = false
        order.each do |visit|
          next unless swap = by_visit[visit][round]?
          selected << swap
          return selected if selected.size == MAX_SWAPS
          progressed = true
        end
        break unless progressed
        round += 1
      end
      selected
    end

    def self.apply(early : Array(Array(UInt8)), swaps : Array(K6SignedSwap), mask : Int32) : Array(Array(UInt8))
      validate_map!(early)
      validate_swaps!(early, swaps)
      max_mask = (1 << swaps.size) - 1
      raise ArgumentError.new("Invalid Dory2 signed swap mask") unless mask >= 0 && mask <= max_mask

      result = early.map(&.dup)
      swaps.each_with_index do |swap, index|
        next if (mask & (1 << index)) == 0
        result[swap.visit][swap.left], result[swap.visit][swap.right] =
          result[swap.visit][swap.right], result[swap.visit][swap.left]
      end
      result
    end

    # Predicts a combined intervention by summing each measured singleton's
    # signed gap delta from the seed. A proposal is returned only for a strict
    # improvement over the seed; ties prefer fewer swaps, then the lower mask.
    def self.proposal(dense : Array(Float64), seed : Array(Float64), singles : Array(Array(Float64))) : Int32
      validate_vectors!(dense, seed, singles)

      best_mask = 0
      best_error = error(dense, seed)
      (1...(1 << singles.size)).each do |mask|
        predicted = seed.dup
        singles.each_with_index do |single, index|
          next if (mask & (1 << index)) == 0
          3.times { |gap| predicted[gap] += single[gap] - seed[gap] }
        end
        candidate_error = error(dense, predicted)
        if better?(candidate_error, mask, best_error, best_mask)
          best_error = candidate_error
          best_mask = mask
        end
      end
      best_error < error(dense, seed) ? best_mask : 0
    end

    # Chooses from measured outcomes. The additive prediction only nominates
    # a multi-swap candidate; true measured gaps decide whether it wins.
    def self.winner(dense : Array(Float64), seed : Array(Float64), singles : Array(Array(Float64)),
                    proposal : Int32, combined : Array(Float64)) : Int32
      validate_vectors!(dense, seed, singles)
      max_mask = (1 << singles.size) - 1
      unless proposal >= 0 && proposal <= max_mask
        raise ArgumentError.new("Invalid Dory2 signed proposal mask")
      end
      multi = proposal.popcount > 1
      if multi
        unless valid_vector?(combined)
          raise ArgumentError.new("Invalid Dory2 measured combined signed gaps")
        end
      elsif !combined.empty?
        raise ArgumentError.new("Unexpected Dory2 measured combined signed gaps")
      end

      best_mask = 0
      best_error = error(dense, seed)
      singles.each_with_index do |single, index|
        mask = 1 << index
        candidate_error = error(dense, single)
        if better?(candidate_error, mask, best_error, best_mask)
          best_error = candidate_error
          best_mask = mask
        end
      end
      if multi
        candidate_error = error(dense, combined)
        if better?(candidate_error, proposal, best_error, best_mask)
          best_mask = proposal
        end
      end
      best_mask
    end

    private def self.validate_map_pair!(early : Array(Array(UInt8)), late : Array(Array(UInt8))) : Nil
      validate_map!(early)
      validate_map!(late)
      raise ArgumentError.new("Invalid Dory2 paired signed page maps") unless early.size == late.size
      early.each_with_index do |row, visit|
        other = late[visit]
        unless row.size == other.size && same_counts?(row, other)
          raise ArgumentError.new("Invalid Dory2 paired signed page maps")
        end
      end
    end

    private def self.validate_map!(maps : Array(Array(UInt8))) : Nil
      unless !maps.empty? && maps.all? { |row| row.size >= PAGE_ZERO_ENTRIES && row.all? { |mode| mode.in?(MODES) } }
        raise ArgumentError.new("Invalid Dory2 signed page map")
      end
      width = maps.first.size
      raise ArgumentError.new("Invalid Dory2 signed page map shape") unless maps.all? { |row| row.size == width }
    end

    private def self.same_counts?(left : Array(UInt8), right : Array(UInt8)) : Bool
      MODES.all? { |mode| left.count(mode) == right.count(mode) }
    end

    private def self.visit_swaps(visit : Int32, early : Array(UInt8), late : Array(UInt8)) : Array(K6SignedSwap)
      groups = Hash(Tuple(UInt8, UInt8), Array(Int32)).new do |hash, key|
        hash[key] = [] of Int32
      end
      (PAGE_ZERO_ENTRIES...early.size).each do |index|
        from = early[index]
        to = late[index]
        groups[{from, to}] << index.to_i32 unless from == to
      end

      candidates = [] of K6SignedSwap
      MODE_PAIRS.each do |left_mode, right_mode|
        lefts = groups[{left_mode, right_mode}]
        rights = groups[{right_mode, left_mode}]
        count = Math.min(Math.min(lefts.size, rights.size), MAX_SWAPS)
        count.times do |index|
          left = lefts[index]
          right = rights[index]
          if left < right
            candidates << K6SignedSwap.new(visit, left, right)
          else
            candidates << K6SignedSwap.new(visit, right, left)
          end
        end
      end
      candidates.sort_by! { |swap| {swap.left, swap.right} }
    end

    private def self.visit_order(visits : Int32) : Array(Int32)
      order = [] of Int32
      left = 0
      right = visits - 1
      while left <= right
        order << left
        order << right if right != left
        left += 1
        right -= 1
      end
      order
    end

    private def self.validate_swaps!(maps : Array(Array(UInt8)), swaps : Array(K6SignedSwap)) : Nil
      raise ArgumentError.new("Too many Dory2 signed page swaps") if swaps.size > MAX_SWAPS
      used = [] of Tuple(Int32, Int32)
      swaps.each do |swap|
        unless swap.visit.in?(0...maps.size) && swap.left >= PAGE_ZERO_ENTRIES &&
               swap.left < swap.right && swap.right < maps[swap.visit].size &&
               maps[swap.visit][swap.left] != maps[swap.visit][swap.right]
          raise ArgumentError.new("Invalid Dory2 signed page swap")
        end
        {swap.left, swap.right}.each do |page|
          key = {swap.visit, page}
          raise ArgumentError.new("Overlapping Dory2 signed page swaps") if used.includes?(key)
          used << key
        end
      end
    end

    private def self.validate_vectors!(dense : Array(Float64), seed : Array(Float64),
                                       singles : Array(Array(Float64))) : Nil
      unless valid_vector?(dense) && valid_vector?(seed) && singles.size <= MAX_SWAPS &&
             singles.all? { |single| valid_vector?(single) }
        raise ArgumentError.new("Invalid Dory2 signed gap vectors")
      end
    end

    private def self.valid_vector?(values : Array(Float64)) : Bool
      values.size == 3 && values.all?(&.finite?)
    end

    private def self.error(dense : Array(Float64), candidate : Array(Float64)) : Float64
      total = 0.0_f64
      3.times do |gap|
        residual = candidate[gap] - dense[gap]
        total += residual * residual
      end
      total
    end

    private def self.better?(candidate_error : Float64, candidate_mask : Int32,
                             best_error : Float64, best_mask : Int32) : Bool
      candidate_error < best_error ||
        (candidate_error == best_error &&
          (candidate_mask.popcount < best_mask.popcount ||
            (candidate_mask.popcount == best_mask.popcount && candidate_mask < best_mask)))
    end
  end
end
