module ML::Dory2::Metal
  # Quotas are fixed before looking at scores. A short prefix uses the same
  # density as 256K with 1024 hot positions, including future decode capacity.
  struct K6PagePlan
    OUTPUT_POLICIES = {"k46-out", "k46-first", "k46-spread", "k46-first-spread", "k46-tie", "k46-joint", "k46-split", "k46-early", "k46-logit", "k46-signed"}
    POLICIES        = {"k46", "k46-control", "k6-guard", "k46-q", *OUTPUT_POLICIES}
    private HEADS_PER_PAGE  = 8
    # Keep the original 32 KiB reserve for host tags and allocation overhead.
    private VISIT_BYTES       = (3_i64 << 30) // 9 // 16384 * 16384 - 32768
    private REFERENCE_COLD    = VISIT_BYTES - 1024 * 4096
    private REFERENCE_ENTRIES = (262144 - 1024) // 64 * 8

    getter entries : Int32
    getter exact : Int32
    getter six : Int32
    getter policy : String

    def initialize(rows : Int32, context : Int32, @policy : String)
      unless POLICIES.includes?(@policy) && 0 < rows < context <= 262144
        raise ArgumentError.new("Invalid Dory2 page policy or capacity")
      end
      @entries = (rows + 63) // 64 * 8
      # Keep a small exact rescue pool for large residual errors at six bits.
      @exact = @entries // 64
      if @policy == "k6-guard"
        # Diagnostic above budget, isolating the effect of exact rescue.
        @six = @entries - @exact
      else
        hot = (context - rows + 3).to_i64 // 4 * 16384
        limit = Math.min(VISIT_BYTES - hot, REFERENCE_COLD * @entries // REFERENCE_ENTRIES)
        extra = limit - @entries.to_i64 * 9732
        raise ArgumentError.new("Dense suffix exceeds the Dory2 page budget") if extra < 0
        @exact = Math.min(@exact, (extra // 23040).to_i32)
        @six = Math.min(@entries - @exact, ((extra - @exact * 23040) // 4096).to_i32)
      end
    end

    def bytes : Int64
      @entries.to_i64 * 9732 + @six * 4096 + @exact * 23040
    end

    def self.query_policy?(policy : String) : Bool
      policy == "k46-q" || output_policy?(policy)
    end

    def self.output_policy?(policy : String) : Bool
      OUTPUT_POLICIES.includes?(policy)
    end

    def self.tie_policy?(policy : String) : Bool
      policy == "k46-tie"
    end

    def self.joint_policy?(policy : String) : Bool
      policy == "k46-joint"
    end

    def self.split_policy?(policy : String) : Bool
      policy == "k46-split"
    end

    def self.paired_seed_policy?(policy : String) : Bool
      policy.in?("k46-early", "k46-logit", "k46-signed")
    end

    def self.first_policy?(policy : String) : Bool
      policy.in?("k46-first", "k46-first-spread")
    end

    def self.spread_policy?(policy : String) : Bool
      policy.in?("k46-spread", "k46-first-spread")
    end

    def control? : Bool
      @policy == "k46-control"
    end

    private alias Scores = Array(Tuple(Float32, Float32))
    private alias JointScores = Array(Tuple(Float32, Float32, Float32))
    private alias JointErrors = Array(Tuple(Float32, Float32))

    private def valid_scores?(scores : Scores) : Bool
      scores.size == @entries && scores.all? { |pair| pair.all? { |x| x.finite? && x >= 0 } }
    end

    # The control is independent of activations and labels. Scores and the
    # resulting masks are local to each logical visit, including loop repeats.
    def select(slot : Int32, scores : Scores?, early_scores : Scores? = nil) : Array(UInt8)
      raise ArgumentError.new("Invalid Dory2 KV slot") unless slot.in?(0...9)
      unless K6PagePlan.tie_policy?(@policy) == !early_scores.nil? && (!early_scores || valid_scores?(early_scores))
        raise ArgumentError.new("Invalid Dory2 early query scores for page policy")
      end
      order = Array.new(@entries) { |i| i }
      if control?
        order.shuffle!(Random.new(137_u64 + slot))
      else
        unless scores && valid_scores?(scores)
          raise ArgumentError.new("Invalid Dory2 page error scores")
        end
        order = ranked(order, scores)
      end
      modes = Array.new(@entries, 4_u8)
      @exact.times { |i| modes[order[i]] = 16_u8 }
      @six.times { |i| modes[order[i + @exact]] = 6_u8 }
      if scores && early_scores
        break_ties!(order, modes, scores, early_scores)
      end
      modes
    end

    # Propose a per-head reallocation from full-attention replacement errors.
    # Each score is the SSE for one mode with every other page held at seed.
    # Widen before subtraction to preserve small marginal differences between
    # large finite Float32 SSE values.
    def joint_proposal(seed : Array(UInt8), scores : JointScores) : Array(UInt8)
      unless valid_seed?(seed) && valid_joint_scores?(scores)
        raise ArgumentError.new("Invalid Dory2 joint page proposal input")
      end

      proposal = Array.new(@entries, 4_u8)
      HEADS_PER_PAGE.times do |head|
        indices = head_indices(head)
        exact_quota, six_quota, _ = head_quotas(seed, head)
        exact = indices.sort_by do |index|
          gain = scores[index][1].to_f64 - scores[index][2].to_f64
          {-gain, seed[index] == 16_u8 ? 0 : 1, index}
        end.first(exact_quota)
        exact.each do |index|
          proposal[index] = 16_u8
        end

        six = indices.reject { |index| proposal[index] == 16_u8 }.sort_by do |index|
          gain = scores[index][0].to_f64 - scores[index][1].to_f64
          {-gain, seed[index] == 6_u8 ? 0 : 1, index}
        end.first(six_quota)
        six.each { |index| proposal[index] = 6_u8 }
      end
      proposal
    end

    # Keep a proposed head only when the simultaneous map has lower measured
    # SSE for that head. Equal errors and regressions preserve its whole seed.
    def joint_accept(seed : Array(UInt8), proposal : Array(UInt8), errors : JointErrors) : Array(UInt8)
      unless valid_seed?(seed) && valid_joint_map?(proposal) && valid_joint_errors?(errors) &&
             (0...HEADS_PER_PAGE).all? { |head| head_quotas(seed, head) == head_quotas(proposal, head) }
        raise ArgumentError.new("Invalid Dory2 joint page acceptance input")
      end

      accepted = seed.dup
      HEADS_PER_PAGE.times do |head|
        next unless errors[head][1] < errors[head][0]
        head_indices(head).each { |index| accepted[index] = proposal[index] }
      end
      accepted
    end

    private def valid_joint_map?(modes : Array(UInt8)) : Bool
      modes.size == @entries && modes.all? { |mode| mode.in?(4_u8, 6_u8, 16_u8) }
    end

    private def valid_seed?(modes : Array(UInt8)) : Bool
      valid_joint_map?(modes) && modes.count(16_u8) == @exact && modes.count(6_u8) == @six
    end

    private def valid_joint_scores?(scores : JointScores) : Bool
      scores.size == @entries && scores.all? do |triple|
        triple.all? { |value| value.finite? && value >= 0_f32 }
      end
    end

    private def valid_joint_errors?(errors : JointErrors) : Bool
      errors.size == HEADS_PER_PAGE && errors.all? do |pair|
        pair.all? { |value| value.finite? && value >= 0_f32 }
      end
    end

    private def head_indices(head : Int32) : Array(Int32)
      Array.new(@entries // HEADS_PER_PAGE) { |page| head + page * HEADS_PER_PAGE }
    end

    private def head_quotas(modes : Array(UInt8), head : Int32) : Tuple(Int32, Int32, Int32)
      exact = 0
      six = 0
      four = 0
      head_indices(head).each do |index|
        case modes[index]
        when 16_u8 then exact += 1
        when  6_u8 then six += 1
        when  4_u8 then four += 1
        end
      end
      {exact, six, four}
    end

    # Pair the weakest winner with the strongest challenger, moving
    # outwards from each original cutoff. A relative test inside a sort
    # comparator would be non-transitive and could reorder confident pairs.
    private def break_ties!(order : Array(Int32), modes : Array(UInt8), last : Scores, early : Scores) : Nil
      six = order[@exact, @six]
      if @exact > 0
        by_residual = six.sort_by { |i| {-last[i][1], i} }
        Math.min(@exact, @six).times do |k|
          a, b = order[@exact - k - 1], by_residual[k]
          break unless close?(last[a][1], last[b][1])
          if early[b][1] > early[a][1]
            modes[a], modes[b] = 6_u8, 16_u8
          end
        end
      end

      # Only original K6 winners still at K6 may compete with original
      # K4 records. Neither side of an FP16 swap can move a second time.
      low = @exact + @six
      six.reverse_each do |a|
        next unless modes[a] == 6
        break if low >= @entries
        b = order[low]
        break unless close?(gain(last[a]), gain(last[b]))
        if gain(early[b]) > gain(early[a])
          modes[a], modes[b] = 4_u8, 6_u8
        end
        low += 1
      end
    end

    private def gain(errors : Tuple(Float32, Float32)) : Float32
      errors[0] - errors[1]
    end

    # The caller supplies a >= b. Widen the comparison to avoid overflow
    # and use a relative 5% limit even for negative marginal gains.
    private def close?(a : Float32, b : Float32) : Bool
      (a.to_f64 - b.to_f64) * 20.0 <= Math.max(a.abs, b.abs).to_f64
    end

    private def ranked(order : Array(Int32), scores : Array(Tuple(Float32, Float32))) : Array(Int32)
      # Entries 0..7 cover the first 64 positions for each KV head. On short
      # prefixes even eight FP16 entries can exceed the quota. Prioritize
      # these heads at each precision, retaining error order within a tier.
      first = K6PagePlan.first_policy?(@policy)
      order.sort_by! { |i| {first && i >= HEADS_PER_PAGE ? 1 : 0, -scores[i][1], i} }
      if @six < @entries - @exact
        rest = order[@exact..]
        rest.sort_by! { |i| {first && i >= HEADS_PER_PAGE ? 1 : 0, scores[i][1] - scores[i][0], i} }
        order = order.first(@exact) + rest
      end
      order
    end
  end
end
