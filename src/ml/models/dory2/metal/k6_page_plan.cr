module ML::Dory2::Metal
  # Quotas are fixed before looking at scores. A short prefix uses the same
  # density as 256K with 1024 hot positions, including future decode capacity.
  struct K6PagePlan
    OUTPUT_POLICIES = {"k46-out", "k46-first", "k46-spread", "k46-first-spread"}
    POLICIES        = {"k46", "k46-control", "k6-guard", "k46-q", *OUTPUT_POLICIES}
    private HEADS_PER_PAGE  = 8
    # Also reserve 32 KiB for the one-byte-per-entry host audit copy.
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

    def self.first_policy?(policy : String) : Bool
      policy.in?("k46-first", "k46-first-spread")
    end

    def self.spread_policy?(policy : String) : Bool
      policy.in?("k46-spread", "k46-first-spread")
    end

    def control? : Bool
      @policy == "k46-control"
    end

    # The control is independent of activations and labels. Scores and the
    # resulting masks are local to each logical visit, including loop repeats.
    def select(slot : Int32, scores : Array(Tuple(Float32, Float32))?) : Array(UInt8)
      raise ArgumentError.new("Invalid Dory2 KV slot") unless slot.in?(0...9)
      order = Array.new(@entries) { |i| i }
      if control?
        order.shuffle!(Random.new(137_u64 + slot))
      else
        unless scores && scores.size == @entries && scores.all? { |pair| pair.all? { |x| x.finite? && x >= 0 } }
          raise ArgumentError.new("Invalid Dory2 page error scores")
        end
        order = ranked(order, scores)
      end
      modes = Array.new(@entries, 4_u8)
      @exact.times { |i| modes[order[i]] = 16_u8 }
      @six.times { |i| modes[order[i + @exact]] = 6_u8 }
      modes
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
