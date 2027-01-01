require "json"

module ML::Dory2::Metal
  # Compact, JSON-safe audit output from the signed page exchange probe.
  struct K6SignedChoice
    include JSON::Serializable

    getter inputs : Array(Int32)
    getter top : Array(Int32)
    getter runner : Array(Int32)
    getter dense : Array(Float64)
    getter seed : Array(Float64)
    getter singles : Array(Array(Float64))
    getter combined : Array(Float64)
    getter swaps : Array(Array(Int32))
    getter proposal : Int32
    getter winner : Int32

    def initialize(@inputs : Array(Int32), @top : Array(Int32), @runner : Array(Int32),
                   @dense : Array(Float64), @seed : Array(Float64), @singles : Array(Array(Float64)),
                   @combined : Array(Float64), @swaps : Array(Array(Int32)),
                   @proposal : Int32, @winner : Int32)
      mask_limit = 1 << @swaps.size
      measured = [0_i32]
      @swaps.size.times { |index| measured << (1_i32 << index) }
      measured << @proposal if @proposal.popcount > 1
      unless @inputs.size == 3 && @inputs.all? { |token| token.in?(0...131072) } &&
             @top.size == 3 && @top.all? { |token| token.in?(0...131072) } &&
             @runner.size == 3 && @runner.all? { |token| token.in?(0...131072) } &&
             (0...3).all? { |index| @top[index] != @runner[index] } &&
             @inputs[1] == @top[0] && @inputs[2] == @top[1] &&
             @dense.size == 3 && @seed.size == 3 && @dense.all?(&.finite?) && @seed.all?(&.finite?) &&
             @dense.all? { |margin| margin >= 0.0 } &&
             @swaps.size <= 4 && @singles.size == @swaps.size &&
             @singles.all? { |values| values.size == 3 && values.all?(&.finite?) } &&
             @swaps.all? { |swap| swap.size == 3 && swap[0].in?(0...9) && swap[1] > 7 && swap[1] < swap[2] } &&
             @proposal.in?(0...mask_limit) && @winner.in?(0...mask_limit) && measured.includes?(@winner) &&
             (((@proposal.popcount > 1) && @combined.size == 3 && @combined.all?(&.finite?)) ||
             ((@proposal.popcount <= 1) && @combined.empty?))
        raise ArgumentError.new("Invalid Dory2 K6 signed choice")
      end
    end
  end
end
