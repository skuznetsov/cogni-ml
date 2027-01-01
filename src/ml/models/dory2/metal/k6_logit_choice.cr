require "json"

module ML::Dory2::Metal
  # Margin comparison used to choose between the paired early and late K6 maps.
  struct K6LogitChoice
    include JSON::Serializable

    getter winner : String
    getter token : Int32
    getter top : Int32
    getter runner : Int32
    getter dense_margin : Float64
    getter early_margin : Float64
    getter late_margin : Float64

    def initialize(@token : Int32, @top : Int32, @runner : Int32,
                   @dense_margin : Float64, @early_margin : Float64, @late_margin : Float64)
      unless @token.in?(0...131072) && @top.in?(0...131072) && @runner.in?(0...131072) &&
             @top != @runner && {@dense_margin, @early_margin, @late_margin}.all?(&.finite?) &&
             @dense_margin >= 0.0
        raise ArgumentError.new("Invalid Dory2 K6 logit choice")
      end
      early_distortion = (@early_margin - @dense_margin).abs
      late_distortion = (@late_margin - @dense_margin).abs
      @winner = early_distortion < late_distortion ? "k46-early" : "k46-out"
    end
  end
end
