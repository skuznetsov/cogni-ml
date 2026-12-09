module ML::GGUF::Qwen4::Mtp
  # Compare decode wall time per output, excluding the caller's output callback.
  class AutoPolicy
    private MIN_OUTPUTS   =   32
    private WINDOW_ROUNDS =    8
    private SLOW_WINDOWS  =    2
    private SLOW_MARGIN   = 1.05

    @greedy_per_output : Time::Span
    @elapsed = Time::Span.zero
    @rounds = 0
    @outputs = 0
    @slow_windows = 0

    def self.probe?(max_tokens : Int32) : Bool
      max_tokens >= MIN_OUTPUTS
    end

    def initialize(greedy_samples : Tuple(Time::Span, Time::Span, Time::Span))
      @greedy_per_output = greedy_samples.to_a.sort[1]
    end

    # Reports when the decoder should permanently finish this request in W1.
    def observe(elapsed : Time::Span, outputs : Int32) : Bool
      @elapsed += elapsed
      @outputs += outputs
      @rounds += 1
      return false if @rounds < WINDOW_ROUNDS

      @slow_windows = @elapsed > @greedy_per_output * @outputs * SLOW_MARGIN ? @slow_windows + 1 : 0
      @elapsed = Time::Span.zero
      @outputs = 0
      @rounds = 0
      @slow_windows >= SLOW_WINDOWS
    end
  end
end
