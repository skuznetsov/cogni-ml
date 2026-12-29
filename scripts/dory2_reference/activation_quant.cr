require "json"

# Offline calibration uses the diagonal of X^T X for the actual inputs to a
# projection. Repeated logical visits contribute to the same physical weights.
module Dory2Reference::ActivationQuant
  extend self

  class Moments
    include JSON::Serializable
    getter count = 0
    getter energy : Array(Float64)

    def initialize(width : Int32)
      raise ArgumentError.new("Invalid activation width") unless width > 0
      @energy = Array.new(width, 0.0)
    end

    def add(row : Array(Float32)) : Nil
      unless row.size == @energy.size && row.all?(&.finite?)
        raise ArgumentError.new("Invalid activation row")
      end
      row.each_with_index { |v, i| @energy[i] += v.to_f64 ** 2 }
      @count += 1
    end

    # Blend in a uniform diagonal to keep rarely observed channels alive.
    def importance(damping : Float64) : Array(Float32)
      unless @count > 0 && !@energy.empty? && @energy.all? { |v| v.finite? && v >= 0 } && damping.in?(0.0..1.0)
        raise ArgumentError.new("Invalid second moments or damping")
      end
      mean = @energy.sum / @energy.size
      raise ArgumentError.new("Overflow in second moments") unless mean.finite?
      return Array.new(@energy.size, 1_f32) if mean == 0
      @energy.map { |v| Math.max(1e-8, damping + (1.0 - damping) * (v / mean)).to_f32 }
    end
  end

  private alias Prompt = NamedTuple(name: String, digest: String, rows: Int32,
    first_row_source: String, teacher_sha256: String, result_norm_sha256: String)
  private alias Capture = NamedTuple(source_gguf_sha256: String, prompts: Array(Prompt),
    stats: Hash(String, Moments), visit_stats: Hash(String, Array(Moments)))

  # Legacy collectors emit just a map. The teacher-forced collector also
  # records the exact checkpoint and each logical visit before pooling.
  def read_moments(json : String, &source_digest : -> String) : Hash(String, Moments)
    unless JSON.parse(json).as_h.has_key?("stats")
      return Hash(String, Moments).from_json(json)
    end
    capture = Capture.from_json(json)
    raise ArgumentError.new("Calibration source mismatch") unless capture[:source_gguf_sha256] == source_digest.call
    prompts = capture[:prompts]
    unless prompts.size > 0 && prompts.uniq(&.[:digest]).size == prompts.size && prompts.uniq(&.[:name]).size == prompts.size
      raise ArgumentError.new("Missing or duplicate calibration prompt")
    end
    rows = prompts.sum(0_i64) do |p|
      unless p[:rows].in?(1..64) && p[:first_row_source] == "last_prompt_token" && !p[:name].empty? &&
             {p[:digest], p[:teacher_sha256], p[:result_norm_sha256]}.all? { |v| v.matches?(/\A[0-9a-f]{64}\z/) }
        raise ArgumentError.new("Invalid calibration prompt")
      end
      p[:rows].to_i64
    end
    stats, visits = capture[:stats], capture[:visit_stats]
    unless stats["output"]?.try(&.count) == rows && !visits.empty? && visits.keys.sort == (stats.keys - ["output"]).sort
      raise ArgumentError.new("Incomplete calibration visit inventory")
    end
    visits.each do |key, parts|
      pooled = stats[key]
      unless parts.size.in?(1..2) && pooled.count == rows * parts.size &&
             parts.all? { |part| part.count == rows && part.energy.size == pooled.energy.size }
        raise ArgumentError.new("Invalid calibration visit count or width for #{key}")
      end
      pooled.energy.each_with_index do |energy, i|
        total = parts.sum(0.0) { |part| part.energy[i] }
        # The pooled sum interleaves both visits. Allow Float64 summation noise.
        unless energy.finite? && total.finite? && parts.all? { |part| part.energy[i] >= 0 } &&
               (energy - total).abs <= 1e-10 * total
          raise ArgumentError.new("Inconsistent calibration energy for #{key}")
        end
      end
    end
    stats
  end

  # Both models see the same tokens at every step. A teacher argmax is a
  # comparison target, not a language-modeling label from a held-out corpus.
  class Comparison
    getter rows = 0
    getter retained = 0
    @kl = 0.0
    @squared = 0.0

    def add(reference : Array(Float32), target : Int32, candidate : Array(Float32), predicted : Int32) : Nil
      n = reference.size
      unless n == candidate.size && target.in?(0...n) && predicted.in?(0...n) &&
             reference.all?(&.finite?) && candidate.all?(&.finite?) &&
             reference[target] == reference.max && candidate[predicted] == candidate.max
        raise ArgumentError.new("Invalid logit comparison")
      end
      a = reference[target].to_f64
      b = candidate[predicted].to_f64
      z_ref = Math.log(reference.sum(0.0) { |v| Math.exp(v.to_f64 - a) })
      z_candidate = Math.log(candidate.sum(0.0) { |v| Math.exp(v.to_f64 - b) })
      squared = divergence = 0.0
      reference.each_with_index do |v, i|
        log_p = v.to_f64 - a - z_ref
        log_q = candidate[i].to_f64 - b - z_candidate
        divergence += Math.exp(log_p) * (log_p - log_q)
        squared += (v.to_f64 - candidate[i]) ** 2
      end
      @kl += divergence
      @squared += squared / n
      @rows += 1
      @retained += 1 if target == predicted
    end

    def mean_kl : Float64
      raise ArgumentError.new("No compared rows") if @rows == 0
      @kl / @rows
    end

    def rms : Float64
      raise ArgumentError.new("No compared rows") if @rows == 0
      Math.sqrt(@squared / @rows)
    end
  end

  # Compare actual reconstructed codes, including rounded GGML metadata.
  # A strict comparison preserves the original bytes on a tie.
  def better?(target, incumbent, candidate, importance) : Bool
    n = target.size
    unless n > 0 && incumbent.size == n && candidate.size == n && importance.size == n
      raise ArgumentError.new("Mismatched reconstruction widths")
    end
    delta = 0.0
    n.times do |i|
      w = importance[i].to_f64
      raise ArgumentError.new("Invalid channel weight") unless w > 0
      x = target[i].to_f64
      delta += w * ((candidate[i].to_f64 - x) ** 2 - (incumbent[i].to_f64 - x) ** 2)
    end
    raise ArgumentError.new("Nonfinite reconstruction") unless delta.finite?
    delta < 0
  end
end
