require "json"
require "digest/sha256"
require "../../src/ml/models/dory2/metal/k6_session"

module Dory2Reference::SignedReplay
  private alias Dory = ML::Dory2::Metal

  # Evaluate on the same history even after the first free-generation fork.
  # The only inputs are the prompt and model. The signed selector runs in a
  # fresh session and never receives the dense continuation recorded here.
  def self.measure(weights : Dory::Weights, ids : Array(Int32), limit : Int32, eos : Bool)
    context = ids.size - 1 + limit
    prefix = ids[0, ids.size - 1]
    token = ids.last
    top = [] of Int32
    runner = [] of Int32
    dense = [] of Float64
    seed = Dory::K6Session.new(weights, 2, context)
    begin
      seed.capture_split_queries!(prefix.size, 1023)
      seed.append(prefix)
      seed.save_checkpoint
      limit.times do
        best = seed.append([token])
        row = seed.logits
        raise "Invalid dense replay" unless row.all?(&.finite?) && best == row.index(row.max)
        other = best == 0 ? 1 : 0
        row.each_with_index { |v, i| other = i if i != best && v > row[other] }
        top << best
        runner << other
        dense << row[best].to_f64 - row[other].to_f64
        break if eos && best.in?(2, 11)
        token = best
      end
      seed.restore_checkpoint
      seed.freeze_k6_pages!(1023, "k46-early")
      early = replay(seed, ids.last, top, runner)
    ensure
      seed.close
    end

    candidate = Dory::K6Session.new(weights, 2, context)
    begin
      candidate.capture_split_queries!(prefix.size, 1023)
      candidate.append(prefix)
      candidate.freeze_k6_signed!(1023, ids.last)
      signed = replay(candidate, ids.last, top, runner)
      choice = candidate.signed_choice || raise "Missing signed replay choice"
      {top: top, runner: runner, dense: dense, early: early, signed: signed, choice: choice}
    ensure
      candidate.close
    end
  end

  private def self.replay(session : Dory::K6Session, first : Int32, top : Array(Int32), runner : Array(Int32))
    predicted = [] of Int32
    gaps = top.map_with_index do |best, i|
      token = i == 0 ? first : top[i - 1]
      prediction = session.append([token])
      row = session.logits
      raise "Invalid packed replay" unless row.all?(&.finite?) && prediction == row.index(row.max)
      predicted << prediction
      row[best].to_f64 - row[runner[i]].to_f64
    end
    {map_sha256: Digest::SHA256.hexdigest(session.page_modes.to_json), predicted: predicted, gaps: gaps}
  end
end
