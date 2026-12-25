# Compare release builds with the same Q4_K_M weights, fixture and device.
# Stream full FP32 rows into one digest per fixture.
require "digest/sha256"
require "../../src/ml/models/dory2/metal/session"
require "../../src/ml/metal/process_lease"

private alias DoryMetal = ML::Dory2::Metal

private def replay(session : DoryMetal::Session, ids : Array(Int32), greedy_prefix : Int32?) : String
  digest = Digest::SHA256.new
  rows = 0
  # Preserve the short fixture's synthetic tail and its published digest.
  # Optionally cycle the fixture through a long prefix and feed back each
  # greedy prediction for 128 steps, without changing either default replay.
  lengths = ids.size == 3968 ? [3968] : [65, 95, 96, 127, 129, 193, 257, 769, 824, 1025, 2048, 3968]
  lengths = [greedy_prefix] if greedy_prefix
  lengths.each do |n|
    session.reset
    prompt = if greedy_prefix
               Array(Int32).new(n) { |i| ids[i % ids.size] }
             elsif n <= ids.size
               ids.first(n)
             else
               Array(Int32).new(n) { |i| (5743 * i + 97 + 41 * (i // 29)) % 131072 }
             end
    token = session.append(prompt)
    steps = greedy_prefix || n == ids.size ? 128 : 8
    (0..steps).each do |step|
      token = session.append([greedy_prefix ? token : ids[step - 1]]) if step > 0
      row = session.logits
      unless row.size == 131072 && row.all?(&.finite?)
        raise "Invalid logits at length #{n}, continuation step #{step}"
      end
      digest.update(Slice.new(row.to_unsafe, row.size).to_unsafe_bytes)
      rows += 1
    end
  end
  puts "loops=2 rows=#{rows} logits=#{rows * 131072}"
  digest.hexfinal
end

abort "Usage: replay_logits MODEL.gguf CODE.ids [EXPECTED_SHA256 [CONTEXT [GREEDY_PREFIX]]]" unless ARGV.size.in?(2..5)
context = ARGV[3]?.try(&.to_i) || 4096
abort "Invalid replay capacity" unless context.in?(4096..DoryMetal::Session::MAX_CONTEXT)
greedy_prefix = ARGV[4]?.try(&.to_i)
abort "Invalid greedy prefix" if greedy_prefix && !greedy_prefix.in?(1..(context - 128))
ids = File.read(ARGV[1]).strip.split(',').map(&.strip.to_i)
abort "Expected 2048 or 3968 Dory2 token IDs" unless ids.size.in?(2048, 3968) && ids.all? { |id| id.in?(0...131072) }

lease = ML::Metal::ProcessLease.acquire
begin
  weights = DoryMetal::Weights.new(ARGV[0])
  begin
    raise "Expected Dory2 Q4_K_M weights" unless weights.inspector.quantized?
    session = DoryMetal::Session.new(weights, 2, context)
    begin
      actual = replay(session, ids, greedy_prefix)
      puts "sha256=#{actual}"
      raise "Logit digest mismatch" if ARGV.size >= 3 && ARGV[2] != actual
    ensure
      session.close
    end
  ensure
    weights.close
  end
ensure
  lease.close
end
