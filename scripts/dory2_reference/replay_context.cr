# Full-model long-context smoke test using the normal production session.
# Usage: replay_context MODEL.gguf CODE.ids [CONTEXT]
# CODE.ids contains comma-separated token IDs, cycled from position zero.
# This checks execution and reset behavior. It does not measure performance.
require "../../src/ml/models/dory2/metal/checkpoint"
require "../../src/ml/metal/process_lease"

private alias Dory = ML::Dory2::Metal
private VOCAB             = 131072
private PREFIX            =     32
private PROGRESS_INTERVAL =  16384
private APPEND_ROWS       =    256

private def input_ids(ids : Array(Int32), position : Int32, count : Int32) : Array(Int32)
  Array(Int32).new(count) { |i| ids[(position + i) % ids.size] }
end

# The strict GPU argmax chooses the lowest ID on a tie.
private def checked_logits(session : Dory::Session, token : Int32, position : Int32) : Array(Float32)
  raise "Position mismatch: #{session.position} != #{position}" unless session.position == position
  row = session.logits
  raise "Logits width at #{position}: #{row.size}" unless row.size == VOCAB
  best = 0
  row.each_with_index do |value, i|
    raise "Nonfinite logit at position #{position}, token #{i}" unless value.finite?
    best = i if value > row[best]
  end
  raise "Argmax mismatch at #{position}: GPU #{token}, CPU #{best}" unless token == best
  row
end

private def identical?(a : Array(Float32), b : Array(Float32)) : Bool
  a.size == b.size &&
    Slice.new(a.to_unsafe, a.size).to_unsafe_bytes == Slice.new(b.to_unsafe, b.size).to_unsafe_bytes
end

# Compare the full vocabulary after a flash tile and 32 independent decode
# steps. Both paths see the same saved GDP and FP16 KV prefix.
private def check_tile(session : Dory::CheckpointSession, ids : Array(Int32)) : {Int32, Bool}
  finish = session.position + PREFIX
  tail = input_ids(ids, session.position, PREFIX)
  session.save_checkpoint
  batch = session.append(tail)
  actual = checked_logits(session, batch, finish)
  session.restore_checkpoint
  sleep 65.milliseconds
  scalar = session.append(tail, 1)
  reference = checked_logits(session, scalar, finish)
  worst = delta_sq = ref_sq = 0.0
  actual.each_with_index do |x, i|
    y = reference[i].to_f64
    delta = x.to_f64 - y
    worst = Math.max(worst, delta.abs)
    delta_sq += delta * delta
    ref_sq += y * y
  end
  relative = Math.sqrt(delta_sq / ref_sq)
  puts "tile position=#{finish} rows=#{PREFIX} batch=#{batch} scalar=#{scalar} max_abs=#{worst} relative_l2=#{relative}"
  {scalar, batch == scalar && worst <= 0.02 && relative <= 0.0005}
end

private def replay(session : Dory::CheckpointSession, ids : Array(Int32), context : Int32) : Nil
  session.reset
  raise "Initial reset did not clear position" unless session.position == 0
  token = session.append(input_ids(ids, 0, PREFIX))
  initial = checked_logits(session, token, PREFIX)
  puts "initial position=#{PREFIX} token=#{token} finite=true argmax=true"

  # Exercise the default production chunk scheduler on each append.
  # Reserve the last tile for paired prefill and decode. Yield between checks
  # on the display GPU. This replay has no timed throughput window.
  session.reset
  raise "Reset did not clear position before fill" unless session.position == 0
  next_report = PROGRESS_INTERVAL
  checks = [16384, 65536, 131072].select { |n| n <= context - PREFIX } << context
  passed = true
  while session.position < context
    start = session.position
    count = Math.min(APPEND_ROWS, checks.first - PREFIX - start)
    if count == 0
      token, valid = check_tile(session, ids)
      passed &&= valid
      checks.shift
    else
      token = session.append(input_ids(ids, start, count))
      checked_logits(session, token, start + count)
    end
    sleep 65.milliseconds
    if session.position >= next_report
      puts "fill position=#{session.position} token=#{token} finite=true argmax=true"
      next_report = (session.position // PROGRESS_INTERVAL + 1) * PROGRESS_INTERVAL
    end
  end

  last = checked_logits(session, token, context)
  puts "full position=#{context} token=#{token} finite=true argmax=true"

  begin
    session.append(input_ids(ids, context, 1))
    raise "Append beyond context unexpectedly succeeded"
  rescue ex : ArgumentError
    raise ex unless ex.message == "Dory2 context exceeded"
  end
  raise "Rejected append changed position" unless session.position == context
  raise "Rejected append changed logits" unless identical?(last, session.logits)
  puts "overflow rejected=true position_unchanged=true logits_unchanged=true"

  session.reset
  raise "Final reset did not clear position" unless session.position == 0
  token = session.append(input_ids(ids, 0, PREFIX))
  replayed = checked_logits(session, token, PREFIX)
  raise "Initial #{PREFIX}-token logits changed after reset" unless identical?(initial, replayed)
  session.reset
  raise "Cleanup reset did not clear position" unless session.position == 0
  puts "replay position=#{PREFIX} logits_bitwise_equal=true reset_position=0"
  raise "Long-context tile exceeded greedy or logit tolerances" unless passed
end

abort "Usage: replay_context MODEL.gguf CODE.ids [CONTEXT]" unless ARGV.size.in?(2..3)
begin
  context = ARGV.size == 3 ? (ARGV[2].to_i? || raise ArgumentError.new("Invalid context")) : Dory::Session::MAX_CONTEXT
  raise ArgumentError.new("Context must be in 4097..#{Dory::Session::MAX_CONTEXT}") unless context.in?(4097..Dory::Session::MAX_CONTEXT)
  ids = File.read(ARGV[1]).strip.split(',').map do |part|
    part.strip.to_i? || raise ArgumentError.new("Invalid token ID")
  end
  raise ArgumentError.new("Expected token IDs in 0...#{VOCAB}") if ids.empty? || !ids.all? { |id| id.in?(0...VOCAB) }

  STDOUT.sync = true
  lease = ML::Metal::ProcessLease.acquire
  begin
    weights = Dory::Weights.new(ARGV[0])
    begin
      raise "Expected Dory2 Q4_K_M weights" unless weights.inspector.quantized?
      session = Dory::CheckpointSession.new(weights, 2, context)
      begin
        raise "Expected normal production chunk size" unless session.default_chunk == Dory::Session::MAX_CHUNK
        puts "start context=#{context} loops=2 append_rows=#{APPEND_ROWS} chunk=#{session.default_chunk} ids=#{ids.size}"
        replay(session, ids, context)
      ensure
        session.close
      end
    ensure
      weights.close
    end
  ensure
    lease.close
  end
rescue ex
  STDERR.puts "replay_context: #{ex.message}"
  exit 1
end
