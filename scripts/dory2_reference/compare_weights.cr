# Compare Q4_K_M variants at identical BF16 greedy prefixes. Load only one
# model at a time. Reference rows stay in RAM and expire with this process.
require "../../src/ml/models/dory2/metal/session"
require "../../src/ml/metal/process_lease"
require "./activation_quant"

private alias AQ = Dory2Reference::ActivationQuant
private alias Metal = ML::Dory2::Metal

private def with_session(path : String, context : Int32, quantized : Bool, &) : Nil
  weights = Metal::Weights.new(path)
  begin
    raise ArgumentError.new("Unexpected weight format") unless weights.inspector.quantized? == quantized
    session = Metal::Session.new(weights, 2, context)
    begin
      yield session
    ensure
      session.close
    end
  ensure
    weights.close
  end
end

abort "Usage: compare_weights BF16.gguf PROMPT.ids ROWS Q4_K_M.gguf [CANDIDATE.gguf ...]" if ARGV.size < 4
prompt = File.read(ARGV[1]).strip.split(/[\s,]+/).map(&.to_i)
rows = ARGV[2].to_i
unless rows.in?(1..1024) && prompt.size.in?(1..(Metal::Session::MAX_CONTEXT - rows + 1)) &&
       prompt.all?(&.in?(0...131072))
  abort "Expected a valid prompt and 1 to 1024 rows within the model context"
end

context = Math.max(512, prompt.size + rows - 1)
teacher = [] of {Int32, Array(Float32)}
lease = ML::Metal::ProcessLease.acquire
begin
  with_session(ARGV[0], context, false) do |session|
    rows.times do |i|
      token = session.append(i == 0 ? prompt : [teacher.last[0]])
      teacher << {token, session.logits}
      break if token.in?(2, 11)
    end
  end
  ARGV[3..].each_with_index do |path, i|
    score = AQ::Comparison.new
    with_session(path, context, true) do |session|
      teacher.each_with_index do |(token, logits), step|
        prediction = session.append(step == 0 ? prompt : [teacher[step - 1][0]])
        score.add(logits, token, session.logits, prediction)
      end
    end
    puts "model=#{i} rows=#{score.rows} retained=#{score.retained} mean_kl=#{score.mean_kl} rms=#{score.rms}"
  end
ensure
  lease.close
end
