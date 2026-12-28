# Opt-in, two-pass queued inference on packed G32 weights. No drafting.
require "./g32_trial"
require "./gdp_v_trial"
require "../../src/ml/models/dory2/tokenizer"

private alias G32Metal = ML::Dory2::Metal

abort "Usage: g32_generate TRIAL_DIR MODE PROMPT.ids LIMIT [GDP_V_DIR]" unless ARGV.size.in?(4..5)
dir, mode, path = ARGV
limit = ARGV[3].to_i
abort "GDP V requires six" if ARGV[4]? && mode != "six"
unless mode == "base" || Dory2Reference::G32::TRIAL_MODES.includes?(mode)
  abort "Expected base or one of #{Dory2Reference::G32::TRIAL_MODES.join(", ")}"
end
prompt = File.read(path).strip.split(/[\s,]+/).map(&.to_i)
abort "Invalid prompt or limit" unless !prompt.empty? && prompt.all?(&.in?(0...131072)) &&
                                       limit.in?(1..(512 - prompt.size + 1))

lease = ML::Metal::ProcessLease.acquire
begin
  weights = G32Metal::Weights.new(ENV["DORY2_Q4_GGUF"])
  begin
    weights.install_trial(dir, mode) unless mode == "base"
    weights.install_gdp_v_trial(ARGV[4]) if ARGV[4]?
    session = G32Metal::QueuedSession.new(weights, 2, 512)
    begin
      first = session.append(prompt)
      ids = session.greedy(limit)
      raise "Incorrect queued position" unless ids.first == first && session.position == prompt.size + ids.size - 1
      # An early stop after the first ID can discard one already queued row.
      extra = ids.size > 1 && ids.size < limit ? 1 : 0
      weights.check_visits!(session.position + extra, prompt.size)
      STDERR.puts "mode=#{mode} generated_ids=#{ids.join(',')}"
      ids.pop if ids.last.in?(2, 11)
      puts ML::Dory2::Tokenizer.new(weights.inspector.gguf).decode(ids).scrub
    ensure
      session.close
    end
  ensure
    weights.close
  end
ensure
  lease.close
end
