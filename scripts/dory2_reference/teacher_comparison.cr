# Shared teacher-forced comparison for standalone diagnostic tools.
require "../../src/ml/models/dory2/metal/queued"
require "../../src/ml/metal/process_lease"
require "./activation_quant"
require "digest/sha256"

module Dory2Reference::DownComparison
  alias M = ML::Dory2::Metal
  alias AQ = Dory2Reference::ActivationQuant

  def self.run(modes : Array(String), *, verify_pair : Bool = false, &)
    raise "Expected two distinct comparison modes" if verify_pair && (modes.size != 2 || modes.first == modes.last)
    abort "Usage: #{PROGRAM_NAME} ROWS TRIAL_DIR PROMPT.ids [PROMPT.ids ...]" if ARGV.size < 3
    rows = ARGV[0].to_i
    abort "Expected 1..512 rows" unless (1..512).includes?(rows)
    dir = ARGV[1]
    prompts = ARGV[2..].map { |p| File.read(p).strip.split(/[\s,]+/).map(&.to_i) }
    prompts.each do |ids|
      abort "Invalid prompt or context overflow" unless !ids.empty? && ids.size + rows - 1 <= 512 &&
                                                        ids.all? { |id| (0...131072).includes?(id) }
    end
    teacher = prompts.map { [] of {Int32, Array(Float32)} }
    # Keep only the top ID and a digest per position for lossless repacks.
    fingerprints = prompts.map { [] of {Int32, String} } if verify_pair
    lease = ML::Metal::ProcessLease.acquire
    begin
      (%w(bf16 base) + modes).each do |mode|
        weights = M::Weights.new(ENV[mode == "bf16" ? "DORY2_GGUF" : "DORY2_Q4_GGUF"])
        begin
          yield weights, dir, mode unless mode.in?("bf16", "base")
          session = M::Session.new(weights, 2, 512)
          begin
            prompts.each_with_index do |prompt, p|
              session.reset
              targets = teacher[p]
              if mode == "bf16"
                rows.times do |i|
                  token = session.append(i == 0 ? prompt : [targets.last[0]])
                  targets << {token, session.logits}
                  break if token.in?(2, 11)
                end
              else
                score = AQ::Comparison.new
                targets.each_with_index do |(token, logits), i|
                  prediction = session.append(i == 0 ? prompt : [targets[i - 1][0]])
                  current = session.logits
                  score.add(logits, token, current, prediction)
                  if fingerprints && mode != "base"
                    raw = Slice.new(current.to_unsafe, current.size).to_unsafe_bytes
                    entry = {prediction, Digest::SHA256.hexdigest(raw)}
                    if mode == modes.first
                      fingerprints[p] << entry
                    elsif fingerprints[p][i] != entry
                      raise "Prediction or FP32 logit mismatch for #{modes.join(" / ")} at prompt #{p} row #{i}"
                    end
                  end
                end
                weights.check_visits!(prompt.size + targets.size - 1, prompt.size)
                puts "mode=#{mode} prompt=#{File.basename(ARGV[2 + p])} rows=#{score.rows} retained=#{score.retained} mean_kl=#{score.mean_kl} rms=#{score.rms}"
                if fingerprints && mode == modes.last
                  puts "exact_pair=#{modes.join(",")} prompt=#{File.basename(ARGV[2 + p])} rows=#{score.rows}"
                end
                STDOUT.flush
              end
            end
          ensure
            session.close
          end
        ensure
          weights.close
        end
      end
    ensure
      lease.close
    end
  end
end
