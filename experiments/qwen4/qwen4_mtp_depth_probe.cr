require "json"
require "../../src/ml/metal/process_lease"
require "../../src/ml/models/qwen35/tokenizer"
require "../../src/ml/models/qwen4/metal/decoder"

module ML::GGUF::Qwen4::Mtp
  class DraftGraph
    # Use the draft's own pre-head residual, as in a recurrent MTP step.
    # advance reads it into hidden_norm before any write to streams.
    def probe_second_proposal(token : Int32) : Int32
      residual = row_view(View.new(@streams), 0, STREAM_WIDTH)
      result = advance([token], residual, score_last: true).not_nil!
      @attention.discard_last(@position - 1)
      @position -= 1
      result
    end
  end
end

module ML::GGUF::Qwen4::Metal
  class Decoder
    record DepthProbe, ids : Array(Int32), first : Array(Int32), second : Array(Int32),
      first_ms : Array(Float64), second_ms : Array(Float64)

    # The target always follows W1. Appending a speculative draft row and
    # discarding it must leave subsequent first-step proposals unchanged.
    def probe_mtp_depth(prompt : Indexable(Int32), outputs : Int32, *, second : Bool) : DepthProbe
      raise ArgumentError.new("Expected a fresh decoder and at least three outputs") unless @position == 0 && outputs >= 3
      draft = @draft.not_nil!
      graph = @graph.not_nil!
      input, prior = seed_mtp(graph, draft, prompt) { true }.not_nil!
      ids = [input]
      first_ids = [] of Int32
      second_ids = [] of Int32
      first_ms = [] of Float64
      second_ms = [] of Float64
      (outputs - 1).times do |step|
        if step + 2 < outputs
          started = Time.instant
          proposal = draft.advance([input], prior, score_last: true).not_nil!
          first_ms << (Time.instant - started).total_milliseconds
          first_ids << proposal
          if second
            started = Time.instant
            second_ids << draft.probe_second_proposal(proposal)
            second_ms << (Time.instant - started).total_milliseconds
          end
        end
        input = advance_mtp_greedy(graph, input, capture: true)
        ids << input
        prior = graph.captured_streams(0)
      end
      DepthProbe.new(ids, first_ids, second_ids, first_ms, second_ms)
    end
  end
end

alias Checkpoint = ML::GGUF::Qwen4::Checkpoint
alias Decoder = ML::GGUF::Qwen4::Metal::Decoder

def probe(checkpoint, prompt, outputs, *, second)
  decoder = Decoder.new(checkpoint, prompt.size + outputs - 1,
    resident_weights: true, metal_graph: true, prefill_batch: 1536,
    mtp: true, fast_prefill: true, kv_f16: true)
  begin
    decoder.probe_mtp_depth(prompt, outputs, second: second)
  ensure
    decoder.close
  end
end

# Estimate output per round over the same target trajectory, advancing only
# through a verified prefix. Restrict every arm to the same eligible anchors.
def replay(prefixes, width)
  anchor = 0
  rounds = 0
  while anchor < prefixes.size
    step = 1 + Math.min(prefixes[anchor], width - 1)
    anchor = Math.min(anchor + step, prefixes.size)
    rounds += 1
  end
  {rounds: rounds, outputs: anchor, outputs_per_round: anchor.to_f64 / rounds}
end

def median_ms(samples)
  sorted = samples.sort
  (sorted[(sorted.size - 1) // 2] + sorted[sorted.size // 2]) / 2
end

unless ARGV.size == 5
  abort "Usage: qwen4_mtp_depth_probe BACKBONE PLE PROMPTS_JSON LABEL OUTPUTS"
end
backbone, ple, prompts_file, label, output_arg = ARGV
outputs = output_arg.to_i
lease = ML::Metal::ProcessLease.acquire
begin
  raise "Metal device unavailable" unless ML::Metal::Device.init!
  Checkpoint.open(backbone, ple) do |checkpoint|
    prompts = Hash(String, Array(Int32)).from_json(File.read(prompts_file))
    prompt = case label
             when "math"
               tokenizer = ML::GGUF::Qwen35Tokenizer.from_gguf(checkpoint.backbone, backbone)
               tokenizer.encode("Find the least positive integer n for which 2^n+3^n is divisible by 35. Prove minimality. Then find the next two such n. Work step by step.\n\nSolution:")
             when "cutoff"
               Array(Int32).new(2050) { |i| prompts["code"][i % prompts["code"].size] }
             else
               prompts[label]
             end
    measured = probe(checkpoint, prompt, outputs, second: true)
    control = probe(checkpoint, prompt, outputs, second: false)
    raise "Depth probe changed target IDs" unless measured.ids == control.ids
    raise "Depth probe changed first-step draft IDs after rollback" unless measured.first == control.first

    prefixes = measured.first.map_with_index do |id, i|
      if id != measured.ids[i + 1]
        0
      elsif measured.second[i] != measured.ids[i + 2]
        1
      else
        2
      end
    end
    puts({prompt: label, prompt_tokens: prompt.size, output_tokens: outputs,
          rejected_first: prefixes.count(0), accepted_first_only: prefixes.count(1), accepted_both: prefixes.count(2),
          w2: replay(prefixes, 2), w3: replay(prefixes, 3),
          first_ms: median_ms(control.first_ms), second_with_rollback_ms: median_ms(measured.second_ms),
          rollback_first_parity: measured.first.size, ids: measured.ids}.to_json)
  end
ensure
  lease.close
end
