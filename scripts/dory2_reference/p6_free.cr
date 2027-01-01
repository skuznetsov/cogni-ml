require "json"
require "digest/sha256"
require "set"
require "./qbit_replay_session"
require "./k6_signed_replay"
require "../../src/ml/metal/process_lease"
require "../../src/ml/models/dory2/metal/k6_session"

private alias Dory = ML::Dory2::Metal
private alias ReplayQbitSession = Dory2Reference::QBitReplay::ReplayQbitSession
private VOCAB    = Dory2Reference::QBitReplay::VOCAB
private KV_SLOTS = 9

private record Prompt, id : String, ids : Array(Int32), max_new : Int32, holdout : Int32, eos : Bool, sha256 : String

private def integer_field(value : JSON::Any, name : String, line : Int32) : Int64
  (value.as_i? || raise ArgumentError.new("Input line #{line}: #{name} must be an integer")).to_i64
end

private def parse_prompts(path : String) : Array(Prompt)
  prompts = [] of Prompt
  seen = Set(String).new
  File.read_lines(path).each_with_index do |line, index|
    line_number = index + 1
    raise ArgumentError.new("Input line #{line_number} is empty") if line.empty?
    object = JSON.parse(line).as_h
    required = ["id", "ids", "max_new", "holdout", "eos"]
    unless object.size == required.size && required.all? { |key| object.has_key?(key) }
      raise ArgumentError.new("Input line #{line_number} must contain exactly id, ids, max_new, holdout and eos")
    end
    id = object["id"].as_s? || raise ArgumentError.new("Input line #{line_number}: id must be a string")
    raise ArgumentError.new("Input line #{line_number}: id cannot be empty") if id.empty?
    raise ArgumentError.new("Input line #{line_number}: duplicate id #{id.inspect}") unless seen.add?(id)
    raw_ids = object["ids"].as_a? || raise ArgumentError.new("Input line #{line_number}: ids must be an array")
    raise ArgumentError.new("Input line #{line_number}: ids cannot be empty") if raw_ids.empty?
    ids = raw_ids.map_with_index do |value, index|
      token = integer_field(value, "ids[#{index}]", line_number)
      unless token.in?(0_i64...VOCAB.to_i64)
        raise ArgumentError.new("Input line #{line_number}: ids[#{index}] is outside 0...#{VOCAB}")
      end
      token.to_i32
    end
    max_new = integer_field(object["max_new"], "max_new", line_number)
    holdout = integer_field(object["holdout"], "holdout", line_number)
    unless max_new > 0 && max_new <= Dory::Session::MAX_CONTEXT - ids.size + 1
      raise ArgumentError.new("Input line #{line_number}: max_new exceeds available Dory2 context")
    end
    raise ArgumentError.new("Input line #{line_number}: holdout must be 0 or 1") unless holdout.in?(0_i64, 1_i64)
    eos_value = object["eos"].as_bool?
    raise ArgumentError.new("Input line #{line_number}: eos must be a boolean") if eos_value.nil?
    eos = eos_value.not_nil!
    prompts << Prompt.new(id, ids, max_new.to_i32, holdout.to_i32, eos, Digest::SHA256.hexdigest(ids.join(",")))
  end
  raise ArgumentError.new("Input JSONL has no prompts") if prompts.empty?
  prompts
end

private def fresh_output(path : String) : IO::FileDescriptor
  fd = LibC.open(path, LibC::O_WRONLY | LibC::O_CREAT | LibC::O_EXCL, 0o600)
  raise IO::Error.new("Output path must be fresh and writable") if fd < 0
  IO::FileDescriptor.new(fd)
end

private def checked_greedy(session : Dory::PredictionSession, reported : Int32, step : Int32) : Int32
  row = session.logits
  raise "Unexpected logit width at step #{step}" unless row.size == VOCAB
  best = 0
  row.each_with_index do |value, index|
    raise "Nonfinite logit at step #{step}, token #{index}" unless value.finite?
    best = index if value > row[best]
  end
  raise "Greedy result differs from independent argmax at step #{step}: #{reported} != #{best}" unless reported == best
  best
end

private def run_prompt(weights : Dory::Weights, arm : String, prompt : Prompt, output : IO::FileDescriptor) : Nil
  context = prompt.ids.size + prompt.max_new - 1
  unless context > 0 && context <= Dory::Session::MAX_CONTEXT
    raise ArgumentError.new("Prompt context exceeds Dory2 capacity")
  end
  if arm == "signed-replay"
    unless prompt.ids.size > 1024 && prompt.holdout == 1 && prompt.max_new >= 3
      raise ArgumentError.new("Invalid signed replay prompt")
    end
    trace = Dory2Reference::SignedReplay.measure(weights, prompt.ids, prompt.max_new, prompt.eos)
    trace.merge(id: prompt.id, prompt_sha256: prompt.sha256).to_json(output)
    output.puts
    output.flush
    return
  end
  policy = arm.lchop("bf16-")
  paired_seed_policy = Dory::K6PagePlan.paired_seed_policy?(policy)
  if paired_seed_policy
    raise ArgumentError.new("#{policy} requires actual cold rows") unless prompt.ids.size > 1024
    if policy.in?("k46-logit", "k46-signed") && prompt.holdout != 1
      raise ArgumentError.new("#{policy} requires holdout=1")
    end
    if policy == "k46-signed" && prompt.max_new < 3
      raise ArgumentError.new("k46-signed requires at least three decode positions")
    end
    if policy == "k46-early" && prompt.holdout == 0 && prompt.max_new == 1
      raise ArgumentError.new("k46-early requires a post-freeze token when holdout=0")
    end
  end
  page_mode = Dory::K6PagePlan::POLICIES.includes?(policy)
  session = case
            when policy == "k6" || page_mode then Dory::K6Session.new(weights, 2, context)
            when policy == "p8-tail"         then Dory::P8Session.new(weights, 2, context)
            else                                  ReplayQbitSession.new(weights, 2, context)
            end
  begin
    cold_end = Math.max(0, prompt.ids.size - 1024)
    cold_first = arm == "sink" ? 1 : 0
    cold_rows = arm.in?("p6", "tail", "sink") ? Math.max(0, cold_end - cold_first) : 0
    packed_cold_bytes = 0_i64
    sink_rows = arm == "sink" ? 1_i32 : 0_i32
    tail_exceptions = 0_i64
    compact_slots = 0
    query_span = 0
    early_query_span = 0
    early_query_rows = 0
    if (Dory::K6PagePlan.split_policy?(policy) || paired_seed_policy) && session.is_a?(Dory::K6Session)
      query_span = early_query_span = early_query_rows = 8
      session.capture_split_queries!(prompt.ids.size - prompt.holdout, 1024 - prompt.holdout)
    elsif Dory::K6PagePlan.tie_policy?(policy) && session.is_a?(Dory::K6Session)
      hot_rows = 1024 - prompt.holdout
      query_span = 8
      early_query_span = hot_rows - 8
      early_query_rows = 8
      session.capture_tie_queries!(prompt.ids.size - prompt.holdout, hot_rows)
    elsif Dory::K6PagePlan.query_policy?(policy) && session.is_a?(Dory::K6Session)
      hot_rows = 1024 - prompt.holdout
      query_span = Dory::K6PagePlan.spread_policy?(policy) ? hot_rows : 8
      session.capture_page_queries!(prompt.ids.size - prompt.holdout, query_span)
    end
    prefill_prediction = nil.as(Int32?)
    if prompt.holdout == 1
      prefix = prompt.ids[0, prompt.ids.size - 1]
      session.append(prefix) unless prefix.empty?
    else
      prefill_prediction = session.append(prompt.ids)
    end
    if session.is_a?(ReplayQbitSession)
      if arm.in?("p6", "tail", "sink") && session.slot_count != KV_SLOTS
        raise "Expected #{KV_SLOTS} KV slots, got #{session.slot_count}"
      end
      if arm == "p6" && cold_rows > 0
        packed_cold_bytes = session.reconstruct_cold!(cold_first, cold_end, "kv", 6, false)
      elsif arm.in?("tail", "sink") && cold_rows > 0
        stats = session.reconstruct_cold_with_stats!(cold_first, cold_end, "kv", 6, true)
        packed_cold_bytes = stats.packed_bytes
        tail_exceptions = stats.tail_exceptions
      end
    elsif cold_end > 0 && session.position < context
      hot_rows = 1024 - prompt.holdout
      payload_bytes = case session
                      when Dory::K6Session
                        if policy == "k46-signed"
                          session.freeze_k6_signed!(hot_rows, prompt.ids.last)
                          raise "Signed trials changed the prefill frontier" unless session.position == prompt.ids.size - 1
                        elsif policy == "k46-logit"
                          session.freeze_k6_logit!(hot_rows, prompt.ids.last)
                          raise "Missing Dory2 logit choice after k46-logit freeze" unless session.logit_choice
                        else
                          page_mode ? session.freeze_k6_pages!(hot_rows, policy) : session.freeze_k6!(hot_rows)
                        end
                        session.kv_bytes
                      when Dory::P8Session
                        session.freeze_p8!(hot_rows, refine: false)
                        compact_slots = session.compact_slots.size
                        session.kv_bytes - 256 * sizeof(Float32)
                      else
                        raise "Unknown native KV session"
                      end
      cold_rows = session.position - hot_rows
      raise "Unexpected native cold prefix length" unless cold_rows == cold_end
      hot_bytes = KV_SLOTS * (context - cold_rows).to_i64 * Dory::Ops::KV_BYTES_PER_TOKEN
      packed_cold_bytes = payload_bytes - hot_bytes
    end

    next_token = if prompt.holdout == 1
                   checked_greedy(session, session.append([prompt.ids.last]), 0)
                 else
                   checked_greedy(session, prefill_prediction.not_nil!, 0)
                 end
    generated = [] of Int32
    prompt.max_new.times do |step|
      generated << next_token
      break if prompt.eos && next_token.in?(2, 11)
      next_token = checked_greedy(session, session.append([next_token]), step + 1) if step + 1 < prompt.max_new
    end

    JSON.build(output) do |json|
      json.object do
        json.field "id", prompt.id
        json.field "prompt_sha256", prompt.sha256
        json.field "arm", arm
        json.field "page_modes", session.page_modes if page_mode && session.is_a?(Dory::K6Session)
        json.field "ids", generated
        json.field "prompt_tokens", prompt.ids.size
        json.field "cold_rows", cold_rows
        json.field "packed_cold_bytes", packed_cold_bytes
        json.field "holdout", prompt.holdout
        json.field "max_new", prompt.max_new
        json.field "eos", prompt.eos
        if arm.in?("tail", "sink")
          json.field "sink_rows", sink_rows
          json.field "tail_exceptions", tail_exceptions
        end
        json.field "compact_slots", compact_slots if arm == "p8-tail"
        if Dory::K6PagePlan.output_policy?(policy) && policy != "k46-out"
          json.field "query_span", query_span
        end
        if early_query_rows > 0
          json.field "early_query_span", early_query_span
          json.field "early_query_rows", early_query_rows
        end
        if policy == "k46-signed"
          signed = session.as?(Dory::K6Session).try(&.signed_choice) ||
                   raise "Missing Dory2 signed calibration"
          raise "Signed calibration used a different prompt token" unless signed.inputs.first == prompt.ids.last
          json.field "signed_choice", signed
        elsif policy == "k46-logit"
          choice = session.as?(Dory::K6Session).try(&.logit_choice) ||
                   raise "Missing Dory2 logit choice for k46-logit output"
          json.field "logit_choice", choice
        end
      end
    end
    output.puts
    output.flush
  ensure
    session.close
  end
end

abort "Usage: p6_free MODEL.gguf ARM INPUT.jsonl OUT.jsonl" unless ARGV.size == 4

begin
  model, arm, input_path, output_path = ARGV
  bf16_output = arm.starts_with?("bf16-") && Dory::K6PagePlan.output_policy?(arm.lchop("bf16-"))
  unless arm.in?("signed-replay", "bf16", "fp16", "p6", "tail", "sink", "k6", "p8-tail", "bf16-k6", "bf16-k46", "bf16-k46-q") ||
         bf16_output || Dory::K6PagePlan::POLICIES.includes?(arm)
    raise ArgumentError.new("Unknown Dory2 KV evaluation arm")
  end
  prompts = parse_prompts(input_path)
  output = fresh_output(output_path)
  begin
    lease = ML::Metal::ProcessLease.acquire
    begin
      weights = Dory::Weights.new(model)
      begin
        if arm == "bf16" || arm.starts_with?("bf16-")
          unless !weights.inspector.quantized? && weights.inspector.tensor("output.weight").type.bf16?
            raise ArgumentError.new("Expected Dory2 BF16 weights for bf16 arm")
          end
        elsif !weights.inspector.quantized?
          raise ArgumentError.new("Expected Dory2 Q4_K_M weights for #{arm} arm")
        end
        prompts.each { |prompt| run_prompt(weights, arm, prompt, output) }
      ensure
        weights.close
      end
    ensure
      lease.close
    end
  ensure
    output.close
  end
rescue ex
  STDERR.puts "p6_free: #{ex.message}"
  exit 1
end
