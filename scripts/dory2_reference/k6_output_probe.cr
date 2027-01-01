require "json"
require "digest/sha256"
require "../../src/ml/models/dory2/metal/k6_session"
require "../../src/ml/metal/process_lease"

module ML::Dory2::Metal
  # Offline comparison only. Project every alternative on the *same* dense
  # queries, without feeding its output into the next layer. In a separate
  # replay, propagate each policy normally to measure the final logit margin.
  class K6OutputProbe < K6Session
    LEGACY_POLICIES = {"all-16", "k46", "k46-q", "k46-out"}
    SPREAD_POLICIES = {"all-16", "k46-out", "k46-first", "k46-spread", "k46-first-spread"}
    TIE_POLICIES    = {"all-16", "k46-out", "k46-tie"}
    JOINT_POLICIES  = ["all-16", "k46-out", "k46-joint"]
    SPLIT_POLICIES  = ["all-16", "k46-out", "k46-early", "k46-early-joint", "k46-split"]
    private WIDTH           = 3072
    private alias PageScores = Array(Tuple(Float32, Float32))
    private alias JointScores = Array(Tuple(Float32, Float32, Float32))
    private alias TieScoreRow = NamedTuple(slot: Int32, primary: PageScores, early: PageScores)
    private alias JointScoreRow = NamedTuple(slot: Int32, primary: PageScores, mixed: JointScores,
      seed_modes: Array(UInt8), proposal_modes: Array(UInt8),
      accepted_modes: Array(UInt8), errors: Array(Tuple(Float32, Float32)))
    private alias SplitScoreRow = NamedTuple(slot: Int32, early: PageScores, mixed: JointScores,
      seed_modes: Array(UInt8), proposal_modes: Array(UInt8), early_accepted_modes: Array(UInt8),
      accepted_modes: Array(UInt8), early_errors: Array(Tuple(Float32, Float32)),
      errors: Array(Tuple(Float32, Float32)))
    @alternatives = {} of String => Array(K6PagesPrefix)
    @measurements = [] of View
    @policy_names : Array(String) = LEGACY_POLICIES.to_a
    @spread_mode : Bool = false
    @tie_mode : Bool = false
    @joint_mode : Bool = false
    @split_mode : Bool = false
    @tie_score_rows = [] of TieScoreRow
    @joint_score_rows = [] of JointScoreRow
    @split_score_rows = [] of SplitScoreRow
    @joint_scratch_bytes : Int64 = 0_i64
    @active : String? = nil
    @hits = 0

    private FINAL_QUERY_ROWS = 8
    @final_page_queries = [] of View
    @final_page_query_start = 0
    @final_page_query_hits = [] of Int32

    # Capture the baseline independently of the strided production path.
    # These eight-row views belong to the probe session until close.
    def enable_spread!(end_position : Int32, hot_rows : Int32) : Nil
      raise "Probe already packed" unless @alternatives.empty? && !@spread_mode && !@tie_mode && !@joint_mode && !@split_mode
      capture_page_queries!(end_position, hot_rows)
      @final_page_queries = Array.new(@kv.size) { allocate(FINAL_QUERY_ROWS * WIDTH) }
      @final_page_query_start = end_position - FINAL_QUERY_ROWS
      @final_page_query_hits = Array.new(@kv.size, 0)
      @spread_mode = true
      @policy_names = SPREAD_POLICIES.to_a
    end

    def enable_tie!(end_position : Int32, hot_rows : Int32) : Nil
      raise "Probe already packed" unless @alternatives.empty? && !@spread_mode && !@tie_mode && !@joint_mode && !@split_mode
      raise ArgumentError.new("Tie probe requires at least 16 hot rows") unless hot_rows >= 16
      capture_tie_queries!(end_position, hot_rows)
      @tie_mode = true
      @policy_names = TIE_POLICIES.to_a
    end

    def enable_joint!(end_position : Int32) : Nil
      raise "Probe already packed" unless @alternatives.empty? && !@spread_mode && !@tie_mode && !@joint_mode && !@split_mode
      capture_page_queries!(end_position)
      @joint_mode = true
      @policy_names = JOINT_POLICIES
    end

    def enable_split!(end_position : Int32, hot_rows : Int32) : Nil
      raise "Probe already packed" unless @alternatives.empty? && !@spread_mode && !@tie_mode && !@joint_mode && !@split_mode
      capture_split_queries!(end_position, hot_rows)
      @split_mode = true
      @policy_names = SPLIT_POLICIES
    end

    def tie_score_rows
      @tie_score_rows
    end

    def joint_score_rows
      @joint_score_rows
    end

    def split_score_rows
      @split_score_rows
    end

    def joint_scratch_bytes : Int64
      @joint_scratch_bytes
    end

    def joint_summary
      @joint_score_rows.map do |row|
        heads = row[:errors].map_with_index do |error, head|
          before = error[0]
          proposal = error[1]
          accepted = proposal < before
          after = accepted ? proposal : before
          {head: head, before: before, proposal: proposal, after: after, accepted: accepted}
        end
        {slot: row[:slot], seed_sha256: Digest::SHA256.hexdigest(row[:seed_modes].to_json),
         proposal_sha256: Digest::SHA256.hexdigest(row[:proposal_modes].to_json),
         accepted_sha256: Digest::SHA256.hexdigest(row[:accepted_modes].to_json), head_sse: heads}
      end
    end

    def split_summary
      @split_score_rows.map do |row|
        heads = row[:errors].map_with_index do |error, head|
          before = error[0]
          proposal = error[1]
          accepted = proposal < before
          after = accepted ? proposal : before
          {head: head, before: before, proposal: proposal, after: after, accepted: accepted}
        end
        {slot: row[:slot], seed_sha256: Digest::SHA256.hexdigest(row[:seed_modes].to_json),
         proposal_sha256: Digest::SHA256.hexdigest(row[:proposal_modes].to_json),
         early_accepted_sha256: Digest::SHA256.hexdigest(row[:early_accepted_modes].to_json),
         accepted_sha256: Digest::SHA256.hexdigest(row[:accepted_modes].to_json), head_sse: heads}
      end
    end

    private def capture_final_page_queries(op : Ops, slot : Int32, q : Rows, pos : Int32) : Nil
      return if @final_page_queries.empty?
      capture = @final_page_queries[slot]? || raise IO::Error.new("Missing Dory2 final-eight query slot")
      q.count.times do |row|
        index = pos + row - @final_page_query_start
        next if index < 0 || index >= FINAL_QUERY_ROWS
        unless q.width == WIDTH && @final_page_query_hits[slot] == index
          raise IO::Error.new("Unexpected Dory2 final-eight query visit")
        end
        op.map("dory2_copy", capture.slice(index * WIDTH, WIDTH), q[row])
        @final_page_query_hits[slot] += 1
      end
    end

    private def captured_final_page_queries(slot : Int32) : View
      unless @final_page_query_start + FINAL_QUERY_ROWS == @position &&
             slot.in?(0...@final_page_queries.size) && @final_page_query_hits.size == @kv.size &&
             @final_page_query_hits.all? { |count| count == FINAL_QUERY_ROWS }
        raise IO::Error.new("Incomplete Dory2 final-eight query capture")
      end
      capture = @final_page_queries[slot]
      expected_bytes = FINAL_QUERY_ROWS.to_i64 * WIDTH * sizeof(Float32)
      raise "Invalid Dory2 final-eight query capture size" unless capture.size == expected_bytes
      capture
    end

    def prepare_alternatives(cold : Int32, include_tie_scores : Bool = false)
      raise "Probe already packed" unless @alternatives.empty? && @kv.size == 9
      digest = {} of String => String
      final_scores = [] of Array(Tuple(Float32, Float32))
      spread_scores = [] of Array(Tuple(Float32, Float32))
      early_scores = [] of Array(Tuple(Float32, Float32))
      if @split_mode
        @joint_scratch_bytes = Math.max(K6PagesPrefix.joint_scratch_bytes(cold, @position - 8),
          K6PagesPrefix.joint_scratch_bytes(cold, @position))
        @kv.each_with_index do |slot, i|
          early_queries = captured_early_queries(i)
          final_queries = captured_page_queries(i)
          early = K6PagesPrefix.output_scores(slot, cold, @position - 8, early_queries, 8)
          final_scores << K6PagesPrefix.output_scores(slot, cold, @position, final_queries, 8)
          plan = K6PagePlan.new(cold, @context, "k46-split")
          seed = plan.select(i, early)
          mixed = K6PagesPrefix.joint_scores(slot, cold, @position - 8, early_queries, seed)
          proposal = plan.joint_proposal(seed, mixed)
          early_errors = K6PagesPrefix.joint_errors(slot, cold, @position - 8, early_queries, seed, proposal)
          final_errors = K6PagesPrefix.joint_errors(slot, cold, @position, final_queries, seed, proposal)
          @split_score_rows << {slot: i, early: early, mixed: mixed, seed_modes: seed,
                                proposal_modes: proposal,
                                early_accepted_modes: plan.joint_accept(seed, proposal, early_errors),
                                accepted_modes: plan.joint_accept(seed, proposal, final_errors),
                                early_errors: early_errors, errors: final_errors}
        end
      elsif @joint_mode
        @joint_scratch_bytes = K6PagesPrefix.joint_scratch_bytes(cold, @position)
        @kv.each_with_index do |slot, i|
          final_scores << K6PagesPrefix.output_scores(slot, cold, @position, captured_page_queries(i), 8)
        end
      elsif @spread_mode
        @kv.each_with_index do |slot, i|
          final_scores << K6PagesPrefix.output_scores(slot, cold, @position, captured_final_page_queries(i), 8)
          spread_scores << K6PagesPrefix.output_scores(slot, cold, @position, captured_page_queries(i), @position - cold)
        end
      elsif @tie_mode
        @kv.each_with_index do |slot, i|
          final_scores << K6PagesPrefix.output_scores(slot, cold, @position, captured_page_queries(i), 8)
          early_scores << K6PagesPrefix.output_scores(slot, cold, @position - 8, captured_early_queries(i), @position - cold - 8)
        end
        if include_tie_scores
          @tie_score_rows = Array.new(@kv.size) do |i|
            {slot: i, primary: final_scores[i], early: early_scores[i]}
          end
        end
      end
      @policy_names.each do |name|
        plan_policy = if name == "all-16"
                        "k46"
                      elsif @split_mode && name != "k46-out"
                        "k46-out"
                      else
                        name
                      end
        plan = K6PagePlan.new(cold, @context, plan_policy)
        prefixes = @alternatives[name] = [] of K6PagesPrefix
        selections = @kv.map_with_index do |slot, i|
          modes = if name == "all-16"
                    Array.new(plan.entries, 16_u8)
                  elsif @joint_mode && name == "k46-out"
                    plan.select(i, final_scores[i])
                  elsif @joint_mode && name == "k46-joint"
                    seed = plan.select(i, final_scores[i])
                    mixed = K6PagesPrefix.joint_scores(slot, cold, @position, captured_page_queries(i), seed)
                    proposal = plan.joint_proposal(seed, mixed)
                    errors = K6PagesPrefix.joint_errors(slot, cold, @position, captured_page_queries(i), seed, proposal)
                    accepted = plan.joint_accept(seed, proposal, errors)
                    @joint_score_rows << {slot: i, primary: final_scores[i], mixed: mixed,
                                          seed_modes: seed, proposal_modes: proposal,
                                          accepted_modes: accepted, errors: errors}
                    accepted
                  elsif @split_mode && name == "k46-out"
                    plan.select(i, final_scores[i])
                  elsif @split_mode && name == "k46-early"
                    @split_score_rows[i][:seed_modes]
                  elsif @split_mode && name == "k46-early-joint"
                    @split_score_rows[i][:early_accepted_modes]
                  elsif @split_mode && name == "k46-split"
                    @split_score_rows[i][:accepted_modes]
                  elsif @spread_mode
                    scores = K6PagePlan.spread_policy?(name) ? spread_scores[i] : final_scores[i]
                    plan.select(i, scores)
                  elsif @tie_mode
                    name == "k46-tie" ? plan.select(i, final_scores[i], early_scores[i]) : plan.select(i, final_scores[i])
                  else
                    case name
                    when "k46"     then plan.select(i, K6PagesPrefix.scores(slot, cold))
                    when "k46-q"   then plan.select(i, K6PagesPrefix.scores(slot, cold, captured_page_queries(i)))
                    when "k46-out" then plan.select(i, K6PagesPrefix.output_scores(slot, cold, @position, captured_page_queries(i)))
                    else                raise "Unknown probe mode"
                    end
                  end
          prefix = K6PagesPrefix.pack(slot, cold, modes)
          prefixes << prefix
          raise "Mismatched probe budget" unless name == "all-16" ||
                                                 (K6PagesPrefix.bytes_for(cold, modes) == plan.bytes && plan.bytes == prefix.packed.size)
          modes
        end
        digest[name] = Digest::SHA256.hexdigest(selections.to_json)
      end
      (@policy_names.size + 1).times { @measurements << allocate(WIDTH * 9, shared: true) }
      digest
    ensure
      release_page_queries!
    end

    def close : Nil
      @alternatives.each_value { |prefixes| prefixes.each(&.packed.buffer.release) }
      @alternatives.clear
      super
    end

    private def attend(op : Ops, slot : Int32, q : Rows, k : Rows, v : Rows, pos : Int32, output : Rows) : Nil
      if @alternatives.empty?
        capture_final_page_queries(op, slot, q, pos)
        return super
      end
      raise "Expected one decode row" unless q.count == 1
      dense = @kv[slot]
      start = @alternatives["all-16"][slot].rows.to_i64 * Ops::KV_BYTES_PER_TOKEN
      hot = View.new(dense.buffer, dense.offset + start, dense.size - start)
      if active = @active
        return super if active == "dense"
        return op.attention_k6_pages(q, k, v, hot, @alternatives[active][slot], pos, output, @scratch[:workspace])
      end
      raise "Duplicate probe visit" unless @hits.bit(slot) == 0
      @hits |= 1 << slot
      # All paths append the same dense K/V at pos. Only the final dense
      # dispatch supplies the actual projection input to the next layer.
      @policy_names.each_with_index do |name, index|
        target = Rows.new(@measurements[index].slice(slot * WIDTH, WIDTH), 1, WIDTH, WIDTH)
        op.attention_k6_pages(q, k, v, hot, @alternatives[name][slot], pos, target, @scratch[:workspace])
      end
      super
      op.map("dory2_copy", @measurements.last.slice(slot * WIDTH, WIDTH), output[0])
    end

    def observe(token : Int32, prediction : Int32)
      @hits = 0
      raise "Dense trajectory mismatch" unless append([token]) == prediction && @hits == 511
      target = @measurements.last.buffer.read(WIDTH * 9)
      errors = {} of String => Array(Float64)
      @policy_names.each_with_index do |name, index|
        values = @measurements[index].buffer.read(WIDTH * 9)
        errors[name] = Array.new(9) do |slot|
          sse = 0.0
          WIDTH.times do |c|
            i = slot * WIDTH + c
            delta = values[i].to_f64 - target[i].to_f64
            sse += delta * delta
          end
          raise "Nonfinite probe error" unless sse.finite?
          sse
        end
      end
      errors
    end

    # Probe the dense query at the disputed decision even when it falls
    # outside the short consecutive window. Do not count that sample twice.
    def decision_errors(history : Array(Int32), prediction : Int32)
      save_checkpoint
      begin
        @active = "dense"
        (history.size - 1).times do |i|
          raise "Dense history mismatch" unless append([history[i]]) == history[i + 1]
        end
        @active = nil
        observe(history.last, prediction)
      ensure
        @active = nil
        restore_checkpoint
      end
    end

    def decision(history : Array(Int32), left : Int32, right : Int32)
      (["dense"] + @policy_names).map do |name|
        save_checkpoint
        begin
          @active = name
          matches = 0
          best = -1
          history.each_with_index do |token, i|
            best = append([token])
            matches += 1 if i + 1 < history.size && best == history[i + 1]
          end
          scores = logits
          raise "Invalid probe logits" unless scores.all?(&.finite?) && scores[best] == scores.max
          {name: name, matches: matches, best: best, margin: scores[left] - scores[right]}
        ensure
          @active = nil
          restore_checkpoint
        end
      end
    end
  end
end

private alias Dory = ML::Dory2::Metal

private def load_cases(path : String)
  data = File.read_lines(path).map { |line| JSON.parse(line) }
  indexed = data.to_h { |row| {row["id"].as_s, row} }
  raise "Duplicate or empty probe input" unless indexed.size == data.size && !data.empty?
  indexed
end

private def fresh_joint_scores_output(path : String) : IO::FileDescriptor
  fd = LibC.open(path, LibC::O_WRONLY | LibC::O_CREAT | LibC::O_EXCL, 0o600)
  raise IO::Error.new("Joint scores output path must be fresh and writable") if fd < 0
  IO::FileDescriptor.new(fd)
end

full = false
spread = false
tie = false
tie_scores = false
joint = false
split = false
joint_scores_path : String? = nil
while flag = ARGV.first?
  break unless flag.starts_with?("--")
  case option = ARGV.shift
  when "--full"
    abort "Duplicate --full" if full
    full = true
  when "--spread"
    abort "Duplicate --spread" if spread
    spread = true
  when "--tie"
    abort "Duplicate --tie" if tie
    tie = true
  when "--tie-scores"
    abort "Duplicate --tie-scores" if tie_scores
    tie_scores = true
  when "--joint"
    abort "Duplicate --joint" if joint
    joint = true
  when "--split"
    abort "Duplicate --split" if split
    split = true
  when "--joint-scores"
    abort "Duplicate --joint-scores" if joint_scores_path
    joint_scores_path = ARGV.shift? || abort "--joint-scores requires a file"
  else
    if option.starts_with?("--joint-scores=")
      abort "Duplicate --joint-scores" if joint_scores_path
      path = option.lchop("--joint-scores=")
      abort "--joint-scores requires a file" if path.empty?
      joint_scores_path = path
    else
      abort "Usage: k6_output_probe [--full] [--spread|--tie|--joint|--split] [--tie-scores] [--joint-scores FILE] Q4_K_M.gguf SUITE_DIR [MARGIN_CASE ...]"
    end
  end
end
abort "Usage: k6_output_probe [--full] [--spread|--tie|--joint|--split] [--tie-scores] [--joint-scores FILE] Q4_K_M.gguf SUITE_DIR [MARGIN_CASE ...]" unless ARGV.size >= 2
abort "--spread, --tie, --joint, and --split are mutually exclusive" if [spread, tie, joint, split].count(true) > 1
abort "--tie-scores requires --tie" if tie_scores && !tie
abort "--joint-scores requires --joint or --split" if joint_scores_path && !joint && !split
model, dir = ARGV.first(2)
requested = ARGV.skip(2)
inputs = load_cases(File.join(dir, "inputs.jsonl"))
raise "Unknown margin case" unless requested.all? { |id| inputs.has_key?(id) }
required_arms = if tie
                  ["fp16", "k46-out", "k46-tie"]
                elsif spread
                  ["fp16", "k46-out", "k46-first-spread"]
                elsif joint
                  ["fp16", "k46-out", "k46-joint"]
                elsif split
                  ["fp16", "k46-out", "k46-split"]
                else
                  ["fp16", "k46", "k46-q", "k46-out"]
                end
optional_arms = spread ? ["k46-first", "k46-spread"] : [] of String
runs = {} of String => Hash(String, JSON::Any)
(required_arms + optional_arms).each do |arm|
  path = File.join(dir, "#{arm}.jsonl")
  next if optional_arms.includes?(arm) && !File.exists?(path)
  rows = load_cases(path)
  raise "Unmatched suite" unless rows.keys == inputs.keys
  runs[arm] = rows
end
lease = ML::Metal::ProcessLease.acquire
joint_score_file : IO::FileDescriptor? = nil
begin
  joint_score_file = joint_scores_path.try { |path| fresh_joint_scores_output(path) }
  weights = Dory::Weights.new(model)
  begin
    raise "Expected Q4_K_M weights" unless weights.inspector.quantized?
    inputs.each do |id, prompt|
      ids = prompt["ids"].as_a.map(&.as_i)
      cold = ids.size - 1024
      hot_rows = ids.size - 1 - cold
      limit = prompt["max_new"].as_i
      raise "Bad probe prompt" unless cold.in?(1..8192) && prompt["holdout"].as_i == 1 &&
                                      limit.in?(1..(Dory::Session::MAX_CONTEXT - ids.size + 1)) && ids.all?(&.in?(0...131072))
      digest = Digest::SHA256.hexdigest(ids.join(","))
      runs.each do |arm, rows|
        r = rows[id]
        raise "History mismatch" unless r["arm"].as_s == arm && r["prompt_sha256"].as_s == digest &&
                                        r["holdout"].as_i == 1 && r["max_new"].as_i == limit && r["prompt_tokens"].as_i == ids.size
        if tie && arm == "k46-tie"
          raise "Query span mismatch for k46-tie" unless r["query_span"].as_i == 8
          raise "Early query span mismatch for k46-tie" unless r["early_query_span"].as_i == hot_rows - 8
          raise "Early query row mismatch for k46-tie" unless r["early_query_rows"].as_i == 8
        elsif spread && Dory::K6PagePlan.output_policy?(arm) && arm != "k46-out"
          query_span = Dory::K6PagePlan.spread_policy?(arm) ? hot_rows : 8
          raise "Query span mismatch for #{arm}" unless r["query_span"].as_i == query_span
        elsif joint && arm == "k46-joint"
          raise "Query span mismatch for k46-joint" unless r["query_span"].as_i == 8
        elsif split && arm == "k46-split"
          raise "Query span mismatch for k46-split" unless r["query_span"].as_i == 8
          raise "Early query row mismatch for k46-split" unless r["early_query_rows"].as_i == 8
          raise "Early query span mismatch for k46-split" unless r["early_query_span"].as_i == 8
        end
      end
      expected = runs["fp16"][id]["ids"].as_a.map(&.as_i)
      raise "Bad reference" unless expected.size.in?(1..limit) && expected.all?(&.in?(0...131072))
      session = Dory::K6OutputProbe.new(weights, 2, ids.size + limit - 1)
      begin
        if tie
          session.enable_tie!(ids.size - 1, hot_rows)
        elsif spread
          session.enable_spread!(ids.size - 1, hot_rows)
        elsif joint
          session.enable_joint!(ids.size - 1)
        elsif split
          session.enable_split!(ids.size - 1, hot_rows)
        else
          session.capture_page_queries!(ids.size - 1)
        end
        session.append(ids.first(ids.size - 1))
        masks = session.prepare_alternatives(cold, tie_scores)
        routed = if split
                   ["k46-out", "k46-split"]
                 elsif joint
                   ["k46-out", "k46-joint"]
                 elsif tie
                   ["k46-out", "k46-tie"]
                 elsif spread
                   ["k46-out", "k46-first-spread"] + optional_arms.select { |name| runs.has_key?(name) }
                 else
                   ["k46", "k46-q", "k46-out"]
                 end
        routed.each do |name|
          route = runs[name][id]
          if spread || tie || joint || split
            plan = Dory::K6PagePlan.new(cold, ids.size + limit - 1, name)
            raise "Cold prefix mismatch for #{name}" unless route["cold_rows"].as_i == cold
            raise "Packed budget mismatch for #{name}" unless route["packed_cold_bytes"].as_i64 == 9 * plan.bytes
          end
          raise "Routing mismatch for #{name}" unless masks[name] == Digest::SHA256.hexdigest(runs[name][id]["page_modes"].to_json)
        end
        margin = if requested.includes?(id)
                   margin_arm = split ? "k46-split" : (joint ? "k46-joint" : (tie ? "k46-tie" : (spread ? "k46-first-spread" : "k46")))
                   alternate = runs[margin_arm][id]["ids"].as_a.map(&.as_i)
                   step = (0...Math.min(expected.size, alternate.size)).find { |i| expected[i] != alternate[i] } || raise "No margin decision"
                   raise "Invalid alternate token" unless alternate[step].in?(0...131072)
                   history = [ids.last] + expected.first(step)
                   variants = session.decision(history, expected[step], alternate[step])
                   variants.each do |variant|
                     name = variant[:name]
                     next if name == "all-16"
                     arm = name == "dense" ? "fp16" : name
                     next unless runs.has_key?(arm)
                     free = runs[arm][id]["ids"].as_a.map(&.as_i)
                     # A policy which diverged earlier is teacher-forced here.
                     next unless free.first(step) == expected.first(step)
                     unless variant[:matches] == step && variant[:best] == free[step]?
                       raise "Free decision mismatch for #{arm} on #{id}"
                     end
                   end
                   {decision: step + 1, left: expected[step], right: alternate[step], variants: variants,
                    errors: session.decision_errors(history, expected[step])}
                 end
        observed = full ? expected : expected.first(8)
        held_out = observed.map_with_index do |prediction, i|
          session.observe(i == 0 ? ids.last : expected[i - 1], prediction)
        end
        if joint
          if score_file = joint_score_file
            detail = {id: id, prompt_sha256: digest, scratch_bytes_per_slot: session.joint_scratch_bytes,
                      cold_rows: cold, context: ids.size + limit - 1,
                      slots: session.joint_score_rows.map do |row|
                        {slot: row[:slot], original_output_scores: row[:primary], raw_mixed_costs: row[:mixed],
                         seed_modes: row[:seed_modes], proposal_modes: row[:proposal_modes],
                         accepted_modes: row[:accepted_modes], head_sse: row[:errors]}
                      end}
            score_file.puts(detail.to_json)
            score_file.flush
          end
          puts({id: id, prompt_sha256: digest, masks: masks, margin: margin, held_out: held_out,
                joint: session.joint_summary}.to_json)
        elsif split
          query_end = ids.size - 1
          early_query_range = [query_end - 16, query_end - 8]
          validation_query_range = [query_end - 8, query_end]
          if score_file = joint_score_file
            detail = {id: id, prompt_sha256: digest, scratch_bytes_per_slot: session.joint_scratch_bytes,
                      cold_rows: cold, context: ids.size + limit - 1,
                      mode: "split", query_span: 8, early_query_rows: 8, early_query_span: 8,
                      query_end: query_end, early_query_range: early_query_range,
                      validation_query_range: validation_query_range,
                      output_scores_query_range: early_query_range,
                      joint_scores_query_range: early_query_range,
                      joint_errors_query_range: validation_query_range,
                      slots: session.split_score_rows.map do |row|
                        {slot: row[:slot], original_output_scores: row[:early], raw_mixed_costs: row[:mixed],
                         seed_modes: row[:seed_modes], proposal_modes: row[:proposal_modes],
                         early_accepted_modes: row[:early_accepted_modes], accepted_modes: row[:accepted_modes],
                         early_head_sse: row[:early_errors], head_sse: row[:errors]}
                      end}
            score_file.puts(detail.to_json)
            score_file.flush
          end
          puts({id: id, prompt_sha256: digest, mode: "split", query_span: 8,
                early_query_rows: 8, early_query_span: 8, query_end: query_end,
                early_query_range: early_query_range, validation_query_range: validation_query_range,
                output_scores_query_range: early_query_range,
                joint_scores_query_range: early_query_range,
                joint_errors_query_range: validation_query_range,
                held_out_ids: observed,
                masks: masks, margin: margin, held_out: held_out,
                joint: session.split_summary}.to_json)
        elsif tie_scores
          puts({id: id, prompt_sha256: digest, masks: masks, margin: margin, held_out: held_out,
                tie_scores: session.tie_score_rows}.to_json)
        else
          puts({id: id, prompt_sha256: digest, masks: masks, margin: margin, held_out: held_out}.to_json)
        end
      ensure
        session.close
      end
    end
  ensure
    weights.close
  end
ensure
  joint_score_file.try(&.close)
  lease.close
end
