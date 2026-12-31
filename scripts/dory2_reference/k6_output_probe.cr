require "json"
require "digest/sha256"
require "../../src/ml/models/dory2/metal/k6_session"
require "../../src/ml/metal/process_lease"

module ML::Dory2::Metal
  # Offline comparison only. Project every alternative on the *same* dense
  # queries, without feeding its output into the next layer. In a separate
  # replay, propagate each policy normally to measure the final logit margin.
  class K6OutputProbe < K6Session
    POLICIES = {"all-16", "k46", "k46-q", "k46-out"}
    private WIDTH    = 3072
    @alternatives = {} of String => Array(K6PagesPrefix)
    @measurements = [] of View
    @active : String? = nil
    @hits = 0

    def prepare_alternatives(cold : Int32)
      raise "Probe already packed" unless @alternatives.empty? && @kv.size == 9
      digest = {} of String => String
      POLICIES.each do |name|
        plan = K6PagePlan.new(cold, @context, name == "all-16" ? "k46" : name)
        prefixes = @alternatives[name] = [] of K6PagesPrefix
        selections = @kv.map_with_index do |slot, i|
          modes = case name
                  when "all-16"  then Array.new(plan.entries, 16_u8)
                  when "k46"     then plan.select(i, K6PagesPrefix.scores(slot, cold))
                  when "k46-q"   then plan.select(i, K6PagesPrefix.scores(slot, cold, captured_page_queries(i)))
                  when "k46-out" then plan.select(i, K6PagesPrefix.output_scores(slot, cold, @position, captured_page_queries(i)))
                  else                raise "Unknown probe mode"
                  end
          prefix = K6PagesPrefix.pack(slot, cold, modes)
          prefixes << prefix
          raise "Mismatched probe budget" unless name == "all-16" || plan.bytes == prefix.packed.size
          modes
        end
        digest[name] = Digest::SHA256.hexdigest(selections.to_json)
      end
      (POLICIES.size + 1).times { @measurements << allocate(WIDTH * 9, shared: true) }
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
      return super if @alternatives.empty?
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
      POLICIES.each_with_index do |name, index|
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
      POLICIES.each_with_index do |name, index|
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
      (["dense"] + POLICIES.to_a).map do |name|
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

full = ARGV.first? == "--full"
ARGV.shift if full
abort "Usage: k6_output_probe [--full] Q4_K_M.gguf SUITE_DIR [MARGIN_CASE ...]" unless ARGV.size >= 2
model, dir = ARGV.first(2)
requested = ARGV.skip(2)
inputs = load_cases(File.join(dir, "inputs.jsonl"))
raise "Unknown margin case" unless requested.all? { |id| inputs.has_key?(id) }
runs = {"fp16", "k46", "k46-q", "k46-out"}.to_h do |arm|
  rows = load_cases(File.join(dir, "#{arm}.jsonl"))
  raise "Unmatched suite" unless rows.keys == inputs.keys
  {arm, rows}
end

lease = ML::Metal::ProcessLease.acquire
begin
  weights = Dory::Weights.new(model)
  begin
    raise "Expected Q4_K_M weights" unless weights.inspector.quantized?
    inputs.each do |id, prompt|
      ids = prompt["ids"].as_a.map(&.as_i)
      cold = ids.size - 1024
      limit = prompt["max_new"].as_i
      raise "Bad probe prompt" unless cold.in?(1..8192) && prompt["holdout"].as_i == 1 &&
                                      limit.in?(1..(Dory::Session::MAX_CONTEXT - ids.size + 1)) && ids.all?(&.in?(0...131072))
      digest = Digest::SHA256.hexdigest(ids.join(","))
      runs.each do |arm, rows|
        r = rows[id]
        raise "History mismatch" unless r["arm"].as_s == arm && r["prompt_sha256"].as_s == digest &&
                                        r["holdout"].as_i == 1 && r["max_new"].as_i == limit && r["prompt_tokens"].as_i == ids.size
      end
      expected = runs["fp16"][id]["ids"].as_a.map(&.as_i)
      raise "Bad reference" unless expected.size.in?(1..limit) && expected.all?(&.in?(0...131072))
      session = Dory::K6OutputProbe.new(weights, 2, ids.size + limit - 1)
      begin
        session.capture_page_queries!(ids.size - 1)
        session.append(ids.first(ids.size - 1))
        masks = session.prepare_alternatives(cold)
        {"k46", "k46-q", "k46-out"}.each do |name|
          raise "Routing mismatch for #{name}" unless masks[name] == Digest::SHA256.hexdigest(runs[name][id]["page_modes"].to_json)
        end
        margin = if requested.includes?(id)
                   alternate = runs["k46"][id]["ids"].as_a.map(&.as_i)
                   step = (0...Math.min(expected.size, alternate.size)).find { |i| expected[i] != alternate[i] } || raise "No margin decision"
                   raise "Invalid alternate token" unless alternate[step].in?(0...131072)
                   history = [ids.last] + expected.first(step)
                   variants = session.decision(history, expected[step], alternate[step])
                   variants.each do |variant|
                     name = variant[:name]
                     next if name == "all-16"
                     arm = name == "dense" ? "fp16" : name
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
        puts({id: id, prompt_sha256: digest, masks: masks, margin: margin, held_out: held_out}.to_json)
      ensure
        session.close
      end
    end
  ensure
    weights.close
  end
ensure
  lease.close
end
