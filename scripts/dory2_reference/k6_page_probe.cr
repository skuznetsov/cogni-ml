# Post-hoc sensitivity diagnostic. Replay the same token history with a
# different subset of cold pages protected. This deliberately retains dense
# KV and must never be used to measure resident memory or throughput.
require "json"
require "digest/sha256"
require "./k6_budget_page_plan"
require "../../src/ml/models/dory2/metal/k6_session"
require "../../src/ml/metal/process_lease"

module ML::Dory2::Metal
  class K6PageProbe < CheckpointSession
    @packed = [] of K6PagesPrefix

    def errors(cold : Int32)
      @kv.map { |slot| K6PagesPrefix.scores(slot, cold) }
    end

    def replay(cold : Int32, masks : Array(Array(UInt8))?, history : Array(Int32), left : Int32, right : Int32)
      save_checkpoint
      begin
        if masks
          raise ArgumentError.new("Missing visit") unless @kv.size == masks.size
          @kv.each_with_index { |slot, i| @packed << K6PagesPrefix.pack(slot, cold, masks[i]) }
        end
        matched = 0
        best = -1
        history.each_with_index do |token, step|
          best = append([token])
          matched += 1 if step + 1 < history.size && best == history[step + 1]
        end
        values = logits
        raise "Invalid diagnostic logits" unless values.size == 131072 && values.all?(&.finite?) && values[best] == values.max
        {matches: matched, top1: best, margin: values[left] - values[right]}
      ensure
        @packed.each(&.packed.buffer.release)
        @packed.clear
        restore_checkpoint
      end
    end

    private def attend(op : Ops, slot : Int32, q : Rows, k : Rows, v : Rows, pos : Int32, output : Rows) : Nil
      return super if @packed.empty?
      prefix = @packed[slot]
      dense = @kv[slot]
      start = prefix.rows.to_i64 * Ops::KV_BYTES_PER_TOKEN
      hot = View.new(dense.buffer, dense.offset + start, dense.size - start)
      op.attention_k6_pages(q, k, v, hot, prefix, pos, output, @scratch[:workspace])
    end
  end
end

private alias Dory = ML::Dory2::Metal

private def lookup(path : String, id : String)
  rows = File.read_lines(path).map { |line| JSON.parse(line) }.select { |row| row["id"].as_s == id }
  raise "Expected one row for #{id}" unless rows.size == 1
  rows.first
end

budget_sweep = ARGV.first? == "--budget-sweep"
ARGV.shift if budget_sweep
abort "Usage: k6_page_probe [--budget-sweep] MODEL.gguf INPUTS.jsonl REFERENCE.jsonl ALTERNATE.jsonl CASE [Q4_MAP.jsonl BF16_MAP.jsonl]" unless ARGV.size.in?(5, 7) && (!budget_sweep || ARGV.size == 7)
model, inputs, reference, alternate, id = ARGV.first(5)
prompt = lookup(inputs, id)
ids = prompt["ids"].as_a.map(&.as_i)
cold = ids.size - 1024
raise "Expected a 1025–4096 token prompt with a one-token holdout" unless cold.in?(1..3072) && prompt["holdout"].as_i == 1
digest = Digest::SHA256.hexdigest(ids.join(","))
a, b = {reference, alternate}.map do |path|
  row = lookup(path, id)
  raise "Unmatched reference" unless row["prompt_sha256"].as_s == digest && row["holdout"].as_i == 1
  row["ids"].as_a.map(&.as_i)
end
step = (0...Math.min(a.size, b.size)).find { |i| a[i] != b[i] } || raise "No divergent decision"
raise "Invalid diagnostic tokens" unless step < prompt["max_new"].as_i && (a + b + ids).all?(&.in?(0...131072))
history = [ids.last] + a.first(step)
context = ids.size + prompt["max_new"].as_i - 1
pages = (cold + 63) // 64
# Optional matched maps let us vary the routing while fixing the weights,
# prefix and replay history. Check quotas before opening the GPU.
maps = {} of String => Array(Array(UInt8))
if ARGV.size == 7
  plan = Dory::K6PagePlan.new(cold, context, "k46")
  {"k46", "bf16-k46"}.each_with_index do |name, index|
    row = lookup(ARGV[5 + index], id)
    unless row["arm"].as_s == name && row["prompt_sha256"].as_s == digest &&
           row["prompt_tokens"].as_i == ids.size && row["cold_rows"].as_i == cold &&
           row["holdout"].as_i == 1 && row["max_new"].as_i == prompt["max_new"].as_i &&
           row["packed_cold_bytes"].as_i64 == 9 * plan.bytes
      raise "Mismatched page map for #{name}"
    end
    modes = row["page_modes"].as_a.map { |visit| visit.as_a.map(&.as_i.to_u8) }
    unless modes.size == 9 && modes.all? { |m| m.size == plan.entries && m.count(16_u8) == plan.exact &&
           m.count(6_u8) == plan.six && m.count(4_u8) == plan.entries - plan.exact - plan.six }
      raise "Invalid page quotas for #{name}"
    end
    maps[name] = modes
  end
end
lease = ML::Metal::ProcessLease.acquire
begin
  weights = Dory::Weights.new(model)
  begin
    session = Dory::K6PageProbe.new(weights, 2, context)
    begin
      session.append(ids.first(ids.size - 1))
      errors = session.errors(cold)
      raise "Expected nine visits" unless errors.size == 9
      puts({id: id, prompt_sha256: digest, quantized: weights.inspector.quantized?, cold: cold, decision: step + 1,
            left: a[step], right: b[step], history_sha256: Digest::SHA256.hexdigest(history.join(","))}.to_json)
      measure = ->(name : String, masks : Array(Array(UInt8))?) {
        result = session.replay(cold, masks, history, a[step], b[step])
        puts result.merge({variant: name}).to_json
      }
      if budget_sweep
        plan = Dory::K6PagePlan.new(cold, context, "k46")
        baseline = errors.map_with_index { |scores, slot| plan.select(slot, scores) }
        own = weights.inspector.quantized? ? "k46" : "bf16-k46"
        raise "Page selection changed on replay" unless baseline == maps[own]
        measure_sweep = ->(name : String, masks : Array(Array(UInt8))?, swaps : Int32, target_four : Int32?) {
          result = session.replay(cold, masks, history, a[step], b[step])
          puts result.merge({variant: name, swaps: swaps, target_four: target_four}).to_json
        }
        measure_sweep.call("dense", nil, 0, nil)
        measure_sweep.call("k46", baseline, 0, nil)
        pages.times do |page|
          variant = Dory::K6BudgetPagePlan.sweep(cold, baseline, errors, page)
          measure_sweep.call("budget-page-#{page}", variant[:modes], variant[:swaps], variant[:target_four])
        end
      else
        measure.call("dense", nil)
        [16_u8, 6_u8].each do |width|
          measure.call("all-#{width}", Array.new(9) { Array.new(pages * 8, width) })
        end
        {"k46", "k46-control", "k6-guard"}.each do |policy|
          plan = Dory::K6PagePlan.new(cold, context, policy)
          masks = errors.map_with_index { |scores, slot| plan.select(slot, scores) }
          if policy == "k46" && !maps.empty?
            own = weights.inspector.quantized? ? "k46" : "bf16-k46"
            raise "Page selection changed on replay" unless masks == maps[own]
            other = own == "k46" ? "bf16-k46" : "k46"
            measure.call("swapped-map", maps[other])
          end
          measure.call(policy, masks)
        end
        # These rescue masks are interventions, not deployable fixed-budget
        # candidates. Keep every untouched entry and the attention kernel fixed.
        pages.times do |page|
          measure.call("page-#{page}", Array.new(9) { Array.new(pages * 8) { |i| i // 8 == page ? 16_u8 : 6_u8 } })
        end
        9.times do |visit|
          measure.call("visit-#{visit}", Array.new(9) { |i| Array.new(pages * 8, i == visit ? 16_u8 : 6_u8) })
        end
      end
    ensure
      session.close
    end
  ensure
    weights.close
  end
ensure
  lease.close
end
