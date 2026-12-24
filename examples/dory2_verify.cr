# Offline validation only. Feed exactly the reference IDs to Metal even after
# any difference in greedy selection.
require "json"
require "../src/ml/metal/process_lease"
require "../src/ml/models/dory2/metal/session"

private class Comparison
  getter max_abs = 0.0
  @delta_sq = 0.0
  @ref_sq = 0.0
  @file : File
  @width : Int32

  def initialize(dir : String, name : String, meta : JSON::Any, count : Int32, @width : Int32)
    file = "#{name}.f32"
    shape = meta["shape"].as_a.map(&.as_i)
    unless meta["file"].as_s == file && meta["dtype"].as_s == "f32le" && shape == [@width, count, 1, 1]
      raise "Unexpected trace metadata for #{name}"
    end
    path = File.join(dir, file)
    raise "Truncated or oversized #{file}" unless File.size(path) == @width.to_i64 * count * 4
    @file = File.open(path, "rb")
  end

  def add(actual : Array(Float32)) : Slice(Float32)
    raise "Wrong row width" unless actual.size == @width
    expected = Slice(Float32).new(@width)
    @file.read_fully(expected.to_unsafe_bytes)
    actual.each_with_index do |x, i|
      y = expected[i].to_f64
      raise "Nonfinite value at index #{i}" unless x.finite? && y.finite?
      err = x.to_f64 - y
      @max_abs = Math.max(@max_abs, err.abs)
      @delta_sq += err * err
      @ref_sq += y * y
    end
    expected
  end

  def relative_l2 : Float64
    return 0.0 if @delta_sq.zero?
    Math.sqrt(@delta_sq / @ref_sq)
  end

  def close
    @file.close
  end
end

# Ascending ID breaks ties. Keep only five candidates per row.
private def top5(row)
  top = [] of Int32
  row.each_with_index do |x, i|
    next if top.size == 5 && x <= row[top.last]
    index = top.index { |j| x > row[j] } || top.size
    top.insert(index, i)
    top.pop if top.size > 5
  end
  top
end

private def logit_bytes(session) : Bytes
  row = session.logits
  raise "Nonfinite replay logits" unless row.all?(&.finite?)
  Slice.new(row.to_unsafe, row.size).to_unsafe_bytes.dup
end

private def verify(weights, dir : String) : Bool
  run = JSON.parse(File.read(File.join(dir, "run.json")))
  unless run["schema"].as_i == 1 && run["llama_commit"].as_s == "c7a2009584dce855eb7dece379010e89f1ceb521" &&
         run["kv_mode"].as_s == "per_loop" && run["kv_dtype"].as_s == "f16" &&
         run["context"].as_i == 4096 && run["batch"].as_i == 1 && run["flash"].as_i == 0 && !run["steps"].as_bool
    raise "Expected a pinned per-loop FP16 fused graph trace"
  end
  ids = run["ids"].as_a.map(&.as_i)
  raise "Invalid trace length" unless ids.size.in?(1..4096)
  manifest = {} of String => JSON::Any
  File.each_line(File.join(dir, "manifest.jsonl")) do |line|
    entry = JSON.parse(line)
    name = entry["name"].as_s
    raise "Duplicate trace name #{name}" if manifest.has_key?(name)
    manifest[name] = entry
  end
  loops = run["loops"].as_i
  session = ML::Dory2::Metal::Session.new(weights, loops)
  stats = {} of String => Comparison
  required = %w(dory_gdp_input-0 dory_gdp_v_proj-0 dory_gdp_k_proj-0 dory_gdp_q_proj-0
    dory_gdp_gated_norm-0 dory_gdp_out-0 l_out-0 l_out-1 l_out-5 l_out-13 result_norm logits)
  loops.times do |i|
    required << "l_out-#{14 + 24 * i}" << "dory_loop_state-#{i}"
  end
  begin
    first_mismatch = nil.as(Int32?)
    exact_top5 = overlap = 0
    min_margin = Float64::INFINITY
    puts "trace=#{File.basename(dir)} L=#{loops} tokens=#{ids.size}"
    ids.each_with_index do |id, pos|
      greedy = session.append([id], trace: true)
      rows = session.trace_values
      rows["logits"] = session.logits
      required.each { |name| raise "Missing native trace #{name} at #{pos}" unless rows.has_key?(name) }
      rows.each do |name, actual|
        metric = stats[name] ||= Comparison.new(dir, name, manifest[name], ids.size, actual.size)
        reference = metric.add(actual)
        next unless name == "logits"
        a, b = top5(reference), top5(actual)
        raise "Metal argmax disagrees with readback at #{pos}" unless b[0] == greedy
        first_mismatch ||= pos unless a[0] == greedy
        exact_top5 += 1 if a == b
        overlap += (a & b).size
        margin = reference[a[0]] - reference[a[1]]
        min_margin = Math.min(min_margin, margin.to_f64)
        puts "position=#{pos} reference=#{a.join(',')} native=#{b.join(',')} margin=#{margin} native_margin=#{actual[b[0]] - actual[b[1]]}"
      end
    end
    last = logit_bytes(session)
    if ids.size < session.context
      session.append([42])
      after = logit_bytes(session)
    end
    session.reset
    session.append(ids)
    same = last == logit_bytes(session)
    if after
      session.append([42])
      same = false unless after == logit_bytes(session)
    end
    ok = first_mismatch.nil? && same
    stats.each do |name, metric|
      limit = name == "l_out-0" ? 0.005 : 0.03
      pass = metric.relative_l2 <= limit && (name != "logits" || metric.max_abs <= 0.5)
      puts "tensor=#{name} max_abs=#{metric.max_abs} relative_l2=#{metric.relative_l2} pass=#{pass}"
      ok = false unless pass
    end
    puts "summary=#{File.basename(dir)} prefill_bitwise=#{same} exact_top5=#{exact_top5}/#{ids.size} overlap=#{overlap}/#{5 * ids.size} min_margin=#{min_margin} first_greedy_mismatch=#{first_mismatch || "none"} pass=#{ok}"
    ok
  ensure
    stats.each_value(&.close)
    session.close
  end
end

abort "Usage: dory2_verify MODEL.gguf TRACE_DIR [TRACE_DIR ...]" if ARGV.size < 2
lease = ML::Metal::ProcessLease.acquire
begin
  weights = ML::Dory2::Metal::Weights.new(ARGV.shift)
  begin
    passed = ARGV.map { |dir| verify(weights, dir) }.all?
  ensure
    weights.close
  end
ensure
  lease.close
end
exit 1 unless passed
