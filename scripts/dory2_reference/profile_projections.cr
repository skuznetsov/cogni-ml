# Replay native projections or the selected G32 Stripe or Six FFN up visits.
# bench_projections.py gates each window on fresh device-wide idle samples.
# Candidates keep the production bindings. Read the selected schedule from
# each source separately, as the baseline and candidate can use different grids.
require "./g32_trial"
require "./g32_six_probe_data"

private alias Dory = ML::Dory2::Metal
private alias Metal = ML::Metal
private alias View = ML::Dory2::View

private LAYERS     =  8
private REPEATS    = 48
private COMMANDS   = 32
private SIX_LAYERS = [3, 6, 8, 13, 15, 20, 22, 34]
# Pre-encode at most 32 buffers. Holding 100 before the first commit
# blocks commandBuffer allocation on M2 Max. Keep 12,000 timed visits.
private STRIPE_CALLS    = 480
private STRIPE_COMMANDS =  25

private def ns : Int64
  raise "clock_gettime failed" unless LibC.clock_gettime(LibC::CLOCK_MONOTONIC_RAW, out t) == 0
  t.tv_sec.to_i64 * 1_000_000_000 + t.tv_nsec
end

# The captured library prefixes are produced by Ops and G32::Sources.
# Preserve the fixed two-row Q4 and one-row Six contracts of this replay.
private def projection_threads(mode : String, source : String) : Int32
  case mode
  when "up"
    return 96 if source.includes?("#define DORY2_UP_TRIO 1\n")
    return 128 if source.includes?("#define DORY2_UP_QUAD 1\n")
  when "six"
    return 96 if source.includes?("#define DORY2_G32_SIX_TRIO 1\n")
  when "q6"
    return 128 if source.includes?("#define DORY2_GDP_WEAVE_PAIR 1\n")
  end
  64
end

# Match Ops#project_rows and Ops#gdp_projections in their single-token decode
# branches. Direct pipeline selection permits two sources with the same entry
# point, while the production Ops uses a name-keyed pipeline cache.
private def encode(mode : String, arm : String, pipe : Metal::ComputePipeline, threads : Int32,
                   input : View, banks : Array(Array(View)), outputs : Array(Array(View)), repeats : Int32) : Metal::CommandBuffer
  raise "wrong pipeline for #{arm}" unless pipe.name == arm
  cmd = Metal::CommandBuffer.new
  begin
    enc = Metal::ComputeEncoder.new(cmd)
    calls = 0
    begin
      repeats.times do
        banks.each_with_index do |weights, i|
          enc.set_pipeline(pipe)
          if mode.in?("stripe", "six")
            weights[0].bind(enc, 0)
            input.slice(i * 3072, 3072).bind(enc, 1)
            outputs[i][0].bind(enc, 2, Metal::BufferAccess::Write)
            enc.dispatch_threadgroups({1, 12288 // (threads // 32), 1}, {threads, 1, 1})
          elsif mode == "up"
            weights[0].bind(enc, 0)
            input.bind(enc, 1)
            outputs[i][0].bind(enc, 2, Metal::BufferAccess::Write)
            enc.set_value(3072_u32, 3)
            enc.set_value(12288_u32, 4)
            enc.set_value(1_u32, 5)
            enc.dispatch_threadgroups({1, 12288 // (2 * (threads // 32)), 1}, {threads, 1, 1})
          else
            weights.each_with_index { |weight, j| weight.bind(enc, j) }
            input.bind(enc, 6)
            outputs[i].each_with_index { |view, j| view.bind(enc, 7 + j, Metal::BufferAccess::Write) }
            v_groups = mode == "q6" ? 9216 // 6 : 9216 // 4
            groups = v_groups + (1536 + 512 + 3072 + 96 + 288) // 4
            enc.dispatch_threadgroups({1, groups * 64 // threads, 1}, {threads, 1, 1})
          end
          calls += 1
        end
      end
      raise "selected pipeline was not dispatched" unless calls == repeats * banks.size
    ensure
      enc.end_encoding
    end
  rescue ex
    cmd.discard
    raise ex
  end
  cmd
end

private def check_outputs(outputs : Array(Array(View)), sizes : Array(Int32),
                          reference : Array(Array(Array(Float32))), initial : Bool) : Nil
  outputs.each_with_index do |parts, layer|
    parts.each_with_index do |view, part|
      values = view.buffer.read(sizes[part])
      words = values.to_unsafe.as(UInt32*)
      if initial
        raise "constant projection layer=#{layer} part=#{part}" if values.all? { |v| v == values[0] }
        values.each_with_index { |v, i| raise "nonfinite layer=#{layer} part=#{part} index=#{i}" unless v.finite? }
        reference[layer][part] = values
      else
        expected = reference[layer][part]
        bits = expected.to_unsafe.as(UInt32*)
        values.each_with_index do |v, i|
          unless v.finite? && expected[i].finite? && words[i] == bits[i]
            raise "mismatch layer=#{layer} part=#{part} index=#{i}"
          end
        end
      end
    end
  end
end

private def native_projection(mode : String, root : String, candidate : String, weights : Dory::Weights)
  up = mode == "up"
  key = up ? "ffn_up" : "attn_v"
  layers = weights.inspector.config.layout(2, ML::Dory2::CacheMode::PerLoop).layers
  physical = if up
               layers.select(&.kind.mlp?).map(&.physical).uniq
             else
               layers.select(&.kind.gdp?).map(&.physical).uniq
             end
  physical = physical.select do |id|
    type = weights.inspector.tensor("blk.#{id}.#{key}.weight").type
    mode == "q6" ? type.q6_k? : type.q4_k?
  end.first(LAYERS)
  raise "need eight distinct physical layers" unless physical.size == LAYERS

  keys = up ? %w(ffn_up) : %w(attn_v attn_k attn_q attn_gate ssm_alpha ssm_beta)
  rows = up ? [12288] : [9216, 1536, 512, 3072, 96, 288]
  banks = physical.map do |id|
    keys.map_with_index do |key_name, j|
      name = "blk.#{id}.#{key_name}.weight"
      tensor = weights.inspector.tensor(name)
      weight = weights[name]
      valid_type = mode == "q6" && j == 0 ? tensor.type.q6_k? : tensor.type.q4_k?
      unless valid_type && tensor.dims == [3072_i64, rows[j].to_i64] &&
             weight.offset % 16 == 0 && weight.size == tensor.data_bytes
        raise "invalid projection #{name}"
      end
      weight
    end
  end

  kernel = up ? "dory2_mv_q4_k_relu2" : "dory2_gdp_#{mode}_k_decode"
  kernels = File.join(root, "src/ml/metal/kernels")
  paths = ["shared/gemm_q4k.metal", "shared/gemm_q56k.metal", "dory2/gdp_q4_decode.metal"]
  baseline = paths.map { |p| File.read(File.join(kernels, p)) }
  # A directory can replace the shared GEMV helpers along with the entry points.
  replacement = if File.directory?(candidate)
                  paths.map { |p| File.read(File.join(candidate, p)) }
                else
                  baseline[0, 2] + [File.read(candidate)]
                end
  sizes = up ? [12288] : [11264, 3072, 96, 288]
  values = Array(Float32).new(3072) { |j| ((j * 73 + j // 31) % 1013 - 506).to_f32 / 503 }
  {banks, kernel, baseline.join("\n"), replacement.join("\n"), sizes, values}
end

# Keep repeated physical matrices in logical L=2 visit order. Each visit
# uses its own captured input and output, even when the weights are shared.
private def stripe_projection(mode : String, trial : String, captures : String, candidate : String, weights : Dory::Weights)
  weights.install_trial(trial, mode)
  layers = weights.inspector.config.layout(2, ML::Dory2::CacheMode::PerLoop).layers
  visits = layers.select(&.kind.mlp?).map(&.physical).select { |id| weights.g32?("blk.#{id}.ffn_up.weight") }
  if mode == "six"
    raise "expected 12 visits to the eight Six matrices" unless visits.size == 12 && visits.uniq.sort == SIX_LAYERS
    kernel, source = "dory2_g32_six_up", Dory2Reference::G32::Sources::SIX
  else
    raise "expected 30 visits to 21 Stripe matrices" unless visits.size == 30 && visits.uniq.size == 21
    kernel, source = "dory2_g32_stripe_up", Dory2Reference::G32::Sources::STRIPE
  end
  routes = File.read_lines(File.join(captures, "routes.txt"))
  raise "wrong Stripe capture order" unless routes == visits.map_with_index { |id, i| "#{id} #{i}" }
  expected_bytes = mode == "six" ? Dory2Reference::G32::SIX_BYTES : Dory2Reference::G32::STRIPE_BYTES
  banks = visits.map do |id|
    view = weights.g32?("blk.#{id}.ffn_up.weight").not_nil!
    raise "invalid #{mode} view" unless view.size == expected_bytes && view.offset % 16 == 0
    [view]
  end
  values = Array(Float32).new(visits.size * 3072, 0_f32)
  File.open(File.join(captures, "x.bin")) do |file|
    file.read_fully(Slice.new(values.to_unsafe, values.size).to_unsafe_bytes)
    raise "invalid Stripe inputs" if file.read_byte || !values.all?(&.finite?)
    values.each_slice(3072) { |row| raise "constant Stripe input" if row.all? { |v| v == row[0] } }
  end
  {banks, kernel, source, File.read(candidate), [12288], values}
end

# Runs only on the private repacked Stripe buffers of this short-lived process.
# Repeated visits share a matrix. Transform and fingerprint each one just once.
private def prepare_probe(weights : Dory::Weights, data_mode : String) : Nil
  {% if flag?(:dory2_six_direct) || flag?(:dory2_six_mask) || flag?(:dory2_six_fold) || flag?(:dory2_six_lag) || flag?(:dory2_six_slim) || flag?(:dory2_six_trio) %}
    raise "Six probes require the default 64-thread Stripe layout"
  {% else %}
    SIX_LAYERS.each do |layer|
      view = weights.g32?("blk.#{layer}.ffn_up.weight").not_nil!
      unless view.offset == 0 && view.size == Dory2Reference::G32::STRIPE_BYTES
        raise "Expected a complete standalone Stripe matrix"
      end
      data = Bytes.new(view.buffer.contents.as(UInt8*), Dory2Reference::G32::STRIPE_BYTES)
      before = Digest::SHA256.hexdigest(data)
      Dory2Reference::G32::SixProbeData.prepare!(data, data_mode)
      after = data_mode == "original" ? before : Digest::SHA256.hexdigest(data)
      STDERR.puts "probe_data=#{data_mode} layer=#{layer} before=#{before} after=#{after}"
    end
  {% end %}
end

private def run(mode : String, projection, single : String?, probe : String? = nil) : Nil
  banks, kernel, baseline, replacement, sizes, values = projection
  raise "candidate equals baseline" if !probe && replacement == baseline
  pipes = {} of String => Metal::ComputePipeline
  threads = {} of String => Int32
  {"base" => baseline, "candidate" => replacement}.each do |arm, source|
    next if single && arm != single
    pipe = pipes[arm] = Metal::ComputePipeline.new(arm, source, kernel)
    threads[arm] = projection_threads(mode, source)
    raise "Six probes require 64 threads" if probe && threads[arm] != 64
    unless pipe.thread_execution_width == 32 && pipe.max_total_threads_per_threadgroup >= threads[arm]
      raise "unsupported SIMD geometry"
    end
  end

  input = View.new(ML::MetalBuffer.from_array(values))
  g32 = mode.in?("stripe", "six")
  command_count = g32 ? STRIPE_COMMANDS : COMMANDS
  repeats = g32 ? STRIPE_CALLS // banks.size : REPEATS
  outputs = Array.new(banks.size) { sizes.map { |size| View.new(ML::MetalBuffer.new(size.to_i64 * 4)) } }
  reference = Array.new(banks.size) { Array.new(sizes.size) { [] of Float32 } }
  begin
    4.times do |round|
      order = round.even? ? ["base", "candidate"] : ["candidate", "base"]
      order.each do |arm|
        next if single && arm != single
        # Reset before each window. A missing write remains NaN even if an
        # earlier window wrote the same value.
        outputs.each { |parts| parts.each_with_index { |v, j| v.buffer.write(Array(Float32).new(sizes[j], Float32::NAN)) } }
        commands = Array(Metal::CommandBuffer).new
        begin
          (round == 0 ? 1 : command_count).times do
            commands << encode(mode, arm, pipes[arm], threads[arm], input, banks, outputs, repeats)
          end
          puts "await_idle round=#{round} arm=#{arm}"
          STDOUT.flush
          raise "expected go on stdin" unless (STDIN.gets || "").strip == "go"
          start = ns
          gpu = commands.sum(&.commit_and_wait_gpu_elapsed_seconds)
          finish = ns
          unless gpu.finite? && gpu > 0 && gpu * 1e9 <= (finish - start) * 1.01
            raise "invalid GPU timing"
          end
          check_outputs(outputs, sizes, reference, round == 0 && (single != nil || arm == "base"))
          calls = commands.size * repeats * banks.size
          puts "sample round=#{round} arm=#{arm} calls=#{calls} gpu_ms=#{gpu * 1e3} start_ns=#{start} end_ns=#{finish}"
          STDOUT.flush
        ensure
          commands.each { |cmd| cmd.discard unless cmd.committed? }
        end
      end
    end
    if single
      # Every timed window already matched this process's finite warmup.
      # Hash the raw bytes of each complete output in layer and binding order.
      digest = Digest::SHA256.hexdigest do |hash|
        reference.each do |parts|
          parts.each { |values| hash.update(Slice.new(values.to_unsafe, values.size).to_unsafe_bytes) }
        end
      end
      # A diagnostic hash certifies repeatability, never inference parity.
      puts probe ? "diagnostic #{probe} #{digest}" : "validated #{digest}"
    else
      puts "validated"
    end
    STDOUT.flush
  ensure
    outputs.each { |parts| parts.each { |v| v.buffer.release } }
    input.buffer.release
  end
end

begin
  probe = nil
  if ARGV[0]? == "six-probe"
    unless ARGV.size == 6 && Dory2Reference::G32::SixProbeData::MODES.includes?(ARGV[5])
      raise "usage: profile_projections six-probe REPO_ROOT SHADER TRIAL CAPTURES original|identity|tiled"
    end
    probe = ARGV[5]
    single = "candidate"
  elsif ARGV[0]?.in?("stripe", "six")
    single = ARGV[5]?
    unless ARGV.size == 6 && single.in?("base", "candidate")
      raise "usage: profile_projections stripe|six REPO_ROOT CANDIDATE TRIAL CAPTURES base|candidate"
    end
  else
    single = ARGV[3]?
    unless ARGV.size.in?(3, 4) && ARGV[0].in?("up", "q4", "q6") && single.in?(nil, "base", "candidate")
      raise "usage: profile_projections up|q4|q6 REPO_ROOT CANDIDATE [base|candidate]"
    end
  end
  STDOUT.sync = true
  lease = Metal::ProcessLease.acquire
  begin
    weights = Dory::Weights.new(ENV["DORY2_Q4_GGUF"])
    begin
      raise "expected quantized weights" unless weights.inspector.quantized?
      mode = probe ? "six" : ARGV[0]
      root, candidate = File.expand_path(ARGV[1]), File.expand_path(ARGV[2])
      projection = if mode.in?("stripe", "six")
                     stripe_projection(mode, ARGV[3], ARGV[4], candidate, weights)
                   else
                     native_projection(mode, root, candidate, weights)
                   end
      prepare_probe(weights, probe) if probe
      run(mode, projection, single, probe)
    ensure
      weights.close
    end
  ensure
    lease.close
  end
rescue ex
  STDERR.puts "profile_projections: #{ex.message}"
  exit 1
end
