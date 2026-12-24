require "spec"
require "json"
require "../src/ml/models/dory2/inspector"
require "../src/ml/models/dory2/gdp"
require "../src/ml/models/dory2/metal/gdp"
require "../src/ml/metal/process_lease"

private alias RefConfig = ML::Dory2::GDP::Config
private alias RefTrace = ML::Dory2::GDP::Trace
private alias RefScalar = ML::Dory2::GDP::Scalar

private def ref_values(path : String, count : Int32) : Array(Float32)
  raise "Unexpected reference size for #{path}" unless File.size(path) == count.to_i64 * 4
  File.open(path, "rb") do |io|
    Array(Float32).new(count) { io.read_bytes(Float32, IO::ByteFormat::LittleEndian) }
  end
end

private class RefStats
  property max_abs = 0.0
  property error_sq = 0.0
  property reference_sq = 0.0

  def add(actual : Array(Float32), reference : Array(Float32)) : Nil
    raise "Reference shape mismatch #{actual.size} != #{reference.size}" unless actual.size == reference.size
    actual.size.times do |i|
      a = actual[i].to_f64
      b = reference[i].to_f64
      raise "Nonfinite reference comparison at #{i}" unless a.finite? && b.finite?
      e = a - b
      @max_abs = Math.max(@max_abs, e.abs)
      @error_sq += e * e
      @reference_sq += b * b
    end
  end

  def relative_l2 : Float64
    Math.sqrt(@error_sq / Math.max(@reference_sq, 1.0e-30))
  end
end

private class RefMetrics
  @metrics = {} of String => RefStats

  def add(name : String, actual : Array(Float32), reference : Array(Float32)) : Nil
    (@metrics[name] ||= RefStats.new).add(actual, reference)
  end

  def verify(name : String, abs_limit : Float64, relative_limit : Float64) : Nil
    stats = @metrics[name]? || raise "Missing comparison #{name}"
    puts "Dory2 GDP #{name}: max_abs=#{stats.max_abs}, relative_l2=#{stats.relative_l2}"
    stats.max_abs.should be < abs_limit
    stats.relative_l2.should be < relative_limit
  end
end

# Matrix rows use GGUF's contiguous input dimension.
private def ref_project(weight : Array(Float32), input : Array(Float32), rows : Int32) : Array(Float32)
  raise "Projection shape mismatch" unless weight.size == rows * input.size
  Array(Float32).new(rows) do |r|
    acc = 0.0_f32
    input.size.times { |i| acc += weight[r * input.size + i] * input[i] }
    acc
  end
end

private def ref_expand_qk(x : Array(Float32), c : RefConfig) : Array(Float32)
  Array(Float32).new(c.value_heads * c.key_size) do |i|
    h = i // c.key_size
    kh = h // (c.value_heads // c.key_heads)
    x[kh * c.key_size + i % c.key_size]
  end
end

private def ref_expand_keys(x : Array(Float32), c : RefConfig) : Array(Float32)
  Array(Float32).new(c.steps * c.value_heads * c.key_size) do |i|
    s = i // (c.value_heads * c.key_size)
    h = (i // c.key_size) % c.value_heads
    kh = h // (c.value_heads // c.key_heads)
    x[s * c.key_dim + kh * c.key_size + i % c.key_size]
  end
end

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  private alias RefGPU = ML::Dory2::Metal::GDPBlock
  private alias RefView = ML::Dory2::View

  private def ref_gpu_read(buffer : ML::MetalBuffer) : Array(Float32)
    copy = ML::MetalBuffer.new(buffer.size)
    begin
      ML::Metal::Dispatch.execute_blit { |blit| blit.copy_buffer(buffer, 0, copy, 0, buffer.size.to_i32) }
      copy.read((buffer.size // 4).to_i32)
    ensure
      copy.release
    end
  end

  private class RefMetalReplay
    @buffers = [] of ML::MetalBuffer
    @block : RefGPU
    @conv : ML::MetalBuffer
    @bias : ML::MetalBuffer
    @a : ML::MetalBuffer
    @norm : ML::MetalBuffer
    @workspace : ML::MetalBuffer
    @output : ML::MetalBuffer
    @trace : ML::MetalBuffer
    @conv_trace : ML::MetalBuffer

    def initialize(@c : RefConfig, history : Array(Float32), state : Array(Float32),
                   conv : Array(Float32), bias : Array(Float32), a : Array(Float32), norm : Array(Float32),
                   fused : Bool = false)
      @block = RefGPU.new(@c, fused: fused)
      h = upload(history)
      s = upload(state)
      ML::Metal::Dispatch.execute_blit do |blit|
        blit.copy_buffer(h, 0, @block.history, 0, h.size.to_i32)
        blit.copy_buffer(s, 0, @block.state, 0, s.size.to_i32)
      end
      @block.mark_restored!
      @conv = upload(conv)
      @bias = upload(bias)
      @a = upload(a)
      @norm = upload(norm)
      @workspace = allocate(@block.workspace_bytes)
      @output = allocate(@c.value_dim.to_i64 * 4)
      @trace = allocate(@block.trace_bytes)
      @conv_trace = allocate(@block.convolution_trace_bytes)
    end

    def step(mixed : Array(Float32), z : Array(Float32), alpha : Array(Float32), beta : Array(Float32))
      m = ML::MetalBuffer.from_array(mixed)
      zz = ML::MetalBuffer.from_array(z)
      aa = ML::MetalBuffer.from_array(alpha)
      bb = ML::MetalBuffer.from_array(beta)
      begin
        command = ML::Metal::CommandBuffer.new
        encoder = ML::Metal::ComputeEncoder.new(command, concurrent: true)
        begin
          @block.encode_core(encoder, RefView.new(m), RefView.new(zz), RefView.new(aa), RefView.new(bb),
            RefView.new(@conv), RefView.new(@bias), RefView.new(@a), RefView.new(@norm),
            RefView.new(@output), RefView.new(@workspace), RefView.new(@trace), RefView.new(@conv_trace))
        ensure
          encoder.end_encoding
        end
        command.commit_and_wait
        {
          @output.read(@c.value_dim),
          @workspace.read(@c.mixed_dim),
          @trace.read((@block.trace_bytes // 4).to_i32),
          @conv_trace.read(@c.mixed_dim * 2),
        }
      ensure
        bb.release
        aa.release
        zz.release
        m.release
      end
    end

    def final_state
      {ref_gpu_read(@block.history), ref_gpu_read(@block.state)}
    end

    def close : Nil
      @block.close
      @buffers.reverse_each &.release
      @buffers.clear
    end

    private def upload(values : Array(Float32)) : ML::MetalBuffer
      buffer = ML::MetalBuffer.from_array(values)
      @buffers << buffer
      buffer
    end

    private def allocate(bytes : Int64) : ML::MetalBuffer
      buffer = ML::MetalBuffer.new(bytes)
      @buffers << buffer
      buffer
    end
  end
{% end %}

describe "Dory2 first GDP reference replay" do
  it "replays the captured five-token layer against scalar and optional Metal" do
    pending!("Set DORY2_REFERENCE_TESTS=1 to read the local GGUF and reference") unless ENV["DORY2_REFERENCE_TESTS"]? == "1"
    root = ENV["DORY2_MODEL_DIR"]? || "/opt/mldata_ssd/models/dory2"
    dir = File.join(root, "reference", "l2")
    run = JSON.parse(File.read(File.join(dir, "run.json")))
    run["llama_commit"].as_s.should eq("c7a2009584dce855eb7dece379010e89f1ceb521")
    run["loops"].as_i.should eq(2)
    run["ids"].as_a.map(&.as_i).should eq([1, 42, 123, 456, 789])
    run["kv_mode"].as_s.should eq("per_loop")
    steps_dir = ENV["DORY2_REFERENCE_STEPS_DIR"]? || File.join(root, "reference", "l2-steps")
    have_steps = File.file?(File.join(steps_dir, "run.json"))
    raise "Missing requested step reference at #{steps_dir}" if ENV["DORY2_REFERENCE_STEPS_DIR"]? && !have_steps
    step_manifest = {} of String => JSON::Any
    if have_steps
      step_run = JSON.parse(File.read(File.join(steps_dir, "run.json")))
      ["schema", "llama_commit", "loops", "kv_mode", "kv_dtype", "context", "batch", "flash", "ids"].each do |key|
        step_run[key].should eq(run[key])
      end
      step_run["steps"].as_bool.should be_true
      File.each_line(File.join(steps_dir, "manifest.jsonl")) do |line|
        entry = JSON.parse(line)
        step_manifest[entry["name"].as_s] = entry
      end
    end
    inspector = ML::Dory2::Inspector.new(File.join(root, "NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf"), mmap_tensors: true)
    begin
      c = RefConfig.new
      n = 5
      hidden = inspector.config.hidden_size
      hidden.should eq(3072)
      conv = inspector.gguf.read_tensor_f32(inspector.tensor("blk.0.ssm_conv1d.weight"))
      bias = inspector.gguf.read_tensor_f32(inspector.tensor("blk.0.ssm_dt.bias"))
      a = inspector.gguf.read_tensor_f32(inspector.tensor("blk.0.ssm_a"))
      norm = inspector.gguf.read_tensor_f32(inspector.tensor("blk.0.ssm_norm.weight"))
      alpha_w = inspector.gguf.read_tensor_f32(inspector.tensor("blk.0.ssm_alpha.weight"))
      beta_w = inspector.gguf.read_tensor_f32(inspector.tensor("blk.0.ssm_beta.weight"))
      read = ->(name : String, count : Int32) { ref_values(File.join(dir, "dory_gdp_#{name}-0.f32"), count) }
      inputs = read.call("input", n * hidden)
      vp = read.call("v_proj", n * c.steps * c.value_dim)
      kp = read.call("k_proj", n * c.steps * c.key_dim)
      qp = read.call("q_proj", n * c.key_dim)
      z = read.call("gate", n * c.value_dim)
      conv_input = read.call("conv_input", (n + c.conv_width - 1) * c.mixed_dim)
      conv_raw = read.call("conv", n * c.mixed_dim)
      conv_silu = read.call("conv_silu", n * c.mixed_dim)
      q = read.call("q", n * c.steps * c.value_heads * c.key_size)
      k = read.call("k", n * c.steps * c.value_heads * c.key_size)
      v = read.call("v", n * c.steps * c.value_dim)
      decay = read.call("decay", n * c.steps * c.value_heads)
      beta = read.call("beta", n * c.steps * c.value_heads)
      initial_state = read.call("state_in", c.state_elements)
      final_state = read.call("state_out", c.state_elements)
      delta_out = read.call("delta_out", n * c.steps * c.value_dim)
      normalized = read.call("gated_norm", n * c.value_dim)
      history = Array(Float32).new(c.history_elements) do |i|
        ch = i // (c.conv_width - 1)
        t = i % (c.conv_width - 1)
        conv_input[ch * (n + c.conv_width - 1) + t]
      end
      scalar = RefScalar.new(c)
      scalar.restore!(history, initial_state)
      metrics = RefMetrics.new

      {% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
        lease = nil.as(ML::Metal::ProcessLease?)
        gpu = nil.as(RefMetalReplay?)
        if ENV["DORY2_GPU_TESTS"]? == "1"
          lease = ML::Metal::ProcessLease.acquire
          fused = ENV["DORY2_GDP_FUSED"]? == "1"
          puts "Dory2 GDP Metal variant=#{fused ? "fused" : "baseline"}"
          gpu = RefMetalReplay.new(c, history, initial_state, conv, bias, a, norm, fused: fused)
        end
      {% end %}

      begin
        n.times do |t|
          mixed = vp[t * c.steps * c.value_dim, c.steps * c.value_dim] +
                  kp[t * c.steps * c.key_dim, c.steps * c.key_dim] +
                  qp[t * c.key_dim, c.key_dim]
          # Check captured concatenation independently of the projections.
          c.mixed_dim.times do |ch|
            conv_input[ch * (n + c.conv_width - 1) + c.conv_width - 1 + t].should eq(mixed[ch])
          end
          zz = z[t * c.value_dim, c.value_dim]
          input = inputs[t * hidden, hidden]
          alpha = ref_project(alpha_w, input, c.value_heads)
          b = ref_project(beta_w, input, c.steps * c.value_heads)
          trace = RefTrace.new
          output = scalar.step(mixed, zz, alpha, b, conv, bias, a, norm, trace)
          metrics.add("scalar/conv", trace.convolution_raw, conv_raw[t * c.mixed_dim, c.mixed_dim])
          metrics.add("scalar/silu", trace.convolution_silu, conv_silu[t * c.mixed_dim, c.mixed_dim])
          metrics.add("scalar/q", ref_expand_qk(trace.query, c) * c.steps, q[t * c.steps * c.value_heads * c.key_size, c.steps * c.value_heads * c.key_size])
          metrics.add("scalar/k", ref_expand_keys(trace.keys, c), k[t * c.steps * c.value_heads * c.key_size, c.steps * c.value_heads * c.key_size])
          metrics.add("scalar/v", trace.convolution[0, c.steps * c.value_dim], v[t * c.steps * c.value_dim, c.steps * c.value_dim])
          log_decay = trace.decay_log + Array(Float32).new((c.steps - 1) * c.value_heads, 0.0_f32)
          metrics.add("scalar/decay", log_decay, decay[t * c.steps * c.value_heads, c.steps * c.value_heads])
          metrics.add("scalar/beta", trace.beta, beta[t * c.steps * c.value_heads, c.steps * c.value_heads])
          metrics.add("scalar/delta", trace.raw_outputs.flatten, delta_out[t * c.steps * c.value_dim, c.steps * c.value_dim])
          metrics.add("scalar/norm", output, normalized[t * c.value_dim, c.value_dim])

          # The optional diagnostic graph executes the same updates separately,
          # exposing each state and raw output from the pinned llama.cpp oracle.
          step_refs = [] of Tuple(Array(Float32), Array(Float32))
          if have_steps
            c.steps.times do |s|
              suffix = "t#{t.to_s.rjust(3, '0')}_s#{s}-0"
              state_name = t == n - 1 && s == c.steps - 1 ? "dory_gdp_state_out-0" : "dory_gdp_step_state_#{suffix}"
              out_name = "dory_gdp_step_out_#{suffix}"
              state_entry = step_manifest[state_name]? || raise "Missing #{state_name} in manifest"
              out_entry = step_manifest[out_name]? || raise "Missing #{out_name} in manifest"
              {state_entry, out_entry}.each do |entry|
                entry["dtype"].as_s.should eq("f32le")
                entry["file"].as_s.should eq("#{entry["name"].as_s}.f32")
              end
              state_entry["shape"].as_a.map(&.as_i).should eq([c.key_size, c.value_size, c.value_heads, 1])
              out_entry["shape"].as_a.map(&.as_i).should eq([c.value_size, c.value_heads, 1, 1])
              state_ref = ref_values(File.join(steps_dir, state_entry["file"].as_s), c.state_elements)
              out_ref = ref_values(File.join(steps_dir, out_entry["file"].as_s), c.value_dim)
              step_refs << {state_ref, out_ref}
              metrics.add("scalar/ref_step_state_s#{s}", trace.states[s], state_ref)
              metrics.add("scalar/ref_step_out_s#{s}", trace.raw_outputs[s], out_ref)
            end
          end

          {% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
            if metal = gpu
              gout, gconv, gtrace, graw = metal.step(mixed, zz, alpha, b)
              metrics.add("metal/conv", graw[0, c.mixed_dim], trace.convolution_raw)
              metrics.add("metal/silu", graw[c.mixed_dim, c.mixed_dim], trace.convolution_silu)
              metrics.add("metal/qk", gconv, trace.convolution)
              expected_trace = trace.states.flatten + trace.raw_outputs.flatten
              metrics.add("metal/substeps", gtrace, expected_trace)
              k_start = c.steps * c.value_dim
              q_start = k_start + c.steps * c.key_dim
              qk_count = c.steps * c.value_heads * c.key_size
              metrics.add("metal/ref_conv", graw[0, c.mixed_dim], conv_raw[t * c.mixed_dim, c.mixed_dim])
              metrics.add("metal/ref_silu", graw[c.mixed_dim, c.mixed_dim], conv_silu[t * c.mixed_dim, c.mixed_dim])
              metrics.add("metal/ref_q", ref_expand_qk(gconv[q_start, c.key_dim], c) * c.steps, q[t * qk_count, qk_count])
              metrics.add("metal/ref_k", ref_expand_keys(gconv[k_start, c.steps * c.key_dim], c), k[t * qk_count, qk_count])
              metrics.add("metal/ref_v", gconv[0, c.steps * c.value_dim], v[t * c.steps * c.value_dim, c.steps * c.value_dim])
              delta_start = c.steps * c.state_elements
              metrics.add("metal/ref_delta", gtrace[delta_start, c.steps * c.value_dim], delta_out[t * c.steps * c.value_dim, c.steps * c.value_dim])
              step_refs.each_with_index do |(state_ref, out_ref), s|
                metrics.add("metal/ref_step_state_s#{s}", gtrace[s * c.state_elements, c.state_elements], state_ref)
                metrics.add("metal/ref_step_out_s#{s}", gtrace[delta_start + s * c.value_dim, c.value_dim], out_ref)
              end
              metrics.add("metal/norm", gout, normalized[t * c.value_dim, c.value_dim])
            end
          {% end %}
        end
        metrics.add("scalar/state", scalar.state, final_state)
        final_history = Array(Float32).new(c.history_elements) do |i|
          ch = i // (c.conv_width - 1)
          t = i % (c.conv_width - 1)
          conv_input[ch * (n + c.conv_width - 1) + n + t]
        end
        metrics.add("scalar/history", scalar.history, final_history)
        {% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
          if metal = gpu
            h, s = metal.final_state
            metrics.add("metal/history", h, final_history)
            metrics.add("metal/state", s, final_state)
          end
        {% end %}
        ["conv", "silu", "q", "k", "v", "decay", "beta", "delta", "norm", "state", "history"].each do |stage|
          # The decay projection includes a long FP32 dot product. Other
          # comparisons use tighter limits based on the captured five tokens.
          abs_limit = stage == "decay" ? 1.5e-5 : 2.0e-6
          rel_limit = stage == "decay" ? 5.0e-6 : 3.0e-6
          metrics.verify("scalar/#{stage}", abs_limit, rel_limit)
        end
        if have_steps
          c.steps.times do |s|
            ["state", "out"].each { |stage| metrics.verify("scalar/ref_step_#{stage}_s#{s}", 2.0e-6, 3.0e-6) }
          end
        end
        {% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
          if gpu
            if have_steps
              c.steps.times do |s|
                ["state", "out"].each { |stage| metrics.verify("metal/ref_step_#{stage}_s#{s}", 2.0e-6, 3.0e-6) }
              end
            end
            ["conv", "silu", "qk", "substeps", "ref_conv", "ref_silu", "ref_q", "ref_k", "ref_v", "ref_delta", "norm", "state", "history"].each do |stage|
              metrics.verify("metal/#{stage}", 2.0e-6, 3.0e-6)
            end
          end
        {% end %}
      ensure
        {% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
          gpu.try &.close
          lease.try &.close
        {% end %}
      end
    ensure
      inspector.close
    end
  end
end
