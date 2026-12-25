require "spec"
require "../src/ml/models/dory2/gdp"
require "../src/ml/models/dory2/metal/gdp"
require "../src/ml/metal/process_lease"

private alias GDPConfig = ML::Dory2::GDP::Config
private alias GDPScalar = ML::Dory2::GDP::Scalar
private alias GDPTrace = ML::Dory2::GDP::Trace

private def gdp_values(n : Int32, salt : Int32, scale : Float32 = 0.025_f32) : Array(Float32)
  Array(Float32).new(n) { |i| (((i * 37 + salt * 19 + (i // 7) * 11) % 101) - 50).to_f32 * scale }
end

private class GDPFixture
  getter conv : Array(Float32)
  getter bias : Array(Float32)
  getter a : Array(Float32)
  getter norm : Array(Float32)

  def initialize(@c : GDPConfig)
    @conv = gdp_values(@c.mixed_dim * @c.conv_width, 9, 0.012_f32)
    @bias = gdp_values(@c.value_heads, 10, 0.018_f32)
    @a = Array(Float32).new(@c.value_heads) { |i| -0.3_f32 - i.to_f32 * 0.045_f32 }
    @norm = gdp_values(@c.value_dim, 11, 0.008_f32).map { |x| x + 1.0_f32 }
  end

  def input(token : Int32)
    {
      gdp_values(@c.mixed_dim, token * 7 + 1, 0.018_f32),
      gdp_values(@c.value_dim, token * 3 + 2, 0.025_f32),
      gdp_values(@c.value_heads, token * 5 + 3, 0.025_f32),
      gdp_values(@c.steps * @c.value_heads, token * 11 + 4, 0.035_f32),
    }
  end

  def step(block : GDPScalar, token : Int32, trace : GDPTrace? = nil)
    mixed, z, alpha, beta = input(token)
    block.step(mixed, z, alpha, beta, @conv, @bias, @a, @norm, trace)
  end
end

# Independent Float64 oracle using an explicit dense transition matrix:
# S' = d S (I - beta k k^T) + beta v k^T.
# Optional mutations are deliberately wrong implementations for sensitivity tests.
private class GDPMatrixOracle
  getter state : Array(Float64)
  getter history : Array(Float64)
  getter states = [] of Array(Float64)
  getter raw = [] of Array(Float64)
  getter conv = [] of Float64

  def initialize(@c : GDPConfig, history : Array(Float32), state : Array(Float32),
                 @mutation : Symbol = :none)
    @history = history.map(&.to_f64)
    @state = state.map(&.to_f64)
  end

  def step(input, f : GDPFixture) : Array(Float32)
    mixed, z, alpha, beta = input
    c = @c
    @conv = Array(Float64).new(c.mixed_dim) do |ch|
      acc = 0.0
      c.conv_width.times do |t|
        x = t == c.conv_width - 1 ? mixed[ch].to_f64 : @history[ch * (c.conv_width - 1) + t]
        acc += x * f.conv[ch * c.conv_width + t].to_f64
      end
      acc / (1.0 + Math.exp(-acc))
    end
    @history = Array(Float64).new(c.history_elements) do |i|
      ch = i // (c.conv_width - 1)
      t = i % (c.conv_width - 1)
      t == c.conv_width - 2 ? mixed[ch].to_f64 : @history[i + 1]
    end
    kbase = c.steps * c.value_dim
    qbase = kbase + c.steps * c.key_dim
    ((c.steps + 1) * c.key_heads).times do |h|
      off = kbase + h * c.key_size
      n = Math.sqrt(1.0e-6 + c.key_size.times.sum(0.0) { |i| @conv[off + i] ** 2 })
      c.key_size.times { |i| @conv[off + i] /= n }
    end
    @states = [] of Array(Float64)
    @raw = [] of Array(Float64)
    c.steps.times do |s|
      src = @mutation == :reverse ? c.steps - s - 1 : s
      c.value_heads.times do |h|
        kh = @mutation == :modulo ? h % c.key_heads : h // (c.value_heads // c.key_heads)
        x = alpha[h].to_f64 + f.bias[h].to_f64
        decay = 1.0
        if s == 0 || @mutation == :repeated_decay
          decay = Math.exp(Math.log(1.0 + Math.exp(x)) * f.a[h].to_f64)
        end
        b = 1.0 / (1.0 + Math.exp(-beta[src * c.value_heads + h].to_f64))
        k = @conv[kbase + src * c.key_dim + kh * c.key_size, c.key_size]
        c.value_size.times do |j|
          row = (h * c.value_size + j) * c.key_size
          v = @conv[src * c.value_dim + h * c.value_size + j]
          old = @state[row, c.key_size]
          c.key_size.times do |col|
            sum = 0.0
            c.key_size.times do |i|
              transition = decay * ((i == col ? 1.0 : 0.0) - b * k[i] * k[col])
              sum += old[i] * transition
            end
            @state[row + col] = sum + b * v * k[col]
          end
        end
      end
      @states << @state.dup
      @raw << Array(Float64).new(c.value_dim) do |i|
        h = i // c.value_size
        kh = @mutation == :modulo ? h % c.key_heads : h // (c.value_heads // c.key_heads)
        row = i * c.key_size
        c.key_size.times.sum(0.0) { |k| @state[row + k] * @conv[qbase + kh * c.key_size + k] } / Math.sqrt(c.key_size.to_f64)
      end
    end
    gated = Array(Float64).new(c.value_dim) do |i|
      zz = z[i].to_f64
      @raw.last[i] * zz / (1.0 + Math.exp(-zz))
    end
    width = c.value_dim // c.key_heads
    c.key_heads.times do |g|
      off = g * width
      rms = Math.sqrt(width.times.sum(0.0) { |i| gated[off + i] ** 2 } / width + c.norm_eps.to_f64)
      width.times { |i| gated[off + i] *= f.norm[off + i].to_f64 / rms }
    end
    gated.map(&.to_f32)
  end
end

private def gdp_delta(a : Array(Float32), b : Array(Float32)) : Float32
  raise "length mismatch" unless a.size == b.size
  a.size.times.reduce(0.0_f32) { |m, i| Math.max(m, (a[i] - b[i]).abs) }
end

private def gdp_seed(c : GDPConfig)
  {gdp_values(c.history_elements, 71, 0.008_f32), gdp_values(c.state_elements, 72, 0.004_f32)}
end

describe ML::Dory2::GDP::Scalar do
  it "checks dimensions, shapes and restoration before changing state" do
    expect_raises(ArgumentError) { GDPConfig.new(4, 3, 2, 8) }
    expect_raises(ArgumentError) { GDPConfig.new(0, 2, 2, 4) }
    expect_raises(ArgumentError) { GDPConfig.new(4, 2, 2, 4, 0) }
    expect_raises(ArgumentError) { GDPConfig.new(4, 2, 2, 4, 3, 1) }
    expect_raises(ArgumentError) { GDPConfig.new(4, 2, 2, 4, norm_eps: Float32::NAN) }
    c = GDPConfig.new(4, 2, 2, 4)
    block = GDPScalar.new(c)
    history, state = gdp_seed(c)
    block.restore!(history, state)
    history[0] = 100.0_f32
    block.history[0].should_not eq(history[0])
    old_state = block.state.dup
    expect_raises(ArgumentError) { block.restore!(history, [] of Float32) }
    block.state.should eq(old_state)
    f = GDPFixture.new(c)
    mixed, z, alpha, beta = f.input(0)
    expect_raises(ArgumentError) { block.step(mixed, z, alpha, beta[1..], f.conv, f.bias, f.a, f.norm) }
    block.state.should eq(old_state)
    block.reset!
    block.state.all?(&.zero?).should be_true
    block.history.all?(&.zero?).should be_true
  end

  it "matches an independent dense transition at every substep with nonzero history" do
    c = GDPConfig.new(4, 2, 3, 6)
    f = GDPFixture.new(c)
    hist, state = gdp_seed(c)
    scalar = GDPScalar.new(c)
    scalar.restore!(hist, state)
    oracle = GDPMatrixOracle.new(c, hist, state)
    max_error = 0.0_f32
    5.times do |token|
      trace = GDPTrace.new
      actual = f.step(scalar, token, trace)
      expected = oracle.step(f.input(token), f)
      max_error = Math.max(max_error, gdp_delta(actual, expected))
      actual.all?(&.finite?).should be_true
      trace.states.size.should eq(c.steps)
      c.steps.times do |s|
        expected_state = oracle.states[s].map(&.to_f32)
        max_error = Math.max(max_error, gdp_delta(trace.states[s], expected_state))
        trace.states[s].should eq(scalar.state) if s == c.steps - 1
      end
      max_error = Math.max(max_error, gdp_delta(trace.core, oracle.raw.last.map(&.to_f32)))
      max_error = Math.max(max_error, gdp_delta(trace.convolution, oracle.conv.map(&.to_f32)))
      max_error = Math.max(max_error, gdp_delta(scalar.history, oracle.history.map(&.to_f32)))
    end
    max_error.should be < 2.0e-5_f32
  end

  it "detects modulo head mapping, repeated decay and reversed substeps" do
    # Real grouping ratio, including value heads 0, 1, 11, 12 and 95.
    c = GDPConfig.new(3, 8, 2, 96)
    f = GDPFixture.new(c)
    hist, state = gdp_seed(c)
    correct = GDPMatrixOracle.new(c, hist, state)
    correct.step(f.input(3), f)
    [:modulo, :repeated_decay, :reverse].each do |mutation|
      wrong = GDPMatrixOracle.new(c, hist, state, mutation)
      wrong.step(f.input(3), f)
      gdp_delta(correct.state.map(&.to_f32), wrong.state.map(&.to_f32)).should be > 1.0e-5_f32
    end
    scalar = GDPScalar.new(c)
    scalar.restore!(hist, state)
    f.step(scalar, 3)
    [0, 1, 11, 12, 95].each do |h|
      first = h * c.value_size * c.key_size
      len = c.value_size * c.key_size
      gdp_delta(scalar.state[first, len], correct.state[first, len].map(&.to_f32)).should be < 2.0e-6_f32
    end
  end

  it "preserves outputs and state across sequence and chunk boundaries" do
    c = GDPConfig.new(4, 2, 3, 6)
    f = GDPFixture.new(c)
    hist, state = gdp_seed(c)
    reference = GDPScalar.new(c)
    reference.restore!(hist, state)
    outputs = Array(Array(Float32)).new
    snapshots = [] of Tuple(Array(Float32), Array(Float32))
    129.times do |t|
      outputs << f.step(reference, t)
      snapshots << {reference.history.dup, reference.state.dup}
    end
    [1, 3, 4, 5, 31, 32, 33, 127, 128, 129].each do |len|
      test = GDPScalar.new(c)
      test.restore!(hist, state)
      t = 0
      while t < len
        count = Math.min((t % 5) + 1, len - t)
        count.times do
          f.step(test, t).should eq(outputs[t])
          t += 1
        end
      end
      test.history.should eq(snapshots[len - 1][0])
      test.state.should eq(snapshots[len - 1][1])
    end
  end
end

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  private alias GDPView = ML::Dory2::View
  private alias GDPMetal = ML::Dory2::Metal::GDPBlock

  private def gdp_private_read(buffer : ML::MetalBuffer) : Array(Float32)
    copy = ML::MetalBuffer.new(buffer.size)
    begin
      ML::Metal::Dispatch.execute_blit do |blit|
        blit.copy_buffer(buffer, 0, copy, 0, buffer.size.to_i32)
      end
      copy.read((buffer.size // 4).to_i32)
    ensure
      copy.release
    end
  end

  private def gdp_restore(block : GDPMetal, history : Array(Float32), state : Array(Float32)) : Nil
    h = ML::MetalBuffer.from_array(history)
    s = ML::MetalBuffer.from_array(state)
    begin
      ML::Metal::Dispatch.execute_blit do |blit|
        blit.copy_buffer(h, 0, block.history, 0, h.size.to_i32)
        blit.copy_buffer(s, 0, block.state, 0, s.size.to_i32)
      end
      block.mark_restored!
    ensure
      s.release
      h.release
    end
  end

  # Run an entire command chain with identical inputs for each GPU variant.
  # All returned arrays are copied before the GPU resources are released.
  private def gdp_gpu_variant(c : GDPConfig, f : GDPFixture, history : Array(Float32),
                              state : Array(Float32), count : Int32, fused : Bool, traced : Bool,
                              *, queued : Bool = false)
    buffers = [] of ML::MetalBuffer
    block = nil.as(GDPMetal?)
    spare = nil.as(GDPMetal?)
    begin
      gpu = fused ? GDPMetal.new(c, fused: true) : GDPMetal.new(c)
      block = gpu
      spare = GDPMetal.new(c, fused: true) if queued
      gpu.fused?.should eq(fused)
      gdp_restore(gpu, history, state)
      mixed = [] of Float32
      z = [] of Float32
      alpha = [] of Float32
      beta = [] of Float32
      count.times do |t|
        m, zz, aa, bb = f.input(t)
        mixed.concat(m)
        z.concat(zz)
        alpha.concat(aa)
        beta.concat(bb)
      end
      upload = ->(values : Array(Float32)) do
        buf = ML::MetalBuffer.from_array(values)
        buffers << buf
        buf
      end
      m_buf = upload.call(mixed)
      z_buf = upload.call(z)
      a_buf = upload.call(alpha)
      b_buf = upload.call(beta)
      conv_buf = upload.call(f.conv)
      bias_buf = upload.call(f.bias)
      ssm_buf = upload.call(f.a)
      norm_buf = upload.call(f.norm)
      workspace = ML::MetalBuffer.new(gpu.workspace_bytes)
      output = ML::MetalBuffer.new(count.to_i64 * c.value_dim * 4)
      buffers.concat([workspace, output])
      trace_buf = traced ? ML::MetalBuffer.new(count.to_i64 * gpu.trace_bytes) : nil
      buffers << trace_buf if trace_buf
      trace_floats = (gpu.trace_bytes // 4).to_i32
      start = 0
      ([1, 3, 4, 5, 31, 32, 33, 127, 128, 129].select { |n| n < count } + [count]).each do |finish|
        command = ML::Metal::CommandBuffer.new
        encoder = ML::Metal::ComputeEncoder.new(command, concurrent: true)
        begin
          (start...finish).each do |t|
            trace_view = trace_buf.try { |buf| GDPView.new(buf).slice(t * trace_floats, trace_floats) }
            source = nil
            if spare
              source = gpu
              gpu = t.even? ? spare : block
            end
            gpu.encode_core(encoder,
              GDPView.new(m_buf).slice(t * c.mixed_dim, c.mixed_dim),
              GDPView.new(z_buf).slice(t * c.value_dim, c.value_dim),
              GDPView.new(a_buf).slice(t * c.value_heads, c.value_heads),
              GDPView.new(b_buf).slice(t * c.steps * c.value_heads, c.steps * c.value_heads),
              GDPView.new(conv_buf), GDPView.new(bias_buf), GDPView.new(ssm_buf), GDPView.new(norm_buf),
              GDPView.new(output).slice(t * c.value_dim, c.value_dim), GDPView.new(workspace), trace_view,
              source: source)
          end
        ensure
          encoder.end_encoding
        end
        command.commit_and_wait
        if spare && finish == 1
          # The first step may read the initial bank but must never update it.
          gdp_same_bits(gdp_private_read(block.history), history)
          gdp_same_bits(gdp_private_read(block.state), state)
        end
        start = finish
      end
      {
        output.read(count * c.value_dim),
        trace_buf.try { |buf| buf.read(count * trace_floats) } || [] of Float32,
        gdp_private_read(gpu.history),
        gdp_private_read(gpu.state),
      }
    ensure
      spare.try &.close
      block.try &.close
      buffers.reverse_each &.release
    end
  end

  private def gdp_same_bits(actual : Array(Float32), expected : Array(Float32)) : Nil
    actual.size.should eq(expected.size)
    actual.each_with_index do |value, i|
      unless value.finite? && value.unsafe_as(UInt32) == expected[i].unsafe_as(UInt32)
        raise "Dory2 queued GDP mismatch at #{i}: #{value} != #{expected[i]}"
      end
    end
  end

  describe ML::Dory2::Metal::GDPBlock do
    it "preserves the prior bank and every recurrent bit for fixed and general queued shapes" do
      pending!("Set DORY2_GPU_TESTS=1 to run the Metal bank differential") unless ENV["DORY2_GPU_TESTS"]? == "1"
      lease = ML::Metal::ProcessLease.acquire
      begin
        pending!("Metal device unavailable") unless ML::Metal::Device.init!
        # Exercise every channel of the queued post kernel against the
        # one-SIMD implementation, including an observable non-default epsilon.
        # Equal state dimensions alone cannot select the fixed head mapping.
        [GDPConfig.new, GDPConfig.new(norm_eps: 0.03125_f32),
         GDPConfig.new(64, 4, 32, 96), GDPConfig.new(33, 2, 3, 6)].each do |c|
          f = GDPFixture.new(c)
          history, state = gdp_seed(c)
          reference = gdp_gpu_variant(c, f, history, state, 5, true, false)
          queued = gdp_gpu_variant(c, f, history, state, 5, true, false, queued: true)
          # All five outputs, final convolution history and full FP32 state.
          {0, 2, 3}.each { |i| gdp_same_bits(queued[i], reference[i]) }
        end
      ensure
        lease.close
      end
    end

    it "checks fused updates against baseline GPU at SIMD and model boundaries" do
      pending!("Set DORY2_GPU_TESTS=1 to run the Metal A/B differential") unless ENV["DORY2_GPU_TESTS"]? == "1"
      lease = ML::Metal::ProcessLease.acquire
      begin
        pending!("Metal device unavailable") unless ML::Metal::Device.init!
        expect_raises(ArgumentError) { GDPMetal.new(GDPConfig.new(65, 1, 2, 2), fused: true) }
        expect_raises(ArgumentError) { GDPMetal.new(GDPConfig.new(64, 1, 2, 2, 2), fused: true) }
        configs = [1, 31, 32, 33, 63, 64].map { |k| GDPConfig.new(k, 2, 3, 6) }
        configs << GDPConfig.new
        max_output = 0.0_f32
        max_trace = 0.0_f32
        configs.each do |c|
          f = GDPFixture.new(c)
          history, initial = gdp_seed(c)
          count = c.value_heads == 96 ? 3 : (c.key_size == 33 ? 129 : 5)
          baseline = gdp_gpu_variant(c, f, history, initial, count, false, true)
          fused = gdp_gpu_variant(c, f, history, initial, count, true, true)
          quiet = gdp_gpu_variant(c, f, history, initial, count, true, false)
          {baseline, fused, quiet}.each do |result|
            {result[0], result[1], result[2], result[3]}.each do |values|
              values.all?(&.finite?).should be_true
            end
          end
          max_output = Math.max(max_output, gdp_delta(baseline[0], fused[0]))
          max_output = Math.max(max_output, gdp_delta(fused[0], quiet[0]))
          max_trace = Math.max(max_trace, gdp_delta(baseline[1], fused[1]))
          gdp_delta(baseline[2], fused[2]).should eq(0.0_f32)
          gdp_delta(fused[2], quiet[2]).should eq(0.0_f32)
          max_trace = Math.max(max_trace, gdp_delta(baseline[3], fused[3]))
          gdp_delta(fused[3], quiet[3]).should be < 2.0e-6_f32
        end
        max_output.should be < 2.0e-5_f32
        max_trace.should be < 2.0e-5_f32
        puts "Dory2 GDP Metal A/B: max output error=#{max_output}, max state/trace error=#{max_trace}"
      ensure
        lease.close
      end
    end

    it "matches scalar traces and persistent state through uneven command chunks" do
      pending!("Set DORY2_GPU_TESTS=1 to run the Metal differential") unless ENV["DORY2_GPU_TESTS"]? == "1"
      lease = ML::Metal::ProcessLease.acquire
      buffers = [] of ML::MetalBuffer
      block = nil.as(GDPMetal?)
      begin
        pending!("Metal device unavailable") unless ML::Metal::Device.init!
        c = GDPConfig.new(4, 2, 3, 6)
        f = GDPFixture.new(c)
        hist, initial = gdp_seed(c)
        scalar = GDPScalar.new(c)
        scalar.restore!(hist, initial)
        expected = [] of Array(Float32)
        expected_trace = [] of Array(Float32)
        checkpoints = {} of Int32 => Tuple(Array(Float32), Array(Float32))
        boundaries = [1, 3, 4, 5, 31, 32, 33, 127, 128, 129]
        129.times do |token|
          trace = GDPTrace.new
          expected << f.step(scalar, token, trace)
          # GPU trace stores all states followed by all raw substep outputs.
          # Recover earlier raw outputs from the state and normalized query.
          raw = [] of Float32
          trace.states.each do |state|
            c.value_dim.times do |row|
              head = row // c.value_size
              kh = head // (c.value_heads // c.key_heads)
              dot = 0.0_f32
              c.key_size.times do |k|
                dot += state[row * c.key_size + k] * trace.query[kh * c.key_size + k]
              end
              raw << dot / Math.sqrt(c.key_size.to_f32)
            end
          end
          expected_trace << trace.states.flatten + raw
          if boundaries.includes?(token + 1)
            checkpoints[token + 1] = {scalar.history.dup, scalar.state.dup}
          end
        end

        input = Array(Float32).new
        z_values = Array(Float32).new
        alpha_values = Array(Float32).new
        beta_values = Array(Float32).new
        129.times do |t|
          m, z, a, b = f.input(t)
          input.concat(m)
          z_values.concat(z)
          alpha_values.concat(a)
          beta_values.concat(b)
        end
        make_buffer = ->(a : Array(Float32)) do
          buf = ML::MetalBuffer.from_array(a)
          buffers << buf
          buf
        end
        mixed_buf = make_buffer.call(input)
        z_buf = make_buffer.call(z_values)
        alpha_buf = make_buffer.call(alpha_values)
        beta_buf = make_buffer.call(beta_values)
        conv_buf = make_buffer.call(f.conv)
        bias_buf = make_buffer.call(f.bias)
        a_buf = make_buffer.call(f.a)
        norm_buf = make_buffer.call(f.norm)
        gpu = GDPMetal.new(c)
        block = gpu
        workspace = ML::MetalBuffer.new(gpu.workspace_bytes)
        output = ML::MetalBuffer.new(129_i64 * c.value_dim * 4)
        trace_buf = ML::MetalBuffer.new(129_i64 * gpu.trace_bytes)
        buffers.concat([workspace, output, trace_buf])
        gdp_restore(gpu, hist, initial)
        workspace_view = GDPView.new(workspace)
        trace_floats = (gpu.trace_bytes // 4).to_i32
        start = 0
        boundaries.each do |finish|
          command = ML::Metal::CommandBuffer.new
          encoder = ML::Metal::ComputeEncoder.new(command, concurrent: true)
          begin
            (start...finish).each do |t|
              gpu.encode_core(
                encoder,
                GDPView.new(mixed_buf).slice(t * c.mixed_dim, c.mixed_dim),
                GDPView.new(z_buf).slice(t * c.value_dim, c.value_dim),
                GDPView.new(alpha_buf).slice(t * c.value_heads, c.value_heads),
                GDPView.new(beta_buf).slice(t * c.steps * c.value_heads, c.steps * c.value_heads),
                GDPView.new(conv_buf), GDPView.new(bias_buf), GDPView.new(a_buf), GDPView.new(norm_buf),
                GDPView.new(output).slice(t * c.value_dim, c.value_dim), workspace_view,
                GDPView.new(trace_buf).slice(t * trace_floats, trace_floats)
              )
            end
          ensure
            encoder.end_encoding
          end
          command.commit_and_wait
          h, s = checkpoints[finish]
          gdp_delta(gdp_private_read(gpu.history), h).should be < 3.0e-5_f32
          gdp_delta(gdp_private_read(gpu.state), s).should be < 3.0e-5_f32
          start = finish
        end
        actual = output.read(129 * c.value_dim)
        actual_trace = trace_buf.read(129 * trace_floats)
        max_out = 0.0_f32
        max_trace = 0.0_f32
        129.times do |t|
          output_row = actual[t * c.value_dim, c.value_dim]
          tr = actual_trace[t * trace_floats, trace_floats]
          output_row.all?(&.finite?).should be_true
          tr.all?(&.finite?).should be_true
          max_out = Math.max(max_out, gdp_delta(output_row, expected[t]))
          max_trace = Math.max(max_trace, gdp_delta(tr, expected_trace[t]))
        end
        max_out.should be < 8.0e-5_f32
        max_trace.should be < 3.0e-5_f32
        puts "Dory2 GDP GPU: max output error=#{max_out}, max substep trace error=#{max_trace}"
      ensure
        block.try &.close
        buffers.reverse_each &.release
        lease.close
      end
    end
  end
{% end %}
