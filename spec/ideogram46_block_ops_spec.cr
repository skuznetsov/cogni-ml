require "spec"
require "../src/ml/models/ideogram46/metal/block_ops"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  private def bf16_word(value : Float32) : UInt16
    bits = value.unsafe_as(UInt32)
    ((bits &+ 0x7fff_u32 &+ ((bits >> 16) & 1)) >> 16).to_u16
  end

  private def bf16_value(value : Float32) : Float32
    (bf16_word(value).to_u32 << 16).unsafe_as(Float32)
  end

  describe ML::Ideogram46::Metal::BlockOps do
    it "rounds the RMSNorm, modulation, residual, and SwiGLU at BF16 boundaries" do
      ops = ML::Ideogram46::Metal::BlockOps
      tokens = 3
      dim = 273
      count = tokens * dim
      rows = Array.new(count) { |i| ((i * 7 % 29) - 14).to_f32 / 19 }
      gamma = Array.new(dim) { |i| bf16_value(0.3_f32 + (i % 7).to_f32 / 9) }
      modulation = Array.new(dim) { |i| ((i % 17) - 8).to_f32 / 13 }
      modulation[0] = 128.0_f32
      modulation[1] = -128.0_f32
      modulation[2] = 54.25_f32
      state = Array.new(count) { |i| bf16_value(((i * 5 % 31) - 15).to_f32 / 9) }
      buffers = [] of ML::MetalBuffer
      ML::Metal::Device.init!
      begin
        gamma_words = gamma.map { |x| bf16_word(x) }
        weight = ML::MetalBuffer.new(dim.to_i64 * sizeof(UInt16))
        buffers << weight
        weight.write_bytes(gamma_words.to_unsafe.as(UInt8*), dim * sizeof(UInt16))
        [rows, modulation, state].each { |values| buffers << ML::MetalBuffer.from_array(values) }
        results = Array.new(3) do
          buffer = ML::MetalBuffer.new(count.to_i64 * sizeof(Float32))
          buffers << buffer
          buffer
        end
        w, x, m, s, y_scale, y_residual, y_mlp = buffers.map { |b| ML::Ideogram46::Metal::BlockOps::View.new(b) }
        command = ML::Metal::CommandBuffer.new
        encoder = ML::Metal::ComputeEncoder.new(command)
        ops.normalize_scale(encoder, x, w, m, y_scale, tokens, dim)
        ops.normalize_residual(encoder, x, w, m, s, y_residual, tokens, dim)
        ops.swiglu(encoder, x, s, y_mlp, count)
        expect_raises(ArgumentError, /overlaps/) { ops.swiglu(encoder, x, s, x, count) }
        encoder.end_encoding
        command.commit
        command.wait

        norms = rows.each_slice(dim).map do |values|
          squares = values.sum { |value| bf16_value(value).to_f64 ** 2 }
          (1.0 / Math.sqrt(squares / dim + 1e-5)).to_f32
        end.to_a
        scaled, residual, mlp = results.map(&.read(count))
        count.times do |i|
          token, col = i.divmod(dim)
          x_value = bf16_value(rows[i])
          m_value = bf16_value(modulation[col])
          n = bf16_value(x_value * norms[token] * gamma[col])
          scaled[i].should eq(bf16_value(n * bf16_value(1.0_f32 + m_value)))
          residual[i].should eq(bf16_value(state[i] + bf16_value(n * bf16_value(Math.tanh(m_value)))))
          silu = bf16_value(x_value / (1.0_f32 + Math.exp(-x_value)))
          mlp[i].should eq(bf16_value(silu * state[i]))
        end
      ensure
        buffers.each(&.release)
      end
    end
  end
{% end %}
