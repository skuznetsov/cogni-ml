require "spec"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  require "../src/ml/models/dory2/metal/ops"
  require "../src/ml/metal/process_lease"

  # Record every selected kernel so a numerically correct fallback cannot
  # silently satisfy a test for a compile-time fusion.
  struct ML::Metal::ComputeEncoder
    @dory2_fusion_spec_pipelines : Array(String)?

    def dory2_fusion_spec_pipelines : Array(String)
      @dory2_fusion_spec_pipelines ||= [] of String
    end

    def set_pipeline(pipeline : ML::Metal::ComputePipeline) : self
      dory2_fusion_spec_pipelines << pipeline.name
      previous_def
    end
  end

  private alias DFMRows = ML::Dory2::Metal::Rows
  private alias DFMView = ML::Dory2::View
  private DFM_PAD   = 8
  private DFM_GUARD = -31337.25_f32

  private def dfm_seed(rows : Int32, width : Int32, multiplier : Int32, divisor : Int32, bias : Int32 = 0) : Array(Float32)
    values = Array(Float32).new(2 * DFM_PAD + rows * width, DFM_GUARD)
    (rows * width).times do |i|
      values[DFM_PAD + i] = (((i * multiplier + i // 23 + bias) % 509) - 254).to_f32 / divisor
    end
    values
  end

  private def dfm_buffer(buffers : Array(ML::MetalBuffer), values : Array(Float32)) : ML::MetalBuffer
    buffer = ML::MetalBuffer.from_array(values)
    buffers << buffer
    buffer
  end

  private def dfm_rows(buffer : ML::MetalBuffer, rows : Int32, width : Int32) : DFMRows
    DFMRows.new(DFMView.new(buffer, DFM_PAD.to_i64 * 4, rows.to_i64 * width * 4), rows, width, width)
  end

  private def dfm_vector(buffer : ML::MetalBuffer, width : Int32) : DFMView
    DFMView.new(buffer, DFM_PAD.to_i64 * 4, width.to_i64 * 4)
  end

  private def dfm_check_bits(actual : Array(Float32), expected : Array(Float32), label : String) : Nil
    actual.size.should eq(expected.size)
    actual.each_with_index do |value, index|
      if index < DFM_PAD || index >= actual.size - DFM_PAD
        unless value == DFM_GUARD && expected[index] == DFM_GUARD
          raise "#{label} guard changed at #{index}: #{value} / #{expected[index]}"
        end
      elsif !value.finite? || value == DFM_GUARD || !expected[index].finite? ||
            value.unsafe_as(UInt32) != expected[index].unsafe_as(UInt32)
        raise "#{label} FP32 mismatch at #{index}: #{value} / #{expected[index]}"
      end
    end
  end

  private def dfm_require_pipeline(pipelines : Array(String), expected : String, label : String) : Nil
    unless pipelines.includes?(expected)
      raise "#{label}: missing #{expected}; selected #{pipelines.join(", ")}"
    end
  end

  private def dfm_forbid_pipeline(pipelines : Array(String), rejected : String, label : String) : Nil
    if pipelines.includes?(rejected)
      raise "#{label}: unexpectedly selected #{rejected}; selected #{pipelines.join(", ")}"
    end
  end

  private def dfm_expect_adapter_alias_error(weights : ML::Dory2::Metal::Weights, prefix : String,
                                             hidden : DFMRows, x : DFMRows, down : DFMRows,
                                             gamma : DFMView, beta : DFMView, gate : DFMView,
                                             delta : DFMRows) : Nil
    command = ML::Metal::CommandBuffer.new
    encoder = ML::Metal::ComputeEncoder.new(command)
    begin
      op = ML::Dory2::Metal::Ops.new(encoder, weights)
      # The down projection may not share storage with its normalized input.
      aliased_down = DFMRows.new(x.storage.slice(0, 256), 1, 256, 256)
      expect_raises(ArgumentError) { op.norm_adapter(prefix, hidden, x, aliased_down, gamma, beta, gate, delta) }
    ensure
      encoder.end_encoding
      command.discard
    end

    bad_command = ML::Metal::CommandBuffer.new
    bad_encoder = ML::Metal::ComputeEncoder.new(bad_command)
    begin
      op = ML::Dory2::Metal::Ops.new(bad_encoder, weights)
      expect_raises(ArgumentError) { op.norm_adapter(prefix, hidden, x, down, gamma, beta, gate.slice(0, 255), delta) }
    ensure
      bad_encoder.end_encoding
      bad_command.discard
    end
  end

  describe "Dory2 adapter and residual Metal fusion" do
    it "matches separate Q4_K adapter projections and maps on full tiles and their fallbacks" do
      pending!("Set DORY2_GPU_TESTS=1 and DORY2_Q4_GGUF") unless ENV["DORY2_GPU_TESTS"]? == "1" && ENV["DORY2_Q4_GGUF"]?
      lease = ML::Metal::ProcessLease.acquire
      begin
        weights = ML::Dory2::Metal::Weights.new(ENV["DORY2_Q4_GGUF"])
        begin
          prefix = "blk.14."
          [{63, false, false}, {64, false, false}, {65, false, false}, {128, false, false},
           {64, true, false}, {64, false, true}].each do |rows, strict, decode|
            buffers = [] of ML::MetalBuffer
            begin
              x = dfm_seed(rows, 3072, 53, 197, 17)
              gate = dfm_seed(1, 256, 31, 593, 7)
              down = dfm_seed(rows, 256, 37, 317)
              delta = dfm_seed(rows, 3072, 41, 179)
              gate_buf = dfm_buffer(buffers, gate)
              gate_view = dfm_vector(gate_buf, 256)
              fused = {{ flag?(:dory2_pp_adapter) }} && rows % 64 == 0 && !strict && !decode
              run = ->(reference : Bool) do
                x_buf = dfm_buffer(buffers, x)
                down_buf = dfm_buffer(buffers, down)
                delta_buf = dfm_buffer(buffers, delta)
                x_rows = dfm_rows(x_buf, rows, 3072)
                down_rows = dfm_rows(down_buf, rows, 256)
                delta_rows = dfm_rows(delta_buf, rows, 3072)
                command = ML::Metal::CommandBuffer.new
                encoder = ML::Metal::ComputeEncoder.new(command)
                begin
                  op = ML::Dory2::Metal::Ops.new(encoder, weights, strict, decode_rows: decode)
                  if reference
                    op.project(prefix + "loop_adapter_down.weight", x_rows, down_rows)
                    op.map("dory2_mul", down_rows, gate_view)
                    op.project(prefix + "loop_adapter_up.weight", down_rows, delta_rows)
                    op.map("dory2_add", x_rows, delta_rows)
                  else
                    op.adapter(prefix, x_rows, down_rows, gate_view, delta_rows)
                    # Ops owns a copy of the encoder struct. Read its dispatch trace.
                    pipelines = op.encoder.dory2_fusion_spec_pipelines.dup
                  end
                ensure
                  encoder.end_encoding
                end
                command.commit_and_wait
                if pipelines
                  if fused
                    pipelines.should eq(["dory2_adapter_down_mm", "dory2_adapter_up_mm"])
                  else
                    dfm_require_pipeline(pipelines, "dory2_mul", "adapter gate fallback")
                    dfm_require_pipeline(pipelines, "dory2_add", "adapter add fallback")
                  end
                end
                {x_buf.read(x.size), down_buf.read(down.size), delta_buf.read(delta.size)}
              end
              expected = run.call(true)
              actual = run.call(false)
              dfm_check_bits(actual[0], expected[0], "adapter residual rows=#{rows}")
              dfm_check_bits(actual[1], expected[1], "adapter gate rows=#{rows}")
              dfm_check_bits(actual[2], fused ? delta : expected[2], "adapter scratch rows=#{rows}")
              dfm_check_bits(gate_buf.read(gate.size), gate, "adapter coefficients")
            ensure
              buffers.reverse_each &.release
            end
          end
        ensure
          weights.close
        end
      ensure
        lease.close
      end
    end

    {% if flag?(:dory2_rms_adapter) %}
      it "matches the unfused modulated RMSNorm and adapter, and dispatches the fused down kernel" do
        pending!("Set DORY2_GPU_TESTS=1 and DORY2_Q4_GGUF") unless ENV["DORY2_GPU_TESTS"]? == "1" && ENV["DORY2_Q4_GGUF"]?
        lease = ML::Metal::ProcessLease.acquire
        begin
          weights = ML::Dory2::Metal::Weights.new(ENV["DORY2_Q4_GGUF"])
          begin
            prefix = "blk.14."
            {"loop_adapter_down.weight", "loop_adapter_up.weight"}.each do |suffix|
              weights.inspector.tensor(prefix + suffix).type.q4_k?.should be_true
            end

            [{1, false}, {1, true}, {2, false}].each do |rows, decode_rows|
              buffers = [] of ML::MetalBuffer
              begin
                hidden_seed = dfm_seed(rows, 3072, 37, 257, 19)
                x_seed = Array(Float32).new(hidden_seed.size, DFM_GUARD)
                down_seed = Array(Float32).new(2 * DFM_PAD + rows * 256, DFM_GUARD)
                delta_seed = Array(Float32).new(hidden_seed.size, DFM_GUARD)
                hidden_buf = dfm_buffer(buffers, hidden_seed)
                x_buf = dfm_buffer(buffers, x_seed)
                down_buf = dfm_buffer(buffers, down_seed)
                delta_buf = dfm_buffer(buffers, delta_seed)
                gamma_seed = dfm_seed(1, 3072, 17, 4096, 7)
                beta_seed = dfm_seed(1, 3072, 29, 4096, 13)
                gate_seed = dfm_seed(1, 256, 43, 128, 3)
                gamma_buf = dfm_buffer(buffers, gamma_seed)
                beta_buf = dfm_buffer(buffers, beta_seed)
                gate_buf = dfm_buffer(buffers, gate_seed)
                hidden = dfm_rows(hidden_buf, rows, 3072)
                x = dfm_rows(x_buf, rows, 3072)
                down = dfm_rows(down_buf, rows, 256)
                delta = dfm_rows(delta_buf, rows, 3072)
                gamma, beta, gate = dfm_vector(gamma_buf, 3072), dfm_vector(beta_buf, 3072), dfm_vector(gate_buf, 256)

                if rows == 1 && !decode_rows
                  dfm_expect_adapter_alias_error(weights, prefix, hidden, x, down, gamma, beta, gate, delta)
                end

                actual_command = ML::Metal::CommandBuffer.new
                actual_encoder = ML::Metal::ComputeEncoder.new(actual_command)
                begin
                  op = ML::Dory2::Metal::Ops.new(actual_encoder, weights, decode_rows: decode_rows)
                  op.norm_adapter(prefix, hidden, x, down, gamma, beta, gate, delta)
                  pipelines = op.encoder.dory2_fusion_spec_pipelines.dup
                ensure
                  actual_encoder.end_encoding
                end
                actual_command.commit_and_wait

                reference_buffers = [] of ML::MetalBuffer
                begin
                  x_ref_seed = Array(Float32).new(hidden_seed.size, DFM_GUARD)
                  down_ref_seed = Array(Float32).new(2 * DFM_PAD + rows * 256, DFM_GUARD)
                  delta_ref_seed = Array(Float32).new(hidden_seed.size, DFM_GUARD)
                  x_ref_buf = dfm_buffer(reference_buffers, x_ref_seed)
                  down_ref_buf = dfm_buffer(reference_buffers, down_ref_seed)
                  delta_ref_buf = dfm_buffer(reference_buffers, delta_ref_seed)
                  reference_command = ML::Metal::CommandBuffer.new
                  reference_encoder = ML::Metal::ComputeEncoder.new(reference_command)
                  begin
                    reference = ML::Dory2::Metal::Ops.new(reference_encoder, weights, decode_rows: decode_rows)
                    x_ref = dfm_rows(x_ref_buf, rows, 3072)
                    down_ref = dfm_rows(down_ref_buf, rows, 256)
                    delta_ref = dfm_rows(delta_ref_buf, rows, 3072)
                    reference.norm(hidden, prefix + "attn_norm.weight", x_ref, {gamma, beta})
                    reference.adapter(prefix, x_ref, down_ref, gate, delta_ref)
                  ensure
                    reference_encoder.end_encoding
                  end
                  reference_command.commit_and_wait

                  if rows == 1 && !decode_rows
                    dfm_require_pipeline(pipelines, "dory2_rms_adapter_down", "fused adapter")
                    dfm_require_pipeline(pipelines, "dory2_adapter_up", "fused adapter")
                  elsif rows == 1
                    dfm_forbid_pipeline(pipelines, "dory2_rms_adapter_down", "decode-row adapter fallback")
                    dfm_require_pipeline(pipelines, "dory2_rms_mod_decode", "decode-row adapter fallback")
                    dfm_require_pipeline(pipelines, "dory2_adapter_up", "decode-row adapter fallback")
                  else
                    dfm_forbid_pipeline(pipelines, "dory2_rms_adapter_down", "multirow adapter fallback")
                    dfm_require_pipeline(pipelines, "dory2_rms_mod", "multirow adapter fallback")
                  end
                  dfm_check_bits(x_buf.read(x_seed.size), x_ref_buf.read(x_ref_seed.size), "adapter x rows=#{rows}")
                  dfm_check_bits(down_buf.read(down_seed.size), down_ref_buf.read(down_ref_seed.size), "adapter down rows=#{rows}")
                  if rows == 1
                    # Single-row adapter up accumulates into x directly.
                    delta_buf.read(delta_seed.size).should eq(delta_seed)
                  else
                    dfm_check_bits(delta_buf.read(delta_seed.size), delta_ref_buf.read(delta_ref_seed.size), "adapter delta rows=#{rows}")
                  end
                  dfm_check_bits(hidden_buf.read(hidden_seed.size), hidden_seed, "adapter hidden input")
                  dfm_check_bits(gamma_buf.read(gamma_seed.size), gamma_seed, "adapter gamma")
                  dfm_check_bits(beta_buf.read(beta_seed.size), beta_seed, "adapter beta")
                  dfm_check_bits(gate_buf.read(gate_seed.size), gate_seed, "adapter gate")
                ensure
                  reference_buffers.each(&.release)
                end
              ensure
                buffers.each(&.release)
              end
            end
          ensure
            weights.close
          end
        ensure
          lease.close
        end
      end
    {% end %}

    {% if flag?(:dory2_residual_norm) %}
      it "matches the unfused gated residual and modulated RMSNorm bit for bit" do
        pending!("Set DORY2_GPU_TESTS=1 and DORY2_Q4_GGUF") unless ENV["DORY2_GPU_TESTS"]? == "1" && ENV["DORY2_Q4_GGUF"]?
        lease = ML::Metal::ProcessLease.acquire
        begin
          weights = ML::Dory2::Metal::Weights.new(ENV["DORY2_Q4_GGUF"])
          begin
            prefix = "blk.14."
            weight = prefix + "attn_norm.weight"
            [{1, false}, {1, true}, {2, false}].each do |rows, decode_rows|
              buffers = [] of ML::MetalBuffer
              begin
                hidden_seed = dfm_seed(rows, 3072, 31, 263, 9)
                delta_seed = dfm_seed(rows, 3072, 47, 1021, 29)
                dst_seed = Array(Float32).new(hidden_seed.size, DFM_GUARD)
                gate_seed = dfm_seed(1, 3072, 23, 128, 5)
                gamma_seed = dfm_seed(1, 3072, 13, 4096, 11)
                beta_seed = dfm_seed(1, 3072, 41, 4096, 17)
                hidden_buf = dfm_buffer(buffers, hidden_seed)
                delta_buf = dfm_buffer(buffers, delta_seed)
                dst_buf = dfm_buffer(buffers, dst_seed)
                gate_buf = dfm_buffer(buffers, gate_seed)
                gamma_buf = dfm_buffer(buffers, gamma_seed)
                beta_buf = dfm_buffer(buffers, beta_seed)
                hidden = dfm_rows(hidden_buf, rows, 3072)
                delta = dfm_rows(delta_buf, rows, 3072)
                dst = dfm_rows(dst_buf, rows, 3072)
                gate, gamma, beta = dfm_vector(gate_buf, 3072), dfm_vector(gamma_buf, 3072), dfm_vector(beta_buf, 3072)

                # Modulation may not alias the normalization destination.
                if rows == 1
                  bad_command = ML::Metal::CommandBuffer.new
                  bad_encoder = ML::Metal::ComputeEncoder.new(bad_command)
                  begin
                    bad = ML::Dory2::Metal::Ops.new(bad_encoder, weights)
                    dst_alias_gamma = DFMRows.new(gamma, 1, 3072, 3072)
                    expect_raises(ArgumentError) do
                      bad.residual_norm(hidden, delta, gate, weight, dst_alias_gamma, {gamma, beta})
                    end
                  ensure
                    bad_encoder.end_encoding
                    bad_command.discard
                  end
                end

                actual_command = ML::Metal::CommandBuffer.new
                actual_encoder = ML::Metal::ComputeEncoder.new(actual_command)
                begin
                  op = ML::Dory2::Metal::Ops.new(actual_encoder, weights, decode_rows: decode_rows)
                  op.residual_norm(hidden, delta, gate, weight, dst, {gamma, beta})
                  pipelines = op.encoder.dory2_fusion_spec_pipelines.dup
                ensure
                  actual_encoder.end_encoding
                end
                actual_command.commit_and_wait

                reference_buffers = [] of ML::MetalBuffer
                begin
                  hidden_ref_buf = dfm_buffer(reference_buffers, hidden_seed.dup)
                  dst_ref_buf = dfm_buffer(reference_buffers, Array(Float32).new(dst_seed.size, DFM_GUARD))
                  reference_command = ML::Metal::CommandBuffer.new
                  reference_encoder = ML::Metal::ComputeEncoder.new(reference_command)
                  begin
                    reference = ML::Dory2::Metal::Ops.new(reference_encoder, weights, decode_rows: decode_rows)
                    hidden_ref = dfm_rows(hidden_ref_buf, rows, 3072)
                    dst_ref = dfm_rows(dst_ref_buf, rows, 3072)
                    reference.map("dory2_residual", hidden_ref, delta, gate)
                    reference.norm(hidden_ref, weight, dst_ref, {gamma, beta})
                  ensure
                    reference_encoder.end_encoding
                  end
                  reference_command.commit_and_wait

                  if rows == 1 && !decode_rows
                    dfm_require_pipeline(pipelines, "dory2_residual_norm", "fused residual norm")
                  elsif rows == 1
                    dfm_forbid_pipeline(pipelines, "dory2_residual_norm", "decode-row residual fallback")
                    dfm_require_pipeline(pipelines, "dory2_residual", "decode-row residual fallback")
                    dfm_require_pipeline(pipelines, "dory2_rms_mod_decode", "decode-row residual fallback")
                  else
                    dfm_forbid_pipeline(pipelines, "dory2_residual_norm", "multirow residual fallback")
                    dfm_require_pipeline(pipelines, "dory2_residual", "multirow residual fallback")
                    dfm_require_pipeline(pipelines, "dory2_rms_mod", "multirow residual fallback")
                  end
                  dfm_check_bits(hidden_buf.read(hidden_seed.size), hidden_ref_buf.read(hidden_seed.size), "residual hidden rows=#{rows}")
                  dfm_check_bits(dst_buf.read(dst_seed.size), dst_ref_buf.read(dst_seed.size), "residual norm rows=#{rows}")
                  dfm_check_bits(delta_buf.read(delta_seed.size), delta_seed, "residual delta input")
                  dfm_check_bits(gate_buf.read(gate_seed.size), gate_seed, "residual prior gate")
                  dfm_check_bits(gamma_buf.read(gamma_seed.size), gamma_seed, "residual gamma")
                  dfm_check_bits(beta_buf.read(beta_seed.size), beta_seed, "residual beta")
                ensure
                  reference_buffers.each(&.release)
                end
              ensure
                buffers.each(&.release)
              end
            end
          ensure
            weights.close
          end
        ensure
          lease.close
        end
      end
    {% end %}
  end
{% end %}
