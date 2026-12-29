require "spec"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) &&
        (flag?(:dory2_producer_sparse) || flag?(:dory2_producer_residual)) %}
  require "../src/ml/models/dory2/metal/ops"
  require "../src/ml/metal/process_lease"

  # Record the actual pipelines set on this encoder so a numerically correct
  # fallback cannot satisfy a fused-path assertion.
  struct ML::Metal::ComputeEncoder
    @dory2_producer_spec_pipelines : Array(String)?

    def dory2_producer_spec_pipelines : Array(String)
      @dory2_producer_spec_pipelines ||= [] of String
    end

    def set_pipeline(pipeline : ML::Metal::ComputePipeline) : self
      dory2_producer_spec_pipelines << pipeline.name
      previous_def
    end
  end

  private alias DPRows = ML::Dory2::Metal::Rows
  private alias DPView = ML::Dory2::View
  private DPPAD = 8
  private DPGUARD = -31245.125_f32

  private def dp_seed(width : Int32, multiplier : Int32, divisor : Int32, bias : Int32) : Array(Float32)
    values = Array(Float32).new(width + 2 * DPPAD, DPGUARD)
    width.times do |i|
      values[DPPAD + i] = ((i * multiplier + i // 19 + bias) % 509 - 254).to_f32 / divisor
    end
    values
  end

  private def dp_buffer(buffers : Array(ML::MetalBuffer), values : Array(Float32)) : ML::MetalBuffer
    buffer = ML::MetalBuffer.from_array(values)
    buffers << buffer
    buffer
  end

  private def dp_rows(buffer : ML::MetalBuffer, count : Int32, width : Int32, stride : Int32 = width) : DPRows
    size = ((count - 1).to_i64 * stride + width) * 4
    DPRows.new(DPView.new(buffer, DPPAD.to_i64 * 4, size), count, width, stride)
  end

  private def dp_check_bits(actual : Array(Float32), expected : Array(Float32), label : String) : Nil
    actual.size.should eq(expected.size)
    actual.each_with_index do |value, index|
      if index < DPPAD || index >= actual.size - DPPAD
        unless value == DPGUARD && expected[index] == DPGUARD
          raise "#{label} sentinel changed at #{index}: #{value} / #{expected[index]}"
        end
      elsif !value.finite? || !expected[index].finite? || value.unsafe_as(UInt32) != expected[index].unsafe_as(UInt32)
        raise "#{label} FP32 mismatch at #{index}: #{value} / #{expected[index]}"
      end
    end
  end

  private def dp_check_projected(actual : Array(Float32), initial : Array(Float32), label : String) : Nil
    actual.size.should eq(initial.size)
    changed = false
    actual.each_with_index do |value, index|
      if index < DPPAD || index >= actual.size - DPPAD
        unless value == DPGUARD
          raise "#{label} sentinel changed at #{index}: #{value}"
        end
      else
        unless value.finite?
          raise "#{label} produced a nonfinite value at #{index}: #{value}"
        end
        changed ||= value.unsafe_as(UInt32) != initial[index].unsafe_as(UInt32)
      end
    end
    changed.should be_true
  end

  {% if flag?(:dory2_producer_sparse) %}
    describe "Dory2 sparse producer add on Metal" do
      it "adds real Q6_K plane-sparse down into hidden bitwise and guards fallback boundaries" do
        pending!("Set DORY2_GPU_TESTS=1 and DORY2_Q4_GGUF") unless
          ENV["DORY2_GPU_TESTS"]? == "1" && ENV["DORY2_Q4_GGUF"]?
        lease = ML::Metal::ProcessLease.acquire
        begin
          weights = ML::Dory2::Metal::Weights.new(ENV["DORY2_Q4_GGUF"])
          buffers = [] of ML::MetalBuffer
          begin
            weights.prepare_sparse_down
            name = "blk.1.ffn_down.weight"
            weights.inspector.tensor(name).type.q6_k?.should be_true
            weights.sparse_down?(name).should_not be_nil

            input_seed = dp_seed(12288, 73, 509, 11)
            hidden_seed = dp_seed(3072, 37, 503, 19)
            delta_seed = dp_seed(3072, 43, 509, 23)
            input_buffer = dp_buffer(buffers, input_seed)
            actual_buffer = dp_buffer(buffers, hidden_seed)
            expected_buffer = dp_buffer(buffers, hidden_seed)
            delta_buffer = dp_buffer(buffers, delta_seed)
            input = dp_rows(input_buffer, 1, 12288)
            actual = dp_rows(actual_buffer, 1, 3072)
            expected = dp_rows(expected_buffer, 1, 3072)
            delta = dp_rows(delta_buffer, 1, 3072)

            # The sparse mask pass needs 512 private bytes and the output
            # kernel must not share scratch with any input or output buffer.
            scratch_buffer = ML::MetalBuffer.new(576_i64, ML::StorageMode::Private)
            buffers << scratch_buffer
            scratch = DPView.new(scratch_buffer, 32_i64, 512_i64)

            command = ML::Metal::CommandBuffer.new
            encoder = ML::Metal::ComputeEncoder.new(command)
            pipelines = encoder.dory2_producer_spec_pipelines
            begin
              op = ML::Dory2::Metal::Ops.new(encoder, weights, tile_scratch: scratch)
              strict = ML::Dory2::Metal::Ops.new(encoder, weights, strict_prefill: true, tile_scratch: scratch)
              verifier = ML::Dory2::Metal::Ops.new(encoder, weights, tile_scratch: scratch, decode_rows: true)
              no_scratch = ML::Dory2::Metal::Ops.new(encoder, weights)

              strict.sparse_down_add?(name, input, actual).should be_false
              verifier.sparse_down_add?(name, input, actual).should be_false
              no_scratch.sparse_down_add?(name, input, actual).should be_false
              op.sparse_down_add?("blk.73.ffn_down.weight", input, actual).should be_false
              pipelines.should be_empty

              # An aliased input/output cannot use the ReadWrite epilogue.
              alias_hidden = DPRows.new(input.storage.slice(0, 3072), 1, 3072, 3072)
              op.sparse_down_add?(name, input, alias_hidden).should be_false

              # Misaligned and non-contiguous rows stay on the caller's
              # ordinary projection path without emitting partial work.
              misaligned_input = DPRows.new(DPView.new(input_buffer, 36_i64, 12288_i64 * 4), 1, 12288, 12288)
              op.sparse_down_add?(name, misaligned_input, actual).should be_false
              strided_input = DPRows.new(input.storage, 1, 12288, 12296)
              op.sparse_down_add?(name, strided_input, actual).should be_false
              pipelines.should be_empty

              op.sparse_down_add?(name, input, actual).should be_true
              fused_pipelines = pipelines.dup
              fused_pipelines.should contain("dory2_sparse_down_mask")
              fused_pipelines.should contain("dory2_sparse_down_add")
              fused_pipelines.should_not contain("dory2_sparse_down")
              fused_pipelines.should_not contain("dory2_sparse_down_residual")

              # Reference: the existing sparse overwrite projection followed
              # by the ordinary hidden += delta kernel.
              reference = ML::Dory2::Metal::Ops.new(encoder, weights, tile_scratch: scratch)
              reference.project(name, input, delta)
              reference.map("dory2_add", expected, delta)
              pipelines.should contain("dory2_sparse_down")
            ensure
              encoder.end_encoding
            end
            command.commit_and_wait

            dp_check_bits(actual_buffer.read(hidden_seed.size), expected_buffer.read(hidden_seed.size), "sparse producer #{name}")
            dp_check_bits(input_buffer.read(input_seed.size), input_seed, "sparse input #{name}")
            dp_check_projected(delta_buffer.read(delta_seed.size), delta_seed, "sparse delta #{name}")
          ensure
            buffers.each(&.release)
            weights.close
          end
        ensure
          lease.close
        end
      end
    end
  {% end %}

  {% if flag?(:dory2_producer_residual) %}
    private def dp_q4_case(weights : ML::Dory2::Metal::Weights, name : String, input_width : Int32, gated : Bool) : Nil
      buffers = [] of ML::MetalBuffer
      begin
        input_seed = dp_seed(input_width, 71, 509, 7)
        hidden_seed = dp_seed(3072, 37, 503, 19)
        delta_seed = dp_seed(3072, 43, 509, 23)
        input_buffer = dp_buffer(buffers, input_seed)
        actual_buffer = dp_buffer(buffers, hidden_seed)
        expected_buffer = dp_buffer(buffers, hidden_seed)
        delta_buffer = dp_buffer(buffers, delta_seed)
        input = dp_rows(input_buffer, 1, input_width)
        actual = dp_rows(actual_buffer, 1, 3072)
        expected = dp_rows(expected_buffer, 1, 3072)
        delta = dp_rows(delta_buffer, 1, 3072)
        gate_seed = dp_seed(3072, 29, 4096, 5)
        gate_buffer = gated ? dp_buffer(buffers, gate_seed) : nil
        gate = gate_buffer.try { |buffer| dp_rows(buffer, 1, 3072).storage }

        command = ML::Metal::CommandBuffer.new
        encoder = ML::Metal::ComputeEncoder.new(command)
        pipelines = encoder.dory2_producer_spec_pipelines
        begin
          op = ML::Dory2::Metal::Ops.new(encoder, weights)
          strict = ML::Dory2::Metal::Ops.new(encoder, weights, strict_prefill: true)
          verifier = ML::Dory2::Metal::Ops.new(encoder, weights, decode_rows: true)
          strict.producer_residual?(name, input, actual, gate).should be_false
          verifier.producer_residual?(name, input, actual, gate).should be_false
          op.producer_residual?("blk.0.attn_q.weight", input, actual, gate).should be_false
          pipelines.should be_empty

          strided_input = DPRows.new(input.storage, 1, input_width, input_width + 8)
          expect_raises(ArgumentError) { op.producer_residual?(name, strided_input, actual, gate) }

          if input_width == 3072
            # The output may not overlap its producer input.
            expect_raises(ArgumentError) { op.producer_residual?(name, input, input, gate) }
          end
          if gate
            # A gate may not alias the residual output.
            expect_raises(ArgumentError) { op.producer_residual?(name, input, actual, actual.storage) }
          end
          pipelines.should be_empty

          op.producer_residual?(name, input, actual, gate).should be_true
          fused = pipelines.dup
          expected_pipeline = gated ? "dory2_mv_q4_k_residual_gate" : "dory2_mv_q4_k_residual_add"
          fused.should contain(expected_pipeline)
          fused.should_not contain("dory2_mv_q4_k_decode")

          # Reference: original Q4_K projection plus the standalone add or
          # gated residual, through the same row/shape API.
          reference = ML::Dory2::Metal::Ops.new(encoder, weights)
          reference.project(name, input, delta)
          if gate_view = gate
            reference.map("dory2_residual", expected, delta, gate_view)
          else
            reference.map("dory2_add", expected, delta)
          end
          pipelines.should contain("dory2_mv_q4_k_decode")
        ensure
          encoder.end_encoding
        end
        command.commit_and_wait

        dp_check_bits(actual_buffer.read(hidden_seed.size), expected_buffer.read(hidden_seed.size), "Q4 producer #{name}")
        dp_check_bits(input_buffer.read(input_seed.size), input_seed, "Q4 input #{name}")
        dp_check_projected(delta_buffer.read(delta_seed.size), delta_seed, "Q4 delta #{name}")
        if gate_buffer
          dp_check_bits(gate_buffer.read(gate_seed.size), gate_seed, "Q4 gate #{name}")
        end
      ensure
        buffers.each(&.release)
      end
    end

    describe "Dory2 Q4_K producer residual on Metal" do
      it "matches fused GDP, attention and dense FFN producers against standalone residuals" do
        pending!("Set DORY2_GPU_TESTS=1 and DORY2_Q4_GGUF") unless
          ENV["DORY2_GPU_TESTS"]? == "1" && ENV["DORY2_Q4_GGUF"]?
        lease = ML::Metal::ProcessLease.acquire
        begin
          weights = ML::Dory2::Metal::Weights.new(ENV["DORY2_Q4_GGUF"])
          begin
            {
              {"blk.0.ssm_out.weight", 3072, false},
              {"blk.5.attn_output.weight", 3072, false},
              {"blk.14.ssm_out.weight", 3072, true},
              {"blk.19.attn_output.weight", 3072, true},
              # Logical 73 and 75 reuse the second pass's physical indices.
              {"blk.49.ffn_down.weight", 12288, true},
              {"blk.51.ffn_down.weight", 12288, true},
            }.each do |name, width, gated|
              weights.inspector.tensor(name).type.q4_k?.should be_true
              dp_q4_case(weights, name, width, gated)
            end
          ensure
            weights.close
          end
        ensure
          lease.close
        end
      end
    end
  {% end %}
{% end %}
