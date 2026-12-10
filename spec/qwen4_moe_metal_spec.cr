require "./spec_helper"
require "../src/ml/models/qwen4/metal/moe"
require "../src/ml/models/qwen4/metal/mhc"
require "../src/ml/metal/process_lease"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  private alias Qwen4Moe = ML::GGUF::Qwen4::Metal::Moe

  private def qwen4_moe_rows(weights, input, rows : Int32) : Array(Float64)
    width = input.size
    Array(Float64).new(rows) do |row|
      width.times.sum(0.0) { |channel| weights[row * width + channel].to_f64 * input[channel].to_f64 }
    end
  end

  private def qwen4_moe_cpu(input, hidden : Int32, intermediate : Int32, shared : Int32,
                            experts : Int32, top_k : Int32, &weights : String, Int32? -> Array(Float32))
    logits = qwen4_moe_rows(weights.call("gate_inp", nil), input, experts)
    exponentials = logits.map { |logit| Math.exp(logit - logits.max) }
    probabilities = exponentials.map { |exp| exp / exponentials.sum }
    ids = (0...experts).to_a.sort_by { |id| {-probabilities[id], id} }.first(top_k)
    mass = ids.sum { |id| probabilities[id] }
    routed = Array(Float64).new(hidden, 0.0)
    ids.each do |id|
      gate = qwen4_moe_rows(weights.call("gate_exps", id), input, intermediate)
      up = qwen4_moe_rows(weights.call("up_exps", id), input, intermediate)
      features = gate.map_with_index { |g, i| up[i] * g / (1.0 + Math.exp(-g)) }
      down = qwen4_moe_rows(weights.call("down_exps", id), features, hidden)
      routed.map_with_index! { |acc, i| acc + probabilities[id] * down[i] / mass }
    end
    shared_gate = qwen4_moe_rows(weights.call("gate_shexp", nil), input, shared)
    shared_up = qwen4_moe_rows(weights.call("up_shexp", nil), input, shared)
    shared_features = shared_gate.map_with_index { |g, i| shared_up[i] * g / (1.0 + Math.exp(-g)) }
    shared_down = qwen4_moe_rows(weights.call("down_shexp", nil), shared_features, hidden)
    shared_logit = qwen4_moe_rows(weights.call("gate_inp_shexp", nil), input, 1).first
    {routed.map_with_index { |acc, i| acc + shared_down[i] / (1.0 + Math.exp(-shared_logit)) }, ids}
  end

  private def qwen4_moe_packed(type : ML::GGUF::TensorType, elements : Int32, seed : UInt64) : Bytes
    random = Random.new(seed)
    blocks = elements // type.block_elements
    packed = Bytes.new(blocks * type.block_bytes) { random.rand(256).to_u8 }
    blocks.times do |i|
      offset = i * type.block_bytes
      packed[offset] = 0_u8
      packed[offset + 1] = type.q8_0? ? 0x18_u8 : 0x10_u8
      if type.q4_k?
        packed[offset + 2] = 0_u8
        packed[offset + 3] = 0x0c_u8
      end
    end
    packed
  end

  private def qwen4_moe_encode(&)
    command = ML::Metal::CommandBuffer.new
    encoder = ML::Metal::ComputeEncoder.new(command)
    begin
      yield encoder
    ensure
      encoder.end_encoding
    end
    command.commit_and_wait
  end

  private def qwen4_moe_gguf(file : File) : Nil
    format = IO::ByteFormat::LittleEndian
    write_string = ->(value : String) do
      file.write_bytes(value.bytesize.to_u64, format)
      file << value
    end
    shapes = {
      "gate_inp"       => {ML::GGUF::TensorType::F32, [256_u64, 3_u64]},
      "gate_inp_shexp" => {ML::GGUF::TensorType::F32, [256_u64]},
      "gate_exps"      => {ML::GGUF::TensorType::IQ4_XS, [256_u64, 512_u64, 3_u64]},
      "up_exps"        => {ML::GGUF::TensorType::IQ4_XS, [256_u64, 512_u64, 3_u64]},
      "down_exps"      => {ML::GGUF::TensorType::Q4_K, [512_u64, 256_u64, 3_u64]},
      "gate_shexp"     => {ML::GGUF::TensorType::Q8_0, [256_u64, 32_u64]},
      "up_shexp"       => {ML::GGUF::TensorType::Q8_0, [256_u64, 32_u64]},
      "down_shexp"     => {ML::GGUF::TensorType::Q8_0, [32_u64, 256_u64]},
    }
    dimensions = {
      "embedding_length"                  => 256_u32,
      "expert_feed_forward_length"        => 512_u32,
      "expert_shared_feed_forward_length" => 32_u32,
      "expert_count"                      => 3_u32,
      "expert_used_count"                 => 2_u32,
      "block_count"                       => 2_u32,
      "nextn_predict_layers"              => 1_u32,
    }
    file << "GGUF"
    file.write_bytes(3_u32, format)
    file.write_bytes(shapes.size.to_u64, format)
    file.write_bytes(dimensions.size.to_u64 + 1, format)
    write_string.call("general.architecture")
    file.write_bytes(8_u32, format)
    write_string.call("qwen4exp")
    dimensions.each do |key, value|
      write_string.call("qwen4exp.#{key}")
      file.write_bytes(4_u32, format)
      file.write_bytes(value, format)
    end
    offset = 0_u64
    shapes.each do |name, (type, shape)|
      write_string.call("blk.0.ffn_#{name}.weight")
      file.write_bytes(shape.size.to_u32, format)
      shape.each { |dim| file.write_bytes(dim, format) }
      file.write_bytes(type.value, format)
      file.write_bytes(offset, format)
      bytes = shape.product // type.block_elements.to_u64 * type.block_bytes.to_u64
      offset += (bytes + 31) // 32 * 32
    end
    file.write(Bytes.new((-file.pos % 32).to_i32))
    file.truncate(file.pos + offset.to_i64)
    file.flush
  end

  describe Qwen4Moe do
    it "preserves the stock W2 MoE residual bits and validates the fused views" do
      lease = ML::Metal::ProcessLease.acquire
      buffers = [] of ML::MetalBuffer
      begin
        unless ML::Metal::Device.init!
          pending!("Metal device is unavailable")
          next
        end
        width, intermediate, shared, experts, top_k = 2048, 256, 256, 9, 8
        slots, streams = 2, 4
        moe = Qwen4Moe.new(width, intermediate, shared, experts, top_k)
        mixing = ML::GGUF::Qwen4::Metal::Mhc.new(width, streams, 256, 1.0e-6_f32)
        random = Random.new(1717_u64)
        canary = -12345.0_f32
        random_view = ->(n : Int32) do
          values = Array(Float32).new(n + 2) { (random.rand.to_f32 - 0.5_f32) * 2.0_f32 }
          buffer = ML::MetalBuffer.from_array(values)
          buffers << buffer
          Qwen4Moe::View.new(buffer, 4_i64)
        end
        packed_view = ->(kind : ML::GGUF::TensorType, n : Int32, seed : UInt64) do
          bytes = qwen4_moe_packed(kind, n, seed)
          buffer = ML::MetalBuffer.new(bytes.size.to_i64 + 8)
          buffers << buffer
          (buffer.contents.as(UInt8*) + 8).copy_from(bytes.to_unsafe, bytes.size)
          Qwen4Moe::View.new(buffer, 8_i64)
        end
        weights = Qwen4Moe::Weights.new(random_view.call(width * experts), random_view.call(width),
          packed_view.call(ML::GGUF::TensorType::IQ4_XS, width * intermediate * experts, 23_u64),
          packed_view.call(ML::GGUF::TensorType::IQ4_XS, width * intermediate * experts, 24_u64),
          packed_view.call(ML::GGUF::TensorType::Q4_K, intermediate * width * experts, 25_u64),
          packed_view.call(ML::GGUF::TensorType::Q8_0, width * shared, 26_u64),
          packed_view.call(ML::GGUF::TensorType::Q8_0, width * shared, 27_u64),
          packed_view.call(ML::GGUF::TensorType::Q8_0, shared * width, 28_u64))
        input = random_view.call(slots * width)
        block = random_view.call(slots * width)
        residual = random_view.call(slots * width * streams)
        inject = random_view.call(slots * streams)
        workspace = ML::MetalBuffer.new(moe.workspace_bytes(slots) + 8)
        scratch = Qwen4Moe::View.new(workspace, 8_i64)
        size = slots * width * streams + 2
        stock = ML::MetalBuffer.from_array(Array(Float32).new(size, canary))
        fused = ML::MetalBuffer.from_array(Array(Float32).new(size, canary))
        buffers.concat({workspace, stock, fused})
        stock_view = Qwen4Moe::View.new(stock, 4_i64)
        fused_view = Qwen4Moe::View.new(fused, 4_i64)
        inputs = {residual, inject}

        qwen4_moe_encode do |encoder|
          expect_raises(ArgumentError, /resident W2/) do
            moe.encode(encoder, weights, input, fused_view, scratch, 1, residual: inputs)
          end
          expect_raises(ArgumentError, /resident W2/) do
            moe.encode(encoder, weights, input, fused_view, scratch, slots, last_row_only: true, residual: inputs)
          end
          expect_raises(ArgumentError, /resident W2/) do
            moe.encode(encoder, weights, input, fused_view, scratch, slots,
              compact_route: Qwen4Moe::Route.new(scratch, scratch), residual: inputs)
          end
          expect_raises(ArgumentError, /residual inputs must not overlap/) do
            moe.encode(encoder, weights, input, fused_view, scratch, slots, residual: {fused_view, inject})
          end
          expect_raises(ArgumentError, /residual inputs must not overlap/) do
            moe.encode(encoder, weights, input, fused_view, scratch, slots, residual: {residual, scratch})
          end
          moe.encode(encoder, weights, input, block, scratch, slots)
          mixing.encode_combine(encoder, residual, block, inject, stock_view, slots)
          moe.encode(encoder, weights, input, fused_view, scratch, slots, residual: inputs)
        end
        expected, actual = stock.read(size), fused.read(size)
        {expected.first, expected.last, actual.first, actual.last}.each { |value| value.should eq(canary) }
        expected[1, size - 2].all?(&.finite?).should be_true
        expected[1, size - 2].should_not eq(residual.buffer.read(size)[1, size - 2])
        actual[1, size - 2].map { |value| value.unsafe_as(UInt32) }.should eq(
          expected[1, size - 2].map { |value| value.unsafe_as(UInt32) })
      ensure
        buffers.each &.release
        lease.close
      end
    end

    it "validates base layer GGUF metadata, GGML axes and storage before invoking the binder" do
      file = File.tempfile("qwen4-moe", ".gguf")
      qwen4_moe_gguf(file)
      gguf = ML::GGUF::GGUFFile.new(file.path, mmap_tensors: false)
      moe = Qwen4Moe.from_gguf(gguf)
      expect_raises(ArgumentError, /base text blocks/) { moe.bind_weights(gguf, 1) { raise "unexpected bind" } }
      gguf.metadata["qwen4exp.nextn_predict_layers"] = "1"
      expect_raises(ArgumentError, /nextn_predict_layers/) { moe.bind_weights(gguf, 0) { raise "unexpected bind" } }
      gguf.metadata["qwen4exp.nextn_predict_layers"] = 1_u32
      moe.workspace_bytes(512).should be > 0
      expect_raises(ArgumentError, /token count/) { moe.workspace_bytes(2049) }
      expect_raises(Exception, "valid tensors") { moe.bind_weights(gguf, 0) { raise "valid tensors" } }
      down_index = gguf.tensors.index! { |info| info.name == "blk.0.ffn_down_exps.weight" }
      down = gguf.tensors[down_index]
      gguf.tensors[down_index] = ML::GGUF::TensorInfo.new(down.name, [256_i64, 512_i64, 3_i64], down.type, down.offset)
      expect_raises(ArgumentError, /ffn_down_exps/) { moe.bind_weights(gguf, 0) { raise "unexpected bind" } }
      gguf.tensors[down_index] = ML::GGUF::TensorInfo.new(down.name, down.dims, :iq4_xs, down.offset)
      expect_raises(ArgumentError, /ffn_down_exps/) { moe.bind_weights(gguf, 0) { raise "unexpected bind" } }
      gguf.tensors[down_index] = down
      file.truncate(file.size - 32)
      expect_raises(IO::EOFError, /ffn_down_shexp/) { moe.bind_weights(gguf, 0) { raise "unexpected bind" } }
    ensure
      gguf.try &.close
      file.try &.delete
    end

    it "preserves top-k tie order when the remaining probabilities underflow" do
      lease = ML::Metal::ProcessLease.acquire
      buffers = [] of ML::MetalBuffer
      begin
        unless ML::Metal::Device.init!
          pending!("Metal device is unavailable")
          next
        end

        hidden, experts, top_k, tokens = 256, 35, 8, 2
        moe = Qwen4Moe.new(hidden, 256, 32, experts, top_k)
        router = Array(Float32).new(experts * hidden, 0_f32)
        router[(experts - 1) * hidden] = 1_000_f32
        input = Array(Float32).new(tokens * hidden, 0_f32)
        input[0] = 1_f32
        weights = ML::MetalBuffer.from_array(router)
        activations = ML::MetalBuffer.from_array(input)
        logits = ML::MetalBuffer.new(tokens.to_i64 * experts * sizeof(Float32))
        ids = ML::MetalBuffer.new(tokens.to_i64 * top_k * sizeof(UInt32))
        probabilities = ML::MetalBuffer.new(tokens.to_i64 * top_k * sizeof(Float32))
        buffers.concat({weights, activations, logits, ids, probabilities})
        qwen4_moe_encode do |encoder|
          moe.encode_router(encoder, Qwen4Moe::View.new(weights), Qwen4Moe::View.new(activations),
            Qwen4Moe::View.new(logits), Qwen4Moe::Route.new(Qwen4Moe::View.new(ids), Qwen4Moe::View.new(probabilities)), tokens)
        end

        actual_ids = ids.contents.as(UInt32*).to_slice(tokens * top_k)
        actual_ids[0, top_k].to_a.should eq([34_u32, 0_u32, 1_u32, 2_u32, 3_u32, 4_u32, 5_u32, 6_u32])
        actual_ids[top_k, top_k].to_a.should eq((0_u32...8_u32).to_a)
        probabilities.read(tokens * top_k).should eq([1_f32] + Array(Float32).new(7, 0_f32) + Array(Float32).new(8, 0.125_f32))
      ensure
        buffers.each &.release
        lease.close
      end
    end

    it "matches the full CPU MoE for independent tokens, including a top-k tie" do
      lease = ML::Metal::ProcessLease.acquire
      buffers = [] of ML::MetalBuffer
      begin
        unless ML::Metal::Device.init!
          pending!("Metal device is unavailable")
          next
        end
        hidden = 512
        intermediate = 256
        shared = 32
        experts = 35
        top_k = 8
        tokens = 3
        moe = Qwen4Moe.new(hidden, intermediate, shared, experts, top_k)
        router = Array(Float32).new(hidden * experts) do |i|
          channel = i % hidden
          channel == 0 ? (i // hidden - 16).to_f32 / 16 : (channel % 17 - 8).to_f32 / 256
        end
        shared_router = Array(Float32).new(hidden) do |i|
          i == 0 ? 1.75_f32 : (i % 19 - 9).to_f32 / 256
        end
        quantized = {
          "gate_exps"  => {:iq4_xs, hidden * intermediate, experts},
          "up_exps"    => {:iq4_xs, hidden * intermediate, experts},
          "down_exps"  => {:q4_k, intermediate * hidden, experts},
          "gate_shexp" => {:q8_0, hidden * shared, 1},
          "up_shexp"   => {:q8_0, hidden * shared, 1},
          "down_shexp" => {:q8_0, shared * hidden, 1},
        }
        packed = {} of String => Bytes
        quantized.each_with_index do |(name, (kind, elements, matrices)), index|
          type = ML::GGUF::TensorType.parse(kind.to_s)
          packed[name] = qwen4_moe_packed(type, elements * matrices, index.to_u64 + 23_u64)
        end
        dense = {"gate_inp" => router, "gate_inp_shexp" => shared_router}
        views = {"gate_inp", "gate_inp_shexp", "gate_exps", "up_exps", "down_exps",
                 "gate_shexp", "up_shexp", "down_shexp"}.map do |name|
          bytes = if values = dense[name]?
                    Slice.new(values.to_unsafe.as(UInt8*), values.size * sizeof(Float32))
                  else
                    packed[name]
                  end
          buffer = ML::MetalBuffer.new(bytes.size.to_i64 + 8)
          buffers << buffer
          (buffer.contents.as(UInt8*) + 8).copy_from(bytes.to_unsafe, bytes.size)
          Qwen4Moe::View.new(buffer, 8_i64)
        end
        weights = Qwen4Moe::Weights.new(*views)
        input_values = Array(Float32).new(tokens * hidden) do |i|
          i % hidden == 0 ? [1.0_f32, -1.0_f32, 0.0_f32][i // hidden] : (((i * 29) % 101) - 50).to_f32 / 64
        end
        input = ML::MetalBuffer.from_array(input_values)
        output = ML::MetalBuffer.from_array(Array(Float32).new(tokens * hidden + 2, -12345.0_f32))
        workspace = ML::MetalBuffer.new(moe.workspace_bytes(tokens) + 8)
        buffers.concat({input, output, workspace})
        x = Qwen4Moe::View.new(input)
        y = Qwen4Moe::View.new(output, 4_i64)
        scratch = Qwen4Moe::View.new(workspace, 8_i64)

        qwen4_moe_encode do |encoder|
          expect_raises(ArgumentError, /disjoint/) { moe.encode(encoder, weights, x, x, scratch, tokens) }
          expect_raises(ArgumentError, /workspace/) do
            moe.encode(encoder, weights, x, y, Qwen4Moe::View.new(workspace, 12_i64), tokens)
          end
          expect_raises(ArgumentError, /overlap weights/) do
            moe.encode(encoder, weights, x, Qwen4Moe::View.new(views[0].buffer, 8_i64), scratch, tokens)
          end
          moe.encode(encoder, weights, x, y, scratch, tokens)
        end
        actual = output.read(tokens * hidden + 2)
        actual.first.should eq(-12345.0_f32)
        actual.last.should eq(-12345.0_f32)
        route_ids = (workspace.contents.as(UInt32*) + scratch.offset // 4 + tokens * experts)
        tokens.times do |token|
          expected, ids = qwen4_moe_cpu(input_values[token * hidden, hidden], hidden, intermediate, shared, experts, top_k) do |name, expert|
            if values = dense[name]?
              values
            else
              kind, elements, _ = quantized[name]
              type = ML::GGUF::TensorType.parse(kind.to_s)
              bytes = (elements // type.block_elements) * type.block_bytes
              ML::GGUF::Dequant.dequantize(packed[name][(expert || 0) * bytes, bytes], type, elements)
            end
          end
          expected.max_of(&.abs).should be > 0.001
          ids.each_with_index { |id, rank| route_ids[token * top_k + rank].should eq(id.to_u32) }
          expected.each_with_index do |value, channel|
            actual[1 + token * hidden + channel].to_f64.should be_close(value, 2.0e-4 + value.abs * 5.0e-5)
          end
        end

        qwen4_moe_encode { |encoder| moe.encode(encoder, weights, x, y, scratch, 2) }
        pair_ids = workspace.contents.as(UInt32*) + scratch.offset // 4 + 2 * experts
        pair_output = output.read(2 * hidden + 2)
        pair_output.first.should eq(-12345.0_f32)
        2.times do |token|
          logits = qwen4_moe_rows(router, input_values[token * hidden, hidden], experts)
          ids = (0...experts).to_a.sort_by { |id| {-logits[id], id} }.first(top_k)
          ids.each_with_index { |id, rank| pair_ids[token * top_k + rank].should eq(id.to_u32) }
        end
        (2 * hidden).times do |channel|
          reference = actual[1 + channel].to_f64
          pair_output[1 + channel].to_f64.should be_close(reference, 1.0e-5 + reference.abs * 1.0e-6)
        end

        # Repeat the independently checked rows to exercise full and tail
        # expert tiles with distinct routes, as well as the output bounds.
        fast_moe = Qwen4Moe.new(hidden, intermediate, shared, experts, top_k, fast_prefill: true)
        fast_moe.workspace_bytes(128).should eq(moe.workspace_bytes(128))
        fast_moe.workspace_bytes(129).should be > moe.workspace_bytes(129)
        {128, 129, 512, 1024, 1536, 2048}.each do |wide_tokens|
          wide_input = ML::MetalBuffer.from_array(Array(Float32).new(wide_tokens * hidden) { |i| input_values[i % input_values.size] })
          wide_output = ML::MetalBuffer.from_array(Array(Float32).new(wide_tokens * hidden + 2, -12345.0_f32))
          workspace_bytes = fast_moe.workspace_bytes(wide_tokens)
          wide_workspace = ML::MetalBuffer.new(workspace_bytes + 2 * sizeof(UInt32))
          workspace_words = wide_workspace.contents.as(UInt32*)
          last_word = workspace_bytes // sizeof(UInt32) + 1
          workspace_words[0] = 0xdeadbeef_u32
          workspace_words[last_word] = 0xdeadbeef_u32
          buffers.concat({wide_input, wide_output, wide_workspace})
          qwen4_moe_encode do |encoder|
            fast_moe.encode(encoder, weights, Qwen4Moe::View.new(wide_input), Qwen4Moe::View.new(wide_output, 4_i64),
              Qwen4Moe::View.new(wide_workspace, 4_i64), wide_tokens)
          end
          workspace_words[0].should eq(0xdeadbeef_u32)
          workspace_words[last_word].should eq(0xdeadbeef_u32)
          wide_actual = wide_output.read(wide_tokens * hidden + 2)
          wide_actual.first.should eq(-12345.0_f32)
          wide_actual.last.should eq(-12345.0_f32)
          wide_tokens.times do |token|
            actual_offset = 1 + token * hidden
            ref_offset = 1 + (token % tokens) * hidden
            error = hidden.times.sum(0.0) do |channel|
              delta = wide_actual[actual_offset + channel].to_f64 - actual[ref_offset + channel].to_f64
              delta * delta
            end
            reference = hidden.times.sum(0.0) do |channel|
              value = actual[ref_offset + channel].to_f64
              value * value
            end
            Math.sqrt(error / reference).should be < 0.003
          end
          if wide_tokens == 2048
            wide_words = Slice.new(wide_output.contents.as(UInt32*), wide_tokens * hidden + 2)
            sentinel = (-12345.0_f32).unsafe_as(UInt32)
            wide_words.fill(sentinel)
            qwen4_moe_encode do |encoder|
              fast_moe.encode(encoder, weights, Qwen4Moe::View.new(wide_input), Qwen4Moe::View.new(wide_output, 4_i64),
                Qwen4Moe::View.new(wide_workspace, 4_i64), wide_tokens, last_row_only: true)
            end
            final_offset = 1 + (wide_tokens - 1) * hidden
            wide_words[0, final_offset].all? { |word| word == sentinel }.should be_true
            hidden.times do |channel|
              wide_words[final_offset + channel].should eq(wide_actual[final_offset + channel].unsafe_as(UInt32))
            end
            wide_words.last.should eq(sentinel)
            workspace_words[0].should eq(0xdeadbeef_u32)
            workspace_words[last_word].should eq(0xdeadbeef_u32)
            wide_input.contents.as(Float32*)[(wide_tokens - 1) * hidden] = Float32::NAN
            qwen4_moe_encode do |encoder|
              fast_moe.encode(encoder, weights, Qwen4Moe::View.new(wide_input), Qwen4Moe::View.new(wide_output, 4_i64),
                Qwen4Moe::View.new(wide_workspace, 4_i64), wide_tokens, last_row_only: true)
            end
            wide_output.read(wide_tokens * hidden + 2)[final_offset, hidden].all?(&.nan?).should be_true
          end
        end

        # Compact in router rank order and retain the probabilities from the
        # first command. The batch fixture above supplies a distinct route order
        # and a direct full-weight result on the same device.
        control = ML::MetalBuffer.new(3_i64 * top_k * sizeof(UInt32))
        buffers << control
        local_ids = control.contents.as(UInt32*) + 2 * top_k
        top_k.times { |rank| local_ids[rank] = rank.to_u32 }
        stride = top_k.to_i64 * sizeof(UInt32)
        ids = Qwen4Moe::View.new(control)
        probabilities = Qwen4Moe::View.new(control, stride)
        compact = Qwen4Moe::Route.new(Qwen4Moe::View.new(control, 2 * stride), probabilities)
        qwen4_moe_encode do |encoder|
          moe.encode_router(encoder, weights.router, x, scratch, Qwen4Moe::Route.new(ids, probabilities))
        end
        selected = Slice.new(control.contents.as(UInt32*), top_k)
        packed_views = {"gate_exps", "up_exps", "down_exps"}.map do |name|
          bytes = packed[name].size // experts
          buffer = ML::MetalBuffer.new(bytes.to_i64 * top_k)
          buffers << buffer
          selected.each_with_index do |id, rank|
            origin = packed[name][id.to_i * bytes, bytes]
            (buffer.contents.as(UInt8*) + rank * bytes).copy_from(origin.to_unsafe, bytes)
          end
          Qwen4Moe::View.new(buffer)
        end
        compact_weights = Qwen4Moe::Weights.new(weights.router, weights.shared_router, *packed_views,
          weights.shared_gate, weights.shared_up, weights.shared_down)
        qwen4_moe_encode { |encoder| moe.encode(encoder, weights, x, y, scratch, 1) }
        full_token = output.read(hidden + 1)
        full_token.first.should eq(-12345.0_f32)
        hidden.times do |channel|
          reference = actual[1 + channel].to_f64
          full_token[1 + channel].to_f64.should be_close(reference, 1.0e-5 + reference.abs * 1.0e-6)
        end
        qwen4_moe_encode do |encoder|
          moe.encode(encoder, compact_weights, x, y, scratch, 1, compact_route: compact)
        end
        output.read(hidden + 1).should eq(full_token)

        input.contents.as(Float32*)[hidden] = Float32::INFINITY
        qwen4_moe_encode { |encoder| moe.encode(encoder, weights, x, y, scratch, tokens) }
        top_k.times { |rank| route_ids[top_k + rank].should eq(UInt32::MAX) }
        with_invalid = output.read(tokens * hidden + 2)
        with_invalid[1 + hidden, hidden].all?(&.nan?).should be_true
        with_invalid[0, hidden + 1].should eq(actual[0, hidden + 1])
        with_invalid[1 + 2 * hidden, hidden + 1].should eq(actual[1 + 2 * hidden, hidden + 1])
      ensure
        buffers.reverse_each &.release
        lease.close
      end
    end

    it "matches full routing with compact unique experts for batches up to 64 tokens" do
      lease = ML::Metal::ProcessLease.acquire
      buffers = [] of ML::MetalBuffer
      begin
        unless ML::Metal::Device.init!
          pending!("Metal device is unavailable")
          next
        end

        hidden = 256
        intermediate = 256
        shared = 32
        experts = 35
        top_k = 2
        max_tokens = 128
        moe = Qwen4Moe.new(hidden, intermediate, shared, experts, top_k)
        router = Array(Float32).new(hidden * experts) do |i|
          i % hidden == 0 ? (i // hidden - 17).to_f32 : 0.0_f32
        end
        shared_router = Array(Float32).new(hidden, 0.0_f32)
        quantized = {
          "gate_exps"  => {:iq4_xs, hidden * intermediate, experts},
          "up_exps"    => {:iq4_xs, hidden * intermediate, experts},
          "down_exps"  => {:q4_k, intermediate * hidden, experts},
          "gate_shexp" => {:q8_0, hidden * shared, 1},
          "up_shexp"   => {:q8_0, hidden * shared, 1},
          "down_shexp" => {:q8_0, shared * hidden, 1},
        }
        packed = {} of String => Bytes
        quantized.each_with_index do |(name, (kind, elements, matrices)), index|
          type = ML::GGUF::TensorType.parse(kind.to_s)
          packed[name] = qwen4_moe_packed(type, elements * matrices, index.to_u64 + 71_u64)
        end
        dense = {"gate_inp" => router, "gate_inp_shexp" => shared_router}
        views = {"gate_inp", "gate_inp_shexp", "gate_exps", "up_exps", "down_exps",
                 "gate_shexp", "up_shexp", "down_shexp"}.map do |name|
          bytes = if values = dense[name]?
                    Slice.new(values.to_unsafe.as(UInt8*), values.size * sizeof(Float32))
                  else
                    packed[name]
                  end
          buffer = ML::MetalBuffer.new(bytes.size.to_i64)
          buffers << buffer
          buffer.contents.as(UInt8*).copy_from(bytes.to_unsafe, bytes.size)
          Qwen4Moe::View.new(buffer)
        end
        weights = Qwen4Moe::Weights.new(*views)

        compact_expert_ids = [34_u32, 33_u32, 0_u32, 1_u32]
        compact_views = {"gate_exps", "up_exps", "down_exps"}.map do |name|
          bytes = packed[name].size // experts
          buffer = ML::MetalBuffer.new(bytes.to_i64 * compact_expert_ids.size)
          buffers << buffer
          compact_expert_ids.each_with_index do |id, slot|
            source = packed[name][id.to_i * bytes, bytes]
            (buffer.contents.as(UInt8*) + slot * bytes).copy_from(source.to_unsafe, bytes)
          end
          Qwen4Moe::View.new(buffer, 0_i64, bytes.to_i64 * compact_expert_ids.size)
        end
        compact_weights = Qwen4Moe::Weights.new(weights.router, weights.shared_router, *compact_views,
          weights.shared_gate, weights.shared_up, weights.shared_down)

        negative_tokens = {1, 7, 12, 20, 30, 40}
        input_values = Array(Float32).new(max_tokens * hidden) do |i|
          i % hidden == 0 ? (negative_tokens.includes?(i // hidden) ? -1.0_f32 : 1.0_f32) : 0.0_f32
        end
        input = ML::MetalBuffer.from_array(input_values)
        full_output = ML::MetalBuffer.from_array(Array(Float32).new(max_tokens * hidden, -12345.0_f32))
        compact_output = ML::MetalBuffer.from_array(Array(Float32).new(max_tokens * hidden, -12345.0_f32))
        scalar_output = ML::MetalBuffer.from_array(Array(Float32).new(max_tokens * hidden, -12345.0_f32))
        workspace = ML::MetalBuffer.new(moe.workspace_bytes(max_tokens))
        scalar_workspace = ML::MetalBuffer.new(moe.workspace_bytes(1))
        control = ML::MetalBuffer.new(2_i64 * max_tokens * top_k * sizeof(UInt32))
        descriptor_offset = 12_i64
        descriptors = ML::MetalBuffer.new(descriptor_offset + 6_i64 * max_tokens * top_k * sizeof(UInt32))
        buffers.concat({input, full_output, compact_output, scalar_output, workspace, scalar_workspace, control, descriptors})

        input_view = Qwen4Moe::View.new(input)
        full_view = Qwen4Moe::View.new(full_output)
        compact_view = Qwen4Moe::View.new(compact_output)
        scratch = Qwen4Moe::View.new(workspace)
        max_routes = max_tokens * top_k
        route = Qwen4Moe::Route.new(Qwen4Moe::View.new(control),
          Qwen4Moe::View.new(control, max_routes.to_i64 * sizeof(Float32)))
        route_ids = control.contents.as(UInt32*)
        route_probabilities = (control.contents.as(Float32*) + max_routes)
        lookup = {} of UInt32 => UInt32
        compact_expert_ids.each_with_index { |id, slot| lookup[id] = slot.to_u32 }

        group_lengths = Set(Int32).new
        {2, 4, 16, max_tokens}.each do |tokens|
          qwen4_moe_encode do |encoder|
            moe.encode(encoder, weights, input_view, full_view, scratch, tokens)
          end

          active_routes = tokens * top_k
          workspace_floats = workspace.contents.as(Float32*)
          full_ids = (workspace_floats + tokens * experts).as(UInt32*)
          full_probabilities = workspace_floats + tokens * experts + active_routes
          routed_ids = Slice.new(full_ids, active_routes).to_a
          routed_probabilities = Slice.new(full_probabilities, active_routes).to_a
          standalone_route = Qwen4Moe::Route.new(
            Qwen4Moe::View.new(workspace, tokens.to_i64 * experts * sizeof(Float32)),
            Qwen4Moe::View.new(workspace, (tokens.to_i64 * experts + active_routes) * sizeof(Float32)))
          qwen4_moe_encode do |encoder|
            moe.encode_router(encoder, weights.router, input_view, Qwen4Moe::View.new(workspace),
              standalone_route, tokens)
          end
          Slice.new(full_ids, active_routes).to_a.should eq(routed_ids)
          Slice.new(full_probabilities, active_routes).to_a.should eq(routed_probabilities)

          selected = routed_ids
          selected.uniq.should eq(compact_expert_ids.uniq)
          active_routes.times do |entry|
            route_ids[entry] = lookup[selected[entry]]
            route_probabilities[entry] = routed_probabilities[entry]
          end

          qwen4_moe_encode do |encoder|
            moe.encode(encoder, compact_weights, input_view, compact_view, scratch, tokens,
              compact_route: route, compact_experts: compact_expert_ids.size)
          end

          if tokens >= 16
            direct = compact_output.read(tokens * hidden).map { |value| value.unsafe_as(UInt32) }
            group_words = (descriptors.contents.as(UInt8*) + descriptor_offset).as(UInt32*)
            groups = 0
            compact_expert_ids.size.times do |expert|
              indices = (0...active_routes).select { |index| route_ids[index] == expert }
              indices.each_slice(4) do |indices_slice|
                group_lengths << indices_slice.size
                record = group_words + groups * 6
                record[0] = expert.to_u32
                record[1] = indices_slice.size.to_u32
                4.times { |i| record[2 + i] = (indices_slice[i]? || 0).to_u32 }
                groups += 1
              end
            end
            group_view = Qwen4Moe::View.new(descriptors, descriptor_offset, groups.to_i64 * 6 * sizeof(UInt32))
            compact_output.contents.as(Float32*).to_slice(tokens * hidden).fill(-12345.0_f32)
            qwen4_moe_encode do |encoder|
              if tokens == 16
                # The first group contains four routes. Duplicating one must
                # fail rather than allow parallel writes to the same row.
                saved = group_words[3]
                group_words[3] = group_words[2]
                expect_raises(ArgumentError, /grouped route/) do
                  moe.encode(encoder, compact_weights, input_view, compact_view, scratch, tokens,
                    compact_route: route, compact_experts: compact_expert_ids.size,
                    compact_groups: group_view, compact_group_count: groups)
                end
                group_words[3] = saved
                private_groups = ML::MetalBuffer.new(group_view.length.not_nil!, ML::StorageMode::Private)
                buffers << private_groups
                expect_raises(ArgumentError, /shared/) do
                  moe.encode(encoder, compact_weights, input_view, compact_view, scratch, tokens,
                    compact_route: route, compact_experts: compact_expert_ids.size,
                    compact_groups: Qwen4Moe::View.new(private_groups), compact_group_count: groups)
                end
              end
              moe.encode(encoder, compact_weights, input_view, compact_view, scratch, tokens,
                compact_route: route, compact_experts: compact_expert_ids.size,
                compact_groups: group_view, compact_group_count: groups)
            end
            compact_output.read(tokens * hidden).map { |value| value.unsafe_as(UInt32) }.should eq(direct)
            full_output.read(tokens * hidden).map { |value| value.unsafe_as(UInt32) }.should eq(direct)
          end

          # Independent one-token commands exercise the scalar route and shared expert.
          tokens.times do |token|
            token_input = Qwen4Moe::View.new(input, token.to_i64 * hidden * sizeof(Float32))
            token_output = Qwen4Moe::View.new(scalar_output, token.to_i64 * hidden * sizeof(Float32))
            qwen4_moe_encode do |encoder|
              moe.encode(encoder, weights, token_input, token_output,
                Qwen4Moe::View.new(scalar_workspace), 1)
            end
          end

          full_values = full_output.read(tokens * hidden)
          compact_values = compact_output.read(tokens * hidden)
          scalar_values = scalar_output.read(tokens * hidden)
          compact_values.each_with_index do |value, index|
            value.to_f64.should be_close(full_values[index].to_f64, 1.0e-6 + full_values[index].abs * 1.0e-6)
            value.to_f64.should be_close(scalar_values[index].to_f64,
              5.0e-5 + scalar_values[index].abs * 2.0e-5)
          end
        end
        group_lengths.should eq(Set{1, 2, 3, 4})
      ensure
        buffers.reverse_each &.release
        lease.close
      end
    end
  end
{% end %}
