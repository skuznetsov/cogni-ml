require "spec"
require "../src/ml/models/dory2/gdp"
require "../src/ml/models/dory2/metal/gdp_prefill"
require "../src/ml/metal/process_lease"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  private alias PrefillConfig = ML::Dory2::GDP::Config
  private alias PrefillBlock = ML::Dory2::Metal::GDPBlock
  private alias PrefillView = ML::Dory2::View

  private def prefill_values(n : Int32, salt : Int32, scale : Float32) : Array(Float32)
    Array(Float32).new(n) do |i|
      (((i * 37 + (i // 7) * 13 + (i // 13) * salt + salt * 19) % 101) - 50).to_f32 * scale
    end
  end

  private def prefill_read_private(buffer : ML::MetalBuffer) : Array(Float32)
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

  private def prefill_restore(block : PrefillBlock, history : ML::MetalBuffer, state : ML::MetalBuffer) : Nil
    ML::Metal::Dispatch.execute_blit do |blit|
      blit.copy_buffer(history, 0, block.history, 0, history.size.to_i32)
      blit.copy_buffer(state, 0, block.state, 0, state.size.to_i32)
    end
    block.mark_restored!
  end

  private def prefill_bits_equal(actual : Array(Float32), expected : Array(Float32), label : String) : Nil
    raise "#{label} length mismatch" unless actual.size == expected.size
    actual.each_with_index do |value, i|
      reference = expected[i]
      unless value.finite? && reference.finite? && value.unsafe_as(UInt32) == reference.unsafe_as(UInt32)
        raise "#{label}[#{i}]: #{value} (#{value.unsafe_as(UInt32)}) != #{reference} (#{reference.unsafe_as(UInt32)})"
      end
    end
  end

  # Compare a persistent chunked block with a separate fused single-token
  # block. Both start with nonzero state and history and execute the same input
  # stream. Guard ranges also exercise nonzero byte offsets for all outputs.
  private def prefill_differential(c : PrefillConfig, chunks : Array(Int32)) : Nil
    buffers = [] of ML::MetalBuffer
    baseline = nil.as(PrefillBlock?)
    batched = nil.as(PrefillBlock?)
    begin
      base = PrefillBlock.new(c, fused: true)
      baseline = base
      batch = PrefillBlock.new(c, fused: true)
      batched = batch
      total = chunks.sum + 1 # One fused follow-up after the last chunk.
      guard = 7
      suffix = 11
      upload = ->(values : Array(Float32)) do
        buf = ML::MetalBuffer.from_array(values)
        buffers << buf
        buf
      end
      allocate = ->(bytes : Int64) do
        buf = ML::MetalBuffer.new(bytes)
        buffers << buf
        buf
      end
      history = upload.call(prefill_values(c.history_elements, 41, 0.011_f32))
      state = upload.call(prefill_values(c.state_elements, 43, 0.007_f32))
      prefill_restore(base, history, state)
      prefill_restore(batch, history, state)

      mixed_values = [] of Float32
      z_values = [] of Float32
      alpha_values = [] of Float32
      beta_values = [] of Float32
      total.times do |token|
        mixed_values.concat(prefill_values(c.mixed_dim, token * 7 + 1, 0.018_f32))
        z_values.concat(prefill_values(c.value_dim, token * 11 + 2, 0.025_f32))
        alpha_values.concat(prefill_values(c.value_heads, token * 5 + 3, 0.025_f32))
        beta_values.concat(prefill_values(c.steps * c.value_heads, token * 3 + 4, 0.035_f32))
      end
      mixed = PrefillView.new(upload.call(mixed_values))
      z = PrefillView.new(upload.call(z_values))
      alpha = PrefillView.new(upload.call(alpha_values))
      beta = PrefillView.new(upload.call(beta_values))
      conv = PrefillView.new(upload.call(prefill_values(c.mixed_dim * c.conv_width, 9, 0.012_f32)))
      bias = PrefillView.new(upload.call(prefill_values(c.value_heads, 10, 0.018_f32)))
      a = PrefillView.new(upload.call(Array(Float32).new(c.value_heads) { |h| -0.3_f32 - h.to_f32 * 0.045_f32 }))
      norm = PrefillView.new(upload.call(prefill_values(c.value_dim, 11, 0.008_f32).map { |x| x + 1.0_f32 }))

      output_length = guard + total * c.value_dim + suffix
      expected_buffer = upload.call(Array(Float32).new(output_length, -999.0_f32))
      actual_buffer = upload.call(Array(Float32).new(output_length, -999.0_f32))
      expected = PrefillView.new(expected_buffer)
      actual = PrefillView.new(actual_buffer)
      single_workspace = PrefillView.new(allocate.call(base.workspace_bytes))
      max_chunk = chunks.max
      workspace_elements = (batch.prefill_workspace_bytes(max_chunk) // 4).to_i32
      workspace_buffer = upload.call(Array(Float32).new(guard + workspace_elements + suffix, -777.0_f32))
      workspace = PrefillView.new(workspace_buffer).slice(guard, workspace_elements)

      start = 0
      chunks.each do |count|
        command = ML::Metal::CommandBuffer.new
        encoder = ML::Metal::ComputeEncoder.new(command, concurrent: true)
        begin
          count.times do |i|
            token = start + i
            base.encode_core(encoder,
              mixed.slice(token * c.mixed_dim, c.mixed_dim),
              z.slice(token * c.value_dim, c.value_dim),
              alpha.slice(token * c.value_heads, c.value_heads),
              beta.slice(token * c.steps * c.value_heads, c.steps * c.value_heads),
              conv, bias, a, norm,
              expected.slice(guard + token * c.value_dim, c.value_dim), single_workspace)
          end
          batch.encode_prefill(encoder,
            mixed.slice(start * c.mixed_dim, count * c.mixed_dim),
            z.slice(start * c.value_dim, count * c.value_dim),
            alpha.slice(start * c.value_heads, count * c.value_heads),
            beta.slice(start * c.steps * c.value_heads, count * c.steps * c.value_heads),
            conv, bias, a, norm,
            actual.slice(guard + start * c.value_dim, count * c.value_dim), workspace, count)
        ensure
          encoder.end_encoding
        end
        command.commit_and_wait
        start += count
        prefill_bits_equal(actual_buffer.read(output_length), expected_buffer.read(output_length), "output after #{start} tokens")
        prefill_bits_equal(prefill_read_private(batch.history), prefill_read_private(base.history), "history after #{start} tokens")
        prefill_bits_equal(prefill_read_private(batch.state), prefill_read_private(base.state), "state after #{start} tokens")
      end

      # A subsequent single-token encode must consume exactly the same state.
      command = ML::Metal::CommandBuffer.new
      encoder = ML::Metal::ComputeEncoder.new(command, concurrent: true)
      begin
        { {base, expected}, {batch, actual} }.each do |block, output|
          block.encode_core(encoder,
            mixed.slice(start * c.mixed_dim, c.mixed_dim),
            z.slice(start * c.value_dim, c.value_dim),
            alpha.slice(start * c.value_heads, c.value_heads),
            beta.slice(start * c.steps * c.value_heads, c.steps * c.value_heads),
            conv, bias, a, norm, output.slice(guard + start * c.value_dim, c.value_dim), single_workspace)
        end
      ensure
        encoder.end_encoding
      end
      command.commit_and_wait
      prefill_bits_equal(actual_buffer.read(output_length), expected_buffer.read(output_length), "follow-up output")
      prefill_bits_equal(prefill_read_private(batch.history), prefill_read_private(base.history), "follow-up history")
      prefill_bits_equal(prefill_read_private(batch.state), prefill_read_private(base.state), "follow-up state")
      {actual_buffer, expected_buffer}.each do |buffer|
        values = buffer.read(output_length)
        prefill_bits_equal(values[0, guard], Array(Float32).new(guard, -999.0_f32), "output prefix guard")
        prefill_bits_equal(values[output_length - suffix, suffix], Array(Float32).new(suffix, -999.0_f32), "output suffix guard")
      end
      work = workspace_buffer.read(guard + workspace_elements + suffix)
      prefill_bits_equal(work[0, guard], Array(Float32).new(guard, -777.0_f32), "workspace prefix guard")
      prefill_bits_equal(work[guard + workspace_elements, suffix], Array(Float32).new(suffix, -777.0_f32), "workspace suffix guard")
    ensure
      batched.try &.close
      baseline.try &.close
      buffers.reverse_each &.release
    end
  end

  describe ML::Dory2::Metal::GDPBlock do
    it "matches fused single-token outputs and persistent state bitwise across chunks" do
      pending!("Set DORY2_GPU_TESTS=1 to run the Metal prefill differential") unless ENV["DORY2_GPU_TESTS"]? == "1"
      lease = ML::Metal::ProcessLease.acquire
      begin
        pending!("Metal device unavailable") unless ML::Metal::Device.init!
        [1, 31, 32, 33, 63, 64].each_with_index do |key_size, i|
          width = [2, 4, 8, 16, 3, 5][i]
          c = PrefillConfig.new(key_size, 2, 3, 6, conv_width: width)
          prefill_differential(c, [2, 3, 7, 31, 64, 65, 128, 256])
        end
        # The eight-row kernel must not cross value heads. Both fallback
        # shapes have a total value dimension divisible by eight.
        prefill_differential(PrefillConfig.new(64, 2, 8, 6), [2, 31, 64, 129, 256, 1024])
        # Three SIMD groups per head exercise all 24 V lanes and nonzero
        # row offsets. Carry state across full and partial 32-token gate windows.
        prefill_differential(PrefillConfig.new(64, 2, 24, 6), [3, 17, 31, 32, 33, 63, 64, 65, 129])
        prefill_differential(PrefillConfig.new(63, 2, 8, 6), [3, 17])
        prefill_differential(PrefillConfig.new(64, 2, 12, 6), [5, 9])
        # Exercise the two scalar specializations independently. The first
        # layout starts Q/K on a 64-channel boundary. The second has a
        # 384-channel post group but needs the separate Q/K normalization.
        prefill_differential(PrefillConfig.new(64, 2, 16, 4), [2, 7])
        prefill_differential(PrefillConfig.new(63, 2, 32, 24), [3, 8])
        prefill_differential(PrefillConfig.new, [2, 3, 63, 64, 65, 80, 2048])
      ensure
        lease.close
      end
    end

    it "rejects invalid counts, shapes, and overlapping writes before encoding" do
      pending!("Set DORY2_GPU_TESTS=1 to run Metal prefill validation") unless ENV["DORY2_GPU_TESTS"]? == "1"
      lease = ML::Metal::ProcessLease.acquire
      buffers = [] of ML::MetalBuffer
      block = nil.as(PrefillBlock?)
      begin
        pending!("Metal device unavailable") unless ML::Metal::Device.init!
        c = PrefillConfig.new(33, 2, 3, 6)
        gpu = PrefillBlock.new(c, fused: true)
        block = gpu
        [0, 1, PrefillBlock::MAX_PREFILL + 1].each { |count| expect_raises(ArgumentError) { gpu.prefill_workspace_bytes(count) } }
        gpu.prefill_workspace_bytes(2).should eq(2 * gpu.workspace_bytes)
        gpu.prefill_workspace_bytes(64).should eq(64 * gpu.workspace_bytes)
        size = Math.max(c.mixed_dim.to_i64 * c.conv_width * 4, gpu.prefill_workspace_bytes(2))
        buffer = ML::MetalBuffer.new(size)
        buffers << buffer
        view = PrefillView.new(buffer)
        write_buffer = ML::MetalBuffer.new(gpu.prefill_workspace_bytes(2))
        buffers << write_buffer
        write_view = PrefillView.new(write_buffer)
        command = ML::Metal::CommandBuffer.new
        encoder = ML::Metal::ComputeEncoder.new(command)
        begin
          # Count and dimension checks run before any pipeline or state mutation.
          [0, 1, PrefillBlock::MAX_PREFILL + 1].each do |count|
            expect_raises(ArgumentError) do
              gpu.encode_prefill(encoder, view, view, view, view, view, view, view, view, view, view, count)
            end
          end
          expect_raises(ArgumentError, /mixed requires/) do
            gpu.encode_prefill(encoder, view.slice(0, 1), view, view, view, view, view, view, view, view, view, 2)
          end
          expect_raises(ArgumentError, /aligned bytes/) do
            unaligned = PrefillView.new(buffer, 1_i64, buffer.size - 1)
            gpu.encode_prefill(encoder, unaligned, view, view, view, view, view, view, view, view, view, 2)
          end
          expect_raises(ArgumentError, /overlaps mixed/) do
            gpu.encode_prefill(encoder, view, view, view, view, view, view, view, view, view, view, 2)
          end
          expect_raises(ArgumentError, /workspace overlaps output/) do
            gpu.encode_prefill(encoder, view, view, view, view, view, view, view, view, write_view, write_view, 2)
          end
        ensure
          encoder.end_encoding
          command.discard
        end
      ensure
        block.try &.close
        buffers.reverse_each &.release
        lease.close
      end
    end
  end
{% end %}
