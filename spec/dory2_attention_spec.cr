require "spec"
require "../src/ml/metal/dispatch"
require "../src/ml/metal/process_lease"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  private DORY2_ATTN_SOURCE = {{ read_file("#{__DIR__}/../src/ml/metal/kernels/dory2/decoder.metal") }}
  private DORY2_FLASH_SOURCE = {{ read_file("#{__DIR__}/../src/ml/metal/kernels/dory2/attention_prefill.metal") }}
  private ATTN_GUARD = -12345.25_f32
  private ATTN_PREFIX = 32
  private ATTN_PARTIAL_FLOATS = 24 * 16 * 33 * 4

  private def attention_sample(i : Int32) : Float32
    (((i * 73 + (i // 11) * 29 + (i // 127) * 17) % 1009) - 504).to_f32 / 509.0_f32
  end

  private def attention_check(pos : Int32, extreme : Bool, rows : Int32 = 1, *,
                              short : Bool = false, overflow : Bool = false) : Nil
    # Cache rows contain 1024 half keys followed by 1024 half values.
    # Padding after the causal prefix must never affect the result.
    half_values = {0x3c00_u16, 0xb800_u16, 0x3400_u16, 0xc000_u16, 0x3800_u16, 0xb000_u16, 0x0000_u16}
    cache = Array(UInt16).new(ATTN_PREFIX + (pos + rows + 2) * 2048 + ATTN_PREFIX, 0x7bff_u16)
    (pos + rows).times do |t|
      1024.times do |d|
        idx = ATTN_PREFIX + t * 2048 + d
        cache[idx] = if extreme
                       # Equal maxima in distant partitions exercise rescaling
                       # and tails while the remaining logits are very negative.
                       t == pos // 2 || t == pos + rows - 1 ? 0x3c00_u16 : 0xbc00_u16
                     else
                       half_values[(t * 41 + d * 17 + (t // 7) * 31 + (d // 13) * 5) % half_values.size]
                     end
        cache[idx + 1024] = half_values[(t * 13 + d * 3 + (t // 11) * 19 + d // 7) % half_values.size]
      end
    end
    query = Array(Float32).new(ATTN_PREFIX + (rows - 1) * 11264 + 3072 + ATTN_PREFIX, ATTN_GUARD)
    rows.times do |r|
      3072.times do |i|
        query[ATTN_PREFIX + r * 11264 + i] = extreme ? 32.0_f32 : attention_sample(i + r * 3072)
      end
    end
    # One overflowing dot product must not turn into a finite prediction.
    128.times { |i| query[ATTN_PREFIX + i] = Float32::MAX } if overflow
    output = Array(Float32).new(ATTN_PREFIX + 3072 * rows + ATTN_PREFIX, ATTN_GUARD)
    partials = Array(Float32).new(ATTN_PREFIX + ATTN_PARTIAL_FLOATS + ATTN_PREFIX, ATTN_GUARD)
    buffers = [] of ML::MetalBuffer
    begin
      q = ML::MetalBuffer.from_array(query)
      buffers << q
      kv = ML::MetalBuffer.new(cache.size.to_i64 * sizeof(UInt16))
      buffers << kv
      kv.write_bytes(cache.to_unsafe.as(UInt8*), cache.size * sizeof(UInt16))
      serial = ML::MetalBuffer.from_array(output)
      buffers << serial
      split = ML::MetalBuffer.from_array(output)
      buffers << split
      replay = ML::MetalBuffer.from_array(output)
      buffers << replay
      work = ML::MetalBuffer.from_array(partials)
      buffers << work
      pipeline = ->(name : String) do
        p = ML::Metal::PipelineCache.get_or_compile(name, DORY2_ATTN_SOURCE)
        raise "Dory2 attention requires 32-wide SIMD groups" unless p.thread_execution_width == 32 && p.max_total_threads_per_threadgroup >= 32
        p
      end
      serial_pipeline = pipeline.call("dory2_attention")
      short_pipeline = pipeline.call("dory2_attention_short") if short
      split_pipeline = pipeline.call("dory2_attention_split")
      merge_pipeline = pipeline.call("dory2_attention_merge")
      flash_pipeline = ML::Metal::PipelineCache.get_or_compile("dory2_attention_prefill", DORY2_FLASH_SOURCE)
      flash_pipeline.thread_execution_width.should eq(32)
      flash_pipeline.max_total_threads_per_threadgroup.should be >= 128
      cmd = ML::Metal::CommandBuffer.new
      enc = ML::Metal::ComputeEncoder.new(cmd)
      begin
        offset = ATTN_PREFIX.to_i64 * sizeof(Float32)
        enc.set_pipeline(serial_pipeline)
        enc.set_buffer(q, 0, offset: offset)
        enc.set_buffer(kv, 1, offset: ATTN_PREFIX.to_i64 * sizeof(UInt16))
        enc.set_buffer(serial, 2, ML::Metal::BufferAccess::Write, offset: offset)
        enc.set_value(pos.to_u32, 3)
        enc.dispatch_threadgroups({24, rows, 1}, {32, 1, 1})
        2.times do |iteration|
          result = iteration == 0 ? split : replay
          if short_pipeline
            enc.set_pipeline(short_pipeline)
            enc.set_buffer(q, 0, offset: offset)
            enc.set_buffer(kv, 1, offset: ATTN_PREFIX.to_i64 * sizeof(UInt16))
            enc.set_buffer(result, 2, ML::Metal::BufferAccess::Write, offset: offset)
            enc.set_value(pos.to_u32, 3)
            enc.dispatch_threadgroups({24, rows, 1}, {32, 1, 1})
            next
          end
          if rows > 1
            enc.set_pipeline(flash_pipeline)
            enc.set_buffer(q, 0, offset: offset)
            enc.set_buffer(kv, 1, offset: ATTN_PREFIX.to_i64 * sizeof(UInt16))
            enc.set_buffer(result, 2, ML::Metal::BufferAccess::Write, offset: offset)
            enc.set_value(pos.to_u32, 3)
            enc.set_value(rows.to_u32, 4)
            enc.dispatch_threadgroups({24, (rows + 31) // 32, 1}, {128, 1, 1})
            next
          end
          enc.set_pipeline(split_pipeline)
          enc.set_buffer(q, 0, offset: offset)
          enc.set_buffer(kv, 1, offset: ATTN_PREFIX.to_i64 * sizeof(UInt16))
          enc.set_buffer(work, 2, ML::Metal::BufferAccess::Write, offset: offset)
          enc.set_value(pos.to_u32, 3)
          enc.dispatch_threadgroups({24, 16, 1}, {32, 1, 1})
          enc.set_pipeline(merge_pipeline)
          enc.set_buffer(work, 0, offset: offset)
          enc.set_buffer(result, 1, ML::Metal::BufferAccess::Write, offset: offset)
          enc.dispatch_threadgroups({24, 1, 1}, {32, 1, 1})
        end
      ensure
        enc.end_encoding
      end
      cmd.commit_and_wait
      expected = serial.read(output.size)
      actual = split.read(output.size)
      repeated = replay.read(output.size)
      actual.each_with_index do |value, i|
        if i < ATTN_PREFIX || i >= ATTN_PREFIX + 3072 * rows
          value.unsafe_as(UInt32).should eq(ATTN_GUARD.unsafe_as(UInt32))
        else
          ref = expected[i]
          if overflow && i < ATTN_PREFIX + 128
            ref.nan?.should be_true
            value.nan?.should be_true
            repeated[i].nan?.should be_true
            next
          end
          if short
            value.unsafe_as(UInt32).should eq(ref.unsafe_as(UInt32))
          end
          unless value.finite? && ref.finite? && (value - ref).abs <= 0.00005_f32 + 0.00002_f32 * ref.abs
            raise "Dory2 attention pos=#{pos} rows=#{rows} extreme=#{extreme} element=#{i}: #{value} != #{ref}"
          end
        end
        value.unsafe_as(UInt32).should eq(repeated[i].unsafe_as(UInt32))
      end
      work.read(partials.size).each_with_index do |value, i|
        if i < ATTN_PREFIX || i >= ATTN_PREFIX + ATTN_PARTIAL_FLOATS
          value.unsafe_as(UInt32).should eq(ATTN_GUARD.unsafe_as(UInt32))
        end
      end
    ensure
      buffers.reverse_each &.release
    end
  end

  describe "Dory2 causal attention" do
    it "keeps every serial attention bit for short decode and verifier prefixes" do
      pending!("Set DORY2_GPU_TESTS=1 to run the Metal attention test") unless ENV["DORY2_GPU_TESTS"]? == "1"
      lease = ML::Metal::ProcessLease.acquire
      begin
        pending!("Metal device unavailable") unless ML::Metal::Device.init!
        # Exercise every tail length, the first complete group and the
        # last serial row before the verifier switches to split attention.
        [{0, 1}, {1, 1}, {2, 1}, {3, 1}, {4, 1}, {63, 1}, {120, 8}, {125, 3}, {127, 1}].each do |pos, rows|
          attention_check(pos, false, rows, short: true)
          attention_check(pos, true, rows, short: true)
        end
        attention_check(0, true, short: true, overflow: true)
      ensure
        lease.close
      end
    end

    it "matches serial causal attention across boundaries, tails, and extreme logits" do
      pending!("Set DORY2_GPU_TESTS=1 to run the Metal attention test") unless ENV["DORY2_GPU_TESTS"]? == "1"
      lease = ML::Metal::ProcessLease.acquire
      begin
        pending!("Metal device unavailable") unless ML::Metal::Device.init!
        # 128, 144, 160 and 176 keys give each of the 16 partitions
        # zero through three remaining keys after groups of four.
        [127, 128, 143, 159, 175, 257, 824, 2048, 3968, 4095].each do |pos|
          attention_check(pos, false)
          attention_check(pos, true)
        end
        # End just before, on and after a 16-key tile with a full query group.
        [{0, 16}, {0, 31}, {15, 32}, {16, 32}, {17, 32}, {29, 32}, {255, 33}, {1024, 65}, {3840, 256}].each do |pos, rows|
          attention_check(pos, false, rows)
          attention_check(pos, true, rows)
        end
      ensure
        lease.close
      end
    end
  end
{% end %}
