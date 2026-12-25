require "spec"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  require "../src/ml/models/dory2/metal/ops"
  require "../src/ml/metal/process_lease"

  private alias LongRows = ML::Dory2::Metal::Rows
  private LONG_CAPACITY    =            262144
  private LONG_GUARD       =     -12345.25_f32
  private LONG_PAD         =                16
  private LONG_HALF_PAD    =                32
  private LONG_DENSE_VALUE = 0.50048828125_f32
  private LONG_DENSE_BITS  =        0x3801_u16
  private LONG_OLD         = [0, 1, 65535, 131071, 131072, 196607, 261970]

  # Values are exactly representable in half, except 1.0003, which must
  # round to 1.0 in the cache. This independent table also checks the append.
  private def long_half_bits(value : Float32) : UInt16
    case value
    when 0.0_f32             then 0x0000_u16
    when 1.0003_f32, 1.0_f32 then 0x3c00_u16
    when -0.5_f32            then 0xb800_u16
    when 0.25_f32            then 0x3400_u16
    when -2.0_f32            then 0xc000_u16
    when 0.5_f32             then 0x3800_u16
    when -1.0_f32            then 0xbc00_u16
    when 7.0_f32             then 0x4700_u16
    when 8.0_f32             then 0x4800_u16
    when 9.0_f32             then 0x4880_u16
    when 10.0_f32            then 0x4900_u16
    else                          raise "Unexpected half fixture value #{value}"
    end
  end

  private def long_stored(value : Float32) : Float64
    value == 1.0003_f32 ? 1.0_f64 : value.to_f64
  end

  private def long_key(tag : Int32, head : Int32, d : Int32) : Float32
    case d
    when   0 then (7 + (tag + head * 2) % 4).to_f32
    when   5 then {-0.5_f32, 0.25_f32, 1.0_f32}[(tag + head) % 3]
    when  63 then 1.0003_f32
    when 127 then (tag + head).even? ? -1.0_f32 : 1.0_f32
    else          0.0_f32
    end
  end

  private def long_value(tag : Int32, head : Int32, d : Int32) : Float32
    {0.0_f32, 1.0003_f32, -0.5_f32, 0.25_f32, -2.0_f32, 0.5_f32, -1.0_f32}[
      (tag * 5 + head * 3 + d * 3 + d // 13) % 7]
  end

  private def long_query(row : Int32, head : Int32, d : Int32) : Float32
    case d
    when   0 then 16.0_f32 + (head % 3).to_f32 + (row % 4).to_f32 * 0.25_f32
    when   5 then -4.0_f32
    when  63 then 1.0003_f32
    when 127 then head.even? ? 2.0_f32 : -2.0_f32
    else          0.0_f32
    end
  end

  # Zero-filled positions have score 0 and value 0. Only these sparse
  # markers contribute to the numerator. Evaluate softmax in Float64.
  private def long_reference(pos : Int32, row : Int32, head : Int32) : Array(Float64)
    markers = [] of Int32
    LONG_OLD.each_with_index { |_, tag| markers << tag }
    (0..row).each { |r| markers << 200 + pos + r - (LONG_CAPACITY - 32) }
    kv_head = head // 3
    denominator = (pos + row + 1 - markers.size).to_f64
    weights = markers.map do |tag|
      dot = 0.0_f64
      {0, 5, 63, 127}.each do |d|
        dot += long_query(row, head, d).to_f64 * long_stored(long_key(tag, kv_head, d))
      end
      weight = Math.exp(dot / Math.sqrt(128.0_f64))
      denominator += weight
      weight
    end
    Array(Float64).new(128) do |d|
      numerator = 0.0_f64
      markers.each_with_index { |tag, i| numerator += weights[i] * long_stored(long_value(tag, kv_head, d)) }
      numerator / denominator
    end
  end

  private def long_attention_run(weights : ML::Dory2::Metal::Weights, cache : ML::MetalBuffer,
                                 pos : Int32, n : Int32, decode_rows : Bool, *, strict : Bool = false, dense : Bool = false) : Int32
    buffers = [] of ML::MetalBuffer
    begin
      input = ML::MetalBuffer.new((LONG_PAD * 2 + n * 11264).to_i64 * 4)
      buffers << input
      data = input.contents.as(Float32*)
      Slice.new(data, LONG_PAD * 2 + n * 11264).fill(LONG_GUARD)
      n.times do |r|
        base = data + LONG_PAD + r * 11264
        3072.times { |d| base[d] = dense ? 0.0_f32 : long_query(r, d // 128, d % 128) }
        1024.times do |d|
          tag = 200 + pos + r - (LONG_CAPACITY - 32)
          base[3072 + d] = dense ? 0.0_f32 : long_key(tag, d // 128, d % 128)
          base[4096 + d] = dense ? LONG_DENSE_VALUE : long_value(tag, d // 128, d % 128)
        end
      end
      view = ->(offset : Int32, width : Int32) do
        LongRows.new(ML::Dory2::View.new(input, (LONG_PAD + offset).to_i64 * 4,
          ((n - 1).to_i64 * 11264 + width) * 4), n, width, 11264)
      end
      q, k, v = view.call(0, 3072), view.call(3072, 1024), view.call(4096, 1024)
      output = ML::MetalBuffer.from_array(Array(Float32).new(LONG_PAD * 2 + n * 3072, LONG_GUARD))
      buffers << output
      output_rows = LongRows.new(ML::Dory2::View.new(output, LONG_PAD.to_i64 * 4, n.to_i64 * 3072 * 4), n, 3072, 3072)
      # A 256K decode has 64 blocks per partition and one folded plane.
      planes = n == 1 && !strict ? 65 : n
      partials = ML::Dory2::Metal::Ops::ATTENTION_PARTIAL_FLOATS * planes
      scratch = ML::MetalBuffer.from_array(Array(Float32).new(LONG_PAD * 2 + partials, LONG_GUARD))
      buffers << scratch
      work = ML::Dory2::View.new(scratch, LONG_PAD.to_i64 * 4, partials.to_i64 * 4)
      kv = ML::Dory2::View.new(cache, LONG_HALF_PAD.to_i64 * 2, LONG_CAPACITY.to_i64 * 4096)
      cmd = ML::Metal::CommandBuffer.new
      enc = ML::Metal::ComputeEncoder.new(cmd)
      begin
        op = ML::Dory2::Metal::Ops.new(enc, weights, strict_prefill: strict, decode_rows: decode_rows)
        # Both forms of the first out-of-bounds position must fail before
        # encoding an append or dispatch.
        expect_raises(ArgumentError, "KV position out of bounds") do
          op.attention(q, k, v, kv, LONG_CAPACITY, output_rows, work)
        end
        expect_raises(ArgumentError, "KV position out of bounds") do
          op.attention(q, k, v, kv, -1, output_rows, work)
        end
        if n == 1
          unless strict
            expect_raises(ArgumentError, "Invalid Dory2 attention partial scratch") do
              op.attention(q, k, v, kv, pos, output_rows, work.slice(0, partials - 1))
            end
          end
          # A shorter logical view must reject the final physical row.
          truncated = ML::Dory2::View.new(cache, LONG_HALF_PAD.to_i64 * 2, (LONG_CAPACITY - 1).to_i64 * 4096)
          expect_raises(ArgumentError, "KV position out of bounds") do
            op.attention(q, k, v, truncated, LONG_CAPACITY - 1, output_rows, work)
          end
        end
        if n > 1
          expect_raises(ArgumentError, "KV position out of bounds") do
            op.attention(q, k, v, kv, LONG_CAPACITY - n + 1, output_rows, work)
          end
        end
        unless strict
          aliased = ML::Dory2::View.new(cache, LONG_HALF_PAD.to_i64 * 2, work.size)
          expect_raises(ArgumentError, "Invalid Dory2 attention partial scratch") do
            op.attention(q, k, v, kv, pos, output_rows, aliased)
          end
        end
        op.attention(q, k, v, kv, pos, output_rows, work)
      ensure
        enc.end_encoding
      end
      cmd.commit_and_wait

      result = output.read(LONG_PAD * 2 + n * 3072)
      scratch_values = scratch.read(LONG_PAD * 2 + partials)
      {result, scratch_values}.each do |values|
        (values.first(LONG_PAD) + values.last(LONG_PAD)).each do |value|
          value.unsafe_as(UInt32).should eq(LONG_GUARD.unsafe_as(UInt32))
        end
      end
      if n == 1 && !strict
        # The last head's last partition must write its final block.
        scratch_values[LONG_PAD + partials - 3].should be > 0.0_f32
      end
      if n >= 32 && !decode_rows
        # The long flash path reuses at most one 32-row tile.
        used = ML::Dory2::Metal::Ops::ATTENTION_PARTIAL_FLOATS * 32
        scratch_values[LONG_PAD + used, partials - used].all? { |v0| v0.unsafe_as(UInt32) == LONG_GUARD.unsafe_as(UInt32) }.should be_true
      end
      failures = 0
      worst_abs = 0.0_f64
      worst_at = {0, 0, 0}
      worst_actual = 0.0_f64
      worst_expected = 0.0_f64
      n.times do |r|
        24.times do |h|
          reference = dense ? nil : long_reference(pos, r, h)
          128.times do |d|
            actual = result[LONG_PAD + r * 3072 + h * 128 + d].to_f64
            expected = dense ? LONG_DENSE_VALUE.to_f64 : reference.not_nil![d]
            error = actual.finite? ? (actual - expected).abs : Float64::INFINITY
            failures += 1 unless actual.finite? && error <= 0.0001_f64 + 0.0002_f64 * expected.abs
            if error > worst_abs
              worst_abs = error
              worst_at = {r, h, d}
              worst_actual, worst_expected = actual, expected
            end
          end
        end
      end
      if ENV["DORY2_ATTENTION_DIAGNOSTICS"]? == "1"
        path = strict ? "serial" : (n >= 32 ? "flash" : "split")
        STDERR.puts "Dory2 long #{path} dense=#{dense} pos=#{pos} n=#{n} failures=#{failures}/#{n * 3072} " \
                    "max_abs=#{worst_abs} at=#{worst_at} actual=#{worst_actual} expected=#{worst_expected}"
      end

      # Read the shared cache directly, without copying a gigabyte to the
      # host. Check both halves of every appended row and both guards.
      halves = cache.contents.as(UInt16*)
      # The row immediately before this append retains the fixture data.
      before = halves + LONG_HALF_PAD + (pos - 1) * 2048
      1024.times do |i|
        before[i].should eq(0_u16)
        before[1024 + i].should eq(dense ? LONG_DENSE_BITS : 0_u16)
      end
      n.times do |r|
        tag = 200 + pos + r - (LONG_CAPACITY - 32)
        row = halves + LONG_HALF_PAD + (pos + r) * 2048
        1024.times do |d|
          row[d].should eq(dense ? 0_u16 : long_half_bits(long_key(tag, d // 128, d % 128)))
          row[1024 + d].should eq(dense ? LONG_DENSE_BITS : long_half_bits(long_value(tag, d // 128, d % 128)))
        end
      end
      LONG_HALF_PAD.times do |i|
        halves[i].should eq(0xa55a_u16)
        halves[LONG_HALF_PAD + LONG_CAPACITY * 2048 + i].should eq(0xa55a_u16)
      end
      failures
    ensure
      buffers.reverse_each &.release
    end
  end

  # Verification still uses single-head partitions. Compare its first row
  # with a one-token append, including the folded FP32 states before merge.
  private def long_compare_decode(weights : ML::Dory2::Metal::Weights, cache : ML::MetalBuffer) : Nil
    buffers = [] of ML::MetalBuffer
    begin
      lengths = {16383, 16384, 16385, 16400, 20495, 20496}
      halves = cache.contents.as(UInt16*) + LONG_HALF_PAD
      values = {0x3c00_u16, 0xb800_u16, 0x3400_u16, 0xc000_u16, 0x3800_u16, 0xb000_u16, 0x0000_u16}
      lengths.last.times do |t|
        2048.times { |d| halves[t * 2048 + d] = values[(t * 41 + d * 17 + t // 7 + d // 13) % values.size] }
      end
      kv = ML::Dory2::View.new(cache, LONG_HALF_PAD.to_i64 * 2, LONG_CAPACITY.to_i64 * 4096)
      packed = ML::MetalBuffer.from_array(Array(Float32).new(2 * 11264) { |i| ((i * 73 + i // 11) % 1009 - 504).to_f32 / 509 })
      buffers << packed
      output = ML::MetalBuffer.new(3_i64 * 3072 * 4)
      buffers << output
      plane = ML::Dory2::Metal::Ops::ATTENTION_PARTIAL_FLOATS
      # Two verifier rows, followed by up to seven grouped decode planes.
      scratch = ML::MetalBuffer.new(9_i64 * plane * 4)
      buffers << scratch
      lengths.each do |count|
        cmd = ML::Metal::CommandBuffer.new
        enc = ML::Metal::ComputeEncoder.new(cmd)
        begin
          op = ML::Dory2::Metal::Ops.new(enc, weights, decode_rows: true)
          {2, 1}.each do |n|
            base = n == 2 ? 0 : 2
            columns = ->(offset : Int32, width : Int32) {
              LongRows.new(ML::Dory2::View.new(packed).slice(offset, (n - 1) * 11264 + width), n, width, 11264)
            }
            dst = LongRows.new(ML::Dory2::View.new(output).slice(base * 3072, n * 3072), n, 3072, 3072)
            planes = n == 2 ? 2 : 1 + ML::Dory2::Metal::Ops.gqa_block_planes(count)
            work = ML::Dory2::View.new(scratch).slice(base * plane, planes * plane)
            op.attention(columns.call(0, 3072), columns.call(3072, 1024), columns.call(4096, 1024),
              kv, count - 1, dst, work)
          end
        ensure
          enc.end_encoding
        end
        cmd.commit_and_wait
        { {output, 3072}, {scratch, plane} }.each do |(buffer, width)|
          words = buffer.contents.as(UInt32*)
          width.times do |i|
            raise "Dory2 decode mismatch at count=#{count} width=#{width} word=#{i}" unless words[i].unsafe_as(Float32).finite? && words[i] == words[2 * width + i]
          end
        end
      end
    ensure
      buffers.reverse_each &.release
    end
  end

  describe "Dory2 native context attention" do
    it "uses distant FP16 keys through the last position in split and causal prefill" do
      path = ENV["DORY2_Q4_GGUF"]?
      pending!("Set DORY2_GPU_TESTS=1 and DORY2_Q4_GGUF") unless ENV["DORY2_GPU_TESTS"]? == "1" && path
      lease = ML::Metal::ProcessLease.acquire
      weights = nil.as(ML::Dory2::Metal::Weights?)
      cache = nil.as(ML::MetalBuffer?)
      begin
        pending!("Metal device unavailable") unless ML::Metal::Device.init!
        weights = ML::Dory2::Metal::Weights.new(path)
        cache = ML::MetalBuffer.new((LONG_CAPACITY.to_i64 * 2048 + LONG_HALF_PAD * 2) * 2)
        halves = cache.contents.as(UInt16*)
        Slice.new(halves, LONG_HALF_PAD).fill(0xa55a_u16)
        Slice.new(halves + LONG_HALF_PAD, LONG_CAPACITY * 2048).fill(0_u16)
        Slice.new(halves + LONG_HALF_PAD + LONG_CAPACITY * 2048, LONG_HALF_PAD).fill(0xa55a_u16)
        LONG_OLD.each_with_index do |position, tag|
          row = halves + LONG_HALF_PAD + position * 2048
          1024.times do |d|
            row[d] = long_half_bits(long_key(tag, d // 128, d % 128))
            row[1024 + d] = long_half_bits(long_value(tag, d // 128, d % 128))
          end
        end
        # The last token, then overlapping serial, split and flash paths.
        # Later rows are visible in cache but not to earlier queries.
        failures = 0
        failures += long_attention_run(weights, cache, LONG_CAPACITY - 1, 1, true)
        failures += long_attention_run(weights, cache, LONG_CAPACITY - 2, 2, false, strict: true)
        failures += long_attention_run(weights, cache, LONG_CAPACITY - 3, 3, true)
        # Cross a serial dispatch boundary (4 + 1) and a flash boundary
        # (5 * 32 + 1, with a partial final tile) at the maximum context.
        failures += long_attention_run(weights, cache, LONG_CAPACITY - 5, 5, false, strict: true)
        failures += long_attention_run(weights, cache, LONG_CAPACITY - 7, 7, false)
        failures += long_attention_run(weights, cache, LONG_CAPACITY - 31, 31, false)
        failures += long_attention_run(weights, cache, LONG_CAPACITY - 32, 32, false)
        failures += long_attention_run(weights, cache, LONG_CAPACITY - 161, 161, false)
        long_compare_decode(weights, cache)
        # Uniform scores give the exact same constant V at every output.
        # Fill the existing allocation directly without a host-sized copy.
        Slice.new(halves + LONG_HALF_PAD, LONG_CAPACITY * 2048).fill(0_u16)
        LONG_CAPACITY.times do |position|
          Slice.new(halves + LONG_HALF_PAD + position * 2048 + 1024, 1024).fill(LONG_DENSE_BITS)
        end
        failures += long_attention_run(weights, cache, LONG_CAPACITY - 1, 1, true, dense: true)
        failures += long_attention_run(weights, cache, LONG_CAPACITY - 2, 2, false, strict: true, dense: true)
        failures += long_attention_run(weights, cache, LONG_CAPACITY - 32, 32, false, dense: true)
        failures.should eq(0)
      ensure
        cache.try &.release
        weights.try &.close
        lease.close
      end
    end
  end
{% end %}
