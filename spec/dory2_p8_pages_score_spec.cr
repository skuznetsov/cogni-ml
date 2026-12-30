require "spec"
require "../src/ml/models/inkling2/metal/cold_p4_codec"

private alias ScoreHalfOracle = ML::GGUF::Inkling2ColdP4Codec

private def p8_reconstruction_oracle(original : Array(UInt16), base : Array(UInt16), wide : Array(UInt16)) : Array(Float64)
  unless original.size > 0 && original.size == base.size && original.size == wide.size && original.size % 2048 == 0
    raise ArgumentError.new("Invalid P8 reconstruction oracle shapes")
  end
  rows = original.size // 2048
  unless rows >= 32 && rows % 32 == 0
    raise ArgumentError.new("Invalid P8 reconstruction oracle rows")
  end
  {original, base, wide}.each do |values|
    values.each do |bits|
      raise ArgumentError.new("Nonfinite P8 reconstruction oracle input") if (bits & 0x7c00_u16) == 0x7c00_u16
    end
  end

  pages = rows // 32
  energies = [0.0_f64, 0.0_f64]
  gains = Array.new(pages) { [0.0_f64, 0.0_f64] }
  (1...rows).each do |row|
    page = row // 32
    row_offset = row * 2048
    2048.times do |column|
      side = column < 1024 ? 0 : 1
      index = row_offset + column
      source = ScoreHalfOracle.fp16_to_f32(original[index]).to_f64
      compact = ScoreHalfOracle.fp16_to_f32(base[index]).to_f64
      expanded = ScoreHalfOracle.fp16_to_f32(wide[index]).to_f64
      base_delta = source - compact
      wide_delta = source - expanded
      energies[side] += source * source
      gains[page][side] += base_delta * base_delta - wide_delta * wide_delta
    end
  end

  Array(Float64).new(pages) do |page|
    (energies[0] > 0.0_f64 ? gains[page][0] / energies[0] : 0.0_f64) +
      (energies[1] > 0.0_f64 ? gains[page][1] / energies[1] : 0.0_f64)
  end
end

private def p8_reconstruction_fixture : Tuple(Array(UInt16), Array(UInt16), Array(UInt16))
  rows = 64
  original = Array(UInt16).new(rows * 2048, 0_u16)
  base = Array(UInt16).new(original.size, 0_u16)
  wide = Array(UInt16).new(original.size, 0_u16)
  2048.times do |column|
    original[column] = column < 1024 ? 0x6000_u16 : 0x5c00_u16
  end
  (1...rows).each do |row|
    row_offset = row * 2048
    1024.times do |column|
      original[row_offset + column] = 0x4c00_u16 # K = 16
      wide[row_offset + column] = 0x4c00_u16
      original[row_offset + 1024 + column] = 0x3400_u16 # V = 0.25
      wide[row_offset + 1024 + column] = 0x3400_u16 if row >= 32
    end
  end
  {original, base, wide}
end

private def p8_query_reconstruction_oracle(original : Array(UInt16), base : Array(UInt16),
                                           wide : Array(UInt16), queries : Array(Float32)) : Array(Float64)
  unless original.size > 0 && original.size == base.size && original.size == wide.size &&
         original.size % 2048 == 0 && queries.size > 0 && queries.size % 3072 == 0
    raise ArgumentError.new("Invalid P8 query reconstruction oracle shapes")
  end
  rows = original.size // 2048
  unless rows >= 32 && rows % 32 == 0
    raise ArgumentError.new("Invalid P8 query reconstruction oracle rows")
  end
  {original, base, wide}.each do |values|
    values.each do |bits|
      raise ArgumentError.new("Nonfinite P8 query reconstruction FP16 input") if (bits & 0x7c00_u16) == 0x7c00_u16
    end
  end
  queries.each do |value|
    raise ArgumentError.new("Nonfinite P8 query reconstruction FP32 input") unless value.finite?
  end

  query_rows = queries.size // 3072
  pages = rows // 32
  energy_k = 0.0_f64
  energy_v = 0.0_f64
  gains_k = Array(Float64).new(pages, 0.0_f64)
  gains_v = Array(Float64).new(pages, 0.0_f64)
  (1...rows).each do |row|
    page = row // 32
    row_offset = row * 2048
    query_rows.times do |query_row|
      24.times do |qh|
        kv_head = qh // 3
        query_offset = query_row * 3072 + qh * 128
        key_offset = row_offset + kv_head * 128
        source_dot = 0.0_f64
        base_delta_dot = 0.0_f64
        wide_delta_dot = 0.0_f64
        128.times do |column|
          query = queries[query_offset + column].to_f64
          source = ScoreHalfOracle.fp16_to_f32(original[key_offset + column]).to_f64
          compact = ScoreHalfOracle.fp16_to_f32(base[key_offset + column]).to_f64
          expanded = ScoreHalfOracle.fp16_to_f32(wide[key_offset + column]).to_f64
          source_dot += query * source
          base_delta_dot += query * (source - compact)
          wide_delta_dot += query * (source - expanded)
        end
        energy_k += source_dot * source_dot
        gains_k[page] += base_delta_dot * base_delta_dot - wide_delta_dot * wide_delta_dot
      end
    end

    1024.times do |column|
      index = row_offset + 1024 + column
      source = ScoreHalfOracle.fp16_to_f32(original[index]).to_f64
      compact = ScoreHalfOracle.fp16_to_f32(base[index]).to_f64
      expanded = ScoreHalfOracle.fp16_to_f32(wide[index]).to_f64
      base_delta = source - compact
      wide_delta = source - expanded
      energy_v += source * source
      gains_v[page] += base_delta * base_delta - wide_delta * wide_delta
    end
  end

  Array(Float64).new(pages) do |page|
    (energy_k > 0.0_f64 ? gains_k[page] / energy_k : 0.0_f64) +
      (energy_v > 0.0_f64 ? gains_v[page] / energy_v : 0.0_f64)
  end
end

private def p8_query_reconstruction_fixture : Tuple(Array(UInt16), Array(UInt16), Array(UInt16), Array(Float32))
  rows = 64
  query_rows = 2
  original = Array(UInt16).new(rows * 2048, 0_u16)
  base = Array(UInt16).new(original.size, 0_u16)
  wide = Array(UInt16).new(original.size, 0_u16)
  queries = Array(Float32).new(query_rows * 3072, 0.0_f32)

  # Deliberately large but finite header values must have no effect.
  2048.times { |column| original[column] = 0x6800_u16 }
  (1...rows).each do |row|
    row_offset = row * 2048
    8.times do |kv_head|
      3.times do |component|
        key = row_offset + kv_head * 128 + component
        original[key] = 0x3c00_u16
        # The second base error is perpendicular to every query vector.
        base[row_offset + kv_head * 128 + 3] = 0x3c00_u16
        if row < 32
          wide[key] = 0x3c00_u16 if kv_head == 7
        else
          wide[key] = 0x3c00_u16
        end
      end
    end
    1024.times do |column|
      value = row_offset + 1024 + column
      original[value] = 0x3800_u16
      wide[value] = 0x3800_u16 if row >= 32
    end
  end

  query_rows.times do |query_row|
    24.times do |qh|
      magnitude = (qh + 1 + query_row * 2).to_f32
      queries[query_row * 3072 + qh * 128 + qh % 3] = qh.odd? ? -magnitude : magnitude
    end
  end
  {original, base, wide, queries}
end

describe "P8 reconstruction oracle" do
  it "normalizes K and V independently and excludes row zero" do
    original, base, wide = p8_reconstruction_fixture
    scores = p8_reconstruction_oracle(original, base, wide)

    scores.size.should eq(2)
    scores[0].should be_close(31.0_f64 / 63.0_f64, 1e-12)
    scores[1].should be_close(64.0_f64 / 63.0_f64, 1e-12)
  end

  it "handles zero-energy sides and identical mandatory-page candidates" do
    original = Array(UInt16).new(32 * 2048, 0_u16)
    base = Array(UInt16).new(original.size, 0_u16)
    wide = Array(UInt16).new(original.size, 0_u16)
    (1...32).each do |row|
      1024.times do |column|
        index = row * 2048 + column
        original[index] = 0x3c00_u16
        wide[index] = 0x3c00_u16
      end
    end
    p8_reconstruction_oracle(original, base, wide)[0].should eq(1.0_f64)
    p8_reconstruction_oracle(original, wide, wide)[0].should eq(0.0_f64)

    original.fill(0_u16)
    wide.fill(0_u16)
    1024.times { |column| wide[2048 + column] = 0x3c00_u16 }
    p8_reconstruction_oracle(original, base, wide)[0].should eq(0.0_f64)
  end

  it "rejects malformed shapes and nonfinite FP16 values, including row zero" do
    original, base, wide = p8_reconstruction_fixture
    expect_raises(ArgumentError) do
      p8_reconstruction_oracle(original, base[0, base.size - 1], wide)
    end
    short = Array(UInt16).new(31 * 2048, 0_u16)
    expect_raises(ArgumentError) { p8_reconstruction_oracle(short, short, short) }
    original[0] = 0x7c00_u16
    expect_raises(ArgumentError) { p8_reconstruction_oracle(original, base, wide) }
  end
end

describe "P8 query reconstruction oracle" do
  it "projects K through all GQA heads and counts V once across multiple queries" do
    original, base, wide, queries = p8_query_reconstruction_fixture
    scores = p8_query_reconstruction_oracle(original, base, wide, queries)

    # Page zero improves only KV head 7 (its three Q heads); page one improves
    # every projected K head and the unprojected V side exactly once.
    total_query_energy = 11_096_i64
    head7_query_energy = 3_466_i64
    scores[0].should be_close((31_i64 * head7_query_energy).to_f64 / (63_i64 * total_query_energy).to_f64, 1e-12)
    scores[1].should be_close(64.0_f64 / 63.0_f64, 1e-12)

    # Changing any header payload cannot affect either denominator or gain.
    2048.times do |column|
      original[column] = 0x3c00_u16
      base[column] = 0x6800_u16
      wide[column] = 0x5000_u16
    end
    p8_query_reconstruction_oracle(original, base, wide, queries).should eq(scores)
  end

  it "ignores a K reconstruction error perpendicular to q and rejects malformed or nonfinite inputs" do
    original, base, wide, queries = p8_query_reconstruction_fixture
    scores = p8_query_reconstruction_oracle(original, base, wide, queries)
    changed_base = base.dup
    (1...64).each do |row|
      8.times { |kv_head| changed_base[row * 2048 + kv_head * 128 + 3] = 0_u16 }
    end
    p8_query_reconstruction_oracle(original, changed_base, wide, queries).should eq(scores)

    expect_raises(ArgumentError) { p8_query_reconstruction_oracle(original, base[0, base.size - 1], wide, queries) }
    expect_raises(ArgumentError) { p8_query_reconstruction_oracle(original, base, wide, queries[0, queries.size - 1]) }
    expect_raises(ArgumentError) do
      short = Array(UInt16).new(31 * 2048, 0_u16)
      p8_query_reconstruction_oracle(short, short, short, queries)
    end
    invalid_half = original.dup
    invalid_half[0] = 0x7c00_u16
    expect_raises(ArgumentError) { p8_query_reconstruction_oracle(invalid_half, base, wide, queries) }
    invalid_query = queries.dup
    invalid_query[0] = Float32::NAN
    expect_raises(ArgumentError) { p8_query_reconstruction_oracle(original, base, wide, invalid_query) }
  end

  it "returns zero for either side when that side has no source energy" do
    original = Array(UInt16).new(32 * 2048, 0_u16)
    base = Array(UInt16).new(original.size, 0_u16)
    wide = Array(UInt16).new(original.size, 0_u16)
    queries = Array(Float32).new(3072, 1.0_f32)
    1024.times do |column|
      index = 2048 + 1024 + column
      wide[index] = 0x3c00_u16
    end
    p8_query_reconstruction_oracle(original, base, wide, queries)[0].should eq(0.0_f64)
  end
end

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  require "../src/ml/models/dory2/metal/p8_pages_score"
  require "../src/ml/metal/process_lease"

  private alias ScoreCodec = ML::Dory2::Metal::PagedP8Codec
  private alias ScoreRank = ML::Dory2::Metal::PagedP8Rank
  private alias ScoreGPU = ML::Dory2::Metal::PagedP8Score
  private alias ScoreView = ML::Dory2::View

  describe ScoreGPU do
    it "matches causal FP64 page gains across heads and a partial final page" do
      pending!("Set DORY2_GPU_TESTS=1") unless ENV["DORY2_GPU_TESTS"]? == "1"
      lease = ML::Metal::ProcessLease.acquire
      buffers = [] of ML::MetalBuffer
      begin
        pending!("Metal device unavailable") unless ML::Metal::Device.init!
        prefix = 163
        rows = 128
        n = 8
        source = Slice(UInt16).new(prefix * 2048) do |i|
          mag = 0x3000 + ((i * 181 + i // 128 * 19) % 4096)
          ((i * 73 % 29 < 13) ? mag : mag | 0x8000).to_u16
        end
        queries = Slice(Float32).new(n * 3072) { |i| ((i * 43 % 101) - 50).to_f32 * 0.023_f32 }
        # The last two calibrating queries can see the final two rows. Earlier
        # queries must stop before them, including across the 160-row boundary.
        source[(prefix - 2) * 2048, 4096].fill(0x3c00_u16)
        cold = source[0, rows * 2048]
        compact = ScoreCodec.decode(ScoreCodec.pack(cold, [] of Int32), rows)
        wide = ScoreCodec.decode(ScoreCodec.pack(cold, [0, 1, 2, 3]), rows)
        views = {source.to_unsafe_bytes, compact.to_unsafe_bytes, wide.to_unsafe_bytes, queries.to_unsafe_bytes}.map do |data|
          buffer = ML::MetalBuffer.new(data.size.to_i64, ML::StorageMode::Shared)
          buffers << buffer
          buffer.contents.as(UInt8*).copy_from(data.to_unsafe, data.size)
          ScoreView.new(buffer)
        end
        expected = ScoreRank.scores(source, rows, queries)
        actual = ScoreGPU.scores(*views, prefix, [] of Int32)
        expected.size.should eq(4)
        actual.size.should eq(4)
        scale = expected.max_of(&.abs)
        scale.should be > 0.0
        actual.each_with_index do |gain, i|
          gain.should be_close(expected[i], scale * 0.002)
        end
        ScoreRank.choose(actual, 50).should eq(ScoreRank.choose(expected, 50))
        ScoreGPU.scores(*views, prefix, [3])[3].should eq(-Float64::INFINITY)
        expect_raises(ArgumentError) { ScoreGPU.scores(*views, rows, [] of Int32) }

        # Cross the 64 MiB query batch limit and the 8192-position boundary.
        # Compare each causal query with a separate dispatch. Only the hot
        # suffix is extended, so the same cold candidates remain valid.
        long_prefix = 8195
        expanded = ML::MetalBuffer.new(long_prefix.to_i64 * 4096, ML::StorageMode::Shared)
        buffers << expanded
        bits = Slice.new(expanded.contents.as(UInt16*), long_prefix * 2048)
        bits.fill(0x3000_u16)
        bits[0, source.size].copy_from(source)
        bits[(long_prefix - n) * 2048, n * 2048].copy_from(source[0, n * 2048])
        dense = ScoreView.new(expanded)
        many = ScoreGPU.scores(dense, views[1], views[2], views[3], long_prefix, [] of Int32)
        separate = Array.new(4, 0.0)
        n.times do |i|
          query = views[3].slice(i * 3072, 3072)
          single = ScoreGPU.scores(dense, views[1], views[2], query, long_prefix - n + i + 1, [] of Int32)
          single.each_with_index { |gain, page| separate[page] += gain }
        end
        many.should eq(separate)
      ensure
        buffers.each(&.release)
        lease.close
      end
    end
    it "matches the per-page reconstruction score with the CPU oracle" do
      pending!("Set DORY2_GPU_TESTS=1") unless ENV["DORY2_GPU_TESTS"]? == "1"
      lease = ML::Metal::ProcessLease.acquire
      buffers = [] of ML::MetalBuffer
      begin
        pending!("Metal device unavailable") unless ML::Metal::Device.init!
        original, base, wide = p8_reconstruction_fixture
        views = {original, base, wide}.map do |values|
          buffer = ML::MetalBuffer.new(values.size.to_i64 * sizeof(UInt16), ML::StorageMode::Shared)
          buffers << buffer
          buffer.contents.as(UInt16*).copy_from(values.to_unsafe, values.size)
          ScoreView.new(buffer)
        end

        expected = p8_reconstruction_oracle(original, base, wide)
        actual = ScoreGPU.reconstruction(views[0], views[1], views[2])
        actual.size.should eq(expected.size)
        actual.each_with_index { |score, page| score.should be_close(expected[page], 1e-6) }
        ScoreGPU.reconstruction(views[0], views[2], views[2]).each { |score| score.should eq(0.0_f64) }

        expect_raises(ArgumentError) do
          short = ScoreView.new(views[2].buffer, 0_i64, views[2].size - 4096)
          ScoreGPU.reconstruction(views[0], views[1], short)
        end
        misaligned_buffer = ML::MetalBuffer.new(views[0].size + 16, ML::StorageMode::Shared)
        buffers << misaligned_buffer
        misaligned = ScoreView.new(misaligned_buffer, 8_i64, views[0].size)
        expect_raises(ArgumentError) { ScoreGPU.reconstruction(misaligned, views[1], views[2]) }

        views[0].buffer.contents.as(UInt16*).value = 0x7c00_u16
        expect_raises(ArgumentError) { ScoreGPU.reconstruction(views[0], views[1], views[2]) }
        views[0].buffer.contents.as(UInt16*).value = original[0]
        views[1].buffer.contents.as(UInt16*)[2048] = 0x7c00_u16
        expect_raises(ArgumentError) { ScoreGPU.reconstruction(views[0], views[1], views[2]) }

        ScoreGPU.reconstruction_working_bytes(64).should eq(32_i64)
        expect_raises(ArgumentError) { ScoreGPU.reconstruction_working_bytes(33) }
      ensure
        buffers.each(&.release)
        lease.close
      end
    end

    it "matches query-projected K and single-count V gains, including GQA and row zero" do
      pending!("Set DORY2_GPU_TESTS=1") unless ENV["DORY2_GPU_TESTS"]? == "1"
      lease = ML::Metal::ProcessLease.acquire
      buffers = [] of ML::MetalBuffer
      begin
        pending!("Metal device unavailable") unless ML::Metal::Device.init!
        original, base, wide, queries = p8_query_reconstruction_fixture
        views = {original, base, wide}.map do |values|
          buffer = ML::MetalBuffer.new(values.size.to_i64 * sizeof(UInt16), ML::StorageMode::Shared)
          buffers << buffer
          buffer.contents.as(UInt16*).copy_from(values.to_unsafe, values.size)
          ScoreView.new(buffer)
        end
        query_buffer = ML::MetalBuffer.new(queries.size.to_i64 * sizeof(Float32), ML::StorageMode::Shared)
        buffers << query_buffer
        query_buffer.contents.as(Float32*).copy_from(queries.to_unsafe, queries.size)
        query_view = ScoreView.new(query_buffer)

        expected = p8_query_reconstruction_oracle(original, base, wide, queries)
        actual = ScoreGPU.query_reconstruction(views[0], views[1], views[2], query_view)
        actual.size.should eq(expected.size)
        actual.each_with_index { |score, page| score.should be_close(expected[page], 1e-6) }
        ScoreGPU.query_reconstruction(views[0], views[2], views[2], query_view).each do |score|
          score.should eq(0.0_f64)
        end

        # Header values are validated but excluded exactly from both sides.
        header_original = views[0].buffer.contents.as(UInt16*)
        header_base = views[1].buffer.contents.as(UInt16*)
        header_wide = views[2].buffer.contents.as(UInt16*)
        2048.times do |column|
          header_original[column] = 0x3c00_u16
          header_base[column] = 0x6800_u16
          header_wide[column] = 0x5000_u16
        end
        ScoreGPU.query_reconstruction(views[0], views[1], views[2], query_view).should eq(actual)

        expect_raises(ArgumentError) do
          short_queries = ScoreView.new(query_buffer, 0_i64, query_view.size - sizeof(Float32))
          ScoreGPU.query_reconstruction(views[0], views[1], views[2], short_queries)
        end
        misaligned_buffer = ML::MetalBuffer.new(query_view.size + 16, ML::StorageMode::Shared)
        buffers << misaligned_buffer
        misaligned_query = ScoreView.new(misaligned_buffer, 4_i64, query_view.size)
        expect_raises(ArgumentError) do
          ScoreGPU.query_reconstruction(views[0], views[1], views[2], misaligned_query)
        end

        header_original[0] = 0x7c00_u16
        expect_raises(ArgumentError) { ScoreGPU.query_reconstruction(views[0], views[1], views[2], query_view) }
        header_original[0] = 0x3c00_u16
        query_bits = query_buffer.contents.as(Float32*)
        query_bits[0] = Float32::INFINITY
        expect_raises(ArgumentError) { ScoreGPU.query_reconstruction(views[0], views[1], views[2], query_view) }
        query_bits[0] = queries[0]
        query_bits[0] = 3.4e38_f32
        expect_raises(ArgumentError) { ScoreGPU.query_reconstruction(views[0], views[1], views[2], query_view) }

        ScoreGPU.query_reconstruction_working_bytes(64).should eq(32_i64)
        expect_raises(ArgumentError) { ScoreGPU.query_reconstruction_working_bytes(33) }
        expect_raises(ArgumentError) { ScoreGPU.query_reconstruction_working_bytes(Int32::MAX) }
      ensure
        buffers.each(&.release)
        lease.close
      end
    end
  end
{% end %}
