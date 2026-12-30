require "spec"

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
  end
{% end %}
