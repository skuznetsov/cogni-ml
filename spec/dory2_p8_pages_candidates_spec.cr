require "spec"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  require "../src/ml/models/dory2/metal/p8_pages_candidates"
  require "../src/ml/models/dory2/metal/p8_pages_codec"
  require "../src/ml/metal/process_lease"

  private alias CandidateCodec = ML::Dory2::Metal::PagedP8Codec
  private alias CandidateGPU = ML::Dory2::Metal::PagedP8Candidates
  private alias CandidateView = ML::Dory2::View

  describe CandidateGPU do
    it "matches CPU bytes for mixed pages, exact outliers, tied errors and the protected first row" do
      pending!("Set DORY2_GPU_TESTS=1") unless ENV["DORY2_GPU_TESTS"]? == "1"
      lease = ML::Metal::ProcessLease.acquire
      buffers = [] of ML::MetalBuffer
      begin
        pending!("Metal device unavailable") unless ML::Metal::Device.init!
        rows = 96
        source = Slice(UInt16).new(rows * 2048) do |i|
          ((0x3400 + ((i * 53 + i // 128 * 137) % 2048)) | (i.even? ? 0 : 0x8000)).to_u16
        end
        # A Compact overflow in the first row must never promote the page.
        {0, 32 * 2048 + 128}.each do |first|
          source[first, 128].fill(0_u16)
          6.times { |i| source[first + i * 19] = i.odd? ? 0xd640_u16 : 0x5640_u16 }
        end
        source[128] = 0x8000_u16
        source[129] = 0x0001_u16
        source[33 * 2048, 128].fill(0x3800_u16)
        original = ML::MetalBuffer.new(source.size.to_i64 * 2, ML::StorageMode::Shared)
        buffers << original
        original.contents.as(UInt16*).copy_from(source.to_unsafe, source.size)
        levels = ML::MetalBuffer.from_array(ML::Dory2::Metal::P8Codec.levels)
        buffers << levels
        stage = ML::MetalBuffer.new(source.size.to_i64 * 2, ML::StorageMode::Shared)
        buffers << stage
        before = ML::MetalBuffer.stats[:live_bytes]
        candidates = CandidateGPU.new(CandidateView.new(original), CandidateView.new(levels), rows)
        begin
          candidates.mandatory.should eq([1])
          {[1], [0, 1, 2], [1, 2]}.each do |plan|
            expected = CandidateCodec.pack(source, plan)
            if plan == [1, 2]
              # The final mixed stream must still be exact when both
              # decoded ranking views have already been retired.
              scored = ML::MetalBuffer.stats[:live_bytes]
              candidates.release_score_buffers!
              candidates.release_score_buffers!
              expect_raises(IO::Error, /released/) { candidates.base }
              expect_raises(IO::Error, /released/) { candidates.wide }
              ML::MetalBuffer.stats[:live_bytes].should eq(scored - 2 * original.size)
              ML::MetalBuffer.stats[:live_bytes].should eq(before + CandidateGPU.packed_working_bytes(rows))
            end
            actual = candidates.assemble(plan)
            begin
              bytes = Bytes.new(actual.buffer.contents.as(UInt8*) + actual.offset, actual.size.to_i32)
              bytes.size.should eq(expected.size)
              erroneous = bytes.each_index.find { |i| bytes[i] != expected[i] }
              erroneous.should be_nil
            ensure
              actual.buffer.release
            end
            next if plan == [1, 2]
            view = plan.size == 1 ? candidates.base : candidates.wide
            ML::Metal::Dispatch.execute_blit do |blit|
              blit.copy_buffer(view.buffer, view.offset.to_i32, stage, 0, stage.size.to_i32)
            end
            decoded = CandidateCodec.decode(expected, rows)
            actual_bits = Slice.new(stage.contents.as(UInt16*), source.size)
            actual_bits.each_index.find { |i| actual_bits[i] != decoded[i] }.should be_nil
          end
          expect_raises(ArgumentError) { candidates.assemble([0, 2]) }
          expect_raises(ArgumentError) { candidates.assemble([1, 1]) }
          expect_raises(ArgumentError) { candidates.assemble([1, 3]) }
          Slice.new(original.contents.as(UInt16*), source.size).should eq(source)
        ensure
          candidates.close
        end
        ML::MetalBuffer.stats[:live_bytes].should eq(before)
      ensure
        buffers.each(&.release)
        lease.close
      end
    end
  end
{% end %}
