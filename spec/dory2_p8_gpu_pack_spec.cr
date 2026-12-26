require "spec"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  require "../src/ml/models/dory2/metal/p8_attention"
  require "../src/ml/metal/process_lease"
  require "../scripts/dory2_reference/qbit_reconstruction"

  private alias PackCodec = ML::Dory2::Metal::P8Codec
  private alias PackPrefix = ML::Dory2::Metal::P8Prefix
  private alias PackView = ML::Dory2::View
  private alias PackRef = Dory2Reference::QBitReconstruction
  private PACK_GUARD = 64

  struct ML::Dory2::Metal::P8Prefix
    def self.threshold_probe_source
      SOURCE + <<-METAL

        kernel void dory2_p8_threshold_probe(device const float4 *triples [[buffer(0)]],
                                              device uint *results [[buffer(1)]],
                                              uint i [[thread_position_in_grid]]) {
            const float4 t = triples[i];
            results[i] = uint(dory2_p8_normalized_leq(t.x, t.y, t.z));
        }
        METAL
    end
  end

  # Read private and shared storage through the same blit, including guards.
  private def pack_read(buffer : ML::MetalBuffer) : Bytes
    copy = ML::MetalBuffer.new(buffer.size)
    begin
      ML::Metal::Dispatch.execute_blit do |blit|
        blit.copy_buffer(buffer, 0, copy, 0, buffer.size.to_i32)
      end
      Slice.new(copy.contents.as(UInt8*), copy.size.to_i32).dup
    ensure
      copy.release
    end
  end

  private def pack_source(buffers : Array(ML::MetalBuffer), source : Array(UInt16), private_storage : Bool) : PackView
    size = source.size * 2
    upload = ML::MetalBuffer.new((size + 2 * PACK_GUARD).to_i64)
    buffers << upload
    Slice.new(upload.contents.as(UInt8*), upload.size.to_i32).fill(0xa5_u8)
    (upload.contents.as(UInt8*) + PACK_GUARD).as(UInt16*).copy_from(source.to_unsafe, source.size)
    buffer = upload
    if private_storage
      buffer = ML::MetalBuffer.new(upload.size, ML::StorageMode::Private)
      buffers << buffer
      ML::Metal::Dispatch.execute_blit { |blit| blit.copy_buffer(upload, 0, buffer, 0, upload.size.to_i32) }
    end
    PackView.new(buffer, PACK_GUARD.to_i64, size.to_i64)
  end

  private def pack_expected(source : Array(UInt16), compact : Bool, refine : Bool) : Bytes
    stride = compact ? PackCodec::COMPACT_HEAD_BYTES : PackCodec::HEAD_BYTES
    bytes = Bytes.new(source.size // 128 * stride, 0xa5_u8)
    PackCodec.pack!(Slice.new(source.to_unsafe, source.size), bytes, compact: compact, refine: refine)
    bytes
  end

  # The first two channels of head 2 exercise the exact zero boundary.
  # Heads 3 through 7 have zero through four mandatory exceptions.
  private def pack_fixture(rows : Int32) : Array(UInt16)
    tails = {0, 17, 63, 127}
    scales = {0.0001_f32, 0.125_f32, 3.0_f32, 37.0_f32}
    Array(UInt16).new(rows * 2048) do |i|
      channel = i % 128
      head = i // 128
      case head % 16
      when 0
        channel.even? ? 0x0000_u16 : 0x8000_u16
      when 1
        bits = ((channel * 13 + head * 7) % 1023 + 1).to_u16
        channel.even? ? bits : bits | 0x8000_u16
      when 2
        case channel
        when 0 then 0x0000_u16
        when 1 then 0x8000_u16
        else        channel.even? ? 0x3c00_u16 : 0xbc00_u16
        end
      when 3..7
        slot = tails.index(channel)
        if slot && slot < head % 16 - 3
          PackRef.round_f16(slot.even? ? 100.125_f32 : -100.25_f32)
        else
          0_u16
        end
      when 8
        # Equal errors at channels 96..127 exercise stable refinement ties.
        PackRef.round_f16(channel < 96 ? 1.0_f32 : 2.0_f32)
      when 9
        # The normalized first 104 values land exactly on Gaussian boundary 9.
        # Paired signs keep the mean at zero.
        magnitude = channel < 104 ? 0x297c_u16 : 0x3c00_u16
        channel.even? ? magnitude : magnitude | 0x8000_u16
      else
        noise = ((channel * 37 + head * 19 + (channel * channel * 13 + head * 7) % 31) % 257 - 128).to_f32
        PackRef.round_f16(noise * scales[(head % 16 - 9) % 4])
      end
    end
  end

  private def pack_guarded_destination(buffers : Array(ML::MetalBuffer), size : Int32,
                                       private_storage : Bool) : PackView
    mode = private_storage ? ML::StorageMode::Private : ML::StorageMode::Shared
    buffer = ML::MetalBuffer.new((size + 2 * PACK_GUARD).to_i64, mode)
    buffers << buffer
    ML::Metal::Dispatch.execute_blit do |blit|
      blit.fill_buffer(buffer, 0xa5_u8, 0, buffer.size.to_i32)
    end
    PackView.new(buffer, PACK_GUARD.to_i64, size.to_i64)
  end

  private def pack_check_destination(view : PackView, expected : Bytes) : Nil
    bytes = pack_read(view.buffer)
    bytes[0, PACK_GUARD].all? { |v| v == 0xa5_u8 }.should be_true
    bytes[PACK_GUARD, expected.size].should eq(expected)
    bytes[PACK_GUARD + expected.size, PACK_GUARD].all? { |v| v == 0xa5_u8 }.should be_true
  end

  describe "Dory2 native P8 packing" do
    it "matches Float32 division around every Gaussian boundary and the outlier cutoff" do
      pending!("Set DORY2_GPU_TESTS=1") unless ENV["DORY2_GPU_TESTS"]? == "1"
      lease = ML::Metal::ProcessLease.acquire
      buffers = [] of ML::MetalBuffer
      begin
        pending!("Metal device unavailable") unless ML::Metal::Device.init!
        thresholds = ML::GGUF::QwenQBitGaussianCodec.raw_code_boundaries
        thresholds << PackCodec.levels[127]
        triples = [] of Float32
        expected = [] of UInt32
        random = Random.new(1492)
        thresholds.each do |boundary|
          128.times do |i|
            exp = (100 + i % 43).to_u32 << 23
            fraction = i == 0 ? 0_u32 : random.rand(0x800000).to_u32
            sigma = (exp | fraction).unsafe_as(Float32)
            center = (sigma * boundary).unsafe_as(UInt32)
            (-2..2).each do |offset|
              x = (center.to_i32 + offset).unsafe_as(Float32)
              triples << x << sigma << boundary << 0.0_f32
              expected << (x / sigma <= boundary ? 1_u32 : 0_u32)
            end
          end
        end
        input = ML::MetalBuffer.from_array(triples)
        buffers << input
        output = ML::MetalBuffer.new(expected.size.to_i64 * 4)
        buffers << output
        pipe = ML::Metal::PipelineCache.get_or_compile("dory2_p8_threshold_probe", PackPrefix.threshold_probe_source)
        ML::Metal::Dispatch.execute(pipe) do |encoder|
          encoder.set_buffer(input, 0)
          encoder.set_buffer(output, 1, ML::Metal::BufferAccess::Write)
          encoder.dispatch_threadgroups({expected.size // 128, 1, 1}, {128, 1, 1})
        end
        actual = output.contents.as(UInt32*)
        expected.each_with_index { |value, i| actual[i].should eq(value) }
      ensure
        buffers.reverse_each &.release
        lease.close
      end
    end

    it "matches CPU bytes in both layouts and refinement modes with guarded views" do
      pending!("Set DORY2_GPU_TESTS=1") unless ENV["DORY2_GPU_TESTS"]? == "1"
      lease = ML::Metal::ProcessLease.acquire
      buffers = [] of ML::MetalBuffer
      begin
        pending!("Metal device unavailable") unless ML::Metal::Device.init!
        source = pack_fixture(4)
        levels = ML::MetalBuffer.from_array(PackCodec.levels)
        buffers << levels
        [false, true].each do |private_storage|
          input = pack_source(buffers, source, private_storage)
          [false, true].each do |compact|
            [false, true].each do |refine|
              expected = pack_expected(source, compact, refine)
              # Positive and negative zero sit on opposite sides of the
              # Gaussian zero boundary in the nonconstant head.
              head = compact ? PackCodec::COMPACT_HEAD_BYTES : PackCodec::HEAD_BYTES
              expected[2 * head].should eq(0_u8)
              expected[2 * head + 1].should eq(255_u8)
              # The canonical quantizer chooses the lower magnitude at a tie.
              expected[9 * head].should eq(9_u8)
              expected[9 * head + 1].should eq(246_u8)
              if refine
                expected[8 * head + 136, 4].to_a.should eq([96_u8, 97_u8, 98_u8, 99_u8])
              end
              destination = pack_guarded_destination(buffers, expected.size, private_storage)
              prefix = PackPrefix.new(destination, PackView.new(levels), compact: compact)
              repaired = prefix.pack_from!(input, refine: refine, gpu: true)
              prefix.refined?.should eq(refine)
              repaired.should be >= 0
              repaired.should be < source.size // 128
              pack_check_destination(destination, expected)
              if private_storage
                expect_raises(ArgumentError) { prefix.pack_from!(input, refine: refine, gpu: false) }
              else
                prefix.pack_from!(input, refine: refine, gpu: false).should eq(0)
                prefix.refined?.should eq(refine)
                pack_check_destination(destination, expected)
              end
            end
          end
          source_bytes = pack_read(input.buffer)
          source_bytes[0, PACK_GUARD].all? { |v| v == 0xa5_u8 }.should be_true
          source_bytes[PACK_GUARD + input.size.to_i32, PACK_GUARD].all? { |v| v == 0xa5_u8 }.should be_true
          (source_bytes.to_unsafe + PACK_GUARD).as(UInt16*).to_slice(source.size).should eq(Slice.new(source.to_unsafe, source.size))
        end
      ensure
        buffers.reverse_each &.release
        lease.close
      end
    end

    it "repairs more than one batch of binary64-sensitive sigma ties on private storage" do
      pending!("Set DORY2_GPU_TESTS=1") unless ENV["DORY2_GPU_TESTS"]? == "1"
      lease = ML::Metal::ProcessLease.acquire
      buffers = [] of ML::MetalBuffer
      begin
        pending!("Metal device unavailable") unless ML::Metal::Device.init!
        # The exact sigma is 1 - 2^-25, a Float32 midpoint. Sequential
        # binary64 accumulation rounds it down, while exact ties round up.
        heads = 65 * 16
        source = Array(UInt16).new(heads * 128) { |i| i % 128 < 64 ? 0x4000_u16 : 0x0001_u16 }
        expected = pack_expected(source, true, true)
        expected[132, 4].should eq(Bytes[0xff, 0xff, 0x7f, 0x3f])
        input = pack_source(buffers, source, true)
        levels = ML::MetalBuffer.from_array(PackCodec.levels)
        buffers << levels
        destination = pack_guarded_destination(buffers, expected.size, true)
        prefix = PackPrefix.new(destination, PackView.new(levels), compact: true)
        prefix.pack_from!(input, refine: true).should eq(heads)
        pack_check_destination(destination, expected)
      ensure
        buffers.reverse_each &.release
        lease.close
      end
    end

    it "uses the GPU for substantial ordinary noisy data" do
      pending!("Set DORY2_GPU_TESTS=1") unless ENV["DORY2_GPU_TESTS"]? == "1"
      lease = ML::Metal::ProcessLease.acquire
      buffers = [] of ML::MetalBuffer
      begin
        pending!("Metal device unavailable") unless ML::Metal::Device.init!
        # Smoothly varying scales and offsets with deterministic noise.
        source = Array(UInt16).new(8 * 2048) do |i|
          channel = i % 128
          head = i // 128
          noise = ((channel * 73 + head * 47 + channel * channel * 11) % 1009 - 504).to_f32 / 173
          scale = {0.125_f32, 0.75_f32, 3.0_f32, 12.0_f32}[head % 4]
          PackRef.round_f16((noise + (head % 7 - 3).to_f32 / 9) * scale)
        end
        input = pack_source(buffers, source, true)
        levels = ML::MetalBuffer.from_array(PackCodec.levels)
        buffers << levels
        [false, true].each do |refine|
          expected = pack_expected(source, true, refine)
          prefix = PackPrefix.pack(input, PackView.new(levels), 8, refine: refine, gpu: true)
          buffers << prefix.packed.buffer
          prefix.compact?.should be_true
          prefix.refined?.should eq(refine)
          prefix.rows.should eq(8)
          prefix.repaired_heads.should be >= 0
          # Require the native pipeline and leave most heads on the GPU.
          pipeline = ML::Metal::PipelineCache.get("dory2_pack_p8") { raise "Missing P8 pack pipeline" }
          pipeline.thread_execution_width.should eq(32)
          prefix.repaired_heads.should be < (source.size // 128) // 2
          actual = pack_read(prefix.packed.buffer)
          actual[prefix.packed.offset.to_i32, prefix.packed.size.to_i32].should eq(expected)
        end
      ensure
        buffers.reverse_each &.release
        lease.close
      end
    end

    it "retries a late head with five through eight exceptions in wide storage" do
      pending!("Set DORY2_GPU_TESTS=1") unless ENV["DORY2_GPU_TESTS"]? == "1"
      lease = ML::Metal::ProcessLease.acquire
      buffers = [] of ML::MetalBuffer
      begin
        pending!("Metal device unavailable") unless ML::Metal::Device.init!
        rows = 257
        source = Array(UInt16).new(rows * 2048, 0_u16)
        # Distinct heads of the last row cover every compact overflow count.
        (5..8).each do |count|
          count.times do |i|
            source[(rows - 1) * 2048 + (count - 5) * 128 + i * 13] =
              PackRef.round_f16(i.even? ? 100.0_f32 : -100.0_f32)
          end
        end
        expect_raises(PackCodec::NeedsWide) { pack_expected(source, true, false) }
        expected = pack_expected(source, false, false)
        (5..8).each do |count|
          head = (rows - 1) * 16 + count - 5
          (0...8).count { |i| expected[head * PackCodec::HEAD_BYTES + 136 + i] != 255_u8 }.should eq(count)
        end
        input = pack_source(buffers, source, true)
        levels = ML::MetalBuffer.from_array(PackCodec.levels)
        buffers << levels
        baseline = ML::MetalBuffer.stats[:live_bytes]
        prefix = PackPrefix.pack(input, PackView.new(levels), rows, gpu: true)
        buffers << prefix.packed.buffer
        prefix.compact?.should be_false
        prefix.rows.should eq(rows)
        actual = pack_read(prefix.packed.buffer)
        actual[prefix.packed.offset.to_i32, prefix.packed.size.to_i32].should eq(expected)
        ML::MetalBuffer.stats[:live_bytes].should eq(baseline + prefix.packed.buffer.size)
      ensure
        buffers.reverse_each &.release
        lease.close
      end
    end

    it "rejects invalid inputs and aliases without leaking a failed allocation" do
      pending!("Set DORY2_GPU_TESTS=1") unless ENV["DORY2_GPU_TESTS"]? == "1"
      lease = ML::Metal::ProcessLease.acquire
      buffers = [] of ML::MetalBuffer
      begin
        pending!("Metal device unavailable") unless ML::Metal::Device.init!
        source = Array(UInt16).new(2048, 0_u16)
        input = pack_source(buffers, source, false)
        levels = ML::MetalBuffer.from_array(PackCodec.levels)
        buffers << levels
        lv = PackView.new(levels)
        destination = pack_guarded_destination(buffers, PackCodec::COMPACT_ROW_BYTES, false)
        prefix = PackPrefix.new(destination, lv, compact: true)
        baseline = ML::MetalBuffer.stats[:live_bytes]
        expect_raises(ArgumentError) { PackPrefix.pack(input, lv, 0) }
        expect_raises(ArgumentError) { prefix.pack_from!(input.slice(0, 1)) }
        expect_raises(ArgumentError) { prefix.pack_from!(PackView.new(input.buffer, 4_i64, 4096_i64)) }
        alias_buffer = ML::MetalBuffer.new(4096_i64 + PackCodec::COMPACT_ROW_BYTES)
        buffers << alias_buffer
        aliased_input = PackView.new(alias_buffer, 0_i64, 4096_i64)
        aliased_dest = PackView.new(alias_buffer, 4096_i64, PackCodec::COMPACT_ROW_BYTES.to_i64)
        aliased_prefix = PackPrefix.new(aliased_dest, lv, compact: true)
        expect_raises(ArgumentError) { aliased_prefix.pack_from!(aliased_input) }
        aliased_levels = PackView.new(alias_buffer, 0_i64, levels.size)
        expect_raises(ArgumentError) { PackPrefix.new(aliased_dest, aliased_levels, compact: true).pack_from!(input) }
        baseline += alias_buffer.size
        halves = (input.buffer.contents.as(UInt8*) + input.offset).as(UInt16*)
        [0x7c00_u16, 0xfc00_u16, 0x7e01_u16].each do |bad|
          halves[2047] = bad
          expect_raises(ArgumentError, /finite/) { PackPrefix.pack(input, lv, 1, gpu: true) }
          ML::MetalBuffer.stats[:live_bytes].should eq(baseline)
        end
        halves[2047] = 0_u16
        8.times { |i| halves[15 * 128 + i] = 0x7bff_u16 }
        [false, true].each do |refine|
          expect_raises(ArgumentError, /overflows FP16/) { PackPrefix.pack(input, lv, 1, refine: refine, gpu: true) }
          ML::MetalBuffer.stats[:live_bytes].should eq(baseline)
        end
      ensure
        buffers.reverse_each &.release
        lease.close
      end
    end
  end
{% end %}
