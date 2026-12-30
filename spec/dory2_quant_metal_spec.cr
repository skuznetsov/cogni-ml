require "spec"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  require "../src/ml/models/dory2/metal/ops"
  require "../src/ml/metal/process_lease"

  # Observe the pipeline chosen by this encode, even if both tile sizes
  # were already in the process cache before the example started.
  struct ML::Metal::ComputeEncoder
    getter dory2_spec_groups : {Int32, Int32, Int32}?
    getter dory2_spec_threads : {Int32, Int32, Int32}?

    def dispatch_threadgroups(threadgroup_count : {Int32, Int32, Int32}, threadgroup_size : {Int32, Int32, Int32}) : self
      @dory2_spec_groups = threadgroup_count
      @dory2_spec_threads = threadgroup_size
      previous_def
    end

    def dory2_spec_pipeline_name : String
      @pipeline.not_nil!.name
    end
  end

  {% if flag?(:dory2_gdp_slim) %}
    # Check both pitches independently of the loader. A raw fallback must
    # correspond to a block that cannot omit a -128 scale.
    private def qcheck_gdp_slim(raw : ML::Dory2::View, decode : ML::Dory2::View) : Nil
      raw.size.should eq(9216 * 2520)
      src = Bytes.new(raw.buffer.contents.as(UInt8*) + raw.offset, raw.size.to_i)
      if decode == raw
        (9216 * 12).times.any? { |i| !src[i * 210 + 192, 16].includes?(128_u8) }.should be_true
        return
      end
      decode.size.should eq(9216 * 2514)
      dst = Bytes.new(decode.buffer.contents.as(UInt8*) + decode.offset, decode.size.to_i)
      9216.times do |row|
        packed = dst[row * 2514, 2514]
        12.times do |b|
          block = src[(row * 12 + b) * 210, 210]
          index = (packed[2508 + b // 2] >> (4 * (b % 2))) & 15
          unless packed[b * 192, 192] == block[0, 192] && packed[2484 + b * 2, 2] == block[208, 2] &&
                 block[192 + index] == 128 && packed[2304 + b * 15, index] == block[192, index] &&
                 packed[2304 + b * 15 + index, 15 - index] == block[193 + index, 15 - index]
            raise "GDP Q6_K row #{row} block #{b} changed during packing"
          end
        end
      end
    end
  {% end %}

  # Reassemble the logical word independently of the shader's pointer arithmetic.
  private def qsparse_word(base : Pointer(UInt8), stride : Int64, tile_index : Int32, lane : Int32, block : Int32, slot : Int32, part : Int32) : UInt32
    tile = base + tile_index * stride
    {% if flag?(:dory2_packet_sparse6) %}
      # Four tiles have the same activation mask. Decode the slab from the
      # logical tile number, independently of the GPU's base pointers.
      slab = base + (tile_index // 4) * (4 * stride)
      sub = tile_index % 4
      scale = 8 * (slot // 8) + (slot % 8) // 4 + 2 * part
      frame = (block // 2) * 32 + scale * 2 + block % 2
      codes = slab + (frame * 4 + slot % 4) * 384 + sub * 96
      scales = slab + 4 * 48 * 32 * 192 + frame * 128 + sub * 32
      codes.as(UInt16*)[lane].to_u32 | (codes[64 + lane].to_u32 << 16) |
        (scales[lane].to_u32 << 24)
    {% elsif flag?(:dory2_bundle_sparse6) %}
      # A frame holds four adjacent slots with the same physical scale.
      frame = (block // 2) * 32 + (8 * (slot // 8) + (slot % 8) // 4 + 2 * part) * 2 + block % 2
      codes = tile + frame * 416 + (slot % 4) * 96
      scales = tile + frame * 416 + 384
      codes.as(UInt16*)[lane].to_u32 | (codes[64 + lane].to_u32 << 16) |
        (scales[lane].to_u32 << 24)
    {% else %}
      stream = 2 * slot + block % 2
      {% if flag?(:dory2_plane_sparse6) || flag?(:dory2_gather_sparse6) %}
        group = (((stream // 4) * 24 + block // 2) * 4 + part) * 4 + stream % 4
      {% else %}
        group = (stream * 24 + block // 2) * 4 + part
      {% end %}
      {% if flag?(:dory2_compact_sparse6) || flag?(:dory2_gather_sparse6) %}
        codes = tile + group * 96
        scale = (slot // 8) * 8 + (slot % 8) // 4 + 2 * part
        scales = tile + 48 * 32 * 192
        codes.as(UInt16*)[lane].to_u32 | (codes[64 + lane].to_u32 << 16) |
          (scales[(block * 16 + scale) * 32 + lane].to_u32 << 24)
      {% else %}
        tile.as(UInt32*)[group * 32 + lane]
      {% end %}
    {% end %}
  end

  private def qcheck_tile(op : ML::Dory2::Metal::Ops, count : Int32, tall : String, groups : Int32) : Nil
    return unless count.in?(1152, 1216)
    expected = tall.sub("64x128", "64x64")
    tile_tokens = 64
    threads = 256
    if count == 1152
      {% if flag?(:dory2_pp_sg8) %}
        candidate_name = tall.sub("64x128", "32x128") + "_sg8"
        pipeline = ML::Metal::PipelineCache.get(candidate_name) { raise "Missing #{candidate_name}" }
        if pipeline.thread_execution_width == 32 && pipeline.max_total_threads_per_threadgroup >= 256
          pipeline.static_threadgroup_memory_length.should eq(16_384_i64)
          groups *= 2
          expected = candidate_name
          tile_tokens = 128
        end
      {% else %}
        {% if flag?(:dory2_pp_stage) %}
          tall += "_stage"
        {% elsif flag?(:dory2_pp_k8) %}
          tall += "_k8"
        {% end %}
        pipeline = ML::Metal::PipelineCache.get(tall) { raise "Missing #{tall}" }
        if pipeline.thread_execution_width == 32 && pipeline.max_total_threads_per_threadgroup >= 512
          {% if flag?(:dory2_pp_stage) %}
            pipeline.static_threadgroup_memory_length.should eq(24_576_i64)
          {% else %}
            pipeline.static_threadgroup_memory_length.should eq(32_768_i64)
          {% end %}
          expected = tall
          threads = 512
          tile_tokens = 128
        end
      {% end %}
    end
    op.encoder.dory2_spec_pipeline_name.should eq(expected)
    op.encoder.dory2_spec_groups.should eq({groups, (count + tile_tokens - 1) // tile_tokens, 1})
    op.encoder.dory2_spec_threads.should eq({threads, 1, 1})
  end

  private QUP_ROWS   = ML::Dory2::Metal::DecodeUnpack::UP_ROWS
  private QGDP_ROWS  = ML::Dory2::Metal::DecodeUnpack::GDP_ROWS
  private QUP_SIMDS  = {{ flag?(:dory2_up_trio) ? 3 : (flag?(:dory2_up_quad) ? 4 : (flag?(:dory2_solo_up) ? 1 : 2)) }}
  private QGDP_SIMDS = {{ flag?(:dory2_solo_gdp) ? 1 : (flag?(:dory2_gdp_quad) ? 4 : 2) }}

  private alias QR = ML::Dory2::Metal::Rows
  private QGUARD  = -12345.25_f32
  private QPREFIX =             8

  private def qrows(buf : ML::MetalBuffer, count : Int32, width : Int32, stride : Int32, prefix : Int32 = QPREFIX) : QR
    size = ((count - 1).to_i64 * stride + width) * 4
    QR.new(ML::Dory2::View.new(buf, prefix.to_i64 * 4, size), count, width, stride)
  end

  private def qwindow(r : QR, first : Int32, count : Int32) : QR
    size = (count - 1) * r.stride + r.width
    QR.new(r.storage.slice(first * r.stride, size), count, r.width, r.stride)
  end

  # Touch opposite ends of one 32-code subgroup per block. Rotate the
  # subgroup across the row and across verifier tokens.
  private def qdecode_edges(n : Int32, width : Int32 = 3072)
    x = Array(Float32).new(QPREFIX + n * width, 0.0_f32)
    n.times do |t|
      (width // 256).times do |block|
        first = QPREFIX + t * width + block * 256 + ((t + block) % 8) * 32
        x[first] = (block + 1).to_f32
        x[first + 31] = -(t + 1).to_f32
      end
    end
    x
  end

  # Probe each K8 lane independently on the first and last K128 panels.
  # Retain the other rows for dense reductions and subgroup edge cases.
  private def qpanel_lanes!(x : Array(Float32), width : Int32) : Nil
    256.times do |t|
      row = QPREFIX + t * width
      x.fill(0.0_f32, row, width)
      column = t < 128 ? t : width - 256 + t
      x[row + column] = 1.0_f32
    end
  end

  # Isolate one byte of every four-code Q6_K word per token. This covers
  # both parities of the 210-byte blocks and both halves of each block.
  private def q6_byte_lanes
    x = Array(Float32).new(QPREFIX + 4 * 3072, 0.0_f32)
    4.times do |byte|
      (3072 // 4).times do |word|
        x[QPREFIX + byte * 3072 + word * 4 + byte] = ((word * 17 % 101) - 50).to_f32 / 51
      end
    end
    x
  end

  # A nonzero offset and guards on both sides catch writes outside the view.
  private def qtile_scratch(buffers, width : Int32, rows : Int32) : ML::Dory2::View
    bytes = width.to_i64 * rows * 5 // 4
    buffer = ML::MetalBuffer.new(bytes + 64, ML::StorageMode::Private)
    buffers << buffer
    ML::Metal::Dispatch.execute_blit { |b| b.fill_buffer(buffer, 0xa5_u8, 0, buffer.size.to_i32) }
    ML::Dory2::View.new(buffer, 32_i64, bytes)
  end

  # Check the first scales and last codes so a silent fallback cannot pass
  # the differential test. A partial tile or undersized view must stay idle.
  private def qcheck_workspace(scratch : ML::Dory2::View, used : Bool, *, q6 : Bool = false) : Nil
    copy = ML::MetalBuffer.new(128_i64)
    begin
      ML::Metal::Dispatch.execute_blit do |b|
        b.copy_buffer(scratch.buffer, 0, copy, 0, 64)
        b.copy_buffer(scratch.buffer, scratch.size.to_i32, copy, 64, 64)
      end
      words = copy.read(32).map(&.unsafe_as(UInt32))
      guard = 0xa5a5a5a5_u32
      (words.first(8) + words.last(8)).all? { |v| v == guard }.should be_true
      words[8, 8].any? { |v| v != guard }.should eq(used)
      if used && q6
        # Packed V holds centered six-bit codes in signed bytes.
        words[16, 8].each do |word|
          4.times do |byte|
            (word >> (byte * 8)).to_u8!.unsafe_as(Int8).in?(-32..31).should be_true
          end
        end
      elsif used
        words[16, 8].all? { |v| (v & 0xf0f0f0f0_u32) == 0 }.should be_true
      else
        words[16, 8].all? { |v| v == guard }.should be_true
      end
    ensure
      copy.release
    end
  end

  # Each original SIMD lane visits four 16-byte vectors per Q6_K block.
  # Reconstruct its mask independently from the shader's scratch output.
  private def qsparse_index(lane : Int32, block : Int32, slot : Int32) : Int32
    (lane % 2 + 2 * block) * 256 + (lane // 16) * 128 + ((lane // 2) % 8) * 4 + slot * 32
  end

  private def qsparse_data(kind : Symbol, count : Int32) : Array(Float32)
    data = Array(Float32).new(QPREFIX + count * 12288 + QPREFIX, QGUARD)
    data.fill(0.0_f32, QPREFIX, count * 12288)
    if kind == :dense
      (count * 12288).times do |i|
        data[QPREFIX + i] = ((i % 61 + 1).to_f32 / (i % 2 == 0 ? 67.0_f32 : -67.0_f32))
      end
    elsif kind == :patterns
      # Each window sees all 16 masks on both even and odd reduction lanes.
      # Vary both parity and the live component within each active float4.
      32.times do |lane|
        24.times do |block|
          pattern = (lane // 2 + lane % 2 + 7 * block) % 16
          4.times do |slot|
            next if pattern.bit(slot) == 0
            component = (lane + block + 3 * slot) % 4
            scale = ((lane + 17 * block + 7 * slot) % 61 + 1).to_f32
            data[QPREFIX + qsparse_index(lane, block, slot) + component] =
              scale / ((lane + slot).even? ? 67.0_f32 : -67.0_f32)
          end
        end
      end
    elsif kind != :zero
      count.times do |row|
        32.times do |lane|
          [0, 1, 7, 13, 23].each do |block|
            next unless (lane + block + row) % 5 == 0 || (lane == 31 && block == 23)
            slot = (lane + block) % 4
            element = (lane + 2 * block + row) % 4
            data[QPREFIX + row * 12288 + qsparse_index(lane, block, slot) + element] =
              ((lane * 31 + block * 17 + 1) % 61 + 1).to_f32 / (lane % 2 == 0 ? 67.0_f32 : -67.0_f32)
          end
        end
      end
      if kind == :edge
        # Negative zero, values below the supported range, and values just
        # above the upper bound force the complete mask for their lanes.
        { {0, 2, 0, 0x80000000_u32}, {1, 3, 1, 0x1f000000_u32},
         {2, 4, 2, 0x5f800001_u32}, {3, 5, 3, 0xdf800001_u32},
         {4, 6, 0, 0x1f800000_u32}, {5, 8, 1, 0x5f800000_u32},
         {6, 9, 2, 0x9f800000_u32}, {7, 10, 3, 0xdf800000_u32},
         {8, 12, 1, 0x00000001_u32}, {9, 13, 2, 0x807fffff_u32} }.each do |lane, block, slot, bits|
          data[QPREFIX + qsparse_index(lane, block, slot)] = bits.unsafe_as(Float32)
        end
      end
    end
    data
  end

  private def qsparse_masks(data : Array(Float32)) : Array(UInt32)
    # Walk the contiguous input, independently of the shader's gather.
    masks = Array(UInt32).new(32 * 4, 0_u32)
    12288.times do |i|
      bits = data[QPREFIX + i].unsafe_as(UInt32)
      next if bits == 0
      block = i // 256
      lane = (i % 256 // 128) * 16 + (i % 32 // 4) * 2 + block % 2
      magnitude = bits & 0x7fffffff_u32
      if magnitude < 0x1f800000_u32 || magnitude > 0x5f800000_u32
        # Includes negative zero, subnormals and nonfinite inputs.
        masks.fill(0xffffff_u32, lane * 4, 4)
      else
        masks[lane * 4 + i % 128 // 32] |= 1_u32 << (block // 2)
      end
    end
    masks
  end

  # Q4 uses four masks per original lane over twelve waves. Walk the
  # contiguous input to derive the expected masks independently of the gather.
  private def q4_sparse_masks(data : Array(Float32)) : Array(UInt32)
    masks = Array(UInt32).new(32 * 4, 0_u32)
    12288.times do |i|
      bits = data[QPREFIX + i].unsafe_as(UInt32)
      next if bits == 0
      block, offset = i // 256, i % 256
      original = (block % 4) * 8 + ((offset % 128) // 64) * 4 + (offset % 32) // 8
      slot = (offset // 128) * 2 + (offset % 8) // 4
      magnitude = bits & 0x7fffffff_u32
      if magnitude < 0x1f800000_u32 || magnitude > 0x5f800000_u32
        masks.fill(0xfff_u32, original * 4, 4)
      else
        masks[original * 4 + slot] |= 1_u32 << (block // 4)
      end
    end
    masks
  end

  private def q4_sparse_data(kind : Symbol) : Array(Float32)
    return qsparse_data(kind, 1) if kind.in?(:sparse, :dense, :edge)
    data = qsparse_data(:zero, 1)
    data[QPREFIX + 12287] = 1.25_f32 if kind == :last
    if kind == :exception
      # Force dense masks in distinct original lanes, including the last
      # wave. Other lanes retain positive zero and must remain skippable.
      {0x80000000_u32, 0x00000001_u32, 0x1f000000_u32, 0x5f800001_u32,
       0x7f800000_u32, 0xff800000_u32, 0x7fc12345_u32}.each_with_index do |bits, original|
        index = (44 + original // 8) * 256 + ((original % 8) // 4) * 64 +
                (original % 4) * 8 + 132
        data[QPREFIX + index] = bits.unsafe_as(Float32)
      end
    end
    data
  end

  private def qcheck_sparse_masks(scratch : ML::MetalBuffer, data : Array(Float32), used : Bool, *, q4 : Bool = false) : Nil
    copy = ML::MetalBuffer.new(scratch.size)
    begin
      ML::Metal::Dispatch.execute_blit { |b| b.copy_buffer(scratch, 0, copy, 0, copy.size.to_i32) }
      words = copy.read((copy.size // 4).to_i32).map(&.unsafe_as(UInt32))
      guard = 0xa5a5a5a5_u32
      if used
        words[8, 128].should eq(q4 ? q4_sparse_masks(data) : qsparse_masks(data))
        (words.first(8) + words.last(8)).all? { |v| v == guard }.should be_true
      else
        words.all? { |v| v == guard }.should be_true
      end
    ensure
      copy.release
    end
  end

  private def qcheck_sparse_dispatch(op, q4 : Bool, gated : Bool) : Nil
    kernel = gated ? "dory2_sparse_down_residual" : "dory2_sparse_down"
    kernel = "dory2_sparse_q4_down_residual" if q4
    threads = !q4 && {{ flag?(:dory2_serial_sparse6) }} ? 512 : 1024
    op.encoder.dory2_spec_pipeline_name.should eq(kernel)
    op.encoder.dory2_spec_groups.should eq({96, 1, 1})
    op.encoder.dory2_spec_threads.should eq({threads, 1, 1})
  end

  private def qsparse_case(weights, name : String, kind : Symbol, count : Int32, mode : Symbol) : Nil
    buffers = [] of ML::MetalBuffer
    begin
      data = qsparse_data(kind, count)
      buffers << ML::MetalBuffer.from_array(data)
      upload = buffers.last
      buffers << ML::MetalBuffer.new(upload.size, ML::StorageMode::Private)
      input_buffer = buffers.last
      ML::Metal::Dispatch.execute_blit { |b| b.copy_buffer(upload, 0, input_buffer, 0, upload.size.to_i32) }
      input = qrows(input_buffer, count, 12288, 12288)
      stride = count == 1 && mode != :padded ? 3072 : 3072 + 11
      size = QPREFIX + count * stride + QPREFIX
      2.times { buffers << ML::MetalBuffer.from_array(Array(Float32).new(size, QGUARD)) }
      actual, expected = {buffers[-2], buffers[-1]}.map { |buf| qrows(buf, count, 3072, stride) }
      storage = mode == :shared ? ML::StorageMode::Shared : ML::StorageMode::Private
      buffers << ML::MetalBuffer.new(576_i64, storage)
      scratch_buffer = buffers.last
      ML::Metal::Dispatch.execute_blit { |b| b.fill_buffer(scratch_buffer, 0xa5_u8, 0, 576) }
      masks = case mode
              when :none       then nil
              when :short      then ML::Dory2::View.new(scratch_buffer, 32_i64, 508_i64)
              when :misaligned then ML::Dory2::View.new(scratch_buffer, 36_i64, 512_i64)
              when :alias      then ML::Dory2::View.new(input_buffer, input.storage.offset, 512_i64)
              else                  ML::Dory2::View.new(scratch_buffer, 32_i64, 512_i64)
              end
      cmd = ML::Metal::CommandBuffer.new
      enc = ML::Metal::ComputeEncoder.new(cmd)
      begin
        op = ML::Dory2::Metal::Ops.new(enc, weights, strict_prefill: mode == :strict,
          tile_scratch: masks, decode_rows: count > 1)
        op.project(name, input, actual)
        qcheck_sparse_dispatch(op, false, false) if mode == :normal
        ML::Dory2::Metal::Ops.new(enc, weights, strict_prefill: true).project(name, input, expected)
      ensure
        enc.end_encoding
      end
      cmd.commit_and_wait
      ref = expected.storage.buffer.read(size)
      actual.storage.buffer.read(size).each_with_index do |v, i|
        pos = i - QPREFIX
        if pos < 0 || pos >= count * stride || pos % stride >= 3072
          raise "#{name} #{mode} output guard #{i}" unless v == QGUARD && ref[i] == QGUARD
        elsif !v.finite? || v == QGUARD || v.unsafe_as(UInt32) != ref[i].unsafe_as(UInt32)
          raise "#{name} #{kind}/#{mode} output #{i} differs"
        end
      end
      # Read back the private input too, including the alias and outer guards.
      ML::Metal::Dispatch.execute_blit { |b| b.copy_buffer(input_buffer, 0, upload, 0, upload.size.to_i32) }
      upload.read(data.size).each_with_index do |v, i|
        raise "#{name} #{mode} input modified at #{i}" unless v.unsafe_as(UInt32) == data[i].unsafe_as(UInt32)
      end
      qcheck_sparse_masks(scratch_buffer, data, mode == :normal)
    ensure
      buffers.each(&.release)
    end
  end

  # Compare the gated sparse path with strict projection followed by the
  # residual operation. Private views make the alias cases eligible apart
  # from the overlap itself.
  private def qsparse_gated_case(weights, name : String, kind : Symbol, mode : Symbol, *, q4 : Bool = false) : Nil
    buffers = [] of ML::MetalBuffer
    begin
      data = q4 ? q4_sparse_data(kind) : qsparse_data(kind, 1)
      buffers << ML::MetalBuffer.from_array(data)
      input_upload = buffers.last
      buffers << ML::MetalBuffer.new(input_upload.size, ML::StorageMode::Private)
      input_buffer = buffers.last
      scale = Array(Float32).new(3072 + 2 * QPREFIX, QGUARD)
      seed = Array(Float32).new(3072 + 2 * QPREFIX, QGUARD)
      3072.times do |i|
        scale[QPREFIX + i] = ((i * 43) % 257 - 128).to_f32 / 64
        seed[QPREFIX + i] = ((i * 37) % 503 - 251).to_f32 / 173
      end
      buffers << ML::MetalBuffer.from_array(scale)
      gate_upload = buffers.last
      buffers << ML::MetalBuffer.new(gate_upload.size, ML::StorageMode::Private)
      gate_buffer = buffers.last
      ML::Metal::Dispatch.execute_blit do |b|
        b.copy_buffer(input_upload, 0, input_buffer, 0, input_upload.size.to_i32)
        b.copy_buffer(gate_upload, 0, gate_buffer, 0, gate_upload.size.to_i32)
      end
      input = qrows(input_buffer, 1, 12288, 12288)
      gate = qrows(gate_buffer, 1, 3072, 3072).storage
      3.times { buffers << ML::MetalBuffer.from_array(seed) }
      actual, expected, delta = {buffers[-3], buffers[-2], buffers[-1]}.map do |buf|
        qrows(buf, 1, 3072, 3072)
      end
      storage = mode == :shared ? ML::StorageMode::Shared : ML::StorageMode::Private
      mask_bytes = q4 ? 6656_i64 : 512_i64
      buffers << ML::MetalBuffer.new(mask_bytes + 64, storage)
      scratch_buffer = buffers.last
      ML::Metal::Dispatch.execute_blit { |b| b.fill_buffer(scratch_buffer, 0xa5_u8, 0, scratch_buffer.size.to_i32) }
      scratch = case mode
                when :none        then nil
                when :short       then ML::Dory2::View.new(scratch_buffer, 32_i64, mask_bytes - 4)
                when :misaligned  then ML::Dory2::View.new(scratch_buffer, 36_i64, mask_bytes)
                when :alias_gate  then ML::Dory2::View.new(gate_buffer, gate.offset, mask_bytes)
                when :alias_input then ML::Dory2::View.new(input_buffer, input.storage.offset, mask_bytes)
                else                   ML::Dory2::View.new(scratch_buffer, 32_i64, mask_bytes)
                end
      cmd = ML::Metal::CommandBuffer.new
      enc = ML::Metal::ComputeEncoder.new(cmd)
      begin
        op = ML::Dory2::Metal::Ops.new(enc, weights, strict_prefill: mode == :strict, tile_scratch: scratch)
        strict = ML::Dory2::Metal::Ops.new(enc, weights, strict_prefill: true)
        if mode == :project
          op.project(name, input, actual)
          strict.project(name, input, expected)
        else
          used = op.ffn_down_residual?(name, input, actual, gate)
          used.should eq(q4 ? mode == :normal : mode != :strict)
          qcheck_sparse_dispatch(op, q4, true) if mode == :normal
          strict.project(name, input, delta)
          strict.map("dory2_residual", actual, delta, gate) unless used
          strict.map("dory2_residual", expected, delta, gate)
        end
      ensure
        enc.end_encoding
      end
      cmd.commit_and_wait
      reference = expected.storage.buffer.read(seed.size)
      actual.storage.buffer.read(seed.size).each_with_index do |v, i|
        if i < QPREFIX || i >= seed.size - QPREFIX
          raise "#{name} #{mode} residual guard #{i}" unless v == QGUARD && reference[i] == QGUARD
        elsif q4 && kind == :exception
          # The NaN must propagate but its payload may differ.
          raise "#{name} #{mode} NaN propagation #{i}" unless v.nan? && reference[i].nan?
        elsif !v.finite? || v.unsafe_as(UInt32) != reference[i].unsafe_as(UInt32)
          raise "#{name} #{kind}/#{mode} gated residual #{i} differs"
        end
      end
      # Copy back both private inputs, including their guards. A scratch
      # alias must leave them untouched even when dense fusion is available.
      ML::Metal::Dispatch.execute_blit do |b|
        b.copy_buffer(input_buffer, 0, input_upload, 0, input_upload.size.to_i32)
        b.copy_buffer(gate_buffer, 0, gate_upload, 0, gate_upload.size.to_i32)
      end
      { {input_upload, data}, {gate_upload, scale} }.each do |buf, original|
        buf.read(original.size).each_with_index do |v, i|
          raise "#{name} #{mode} input/gate guard #{i}" unless v.unsafe_as(UInt32) == original[i].unsafe_as(UInt32)
        end
      end
      qcheck_sparse_masks(scratch_buffer, data, mode == :normal, q4: q4)
    ensure
      buffers.each(&.release)
    end
  end

  private def qnarrow(op, name : String, input : QR, output : QR) : Nil
    first = 0
    while first < input.count
      # A one-row remainder would switch the control to GEMV, whose
      # reduction order differs from the prefill matrix multiply.
      remaining = input.count - first
      count = remaining == 17 ? 15 : Math.min(16, remaining)
      op.project(name, qwindow(input, first, count), qwindow(output, first, count))
      first += count
    end
  end

  private def qcompare(actual : Float32, reference : Float64, label : String) : Nil
    tolerance = 0.0001 + 0.00002 * reference.abs
    unless actual.finite? && reference.finite? && (actual.to_f64 - reference).abs <= tolerance
      raise "#{label}: #{actual} != #{reference} (tolerance #{tolerance})"
    end
  end

  # Native Q4_K data with different headers and codes on adjacent rows. The
  # row number also crosses the boundaries between the six GDP matrices.
  private def qpair_weights(buffer : ML::MetalBuffer) : Nil
    bytes = Bytes.new(buffer.contents.as(UInt8*), buffer.size.to_i32)
    scale_patterns = [0x00, 0xff, 0x3f, 0xc0, 0x55, 0xaa, 0x80, 0x7f, 0xf0, 0x0f, 0xcc, 0x33]
    (bytes.size // 1728).times do |row|
      12.times do |block|
        p = row * 1728 + block * 144
        d = 0x2000 + ((row * 7 + block * 13 + row // 256) & 0x3ff)
        dm = 0x1800 + ((row * 19 + block * 3 + row // 64) & 0x3ff)
        bytes[p] = (d & 255).to_u8
        bytes[p + 1] = (d >> 8).to_u8
        bytes[p + 2] = (dm & 255).to_u8
        bytes[p + 3] = (dm >> 8).to_u8
        12.times do |i|
          value = if block % 4 == 0
                    scale_patterns[(i + row) % scale_patterns.size]
                  else
                    (row * 29 + row // 8 * 17 + block * 47 + i * 61) & 255
                  end
          bytes[p + 4 + i] = value.to_u8
        end
        128.times do |i|
          value = case (i + row + block) % 8
                  when 0 then 0x0f
                  when 1 then 0xf0
                  when 2 then 0x00
                  when 3 then 0xff
                  when 4 then 0x1e
                  when 5 then 0xe1
                  else        (row * 59 + row // 256 * 13 + block * 31 + i * 71 + (row ^ block ^ i) * 13) & 255
                  end
          bytes[p + 16 + i] = value.to_u8
        end
      end
    end
  end

  private def qpair_input(n : Int32, *, component : Int32? = nil) : Array(Float32)
    data = Array(Float32).new(2 * QPREFIX + n * 3072, QGUARD)
    n.times do |t|
      3072.times do |i|
        target = component || (t >= 2 ? (t - 2) % 4 : nil)
        data[QPREFIX + t * 3072 + i] = if target
                                       # Each packed-dot accumulator gets an isolated
                                       # pass. Vary exponents and signs within its
                                       # four additions to expose ordering errors.
                                       part = ((i % 64) // 32) * 2 + i % 2
                                       exponent = (i * 13 + i // 8 * 7 + t * 11) % 33 - 16
                                       power = ((127 + exponent).to_u32 << 23).unsafe_as(Float32)
                                       positive = (i * 43 + i // 11 + i // 256 * 19 + t * 23) % 7 < 3
                                       part == target ? power * (32 + i % 32).to_f32 / (positive ? 32.0_f32 : -32.0_f32) : 0.0_f32
                                     elsif t % 3 == 1
                                       # Exercise both nibbles and the ends of
                                       # each 256-element block independently.
                                       (i % 32 == (t + i // 256) % 32 || i % 32 == 31) ? ((i // 32 + t) % 11 - 5).to_f32 / 7 : 0.0_f32
                                     else
                                       # Neighboring values nearly cancel. Their
                                       # unequal magnitudes retain sensitivity to
                                       # the lane and wave accumulation order.
                                       magnitude = ((i // 2 * 71 + i // 13 * 19 + t * 101) % 509 + 1).to_f32 / 257
                                       (i.even? ? magnitude : -magnitude + ((i % 7) - 3).to_f32 / 4093)
                                     end
      end
    end
    data
  end

  private def qpair_check(actual : Array(Float32), expected : Array(Float32), label : String, *, relu2 : Bool = false) : Nil
    if relu2
      values = expected[QPREFIX, expected.size - 2 * QPREFIX]
      values.any? { |v| v > 0 }.should be_true
      values.any? { |v| v < 0 }.should be_true
    end
    actual.each_with_index do |value, i|
      reference = expected[i]
      interior = i >= QPREFIX && i < actual.size - QPREFIX
      unless interior
        raise "#{label} output guard #{i}" unless value == QGUARD && reference == QGUARD
        next
      end
      if !reference.finite? || reference == QGUARD
        raise "#{label} scalar GEMV did not write a finite value at #{i}"
      end
      if relu2 && interior
        reference = Math.max(reference, 0.0_f32)
        reference *= reference
      end
      unless value.finite? && value.unsafe_as(UInt32) == reference.unsafe_as(UInt32)
        raise "#{label} mismatch at #{i}"
      end
    end
  end

  # Compile the native layout in every configuration. Packed layouts have
  # their own tests and intentionally bypass the paired native-row schedule.
  private QPAIR_SOURCE =
    ({{ flag?(:dory2_packed_q4) }} ? "#define DORY2_PACKED_Q4 1\n" : "") +
    ({{ flag?(:dory2_packed_q6) }} ? "#define DORY2_PACKED_Q6 1\n" : "") +
    ({{ flag?(:dory2_zip_up) }} ? "#define DORY2_ZIP_UP 1\n" : "") +
    ({{ flag?(:dory2_zip_gdp) }} ? "#define DORY2_ZIP_GDP 1\n" : "") +
    ({{ flag?(:dory2_fast_q4) }} ? "#define DORY2_FAST_Q4 1\n" : "") +
    ({{ flag?(:dory2_byte_q4) }} ? "#define DORY2_BYTE_Q4 1\n" : "") +
    ({{ flag?(:dory2_reuse_q4) }} ? "#define DORY2_REUSE_Q4 1\n" : "") +
    ({{ flag?(:dory2_dot_q4) }} ? "#define DORY2_DOT_Q4 1\n" : "") +
    ({{ flag?(:dory2_pair_up) }} ? "#define DORY2_PAIR_UP 1\n" : "") +
    ({{ flag?(:dory2_pair_gdp) }} ? "#define DORY2_PAIR_GDP 1\n" : "") +
    ({{ flag?(:dory2_gdp_vecx) }} ? "#define DORY2_GDP_VECX 1\n" : "") +
    ({{ flag?(:dory2_gdp_mixed_fast) }} ? "#define DORY2_GDP_MIXED_FAST 1\n" : "") +
    ({{ flag?(:dory2_gdp_q4_uniform) }} ? "#define DORY2_GDP_Q4_UNIFORM 1\n" : "") +
    ({{ flag?(:dory2_gdp_q4_header_bcast) }} ? "#define DORY2_GDP_Q4_HEADER_BCAST 1\n" : "") +
    ({{ flag?(:dory2_up_trio) }} ? "#define DORY2_UP_TRIO 1\n" : "") +
    ({{ flag?(:dory2_up_quad) }} ? "#define DORY2_UP_QUAD 1\n" : "") +
    ({{ flag?(:dory2_gdp_weave) || flag?(:dory2_gdp_weave_pair) }} ? "#define DORY2_GDP_WEAVE 1\n" : "") +
    ({{ flag?(:dory2_gdp_weave_pair) }} ? "#define DORY2_GDP_WEAVE_PAIR 1\n" : "") +
    ({{ flag?(:dory2_solo_up) }} ? "#define DORY2_SOLO_UP 1\n" : "") +
    ({{ flag?(:dory2_solo_gdp) }} ? "#define DORY2_SOLO_GDP 1\n" : "") +
    ({{ flag?(:dory2_gdp_quad) }} ? "#define DORY2_GDP_QUAD 1\n" : "") +
    ({{ flag?(:dory2_gdp_tile) }} ? "#define DORY2_GDP_TILE 1\n" : "") +
    "#define DORY2_UP_Q4_ROWS #{QUP_ROWS}\n" +
    "#define DORY2_GDP_Q4_ROWS #{QGDP_ROWS}\n" +
    {{ read_file("#{__DIR__}/../src/ml/metal/kernels/shared/gemm_q4k.metal") }} + "\n" +
    {{ read_file("#{__DIR__}/../src/ml/metal/kernels/shared/gemm_q56k.metal") }} + "\n" +
    {{ read_file("#{__DIR__}/../src/ml/metal/kernels/dory2/gdp_q4_decode.metal") }}

  # Compile the ordinary scalar GEMV in a separate library, without any
  # candidate feature defines or Dory's paired/unpacked helpers. Its default
  # Q4KMatVec::Scalar path uses the original halfword masks and lane order.
  private QPAIR_REFERENCE_SOURCE =
    {{ read_file("#{__DIR__}/../src/ml/metal/kernels/shared/gemm_q4k.metal") }}

  private def qpair_project(enc, pipeline, weight : ML::Dory2::View, input : ML::Dory2::View,
                            output : ML::Dory2::View, rows : Int32, *, width : Int32 = 3072, batch : Int32 = 1,
                            dory : Bool = false) : Nil
    enc.set_pipeline(pipeline)
    weight.bind(enc, 0)
    input.bind(enc, 1)
    output.bind(enc, 2, ML::Metal::BufferAccess::Write)
    enc.set_value(width.to_u32, 3)
    enc.set_value(rows.to_u32, 4)
    enc.set_value(batch.to_u32, 5)
    groups = dory ? {batch, rows // 4, 1} : {rows // 4, batch, 1}
    enc.dispatch_threadgroups(groups, {64, 1, 1})
  end

  describe "Dory2 native quantized Metal projections" do
    it "matches native Q4_K GEMV for adjacent rows and routed GDP tokens" do
      pending!("Set DORY2_GPU_TESTS=1") unless ENV["DORY2_GPU_TESTS"]? == "1"
      lease = ML::Metal::ProcessLease.acquire
      buffers = [] of ML::MetalBuffer
      begin
        # Isolate synthetic pipelines from the global cache. Only the
        # interleaved projections replace native bytes in this fixture.
        up = ML::Metal::ComputePipeline.new("dory2_mv_q4_k_relu2", QPAIR_SOURCE)
        decode = ML::Metal::ComputePipeline.new("dory2_mv_q4_k_decode", QPAIR_SOURCE)
        gdp = ML::Metal::ComputePipeline.new("dory2_gdp_q4_k_decode", QPAIR_SOURCE)
        ordinary = ML::Metal::ComputePipeline.new("simd_mv_q4k_f32", QPAIR_REFERENCE_SOURCE)
        sizes = {9216, 1536, 512, 3072, 96, 288}
        offsets = {0, 9216, 10752, 0, 0, 0}
        weights = ML::MetalBuffer.new(14720_i64 * 1728)
        buffers << weights
        qpair_weights(weights)
        {% if flag?(:dory2_zip_up) || flag?(:dory2_zip_gdp) %}
          packed = ML::MetalBuffer.new(weights.size + 64)
          buffers << packed
          storage = Bytes.new(packed.contents.as(UInt8*), packed.size.to_i)
          storage.fill(0xa5_u8)
          original = Bytes.new(weights.contents.as(UInt8*), weights.size.to_i, read_only: true)
          ML::Dory2::Metal::Q4Zip.pack!(original, storage[32, original.size])
        {% end %}
        matrices = [] of ML::Dory2::View
        first = 0_i64
        sizes.each do |rows|
          matrices << ML::Dory2::View.new(weights, first * 1728, rows.to_i64 * 1728)
          first += rows
        end

        # The up path is single-token. Both signs exercise the ReLU boundary
        # while the independent scalar shader retains the preactivation.
        up_weights = ML::Dory2::View.new(weights, 0_i64, 12288_i64 * 1728)
        {% if flag?(:dory2_zip_up) %}
          candidate_up = ML::Dory2::View.new(packed, 32_i64, up_weights.size)
        {% else %}
          candidate_up = up_weights
        {% end %}
        [{1.0_f32, nil}, {-1.0_f32, nil}, {1.0_f32, 0}, {1.0_f32, 1}, {1.0_f32, 2}, {1.0_f32, 3}].each do |(sign, component)|
          data = qpair_input(1, component: component)
          3072.times { |i| data[QPREFIX + i] *= sign }
          buffers << ML::MetalBuffer.from_array(data)
          input = qrows(buffers.last, 1, 3072, 3072)
          2.times { buffers << ML::MetalBuffer.from_array(Array(Float32).new(12288 + 2 * QPREFIX, QGUARD)) }
          actual = qrows(buffers[-2], 1, 12288, 12288)
          reference = qrows(buffers[-1], 1, 12288, 12288)
          cmd = ML::Metal::CommandBuffer.new
          enc = ML::Metal::ComputeEncoder.new(cmd)
          begin
            enc.set_pipeline(up)
            candidate_up.bind(enc, 0)
            input.storage.bind(enc, 1)
            actual.storage.bind(enc, 2, ML::Metal::BufferAccess::Write)
            enc.set_value(3072_u32, 3)
            enc.set_value(12288_u32, 4)
            enc.set_value(1_u32, 5)
            enc.dispatch_threadgroups({1, 12288 // (QUP_SIMDS * QUP_ROWS), 1}, {32 * QUP_SIMDS, 1, 1})
            enc.dory2_spec_groups.should eq({1, 12288 // (QUP_SIMDS * QUP_ROWS), 1})
            enc.dory2_spec_threads.should eq({32 * QUP_SIMDS, 1, 1})
            qpair_project(enc, ordinary, up_weights, input.storage, reference.storage, 12288)
          ensure
            enc.end_encoding
          end
          cmd.commit_and_wait
          qpair_check(buffers[-2].read(12288 + 2 * QPREFIX), buffers[-1].read(12288 + 2 * QPREFIX), "FFN up sign=#{sign} component=#{component}", relu2: true)
        end

        # Odd and full verifier batches cover token stride and each matrix
        # transition, including the separately pitched alpha and beta rows.
        {1, 3, 8}.each do |n|
          buffers << ML::MetalBuffer.from_array(qpair_input(n))
          input_buffer = buffers.last
          input = qrows(input_buffer, n, 3072, 3072)
          start = buffers.size
          {11264, 3072, 96, 288}.each do |width|
            2.times { buffers << ML::MetalBuffer.from_array(Array(Float32).new(n * width + 2 * QPREFIX, QGUARD)) }
          end
          outs = {11264, 3072, 96, 288}.map_with_index { |width, i| qrows(buffers[start + 2 * i], n, width, width) }
          refs = {11264, 3072, 96, 288}.map_with_index { |width, i| qrows(buffers[start + 2 * i + 1], n, width, width) }
          cmd = ML::Metal::CommandBuffer.new
          enc = ML::Metal::ComputeEncoder.new(cmd)
          begin
            enc.set_pipeline(gdp)
            matrices.each_with_index do |matrix, i|
              {% if flag?(:dory2_zip_gdp) %}
                ML::Dory2::View.new(packed, 32_i64 + matrix.offset, matrix.size).bind(enc, i)
              {% else %}
                matrix.bind(enc, i)
              {% end %}
            end
            input.storage.bind(enc, 6)
            outs.each_with_index { |output, i| output.storage.bind(enc, 7 + i, ML::Metal::BufferAccess::Write) }
            enc.dispatch_threadgroups({n, 14720 // (QGDP_SIMDS * QGDP_ROWS), 1}, {32 * QGDP_SIMDS, 1, 1})
            enc.dory2_spec_groups.should eq({n, 14720 // (QGDP_SIMDS * QGDP_ROWS), 1})
            enc.dory2_spec_threads.should eq({32 * QGDP_SIMDS, 1, 1})
            n.times do |token|
              sizes.each_with_index do |rows, i|
                output = refs[i < 3 ? 0 : i - 2][token].slice(offsets[i], rows)
                qpair_project(enc, ordinary, matrices[i], input[token], output, rows)
              end
            end
          ensure
            enc.end_encoding
          end
          cmd.commit_and_wait
          {11264, 3072, 96, 288}.each_with_index do |width, i|
            count = n * width + 2 * QPREFIX
            qpair_check(buffers[start + 2 * i].read(count), buffers[start + 2 * i + 1].read(count), "GDP n=#{n} output=#{i}")
          end
        end

        # Shapes outside the fixed native up/GDP schedule must retain the
        # general GEMV's token and group coordinates. Test both entry points.
        [{1024, 1, true}, {3072, 3, false}, {3072, 1, false}].each do |(width, n, relu2)|
          rows = 512
          data = Array(Float32).new(2 * QPREFIX + n * width, QGUARD)
          n.times do |t|
            width.times { |i| data[QPREFIX + t * width + i] = ((i * 17 + t * 31) % 97 - 48).to_f32 / 19 }
          end
          buffers << ML::MetalBuffer.from_array(data)
          input = qrows(buffers.last, n, width, width)
          2.times { buffers << ML::MetalBuffer.from_array(Array(Float32).new(2 * QPREFIX + n * rows, QGUARD)) }
          actual = qrows(buffers[-2], n, rows, rows)
          reference = qrows(buffers[-1], n, rows, rows)
          weight = ML::Dory2::View.new(weights, 0_i64, rows.to_i64 * (width // 256) * 144)
          cmd = ML::Metal::CommandBuffer.new
          enc = ML::Metal::ComputeEncoder.new(cmd)
          begin
            qpair_project(enc, relu2 ? up : decode, weight, input.storage, actual.storage, rows, width: width, batch: n, dory: true)
            qpair_project(enc, ordinary, weight, input.storage, reference.storage, rows, width: width, batch: n)
          ensure
            enc.end_encoding
          end
          cmd.commit_and_wait
          qpair_check(buffers[-2].read(2 * QPREFIX + n * rows), buffers[-1].read(2 * QPREFIX + n * rows),
            "fallback width=#{width} batch=#{n}", relu2: relu2)
        end
        {% if flag?(:dory2_zip_up) || flag?(:dory2_zip_gdp) %}
          storage[0, 32].all? { |b| b == 0xa5_u8 }.should be_true
          storage[32 + original.size, 32].all? { |b| b == 0xa5_u8 }.should be_true
        {% end %}
      ensure
        buffers.each(&.release)
        lease.close
      end
    end

    it "forces all four Q6_K masks only for lanes with exceptional activations" do
      pending!("Set DORY2_GPU_TESTS=1") unless ENV["DORY2_GPU_TESTS"]? == "1"
      lease = ML::Metal::ProcessLease.acquire
      buffers = [] of ML::MetalBuffer
      begin
        data = qsparse_data(:zero, 1)
        # Infinities, NaN and negative zero each occupy a different slot
        # and lane. Neighbouring lanes must still skip their zero groups.
        {0x7f800000_u32, 0xff800000_u32, 0x7fc12345_u32, 0x80000000_u32}.each_with_index do |bits, j|
          data[QPREFIX + qsparse_index(28 + j, 23, j) + j] = bits.unsafe_as(Float32)
          data[QPREFIX + qsparse_index(24 + j, 23, j) + j] = 1.0_f32
        end
        buffers << ML::MetalBuffer.from_array(data)
        buffers << ML::MetalBuffer.new(576_i64, ML::StorageMode::Private)
        input, scratch = buffers
        ML::Metal::Dispatch.execute_blit { |b| b.fill_buffer(scratch, 0xa5_u8, 0, 576) }
        mask = ML::Metal::PipelineCache.get_or_compile("dory2_sparse_down_mask", ML::Dory2::Metal::Weights::SPARSE_DOWN)
        ML::Metal::Dispatch.execute(mask) do |enc|
          qrows(input, 1, 12288, 12288).storage.bind(enc, 0)
          ML::Dory2::View.new(scratch, 32_i64, 512_i64).bind(enc, 1, ML::Metal::BufferAccess::Write)
          enc.dispatch_threadgroups({32, 1, 1}, {32, 1, 1})
        end
        qcheck_sparse_masks(scratch, data, true)
      ensure
        buffers.each(&.release)
        lease.close
      end
    end

    it "packs Q6_K words in reduction order and preserves exceptional scales across tiles" do
      pending!("Set DORY2_GPU_TESTS=1") unless ENV["DORY2_GPU_TESTS"]? == "1"
      lease = ML::Metal::ProcessLease.acquire
      buffers = [] of ML::MetalBuffer
      begin
        bytes = 3072_i64 * 48 * 210
        packed_bytes = 3072_i64 * 48 * {{ flag?(:dory2_compact_sparse6) || flag?(:dory2_gather_sparse6) || flag?(:dory2_bundle_sparse6) ? 210 : 258 }}
        buffers << ML::MetalBuffer.new(bytes)
        buffers << ML::MetalBuffer.new(packed_bytes + 96 * 8 + 32)
        raw, packed = buffers
        scales = raw.contents.as(UInt16*)
        scales.clear(bytes // 2)
        { {0, 0, 0x7c00_u16}, {31, 47, 0xfc00_u16}, {32, 1, 0x7e00_u16},
         {63, 46, 0x7bff_u16}, {3071, 46, 0xfe01_u16} }.each do |row, block, bits|
          scales[(row * 48 + block) * 105 + 104] = bits
        end
        # Exercise every code in every six-bit field with nonuniform
        # neighbours. The signed representation must keep the scale intact.
        64.times do |row|
          block = raw.contents.as(UInt8*) + row * 48 * 210
          4.times do |i|
            code = (row + 17 * i) % 64
            block[i] = (code & 15).to_u8
            block[128 + i] = (code >> 4).to_u8
          end
          block[192] = (255 - row).to_u8
        end
        # Populate a complete tile independently of the GPU packing order.
        # Leave the d fields finite so the exceptional masks stay unchanged.
        full = raw.contents.as(UInt8*) + 64 * 48 * 210
        (32 * 48).times do |i|
          208.times { |j| full[210 * i + j] = ((i * 73) ^ (i >> 3) ^ (j * 29) ^ (j >> 2)).to_u8! }
          full.as(UInt16*)[105 * i + 104] = (i + 1).to_u16
        end
        # Tile 1, odd block 1 starts the second reduction lane's stream.
        odd = raw.contents.as(UInt8*) + (32 * 48 + 1) * 210
        odd[0] = 7_u8
        odd[192] = 0x82_u8
        probe = raw.contents.as(UInt8*) + (53 * 48 + 33) * 210
        208.times { |i| probe[i] = ((i * 73 + 91) & 255).to_u8 }
        # Last row, last block, last four codes. The high nibble of each
        # low byte and the high pair of each high byte encode 1, 18, 35, 52.
        last = raw.contents.as(UInt8*) + bytes - 210
        4.times do |i|
          last[124 + i] = ((i + 1) << 4).to_u8
          last[188 + i] = (i << 6).to_u8
        end
        last[207] = 0x81_u8
        guard = Slice.new(packed.contents.as(UInt8*) + packed_bytes + 96 * 8, 32)
        guard.fill(0xa5_u8)
        pack = ML::Metal::PipelineCache.get_or_compile("dory2_pack_sparse_down", ML::Dory2::Metal::Weights::SPARSE_DOWN)
        ML::Metal::Dispatch.execute(pack) do |enc|
          ML::Dory2::View.new(raw).bind(enc, 0)
          ML::Dory2::View.new(packed).bind(enc, 1, ML::Metal::BufferAccess::Write)
          enc.dispatch_threadgroups({96, 48, 1}, {32, 1, 1})
        end
        tail = packed.contents.as(UInt8*) + packed_bytes
        packed_base = packed.contents.as(UInt8*)
        stride = packed_bytes // 96
        signed = {{ flag?(:dory2_signed_sparse6) }}
        64.times do |row|
          word = qsparse_word(packed_base, stride, row // 32, row % 32, 0, 0, 0)
          (word >> 24).should eq(255 - row)
          4.times do |i|
            field = ((word >> (6 * i)) & 63).to_i
            value = signed ? (field >= 32 ? field - 64 : field) : field - 32
            value.should eq((row + 17 * i) % 64 - 32)
          end
        end
        sign_bits = signed ? 0x00820820_u32 : 0_u32
        {% if flag?(:dory2_packet_sparse6) %}
          # Tile two is the penultimate multiplier array in the first slab.
          multipliers = (packed_base + 4 * stride - 2 * 48 * 32 * 2).as(UInt16*)
        {% else %}
          multipliers = (packed_base + 3 * stride - 48 * 32 * 2).as(UInt16*)
        {% end %}
        (32 * 48).times do |i|
          lane, block = i // 48, i % 48
          multipliers[block * 32 + lane].should eq(i + 1)
          data = full + 210 * i
          64.times do |part|
            # Source order is two halves of 128 values, four 32-wide
            # sections per half and eight groups of four per section.
            section = (part // 8) % 4
            slot = (part // 32) * 8 + part % 8
            expected_word = data[192 + part // 4].to_u32 << 24
            4.times do |j|
              col = 4 * (part % 8) + j
              lo = data[(part // 32) * 64 + (section % 2) * 32 + col]
              hi = data[128 + (part // 32) * 32 + col]
              code = ((lo >> (4 * (section // 2))) & 15) | (((hi >> (2 * section)) & 3) << 4)
              expected_word |= code.to_u32 << (6 * j)
            end
            actual = qsparse_word(packed_base, stride, 2, lane, block, slot, section) ^ sign_bits
            raise "Sparse word mismatch row #{lane} block #{block} part #{part}" unless actual == expected_word
          end
        end
        qsparse_word(packed_base, stride, 1, 0, 1, 0, 0).should eq(0x82000007_u32 ^ sign_bits)
        256.times do |i|
          half = i // 128
          section = (i // 32) % 4
          col = i % 32
          lo = probe[64 * half + 32 * (section % 2) + col]
          hi = probe[128 + 32 * half + col]
          code = ((lo >> (4 * (section // 2))) & 15) | (((hi >> (2 * section)) & 3) << 4)
          word = qsparse_word(packed_base, stride, 1, 21, 33, 8 * half + col // 4, section) ^ sign_bits
          ((word >> (6 * (col % 4))) & 63).should eq(code)
          (word >> 24).should eq(probe[192 + i // 16])
        end
        scale_bytes = 48 * 32 * 2
        last_word = 0x81000000_u32 | 1 | (18 << 6) | (35 << 12) | (52 << 18)
        qsparse_word(packed_base, stride, 95, 31, 47, 15, 3).should eq(last_word ^ sign_bits)
        (tail - scale_bytes).as(UInt16*)[46 * 32 + 31].should eq(0xfe01_u16)
        guard.all? { |v| v == 0xa5_u8 }.should be_true
        required = Slice.new(tail.as(UInt32*), 192)
        expected = Array(UInt32).new(192, 0_u32)
        expected[0] = expected[3] = 1_u32
        expected[1] = expected[190] = 1_u32 << 23
        required.to_a.should eq(expected)
      ensure
        buffers.each(&.release)
        lease.close
      end
    end

    it "records nonfinite Q4_K scales in the packed tile exception mask" do
      pending!("Set DORY2_GPU_TESTS=1") unless ENV["DORY2_GPU_TESTS"]? == "1"
      lease = ML::Metal::ProcessLease.acquire
      buffers = [] of ML::MetalBuffer
      begin
        buffers << ML::MetalBuffer.new(32_i64 * 48 * 144)
        raw = buffers.last
        raw.contents.as(UInt8*).clear(raw.size)
        # Test d and dmin in different rows and waves, including the last
        # block. A finite maximum half must not set an exception bit.
        { {0, 0, 0, 0x7c00_u16}, {1, 45, 2, 0xfc00_u16},
         {31, 47, 2, 0x7e01_u16}, {2, 46, 0, 0x7bff_u16} }.each do |row, block, offset, bits|
          p = raw.contents.as(UInt8*) + (row * 48 + block) * 144 + offset
          p.as(UInt16*).value = bits
        end
        packed_bytes = 96_i64 * 48 * 32 * 148
        buffers << ML::MetalBuffer.new(packed_bytes + 96 * 16 + 32)
        packed = buffers.last
        tail = packed.contents.as(UInt8*) + packed_bytes
        Slice.new(tail, 96 * 16 + 32).fill(0xa5_u8)
        pack = ML::Metal::PipelineCache.get_or_compile("dory2_pack_sparse_q4_down", ML::Dory2::Metal::Weights::SPARSE_Q4_DOWN)
        ML::Metal::Dispatch.execute(pack) do |enc|
          ML::Dory2::View.new(raw).bind(enc, 0)
          ML::Dory2::View.new(packed).bind(enc, 1, ML::Metal::BufferAccess::Write)
          enc.dispatch_threadgroups({1, 48, 1}, {32, 1, 1})
        end
        Slice.new(tail.as(UInt32*), 4).to_a.should eq([1_u32, 1_u32 << 11, 0_u32, 1_u32 << 11])
        Slice.new(tail + 16, 95 * 16 + 32).all? { |v| v == 0xa5_u8 }.should be_true
      ensure
        buffers.each(&.release)
        lease.close
      end
    end

    it "matches strict Q4_K gated down and preserves sparse scratch guards" do
      pending!("Set DORY2_GPU_TESTS=1 and DORY2_Q4_GGUF") unless ENV["DORY2_GPU_TESTS"]? == "1" && ENV["DORY2_Q4_GGUF"]?
      lease = ML::Metal::ProcessLease.acquire
      begin
        weights = ML::Dory2::Metal::Weights.new(ENV["DORY2_Q4_GGUF"])
        begin
          name = "blk.36.ffn_down.weight"
          weights.inspector.tensor(name).type.q4_k?.should be_true
          weights.sparse_down?(name).should be_nil
          qsparse_gated_case(weights, name, :sparse, :unselected, q4: true)
          weights.prepare_sparse_down
          packed = weights.sparse_down?(name).not_nil!
          weights.prepare_sparse_down
          weights.sparse_down?(name).should eq(packed)
          [:zero, :last, :sparse, :edge, :dense, :exception].each do |kind|
            qsparse_gated_case(weights, name, kind, :normal, q4: true)
          end
          [38, 43, 45].each do |layer|
            qsparse_gated_case(weights, "blk.#{layer}.ffn_down.weight", :sparse, :normal, q4: true)
          end
          [49, 51].each do |layer|
            weights.sparse_down?("blk.#{layer}.ffn_down.weight").should be_nil
          end
          # The non-gated projection must leave the Q4 scratch untouched.
          [:project, :none, :short, :misaligned, :alias_gate, :alias_input, :shared, :strict].each do |mode|
            qsparse_gated_case(weights, name, :sparse, mode, q4: true)
          end
        ensure
          weights.close
        end
      ensure
        lease.close
      end
    end

    it "matches strict Q6_K down projections and consumes only eligible sparse scratch" do
      pending!("Set DORY2_GPU_TESTS=1 and DORY2_Q4_GGUF") unless ENV["DORY2_GPU_TESTS"]? == "1" && ENV["DORY2_Q4_GGUF"]?
      lease = ML::Metal::ProcessLease.acquire
      begin
        weights = ML::Dory2::Metal::Weights.new(ENV["DORY2_Q4_GGUF"])
        begin
          # A session can still use the dense GGUF before any optional packing.
          uncached = "blk.15.ffn_down.weight"
          weights.sparse_down?(uncached).should be_nil
          qsparse_case(weights, uncached, :sparse, 1, :unselected)
          qsparse_gated_case(weights, uncached, :sparse, :unselected)
          # An unavailable sparse pipeline silently falls back to dense,
          # which can pass logit parity without testing the selected layout.
          {"dory2_sparse_down", "dory2_sparse_down_residual"}.each do |kernel|
            pipeline = ML::Metal::PipelineCache.get_or_compile(kernel, ML::Dory2::Metal::Weights::SPARSE_DOWN)
            pipeline.thread_execution_width.should eq(32)
            pipeline.max_total_threads_per_threadgroup.should be >= ML::Dory2::Metal::Weights::SPARSE_Q6_THREADS
          end
          weights.prepare_sparse_down
          names = [1, 3, 6, 8, 10, 13].map { |layer| "blk.#{layer}.ffn_down.weight" }
          first = weights.sparse_down?(names.first).not_nil!
          block_bytes = {{ flag?(:dory2_compact_sparse6) || flag?(:dory2_gather_sparse6) || flag?(:dory2_bundle_sparse6) ? 210 : 258 }}
          ML::Dory2::Inspector::Q6_K_FFN_DOWN.each do |layer|
            view = weights.sparse_down?("blk.#{layer}.ffn_down.weight").not_nil!
            view.size.should eq(3072_i64 * 48 * block_bytes + 96 * 8)
            (view.offset % 128).should eq(0)
          end
          weights.prepare_sparse_down
          weights.sparse_down?(names.first).should eq(first)
          names.each do |name|
            weights.inspector.tensor(name).type.q6_k?.should be_true
            weights.sparse_down?(name).should_not be_nil
            qsparse_case(weights, name, :sparse, 1, :normal)
          end
          [names.first, names.last].each do |name|
            [:zero, :dense, :edge].each { |kind| qsparse_case(weights, name, kind, 1, :normal) }
          end
          [:none, :short, :misaligned, :alias, :strict, :shared, :padded].each do |mode|
            qsparse_case(weights, names.first, :sparse, 1, mode)
          end
          qsparse_case(weights, names.first, :sparse, 2, :multi)
          qsparse_case(weights, names.first, :patterns, 1, :normal)
          # Every loop and tail Q6_K FFN uses a per-channel residual gate.
          ML::Dory2::Inspector::Q6_K_FFN_DOWN.select { |i| i > 13 }.each do |layer|
            name = "blk.#{layer}.ffn_down.weight"
            weights.inspector.tensor(name).type.q6_k?.should be_true
            weights.sparse_down?(name).should_not be_nil
            [:sparse, :zero, :dense, :edge].each { |kind| qsparse_gated_case(weights, name, kind, :normal) }
          end
          gated = "blk.40.ffn_down.weight"
          qsparse_gated_case(weights, gated, :patterns, :normal)
          [:none, :short, :misaligned, :alias_gate, :alias_input, :shared, :strict].each do |mode|
            qsparse_gated_case(weights, gated, :sparse, mode)
          end
        ensure
          weights.close
        end
      ensure
        lease.close
      end
    end

    it "matches independently dequantized rows on the real GGUF" do
      pending!("Set DORY2_GPU_TESTS=1 and DORY2_Q4_GGUF") unless ENV["DORY2_GPU_TESTS"]? == "1" && ENV["DORY2_Q4_GGUF"]?
      lease = ML::Metal::ProcessLease.acquire
      begin
        weights = ML::Dory2::Metal::Weights.new(ENV["DORY2_Q4_GGUF"])
        begin
          weights.inspector.quantized?.should be_true
          gguf = weights.inspector.gguf
          ids = [131071, 0, 42, 131071]
          emb = ML::MetalBuffer.from_array(Array(Float32).new(QPREFIX + ids.size * 3072 + QPREFIX, QGUARD))
          begin
            cmd = ML::Metal::CommandBuffer.new
            enc = ML::Metal::ComputeEncoder.new(cmd)
            begin
              ML::Dory2::Metal::Ops.new(enc, weights).embed(ids, qrows(emb, ids.size, 3072, 3072))
            ensure
              enc.end_encoding
            end
            cmd.commit_and_wait
            vals = emb.read(QPREFIX + ids.size * 3072 + QPREFIX)
            info = weights.inspector.tensor("token_embd.weight")
            ids.each_with_index do |id, t|
              packed = Bytes.new((info.data_bytes // info.dims[1]).to_i32)
              gguf.read_tensor_range(info, id.to_i64 * packed.size, packed)
              ref = ML::GGUF::Dequant.dequantize(packed, info.type, 3072)
              ref.each_with_index { |v, i| qcompare(vals[QPREFIX + t * 3072 + i], v.to_f64, "embedding #{id}/#{i}") }
            end
            (vals.first(QPREFIX) + vals.last(QPREFIX)).all? { |v| v == QGUARD }.should be_true
          ensure
            emb.release
          end

          ["blk.0.ssm_alpha.weight", "blk.0.attn_v.weight", "blk.0.ssm_out.weight", "blk.1.ffn_down.weight", "blk.14.loop_adapter_up.weight"].each do |name|
            info = weights.inspector.tensor(name)
            width, rows = info.dims[0].to_i32, info.dims[1].to_i32
            row_bytes = (info.data_bytes // rows).to_i32
            channels = [0, 1, rows // 2, rows - 2, rows - 1].uniq
            decoded = {} of Int32 => Array(Float32)
            channels.each do |row|
              bytes = Bytes.new(row_bytes)
              gguf.read_tensor_range(info, row.to_i64 * row_bytes, bytes)
              decoded[row] = ML::GGUF::Dequant.dequantize(bytes, info.type, width)
            end
            counts = [1, 5, 7, 8, 16, 33, 64, 97, 256]
            # Probe two consecutive blocks at both Q6_K alignments. For GDP
            # output and FFN down, include the very last direct-load panel.
            basis_size = 2 * 256
            basis_start = name.in?({"blk.0.ssm_out.weight", "blk.1.ffn_down.weight"}) ? width - basis_size : 0
            counts << basis_size if basis_start > 0 || name.in?({"blk.0.ssm_alpha.weight", "blk.0.attn_v.weight"})
            counts.each do |count|
              stride = rows + 11
              inp = Array(Float32).new(QPREFIX + count * width + QPREFIX, QGUARD)
              if count == basis_size
                inp.fill(0.0_f32, QPREFIX, count * width)
                count.times { |i| inp[QPREFIX + i * width + basis_start + i] = 1.0_f32 }
              else
                (count * width).times do |i|
                  inp[QPREFIX + i] = (((i.to_i64 * 73 + (i // 11) * 29) % 1009) - 504).to_f32 / 509.0_f32
                end
              end
              ib = ML::MetalBuffer.from_array(inp)
              ob = ML::MetalBuffer.from_array(Array(Float32).new(QPREFIX + count * stride + QPREFIX, QGUARD))
              begin
                cmd = ML::Metal::CommandBuffer.new
                enc = ML::Metal::ComputeEncoder.new(cmd)
                begin
                  ML::Dory2::Metal::Ops.new(enc, weights, strict_prefill: count <= 5).project(
                    name, qrows(ib, count, width, width), qrows(ob, count, rows, stride))
                ensure
                  enc.end_encoding
                end
                cmd.commit_and_wait
                actual = ob.read(QPREFIX + count * stride + QPREFIX)
                actual.each_with_index do |v, i|
                  p = i - QPREFIX
                  if p < 0 || p >= count * stride || p % stride >= rows
                    raise "#{name} guard #{i}" unless v == QGUARD
                  else
                    raise "#{name} missing or nonfinite output #{i}" unless v.finite? && v != QGUARD
                  end
                end
                count.times do |t|
                  channels.each do |row|
                    if count == basis_size
                      k = basis_start + t
                      unless actual[QPREFIX + t * stride + row] == decoded[row][k]
                        raise "#{name} code mismatch channel=#{row} block=#{k // 256} index=#{k % 256}"
                      end
                      next
                    end
                    ref = 0.0
                    width.times { |k| ref += decoded[row][k].to_f64 * inp[QPREFIX + t * width + k].to_f64 }
                    qcompare(actual[QPREFIX + t * stride + row], ref, "#{name} count=#{count} token=#{t} row=#{row}")
                  end
                end
              ensure
                ob.release
                ib.release
              end
            end
          end
        ensure
          weights.close
        end
      ensure
        lease.close
      end
    end

    it "projects only the draft vocabulary prefix and preserves full target heads" do
      pending!("Set DORY2_GPU_TESTS=1 and DORY2_Q4_GGUF") unless ENV["DORY2_GPU_TESTS"]? == "1" && ENV["DORY2_Q4_GGUF"]?
      lease = ML::Metal::ProcessLease.acquire
      begin
        weights = ML::Dory2::Metal::Weights.new(ENV["DORY2_Q4_GGUF"])
        begin
          weights.inspector.tensor("output.weight").type.q6_k?.should be_true
          buffers = [] of ML::MetalBuffer
          begin
            x = Array(Float32).new(3072 + 2 * QPREFIX, QGUARD)
            3072.times { |i| x[QPREFIX + i] = ((i * 73 + i // 19) % 1021 - 510).to_f32 / 511 }
            buffers << ML::MetalBuffer.from_array(x)
            input = qrows(buffers.first, 1, 3072, 3072).storage
            vocab = 131072
            actual, expected, target, strict = {0, 1, 2, 3}.map do |_|
              buffers << ML::MetalBuffer.from_array(Array(Float32).new(vocab + 2 * QPREFIX, QGUARD))
              qrows(buffers.last, 1, vocab, vocab).storage
            end
            cmd = ML::Metal::CommandBuffer.new
            enc = ML::Metal::ComputeEncoder.new(cmd)
            begin
              op = ML::Dory2::Metal::Ops.new(enc, weights)
              target_op = ML::Dory2::Metal::Ops.new(enc, weights, decode_rows: true)
              strict_op = ML::Dory2::Metal::Ops.new(enc, weights, strict_prefill: true)
              expect_raises(ArgumentError) { target_op.draft_logits(input, actual) }
              expect_raises(ArgumentError) { strict_op.draft_logits(input, actual) }
              expect_raises(ArgumentError) { op.draft_logits(input, actual.slice(0, ML::Dory2::Metal::Ops::DRAFT_VOCAB)) }
              prefix = op.draft_logits(input, actual)
              {% if flag?(:dory2_packed_q6) %}
                # Truncation no longer has the full vocabulary shape.
                op.encoder.dory2_spec_pipeline_name.should eq("dory2_mv_q6_k_plain")
              {% end %}
              prefix.buffer.same?(actual.buffer).should be_true
              prefix.offset.should eq(actual.offset)
              prefix.size.should eq(ML::Dory2::Metal::Ops::DRAFT_VOCAB * 4)
              op.project("output.weight", input, expected)
              target_op.project("output.weight", input, target)
              expected_pipeline = {{ flag?(:dory2_fast_q6) || flag?(:dory2_packed_q6) }} ? "dory2_mv_q6_k_packed" : "simd_mv_q6k_f32_packed"
              expected_pipeline = "dory2_q6_head" if ML::Dory2::Metal::DecodeUnpack::HEAD_ROWS > 0
              target_op.encoder.dory2_spec_pipeline_name.should eq(expected_pipeline)
              strict_op.project("output.weight", input, strict)
              strict_op.encoder.dory2_spec_pipeline_name.should eq("simd_mv_q6k_f32")
            ensure
              enc.end_encoding
            end
            cmd.commit_and_wait
            size = vocab + 2 * QPREFIX
            draft = buffers[1].read(size)
            reference = buffers[2].read(size)
            target_values = buffers[3].read(size)
            strict_values = buffers[4].read(size)
            {draft, reference, target_values, strict_values}.each do |values|
              (values.first(QPREFIX) + values.last(QPREFIX)).all? { |v| v == QGUARD }.should be_true
            end
            vocab.times do |i|
              j = QPREFIX + i
              ref = reference[j]
              unless ref.finite? && ref != QGUARD &&
                     target_values[j].unsafe_as(UInt32) == ref.unsafe_as(UInt32) &&
                     strict_values[j].unsafe_as(UInt32) == ref.unsafe_as(UInt32)
                raise "Full Q6_K output mismatch at #{i}"
              end
              if i < ML::Dory2::Metal::Ops::DRAFT_VOCAB
                raise "Draft Q6_K output mismatch at #{i}" unless draft[j].unsafe_as(UInt32) == ref.unsafe_as(UInt32)
              else
                raise "Draft wrote past its prefix at #{i}" unless draft[j] == QGUARD
              end
            end
          ensure
            buffers.each(&.release)
          end
        ensure
          weights.close
        end
      ensure
        lease.close
      end
    end

    it "matches separate FFN up and ReLU squared through the last partial tile" do
      pending!("Set DORY2_GPU_TESTS=1 and DORY2_Q4_GGUF") unless ENV["DORY2_GPU_TESTS"]? == "1" && ENV["DORY2_Q4_GGUF"]?
      lease = ML::Metal::ProcessLease.acquire
      begin
        weights = ML::Dory2::Metal::Weights.new(ENV["DORY2_Q4_GGUF"])
        begin
          name = "blk.1.ffn_up.weight"
          weights.inspector.tensor(name).type.q4_k?.should be_true
          {% if flag?(:dory2_wave_up) || flag?(:dory2_zip_up) || flag?(:dory2_short_up) || flag?(:dory2_direct_up) %}
            decode = weights.ffn_up_decode_weight(name)
            {% if flag?(:dory2_direct_up) %}
              {% if flag?(:dory2_prefix_q4) %}
                native = weights[name]
                source = Bytes.new(native.buffer.contents.as(UInt8*) + native.offset, native.size.to_i, read_only: true)
                decode.size.should eq(ML::Dory2::Metal::Q4Prefix.packed_bytes(source))
              {% else %}
                decode.size.should eq(12288_i64 * ML::Dory2::Metal::Weights::DirectRow::ROW_BYTES)
              {% end %}
              decode.buffer.size.should eq(decode.size)
              {% if flag?(:dory2_column_q4) %}
                decode.size.should be < weights[name].size
              {% end %}
            {% elsif flag?(:dory2_short_up) %}
              decode.size.should eq(12288_i64 * ML::Dory2::Metal::Q4Short::ROW_BYTES)
              decode.buffer.size.should eq(decode.size)
              decode.size.should be < weights[name].size
            {% else %}
              decode.size.should eq(weights[name].size)
            {% end %}
            decode.buffer.should_not eq(weights[name].buffer)
            weights.ffn_up_decode_weight(name).should eq(decode)
            expect_raises(ArgumentError) { weights.ffn_up_decode_weight("blk.0.attn_v.weight") }
          {% end %}
          cases = [1, 63, 64, 65, 131, 256, 960, 1024, 1025, 1088].map { |n| {n, false} }
          cases << {1, true}
          # Nine full 128-token tiles, then a separate packed 64-token fallback.
          cases << {1152, true} << {1216, true}
          cases.each do |n, edges|
            buffers = [] of ML::MetalBuffer
            begin
              x = edges ? qdecode_edges(n) : Array(Float32).new(QPREFIX + n * 3072) { |i| ((i * 71 + i // 11) % 503 - 251).to_f32 / 257 }
              qpanel_lanes!(x, 3072) if n == 1152
              buffers << ML::MetalBuffer.from_array(x)
              input = qrows(buffers[0], n, 3072, 3072)
              size = 2 * QPREFIX + n * 12288
              2.times { buffers << ML::MetalBuffer.from_array(Array(Float32).new(size, QGUARD)) }
              actual, expected = {1, 2}.map { |i| qrows(buffers[i], n, 12288, 12288) }
              buffers << ML::MetalBuffer.from_array(Array(Float32).new(size, QGUARD)) if n == 1
              scratch = qtile_scratch(buffers, 3072, n == 1088 ? 12224 : 12288) if n >= 960
              cmd = ML::Metal::CommandBuffer.new
              enc = ML::Metal::ComputeEncoder.new(cmd)
              begin
                op = ML::Dory2::Metal::Ops.new(enc, weights)
                packed = ML::Dory2::Metal::Ops.new(enc, weights, tile_scratch: scratch)
                packed.ffn_up(name, input, actual)
                if n == 1
                  packed.encoder.dory2_spec_pipeline_name.should eq("dory2_mv_q4_k_relu2")
                  packed.encoder.dory2_spec_groups.should eq({1, 12288 // (QUP_SIMDS * QUP_ROWS), 1})
                  packed.encoder.dory2_spec_threads.should eq({32 * QUP_SIMDS, 1, 1})
                end
                qcheck_tile(packed, n, "dory2_q4_k_mm_64x128_relu2_tiled", 12288 // 64)
                if n == 1
                  ML::Dory2::Metal::Ops.new(enc, weights, strict_prefill: true).project(name, input, expected)
                  fallback = qrows(buffers[3], n, 12288, 12288)
                  op.project(name, input, fallback)
                  op.encoder.dory2_spec_pipeline_name.should eq("dory2_mv_q4_k_decode")
                  op.encoder.dory2_spec_groups.should eq({1, 12288 // 4, 1})
                  op.encoder.dory2_spec_threads.should eq({64, 1, 1})
                  op.map("dory2_relu2", fallback)
                elsif n == 64 || n == 131
                  # Check direct loads and the staged tail against single-fragment tiles.
                  qnarrow(op, name, input, expected)
                else
                  op.project(name, input, expected)
                end
                op.map("dory2_relu2", expected)
              ensure
                enc.end_encoding
              end
              cmd.commit_and_wait
              qcheck_workspace(scratch, n.in?(1024, 1152, 1216)) if scratch
              reference = buffers[2].read(size)
              if n == 1
                buffers[3].read(size).each_with_index do |value, i|
                  raise "FFN non-ReLU fallback mismatch at #{i}" unless value.unsafe_as(UInt32) == reference[i].unsafe_as(UInt32)
                end
              end
              positive = zero = false
              buffers[1].read(size).each_with_index do |value, i|
                if i < QPREFIX || i >= size - QPREFIX
                  value.should eq(QGUARD)
                else
                  unless value.finite? && value >= 0 && value.unsafe_as(UInt32) == reference[i].unsafe_as(UInt32)
                    raise "FFN ReLU squared mismatch n=#{n} edges=#{edges} offset=#{i}"
                  end
                  positive ||= value > 0
                  zero ||= value == 0
                end
              end
              (positive && zero).should be_true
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

    it "matches strict decode and narrow prefill for FFN down and GDP output bit for bit" do
      pending!("Set DORY2_GPU_TESTS=1 and DORY2_Q4_GGUF") unless ENV["DORY2_GPU_TESTS"]? == "1" && ENV["DORY2_Q4_GGUF"]?
      lease = ML::Metal::ProcessLease.acquire
      begin
        weights = ML::Dory2::Metal::Weights.new(ENV["DORY2_Q4_GGUF"])
        begin
          panel_probe = 2 * 64 + 3
          cases = [1, 64, panel_probe, 768, 769, 1152, 1216].map { |n| {"blk.1.ffn_down.weight", n} }
          cases.concat([1, 63, 64, 65, 128, panel_probe, 1152, 1216].map { |n| {"blk.36.ffn_down.weight", n} })
          cases.concat([1, 64, 65, panel_probe, 1152, 1216].map { |n| {"blk.0.ssm_out.weight", n} })
          attention = weights.inspector.config.layout(2, ML::Dory2::CacheMode::PerLoop).layers.find(&.kind.attention?).not_nil!
          cases << {"blk.#{attention.physical}.attn_k.weight", 1152}
          trials = cases.map { |name, n| {name, n, :aligned} }
          trials << {"blk.36.ffn_down.weight", 1, :padded}
          trials << {"blk.0.ssm_out.weight", 1, :padded}
          # Exercise the pitch and base-address guards independently.
          [:padded, :shifted].each do |layout|
            trials << {"blk.1.ffn_down.weight", 1152, layout}
            trials << {"blk.0.ssm_out.weight", 1152, layout}
          end
          trials.each do |name, n, layout|
            prefix = layout == :shifted ? QPREFIX + 1 : QPREFIX
            tall = n == 1152 && layout == :aligned
            tensor = weights.inspector.tensor(name)
            expected_type = name == "blk.1.ffn_down.weight" ? ML::GGUF::TensorType::Q6_K : ML::GGUF::TensorType::Q4_K
            tensor.type.should eq(expected_type)
            width, rows = tensor.dims[0].to_i32, tensor.dims[1].to_i32
            q6 = tensor.type.q6_k?
            buffers = [] of ML::MetalBuffer
            begin
              data = layout == :padded ? qdecode_edges(n, width) : Array(Float32).new(QPREFIX + n * width) { |i| ((i * 73 + i // 19) % 1021 - 510).to_f32 / 511 }
              qpanel_lanes!(data, width) if tall
              buffers << ML::MetalBuffer.from_array(data)
              input = qrows(buffers.first, n, width, width)
              pitch = layout == :padded ? rows + 11 : (rows == 1024 ? 5120 : rows)
              size = 2 * prefix + n * pitch
              2.times { buffers << ML::MetalBuffer.from_array(Array(Float32).new(size, QGUARD)) }
              actual, expected = {1, 2}.map { |i| qrows(buffers[i], n, rows, pitch, prefix) }
              scratch = qtile_scratch(buffers, width, rows) if n >= 768
              cmd = ML::Metal::CommandBuffer.new
              enc = ML::Metal::ComputeEncoder.new(cmd)
              begin
                op = ML::Dory2::Metal::Ops.new(enc, weights, tile_scratch: scratch)
                op.project(name, input, actual)
                if tall
                  stem = q6 ? "q6_k" : "q4_k"
                  suffix = !q6 && width == 12288 ? "_down" : ""
                  qcheck_tile(op, n, "dory2_#{stem}_mm_64x128#{suffix}_tiled", rows // 64)
                elsif n.in?(1152, 1216)
                  fallback = q6 ? "q6_k_mm_64x64_tiled" : (width == 12288 ? "q4_k_mm_64x64_down" : "q4_k_mm_64x64")
                  op.encoder.dory2_spec_pipeline_name.should eq("dory2_#{fallback}")
                end
                if n == 1
                  ML::Dory2::Metal::Ops.new(enc, weights, strict_prefill: true).project(name, input, expected)
                else
                  qnarrow(op, name, input, expected)
                end
              ensure
                enc.end_encoding
              end
              cmd.commit_and_wait
              qcheck_workspace(scratch, q6 ? n % 64 == 0 : tall, q6: q6) if scratch
              reference = buffers[2].read(size)
              buffers[1].read(size).each_with_index do |v, i|
                if i < prefix || i >= size - prefix || (i - prefix) % pitch >= rows
                  v.should eq(QGUARD)
                elsif !v.finite? || v == QGUARD || v.unsafe_as(UInt32) != reference[i].unsafe_as(UInt32)
                  raise "#{name} mismatch n=#{n} layout=#{layout} offset=#{i}"
                end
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

    it "matches the strict loop adapter, including gated down and decode rows" do
      pending!("Set DORY2_GPU_TESTS=1 and DORY2_Q4_GGUF") unless ENV["DORY2_GPU_TESTS"]? == "1" && ENV["DORY2_Q4_GGUF"]?
      lease = ML::Metal::ProcessLease.acquire
      begin
        weights = ML::Dory2::Metal::Weights.new(ENV["DORY2_Q4_GGUF"])
        begin
          {"blk.14.", "blk.36."}.each do |prefix|
            {"loop_adapter_down.weight", "loop_adapter_up.weight"}.each do |suffix|
              weights.inspector.tensor(prefix + suffix).type.q4_k?.should be_true
            end
            # Exercise fused single-token, strict fallback and multirow decode fallback.
            [{1, false}, {1, true}, {8, false}, {8, true}].each do |n, strict_mode|
              buffers = [] of ML::MetalBuffer
              begin
                xsize = 2 * QPREFIX + n * 3072
                dsize = 2 * QPREFIX + n * 256
                gsize = 2 * QPREFIX + 256
                xseed = Array(Float32).new(xsize, QGUARD)
                (n * 3072).times do |i|
                  xseed[QPREFIX + i] = ((i * 73 + i // 19) % 1021 - 510).to_f32 / 511
                end
                gseed = Array(Float32).new(gsize, QGUARD)
                256.times { |i| gseed[QPREFIX + i] = ((i * 43) % 257 - 128).to_f32 / 64 }
                2.times { buffers << ML::MetalBuffer.from_array(xseed) }
                2.times { buffers << ML::MetalBuffer.from_array(Array(Float32).new(dsize, QGUARD)) }
                2.times { buffers << ML::MetalBuffer.from_array(Array(Float32).new(xsize, QGUARD)) }
                buffers << ML::MetalBuffer.from_array(gseed)
                x = qrows(buffers[0], n, 3072, 3072)
                xref = qrows(buffers[1], n, 3072, 3072)
                down = qrows(buffers[2], n, 256, 256)
                dref = qrows(buffers[3], n, 256, 256)
                delta = qrows(buffers[4], n, 3072, 3072)
                delta_ref = qrows(buffers[5], n, 3072, 3072)
                gate = qrows(buffers[6], 1, 256, 256).storage
                cmd = ML::Metal::CommandBuffer.new
                enc = ML::Metal::ComputeEncoder.new(cmd)
                begin
                  op = ML::Dory2::Metal::Ops.new(enc, weights, strict_prefill: strict_mode, decode_rows: true)
                  strict = ML::Dory2::Metal::Ops.new(enc, weights, strict_prefill: true)
                  if n == 1 && !strict_mode
                    overlap = QR.new(x.storage.slice(0, n * 256), n, 256, 256)
                    expect_raises(ArgumentError) { op.adapter(prefix, x, overlap, gate, delta) }
                    expect_raises(ArgumentError) { op.adapter(prefix, x, down, gate.slice(0, 255), delta) }
                  end
                  op.adapter(prefix, x, down, gate, delta)
                  strict.project(prefix + "loop_adapter_down.weight", xref, dref)
                  strict.map("dory2_mul", dref, gate)
                  strict.project(prefix + "loop_adapter_up.weight", dref, delta_ref)
                  strict.map("dory2_add", xref, delta_ref)
                ensure
                  enc.end_encoding
                end
                cmd.commit_and_wait
                [{0, 1, xsize, "x"}, {2, 3, dsize, "gated down"}].each do |a, r, size, label|
                  actual = buffers[a].read(size)
                  reference = buffers[r].read(size)
                  actual.each_with_index do |v, i|
                    if i < QPREFIX || i >= size - QPREFIX
                      raise "#{prefix} #{label} guard #{i}" unless v == QGUARD && reference[i] == QGUARD
                    elsif !v.finite? || v == QGUARD || v.unsafe_as(UInt32) != reference[i].unsafe_as(UInt32)
                      raise "#{prefix} #{label} mismatch n=#{n} strict=#{strict_mode} offset=#{i}"
                    end
                  end
                end
                # Only the fast path leaves the entire delta buffer untouched.
                if n == 1 && !strict_mode
                  buffers[4].read(xsize).all? { |v| v == QGUARD }.should be_true
                else
                  buffers[4].read(xsize).should eq(buffers[5].read(xsize))
                end
                {4, 5}.each do |i|
                  values = buffers[i].read(xsize)
                  (values.first(QPREFIX) + values.last(QPREFIX)).all? { |v| v == QGUARD }.should be_true
                end
                buffers[6].read(gsize).should eq(gseed)
              ensure
                buffers.each(&.release)
              end
            end
          end
        ensure
          weights.close
        end
      ensure
        lease.close
      end
    end

    it "adds gated Q6_K FFN down directly to hidden with the strict result" do
      pending!("Set DORY2_GPU_TESTS=1 and DORY2_Q4_GGUF") unless ENV["DORY2_GPU_TESTS"]? == "1" && ENV["DORY2_Q4_GGUF"]?
      lease = ML::Metal::ProcessLease.acquire
      begin
        weights = ML::Dory2::Metal::Weights.new(ENV["DORY2_Q4_GGUF"])
        buffers = [] of ML::MetalBuffer
        begin
          name = "blk.1.ffn_down.weight"
          size = 3072 + 2 * QPREFIX
          x = Array(Float32).new(12288 + QPREFIX) { |i| ((i * 73 + i // 19) % 1021 - 510).to_f32 / 511 }
          buffers << ML::MetalBuffer.from_array(x)
          input = qrows(buffers.first, 1, 12288, 12288)
          seed = Array(Float32).new(size, QGUARD)
          3072.times { |i| seed[QPREFIX + i] = ((i * 37) % 503 - 251).to_f32 / 173 }
          actual, expected, delta = {1, 2, 3}.map do |_|
            buffers << ML::MetalBuffer.from_array(seed)
            qrows(buffers.last, 1, 3072, 3072)
          end
          scale = Array(Float32).new(size) { |i| ((i * 43) % 257 - 128).to_f32 / 64 }
          buffers << ML::MetalBuffer.from_array(scale)
          gate = qrows(buffers.last, 1, 3072, 3072).storage
          cmd = ML::Metal::CommandBuffer.new
          enc = ML::Metal::ComputeEncoder.new(cmd)
          begin
            op = ML::Dory2::Metal::Ops.new(enc, weights)
            strict = ML::Dory2::Metal::Ops.new(enc, weights, strict_prefill: true)
            strict.ffn_down_residual?(name, input, actual, gate).should be_false
            op.ffn_down_residual?("blk.36.ffn_down.weight", input, actual, gate).should be_false
            overlap = qrows(buffers.first, 1, 3072, 3072)
            expect_raises(ArgumentError) { op.ffn_down_residual?(name, input, overlap, gate) }
            expect_raises(ArgumentError) { op.ffn_down_residual?(name, input, actual, actual.storage) }
            expect_raises(ArgumentError) { op.ffn_down_residual?(name, input, actual, gate.slice(0, 3071)) }
            op.ffn_down_residual?(name, input, actual, gate).should be_true
            strict.project(name, input, delta)
            strict.map("dory2_residual", expected, delta, gate)
          ensure
            enc.end_encoding
          end
          cmd.commit_and_wait
          reference = buffers[2].read(size)
          buffers[1].read(size).each_with_index do |v, i|
            if i < QPREFIX || i >= size - QPREFIX
              v.should eq(QGUARD)
            elsif !v.finite? || v == QGUARD || v.unsafe_as(UInt32) != reference[i].unsafe_as(UInt32)
              raise "Gated FFN down mismatch offset=#{i}"
            end
          end
        ensure
          buffers.each(&.release)
          weights.close
        end
      ensure
        lease.close
      end
    end

    it "matches RMSNorm followed by per-channel modulation on every row" do
      pending!("Set DORY2_GPU_TESTS=1 and DORY2_Q4_GGUF") unless ENV["DORY2_GPU_TESTS"]? == "1" && ENV["DORY2_Q4_GGUF"]?
      lease = ML::Metal::ProcessLease.acquire
      begin
        weights = ML::Dory2::Metal::Weights.new(ENV["DORY2_Q4_GGUF"])
        begin
          name = "blk.14.attn_norm.weight"
          scale = weights.inspector.gguf.read_tensor_f32(weights.inspector.tensor(name))
          {1, 8, 65}.each do |n|
            buffers = [] of ML::MetalBuffer
            begin
              size = 2 * QPREFIX + n * 3072
              x = Array(Float32).new(size) { |i| ((i * 37 + i // 17) % 507 - 253).to_f32 / 257 }
              # A low-energy row makes a change to epsilon observable.
              3072.times { |i| x[QPREFIX + i] *= 0.001_f32 } if n > 1
              # In a verifier window, let the last of twelve loads per thread
              # dominate the final row. An omitted tail changes the full norm.
              if n == 8
                256.times { |i| x[QPREFIX + n * 3072 - 256 + i] *= 64.0_f32 }
              end
              buffers << ML::MetalBuffer.from_array(x)
              input = qrows(buffers[0], n, 3072, 3072)
              2.times { buffers << ML::MetalBuffer.from_array(Array(Float32).new(size, QGUARD)) }
              actual, expected = {1, 2}.map { |i| qrows(buffers[i], n, 3072, 3072) }
              coeff = {31, 53}.map { |k| Array(Float32).new(QPREFIX + 3072) { |i| ((i * k) % 211 - 105).to_f32 / 97 } }
              gamma, beta = coeff.map do |values|
                buffers << ML::MetalBuffer.from_array(values)
                qrows(buffers.last, 1, 3072, 3072).storage
              end
              # Compare both one-row specializations against the original
              # reduction, including the ordinary head's View overload.
              3.times { buffers << ML::MetalBuffer.from_array(Array(Float32).new(size, QGUARD)) } if n == 1
              cmd = ML::Metal::CommandBuffer.new
              enc = ML::Metal::ComputeEncoder.new(cmd)
              begin
                op = ML::Dory2::Metal::Ops.new(enc, weights)
                expect_raises(ArgumentError) { op.norm(input, name, actual, {gamma, beta.slice(0, 3071)}) }
                op.norm(input, name, actual, {gamma, beta})
                strict = ML::Dory2::Metal::Ops.new(enc, weights, strict_prefill: true)
                strict.norm(input, name, expected)
                op.map("dory2_modulate", expected, gamma, beta)
                if n == 1
                  plain, head, control = {5, 6, 7}.map { |i| qrows(buffers[i], 1, 3072, 3072) }
                  op.norm(input, name, plain)
                  op.norm(input[0], name, head[0])
                  strict.norm(input, name, control)
                end
              ensure
                enc.end_encoding
              end
              cmd.commit_and_wait
              if n == 1
                control = buffers[7].read(size).map(&.unsafe_as(UInt32))
                {5, 6}.each do |i|
                  values = buffers[i].read(size)
                  (values.first(QPREFIX) + values.last(QPREFIX)).all? { |v| v == QGUARD }.should be_true
                  values[QPREFIX, 3072].all? { |v| v.finite? && v != QGUARD }.should be_true
                  values.map(&.unsafe_as(UInt32)).should eq(control)
                end
              end
              reference = buffers[2].read(size)
              buffers[1].read(size).each_with_index do |value, i|
                if i < QPREFIX || i >= size - QPREFIX
                  value.should eq(QGUARD)
                elsif !value.finite? || value == QGUARD || value.unsafe_as(UInt32) != reference[i].unsafe_as(UInt32)
                  raise "Modulated RMSNorm mismatch n=#{n} offset=#{i}"
                end
              end
              # The Metal paths share their reduction. Check it independently.
              n.times do |row|
                start = QPREFIX + row * 3072
                sum = 3072.times.sum { |j| x[start + j].to_f64 ** 2 }
                inv = 1.0 / Math.sqrt(sum / 3072 + 1e-5)
                {0, 1, 1023, 2048, 3071}.each do |j|
                  norm = x[start + j] * inv * scale[j]
                  ref = norm * (1.0 + coeff[0][QPREFIX + j]) + coeff[1][QPREFIX + j]
                  qcompare(reference[start + j], ref, "RMSNorm #{row}/#{j}")
                end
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

    it "matches all six GDP projections across separate dispatches and tile widths" do
      pending!("Set DORY2_GPU_TESTS=1 and DORY2_Q4_GGUF") unless ENV["DORY2_GPU_TESTS"]? == "1" && ENV["DORY2_Q4_GGUF"]?
      lease = ML::Metal::ProcessLease.acquire
      begin
        weights = ML::Dory2::Metal::Weights.new(ENV["DORY2_Q4_GGUF"])
        begin
          {% if flag?(:dory2_gdp_plane) %}
            layers = weights.inspector.config.layout(2, ML::Dory2::CacheMode::PerLoop).layers.select(&.kind.gdp?)
            native = Bytes.new(9216 * 2520)
            checked = 0
            layers.map(&.physical).uniq.each do |id|
              name = "blk.#{id}.attn_v.weight"
              next unless weights.inspector.tensor(name).type.q6_k?
              raw = weights[name]
              packed = weights.gdp_decode_weight(name, prepare: false)
              packed.buffer.should_not eq(raw.buffer)
              packed.size.should eq(raw.size)
              (packed.offset % 128).should eq(0)
              data = Bytes.new(packed.buffer.contents.as(UInt8*) + packed.offset, packed.size.to_i)
              ML::Dory2::Metal::GDPPlane.unpack_q6_k_matrix!(data, 9216, native)
              original = Bytes.new(raw.buffer.contents.as(UInt8*) + raw.offset, raw.size.to_i)
              raise "Q6_K GDP plane mismatch for #{name}" unless native == original
              checked += 1
            end
            checked.should be > 0
          {% end %}
          {"blk.0.", "blk.7."}.each_with_index do |prefix, index|
            weights.inspector.tensor(prefix + "attn_v.weight").type.q6_k?.should eq(index == 0)
            ML::Dory2::Metal::Weights::GDP_INPUTS.each do |key|
              name = prefix + key + ".weight"
              tensor = weights.inspector.tensor(name)
              weights[name].size.should eq(tensor.data_bytes)
              {% if flag?(:dory2_wave_gdp) || flag?(:dory2_zip_gdp) || flag?(:dory2_short_gdp) || flag?(:dory2_direct_gdp) %}
                if tensor.type.q4_k?
                  weights.gdp_decode_weight(name, prepare: false).should eq(weights[name])
                end
              {% end %}
              decode = weights.gdp_decode_weight(name)
              if {{ flag?(:dory2_gdp_compact) }} && tensor.type.q4_k?
                decode.size.should eq(tensor.dims[1] * 1720)
                decode.buffer.should_not eq(weights[name].buffer)
              elsif {{ flag?(:dory2_wave_gdp) || flag?(:dory2_zip_gdp) || flag?(:dory2_short_gdp) || flag?(:dory2_direct_gdp) }} && tensor.type.q4_k?
                {% if flag?(:dory2_direct_gdp) %}
                  {% if flag?(:dory2_prefix_q4) %}
                    native = weights[name]
                    source = Bytes.new(native.buffer.contents.as(UInt8*) + native.offset, native.size.to_i, read_only: true)
                    decode.size.should eq(ML::Dory2::Metal::Q4Prefix.packed_bytes(source))
                  {% else %}
                    decode.size.should eq(tensor.dims[1] * ML::Dory2::Metal::Weights::DirectRow::ROW_BYTES)
                  {% end %}
                  decode.buffer.size.should eq(decode.size)
                  {% if flag?(:dory2_column_q4) %}
                    decode.size.should be < weights[name].size
                  {% end %}
                {% elsif flag?(:dory2_short_gdp) %}
                  decode.size.should eq(tensor.dims[1] * ML::Dory2::Metal::Q4Short::ROW_BYTES)
                  decode.buffer.size.should eq(decode.size)
                  decode.size.should be < weights[name].size
                {% else %}
                  decode.size.should eq(weights[name].size)
                {% end %}
                decode.buffer.should_not eq(weights[name].buffer)
                weights.gdp_decode_weight(name, prepare: false).should eq(decode)
                weights.gdp_decode_weight(name).should eq(decode)
              else
                {% if flag?(:dory2_gdp_slim) %}
                  if tensor.type.q6_k?
                    qcheck_gdp_slim(weights[name], decode)
                    next
                  end
                {% elsif flag?(:dory2_gdp_plane) %}
                  if tensor.type.q6_k?
                    decode.buffer.should_not eq(weights[name].buffer)
                    decode.size.should eq(weights[name].size)
                    next
                  end
                {% end %}
                decode.should eq(weights[name])
              end
            end
            panel_probe = 2 * 64 + 3
            counts = [1, 7, 13, 33, 63, 64, 65, 128, panel_probe, 256]
            counts.concat(index == 0 ? [768, 769] : [960, 1024, 1025, 1088])
            # The verifier uses row-wise GEMV even for multi-token inputs.
            # Check the pitch of V and all five Q4_K suffixes independently.
            cases = counts.map { |n| {n, false, false} }
            # Exercise both K halves and the padded alpha/beta outputs
            # with full 128-token groups and with an odd count of 64s.
            cases << {1152, false, true} << {1216, false, true}
            cases.concat((1..8).map { |n| {n, true, false} })
            cases << {8, true, true}
            cases << {4, true, true} if index == 0
            cases.each do |n, verify, edges|
              buffers = [] of ML::MetalBuffer
              begin
                x = if edges && n == 4
                      q6_byte_lanes
                    elsif edges
                      qdecode_edges(n)
                    else
                      Array(Float32).new(QPREFIX + n * 3072) { |i| (i % 103 - 51).to_f32 / 63 }
                    end
                qpanel_lanes!(x, 3072) if n == 1152
                buffers << ML::MetalBuffer.from_array(x)
                input = qrows(buffers.first, n, 3072, 3072)
                # Both 96 and 288 round up to separate 64-row tiles.
                padded = 14336 + 128 + 320
                rows = index == 0 ? 9216 : (n == 1088 ? padded - 64 : padded)
                scratch = qtile_scratch(buffers, 3072, rows) if n >= 768
                first_output = buffers.size
                cmd = ML::Metal::CommandBuffer.new
                enc = ML::Metal::ComputeEncoder.new(cmd)
                begin
                  op = ML::Dory2::Metal::Ops.new(enc, weights, tile_scratch: scratch, decode_rows: verify)
                  2.times do |mode|
                    mixed, z, alpha, beta = {11264, 3072, 96, 288}.map do |width|
                      buffer = ML::MetalBuffer.from_array(Array(Float32).new(n * width + 2 * QPREFIX, QGUARD))
                      buffers << buffer
                      qrows(buffer, n, width, width)
                    end
                    if mode == 0
                      op.gdp_projections(prefix, input, mixed, z, alpha, beta)
                      dtype = index == 0 ? "q6_k" : "q4_k"
                      if n == 1 || verify
                        pipeline = "dory2_gdp_#{dtype}_decode"
                        {% if flag?(:dory2_gdp_slim) %}
                          v_name = prefix + "attn_v.weight"
                          pipeline += "_slim" if index == 0 && weights.gdp_decode_weight(v_name) != weights[v_name]
                        {% elsif flag?(:dory2_gdp_plane) %}
                          pipeline += "_plane" if index == 0
                        {% end %}
                        op.encoder.dory2_spec_pipeline_name.should eq(pipeline)
                        # Q6_K V has three rows per SIMD. All other matrices
                        # use the configured Q4_K rows per SIMD.
                        simd_tiles = if index == 0
                                       9216 // 3 + (1536 + 512 + 3072 + 96 + 288) // QGDP_ROWS
                                     else
                                       14720 // QGDP_ROWS
                                     end
                        simds = index == 0 && {{ flag?(:dory2_gdp_weave_pair) }} ? 4 : QGDP_SIMDS
                        op.encoder.dory2_spec_groups.should eq({n, simd_tiles // simds, 1})
                        op.encoder.dory2_spec_threads.should eq({32 * simds, 1, 1})
                      end
                      qcheck_tile(op, n, "dory2_gdp_#{dtype}_mm_64x128_tiled", 231)
                    elsif n == 64 || n == 128 || n == panel_probe
                      # Check full tiles and a partial final tile against narrow tiles.
                      0.step(to: n - 1, by: 16) do |first|
                        count = Math.min(16, n - first)
                        window = {input, mixed, z, alpha, beta}.map do |r|
                          qwindow(r, first, count)
                        end
                        op.gdp_projections(prefix, *window)
                      end
                    else
                      # Decode controls keep the original scalar masks.
                      control = ML::Dory2::Metal::Ops.new(enc, weights, strict_prefill: n == 1 || verify)
                      control.project(prefix + "attn_v.weight", input, mixed.slice(0, 9216))
                      control.project(prefix + "attn_k.weight", input, mixed.slice(9216, 1536))
                      control.project(prefix + "attn_q.weight", input, mixed.slice(10752, 512))
                      control.project(prefix + "attn_gate.weight", input, z)
                      control.project(prefix + "ssm_alpha.weight", input, alpha)
                      control.project(prefix + "ssm_beta.weight", input, beta)
                    end
                  end
                ensure
                  enc.end_encoding
                end
                cmd.commit_and_wait
                if scratch
                  used = index == 0 ? n.in?(768, 1152, 1216) : n.in?(1024, 1152, 1216)
                  qcheck_workspace(scratch, used, q6: index == 0)
                end
                {11264, 3072, 96, 288}.each_with_index do |width, i|
                  size = n * width + 2 * QPREFIX
                  actual = buffers[first_output + i].read(size)
                  reference = buffers[first_output + 4 + i].read(size)
                  actual.each_with_index do |value, j|
                    if j < QPREFIX || j >= size - QPREFIX
                      value.should eq(QGUARD)
                    elsif !value.finite? || value == QGUARD || value.unsafe_as(UInt32) != reference[j].unsafe_as(UInt32)
                      raise "#{prefix} GDP mismatch n=#{n} verify=#{verify} edges=#{edges} output=#{i} offset=#{j}"
                    end
                  end
                end
              ensure
                buffers.each(&.release)
              end
            end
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
