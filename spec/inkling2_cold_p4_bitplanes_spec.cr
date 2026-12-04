require "./spec_helper"

{% if flag?(:darwin) && !flag?(:cpu_only) %}
  private BITPLANE_SPEC_SOURCE = {{ read_file("src/ml/metal/kernels/inkling2/inkling2_cold_p4_bitplanes.metal") }}
  private BITPLANE_ATTENTION_SPEC_SOURCE = {{ read_file("src/ml/metal/kernels/inkling2/inkling2_resident_attention.metal") }}
  private BITPLANE_SELECTOR_SPEC_SOURCE = BITPLANE_ATTENTION_SPEC_SOURCE + "\n" + {{ read_file("src/ml/metal/kernels/inkling2/inkling2_cold_p4_progressive.metal") }}
  private BITPLANE_SPEC_ROWS = 35
  private BITPLANE_SPEC_HEADS = 8
  private BITPLANE_SPEC_WORDS_PER_HEAD = 18
  private BITPLANE_SPEC_TILE_ROWS = 16
  private BITPLANE_SPEC_TILE_WORDS = 2_304

  private def bitplane_spec_source_word(row : Int32, head : Int32, word : Int32) : UInt32
    case word
    when 0
      0x3e800000_u32 ^ (row.to_u32 << 10) ^ head.to_u32
    when 1
      0x3f000000_u32 ^ (row.to_u32 << 9) ^ (head.to_u32 << 1)
    else
      packed = 0_u32
      8.times do |nibble|
        code = ((row * 5 + head * 3 + (word - 2) * 8 + nibble * 7) % 16).to_u32
        packed |= code << (4 * nibble)
      end
      packed
    end
  end

  private def bitplane_spec_initial_words : Array(UInt32)
    cold_words = BITPLANE_SPEC_ROWS * BITPLANE_SPEC_HEADS * BITPLANE_SPEC_WORDS_PER_HEAD
    words = Array(UInt32).new(cold_words + 2, 0_u32)
    words[0] = 0x71c0ffee_u32
    BITPLANE_SPEC_ROWS.times do |row|
      BITPLANE_SPEC_HEADS.times do |head|
        BITPLANE_SPEC_WORDS_PER_HEAD.times do |word|
          index = 1 + (row * BITPLANE_SPEC_HEADS + head) * BITPLANE_SPEC_WORDS_PER_HEAD + word
          words[index] = bitplane_spec_source_word(row, head, word)
        end
      end
    end
    words[-1] = 0xd15ea5ed_u32
    words
  end

  private def bitplane_spec_forward_words(original : Array(UInt32)) : Array(UInt32)
    expected = original.dup
    complete_rows = BITPLANE_SPEC_ROWS // BITPLANE_SPEC_TILE_ROWS * BITPLANE_SPEC_TILE_ROWS
    (0...complete_rows).step(BITPLANE_SPEC_TILE_ROWS) do |tile_row|
      tile = tile_row // BITPLANE_SPEC_TILE_ROWS
      BITPLANE_SPEC_HEADS.times do |head|
        BITPLANE_SPEC_TILE_ROWS.times do |row_in_tile|
          row = tile_row + row_in_tile
          source = 1 + (row * BITPLANE_SPEC_HEADS + head) * BITPLANE_SPEC_WORDS_PER_HEAD
          tile_base = 1 + tile * BITPLANE_SPEC_TILE_WORDS
          affine = tile_base + 2_048 + (head * BITPLANE_SPEC_TILE_ROWS + row_in_tile) * 2
          expected[affine] = original[source]
          expected[affine + 1] = original[source + 1]

          4.times do |plane|
            4.times do |group|
              packed_bits = 0_u32
              32.times do |bit|
                channel = group * 32 + bit
                source_word = original[source + 2 + channel // 8]
                code = (source_word >> (4 * (channel % 8))) & 15_u32
                packed_bits |= ((code >> plane) & 1_u32) << bit
              end
              destination = tile_base + plane * 512 + head * 64 + row_in_tile * 4 + group
              expected[destination] = packed_bits
            end
          end
        end
      end
    end
    expected
  end

  private def bitplane_spec_u32_buffer(values : Array(UInt32)) : ML::MetalBuffer
    buffer = ML::MetalBuffer.new(values.size.to_i64 * sizeof(UInt32))
    buffer.write_bytes(values.to_unsafe.as(UInt8*), values.size * sizeof(UInt32))
    buffer
  end

  private def bitplane_spec_u16_buffer(values : Array(UInt16)) : ML::MetalBuffer
    buffer = ML::MetalBuffer.new(values.size.to_i64 * sizeof(UInt16))
    buffer.write_bytes(values.to_unsafe.as(UInt8*), values.size * sizeof(UInt16))
    buffer
  end

  describe "Inkling 2 cold P4 bitplane transpose" do
    it "matches the complete-tile bitplane layout and reverses it byte-for-byte" do
      pending!("Metal unavailable") unless ML::Metal::Device.init!

      original = bitplane_spec_initial_words
      expected_forward = bitplane_spec_forward_words(original)
      buffer = ML::MetalBuffer.new(original.size.to_i64 * sizeof(UInt32))
      buffer.write_bytes(original.to_unsafe.as(UInt8*), original.size * sizeof(UInt32))
      pipeline = ML::Metal::PipelineCache.get_or_compile(
        "inkling2_cold_p4_transpose_k", BITPLANE_SPEC_SOURCE)
      begin
        # Shader Validation reports the instrumented allocation at twice the source size.
        {9_216_i64, 18_432_i64}.should contain(pipeline.static_threadgroup_memory_length)
        [0_u32, 1_u32].each do |inverse|
          command = ML::Metal::CommandBuffer.new
          encoder = ML::Metal::ComputeEncoder.new(command)
          begin
            encoder.set_pipeline(pipeline)
            encoder.set_buffer(buffer, 0, ML::Metal::BufferAccess::ReadWrite,
              offset: sizeof(UInt32).to_i64)
            encoder.set_value(inverse, 1)
            encoder.dispatch_threadgroups({2, 1, 1}, {128, 1, 1})
          ensure
            encoder.end_encoding
          end
          command.commit_and_wait

          actual = Slice.new(buffer.contents.as(UInt32*), original.size).to_a
          if inverse == 0_u32
            actual.should eq(expected_forward)
          else
            actual.should eq(original)
          end
        end
      ensure
        buffer.release
      end
    end

    it "compiles a distinct GQA3 bitplane reader and preserves the affine reader symbol" do
      pending!("Metal unavailable") unless ML::Metal::Device.init!

      legacy = ML::Metal::PipelineCache.get_or_compile(
        "inkling2_resident_attention_split_qk8_cold_p4_affine_gqa3_unsplit",
        BITPLANE_ATTENTION_SPEC_SOURCE)
      bitplane = ML::Metal::PipelineCache.get_or_compile(
        "inkling2_resident_attention_split_qk8_cold_p4_bitplane", BITPLANE_ATTENTION_SPEC_SOURCE)
      legacy.thread_execution_width.should eq(32)
      bitplane.thread_execution_width.should eq(32)
    end

    it "ranks the sign plane independently of identical magnitude bits" do
      pending!("Metal unavailable") unless ML::Metal::Device.init!

      page_rows = 64
      cold_rows = 2 * page_rows
      words_per_row = BITPLANE_SPEC_HEADS * BITPLANE_SPEC_WORDS_PER_HEAD
      keys = bitplane_spec_u32_buffer(Array(UInt32).new(cold_rows * words_per_row) do |index|
        case index % BITPLANE_SPEC_WORDS_PER_HEAD
        when 0 then 0_u32
        when 1 then 1_f32.unsafe_as(UInt32)
        else        index // words_per_row < page_rows ? 0x33333333_u32 : 0xbbbbbbbb_u32
        end
      end)
      # A single nonzero lookup group distinguishes all-positive from
      # all-negative codes. Their other three bit planes are identical.
      lut = ML::MetalBuffer.from_array(Array(Float32).new(BITPLANE_SPEC_HEADS * 513 * 4) do |index|
        case index % (513 * 4) // 4
        when 0  then 1_f32
        when 15 then -1_f32
        else         0_f32
        end
      end)
      stats = ML::MetalBuffer.new(BITPLANE_SPEC_HEADS * 2 * 8 * sizeof(Float32).to_i64)

      begin
        transform = ML::Metal::PipelineCache.get_or_compile("inkling2_cold_p4_transpose_k", BITPLANE_SPEC_SOURCE)
        ML::Metal::Dispatch.execute(transform) do |encoder|
          encoder.set_buffer(keys, 0, ML::Metal::BufferAccess::ReadWrite)
          encoder.set_value(0_u32, 1)
          encoder.dispatch_threadgroups({cold_rows // BITPLANE_SPEC_TILE_ROWS, 1, 1}, {128, 1, 1})
        end
        coarse = ML::Metal::PipelineCache.get_or_compile("p4_coarse_stats", BITPLANE_SELECTOR_SPEC_SOURCE)
        ML::Metal::Dispatch.execute(coarse) do |encoder|
          encoder.set_buffer(keys, 0)
          encoder.set_buffer(lut, 1)
          encoder.set_buffer(stats, 2, ML::Metal::BufferAccess::Write)
          encoder.set_value(cold_rows.to_u32, 3)
          encoder.dispatch_threadgroups({1, 1, BITPLANE_SPEC_HEADS}, {128, 1, 1})
        end

        scores = stats.contents.as(Float32*)
        BITPLANE_SPEC_HEADS.times do |head|
          3.times do |query_head|
            index = head * 16 + query_head
            scores[index].should be_close(0.7978846_f32, 1e-6_f32)
            scores[index + 8].should be_close(-0.7978846_f32, 1e-6_f32)
            scores[index + 4].should eq(64_f32)
            scores[index + 12].should eq(64_f32)
          end
        end
      ensure
        {keys, lut, stats}.each(&.release)
      end
    end

    it "keeps GQA3 attention partials bit-identical across cold layout and a batched hot suffix" do
      pending!("Metal unavailable") unless ML::Metal::Device.init!

      rows = 2
      cold_rows = 35
      n_head = 24
      n_head_kv = 8
      kv_width = n_head_kv * 128
      partial_count = rows * n_head * 130
      original_words = bitplane_spec_initial_words[1, cold_rows * n_head_kv * BITPLANE_SPEC_WORDS_PER_HEAD]
      # The helper-generated source has guard canaries; the device cache starts
      # at its first packed row, so give the dense kernels a guard-free copy.
      original_keys = bitplane_spec_u32_buffer(original_words)
      bitplane_keys = bitplane_spec_u32_buffer(original_words)
      values = bitplane_spec_u32_buffer(original_words.dup)
      k_tile = bitplane_spec_u16_buffer(Array(UInt16).new(rows * kv_width) do |index|
        (0x3400 + index % 113 * 0x10).to_u16
      end)
      v_tile = bitplane_spec_u16_buffer(Array(UInt16).new(rows * kv_width) do |index|
        (0x3200 + index % 97 * 0x10).to_u16
      end)
      q = ML::MetalBuffer.from_array(Array(Float32).new(rows * n_head * 128) do |index|
        ((index * 13) % 31 - 15).to_f32 * 0.03125_f32
      end)
      q_relative = ML::MetalBuffer.from_array(Array(Float32).new(rows * n_head * 16) do |index|
        ((index * 7) % 19 - 9).to_f32 * 0.015625_f32
      end)
      gate = ML::MetalBuffer.from_array(Array(Float32).new(rows * n_head * 128, 0.0_f32))
      sink = ML::MetalBuffer.from_array(Array(Float32).new(rows * n_head) do |index|
        ((index * 5) % 13 - 6).to_f32 * 0.0078125_f32
      end)
      relative_bias = ML::MetalBuffer.from_array(Array(Float32).new(16 * 16) do |index|
        ((index * 3) % 17 - 8).to_f32 * 0.01_f32
      end)
      transformer = ML::Metal::PipelineCache.get_or_compile(
        "inkling2_cold_p4_transpose_k", BITPLANE_SPEC_SOURCE)
      attention_source = BITPLANE_ATTENTION_SPEC_SOURCE
      attention_names = {
        "inkling2_resident_attention_split_qk8_cold_p4_affine_gqa3_unsplit",
        "inkling2_resident_attention_split_qk8_cold_p4_bitplane",
      }
      attention_outputs = attention_names.map do |name|
        ML::Metal::PipelineCache.get_or_compile(name, attention_source)
      end
      expected = [] of Array(UInt32)

      begin
        command = ML::Metal::CommandBuffer.new
        encoder = ML::Metal::ComputeEncoder.new(command)
        begin
          encoder.set_pipeline(transformer)
          encoder.set_buffer(bitplane_keys, 0, ML::Metal::BufferAccess::ReadWrite)
          encoder.set_value(0_u32, 1)
          encoder.dispatch_threadgroups({cold_rows // BITPLANE_SPEC_TILE_ROWS, 1, 1}, {128, 1, 1})
        ensure
          encoder.end_encoding
        end
        command.commit_and_wait

        attention_names.each_with_index do |name, index|
          output = ML::MetalBuffer.new(partial_count.to_i64 * sizeof(Float32))
          begin
            command = ML::Metal::CommandBuffer.new
            encoder = ML::Metal::ComputeEncoder.new(command)
            begin
              encoder.set_pipeline(attention_outputs[index])
              {q, k_tile, v_tile, q_relative, gate, sink, relative_bias, index == 0 ? original_keys : bitplane_keys,
               values, output}.each_with_index do |buffer, slot|
                access = slot == 9 ? ML::Metal::BufferAccess::Write : ML::Metal::BufferAccess::Read
                encoder.set_buffer(buffer, slot.to_i32, access)
              end
              encoder.set_value(cold_rows.to_u32, 10)
              encoder.set_value(rows.to_u32, 11)
              encoder.set_value(cold_rows.to_u32, 12)
              encoder.set_value(kv_width.to_u32, 13)
              encoder.set_value(n_head.to_u32, 14)
              encoder.set_value(n_head_kv.to_u32, 15)
              encoder.set_value(128_u32, 16)
              encoder.set_value(16_u32, 17)
              encoder.set_value(16_u32, 18)
              encoder.set_value(1_024_u32, 19)
              encoder.set_value(0_u32, 20)
              encoder.set_value(1_u32, 21)
              encoder.set_value(0_u32, 22)
              encoder.set_threadgroup_memory(448, 0)
              encoder.dispatch({256, rows, n_head_kv}, {256, 1, 1})
            ensure
              encoder.end_encoding
            end
            command.commit_and_wait
            actual = Slice.new(output.contents.as(Float32*), partial_count).to_a.map(&.unsafe_as(UInt32))
            expected << actual
          ensure
            output.release
          end
        end

        expected[1].should eq(expected[0])
      ensure
        {original_keys, bitplane_keys, values, k_tile, v_tile, q, q_relative, gate, sink, relative_bias}.each(&.release)
      end
    end
  end
{% end %}
