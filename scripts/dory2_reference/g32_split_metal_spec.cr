require "spec"
require "./g32_split"
require "./g32_compact"
require "./g32_direct"
require "./g32_dense"
require "./g32_prime"
require "./g32_stripe"
require "./g32_palette"
require "./g32_transition"
require "./g32_six_mask"
require "./g32_six_direct"
require "./g32_sources"
require "../../src/ml/metal/dispatch"
require "../../src/ml/metal/process_lease"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  private alias G32Sources = Dory2Reference::G32::Sources
  private SIX_SLIM_ENABLED = {{ flag?(:dory2_six_slim) }}
  private SIX_FOLD_ENABLED = {{ flag?(:dory2_six_fold) }}
  private SIX_MASK_ENABLED = {{ flag?(:dory2_six_mask) }}
  private SIX_DIRECT_ENABLED = {{ flag?(:dory2_six_direct) }}
  private SIX_ROW_BYTES = if SIX_DIRECT_ENABLED
    Dory2Reference::G32::SixDirect::ROW_BYTES
  elsif SIX_MASK_ENABLED
    Dory2Reference::G32::SixMask::ROW_BYTES
  elsif SIX_FOLD_ENABLED
    Dory2Reference::G32::Transition::ROW_BYTES
  elsif SIX_SLIM_ENABLED
    Dory2Reference::G32::Compact::ROW_BYTES
  else
    Dory2Reference::G32::Stripe::ROW_BYTES
  end
  # Always retain a Six Stripe reference, including in Six Mask builds.
  private SIX_STRIPE = "#define DORY2_G32_SIX 1\n" + G32Sources::STRIPE
  private G32_POSITIVE = StaticArray[
    0x3da18fb8_u32, 0x3e747262_u32, 0x3ecf6cea_u32, 0x3f158a3a_u32,
    0x3f491a06_u32, 0x3f8408fb_u32, 0x3fb45dcf_u32, 0x4007469a_u32,
  ]

  # The first 98 rows cover every stream boundary. A permutation scatters each
  # row's linear groups through the native blocks. Both inputs share weights.
  private def g32_fixture(rows = 98)
    random = Random.new(523_u64)
    x = Array(Float32).new(3072) { random.rand(-255..255) / 256_f32 }
    raw = Bytes.new(rows * 1728, 0_u8)
    dots = Array(Float64).new(rows, 0.0)
    rows.times do |r|
      96.times do |id|
        block = id // 8
        g = id % 8
        pos = r * 1728 + block * 144
        # Row 81 has 15 leading Gaussian groups, exercising the maximum hot
        # lag of 15. Rows 80 and 97 cover the cold boundary and a mixed tail.
        gaussian = if r == 97
                     id < 15 || id == 95
                   elsif r == 81
                     id < 15
                   else
                     (37 * id + 13) % 96 >= r % 97
                   end
        # Exercise low scale codes in already-linear blocks without changing
        # the fixture's stream boundaries.
        untagged_low = (r.in?(95, 96) && block == 0) || (r == 97 && block == 2)
        raise "Untagged fixture changed stream boundary" if untagged_low && gaussian
        # d = 2^-9 or 2^-10, dmin = 2^-10, mn = 3.
        raw[pos + 1] |= block.even? ? 0x18_u8 : 0x14_u8
        raw[pos + 1] |= 0x80_u8 if gaussian
        raw[pos + 3] = 0x14_u8
        sc = untagged_low ? (g.even? ? 1_u8 : 7_u8) : (gaussian ? 1_u8 : 8_u8)
        if g < 4
          raw[pos + 4 + g] = sc
          raw[pos + 8 + g] = 3_u8
        else
          raw[pos + 8 + g] = sc | 0x30_u8
        end
        d = block.even? ? 1.0 / 512 : 1.0 / 1024
        32.times do |j|
          code = random.rand(16)
          raw[pos + 16 + (g // 2) * 32 + j] |= (code << ((g % 2) * 4)).to_u8
          w = if gaussian
                center = G32_POSITIVE[code < 8 ? code : 15 - code].unsafe_as(Float32)
                d * 67 * (code < 8 ? center : -center)
              else
                d * sc * code - 3.0 / 1024
              end
          dots[r] += x[32 * id + j] * w
        end
      end
    end
    packed = Bytes.new(rows * Dory2Reference::G32::Split::ROW_BYTES)
    Dory2Reference::G32::Split.pack!(raw, packed)
    rows.times do |r|
      start = r * Dory2Reference::G32::Split::ROW_BYTES
      count = (packed[start + 145].to_i >> 4) | (packed[start + 147].to_i & 240)
      count.should eq(r == 97 ? 80 : r % 97)
      (packed[start + 48 + 64].to_i - 64).should eq(15) if r == 81
    end
    {raw, x + x.map { |v| -v }, dots}
  end

  describe "G32 regrouped Metal FFN up" do
    [{"u16", G32Sources::U16}, {"shift", G32Sources::SHIFT}, {"mantissa", G32Sources::MANTISSA}, {"dense", G32Sources::DENSE}, {"routes", G32Sources::ROUTES}].each do |layout, decoder|
      it "decodes all 256 packed bytes at every position as exact Gaussian and linear FP32 values in #{layout}" do
        pending!("Set DORY2_GPU_TESTS=1 to run the G32 Metal test") unless ENV["DORY2_GPU_TESTS"]? == "1"
        lease = ML::Metal::ProcessLease.acquire
        buffers = [] of ML::MetalBuffer
        begin
          pending!("Metal device unavailable") unless ML::Metal::Device.init!
          name = "dory2_g32_#{layout}_test"
          source = decoder + <<-METAL

            kernel void #{name}(device const uint2* in [[buffer(0)]],
                                           device float4* out [[buffer(1)]],
                                           uint i [[thread_position_in_grid]]) {
                float4 lo0, lo1, hi0, hi1;
                dory2_g32_table_decode(in[i], lo0, lo1, hi0, hi1);
                out[8*i] = lo0;
                out[8*i+1] = lo1;
                out[8*i+2] = hi0;
                out[8*i+3] = hi1;
                dory2_g32_linear_word(in[i].x, lo0, hi0);
                dory2_g32_linear_word(in[i].y, lo1, hi1);
                out[8*i+4] = lo0;
                out[8*i+5] = lo1;
                out[8*i+6] = hi0;
                out[8*i+7] = hi1;
            }
            METAL
          input = ML::MetalBuffer.new(256_i64 * 8)
          buffers << input
          packed = Bytes.new(input.contents.as(UInt8*), 256 * 8)
          # Each column is a permutation. Distinct neighbours expose swizzles.
          256.times do |i|
            8.times { |j| packed[8 * i + j] = ((i * (2 * j + 1) + 37 * j) & 255).to_u8 }
          end
          output = ML::MetalBuffer.from_array(Array.new(256 * 32, Float32::NAN))
          buffers << output
          pipeline = ML::Metal::PipelineCache.get_or_compile(name, source)
          command = ML::Metal::CommandBuffer.new
          encoder = ML::Metal::ComputeEncoder.new(command)
          begin
            encoder.set_pipeline(pipeline)
            encoder.set_buffer(input, 0)
            encoder.set_buffer(output, 1, ML::Metal::BufferAccess::Write)
            encoder.dispatch_threadgroups({8, 1, 1}, {32, 1, 1})
          ensure
            encoder.end_encoding
          end
          command.commit_and_wait
          output.read(256 * 32).each_with_index do |value, i|
            byte = packed[(i // 32) * 8 + i % 8]
            code = (i % 16 < 8 ? byte & 15 : byte >> 4).to_i
            bits = if i % 32 >= 16
                     code.to_f32.unsafe_as(UInt32)
                   else
                     code < 8 ? G32_POSITIVE[code] : G32_POSITIVE[15 - code] | 0x80000000_u32
                   end
            value.unsafe_as(UInt32).should eq(bits)
          end
        ensure
          buffers.reverse_each &.release
          lease.close
        end
      end
    end

    it "preserves every finite half bit pattern in both scale positions at counts 80 and 95" do
      pending!("Set DORY2_GPU_TESTS=1 to run the G32 Metal test") unless ENV["DORY2_GPU_TESTS"]? == "1"
      lease = ML::Metal::ProcessLease.acquire
      output = nil.as(ML::MetalBuffer?)
      begin
        pending!("Metal device unavailable") unless ML::Metal::Device.init!
        source = G32Sources::PAIRED + <<-METAL

          kernel void dory2_g32_paired_scale_test(device float4* out [[buffer(0)]],
                                                  uint i [[thread_position_in_grid]]) {
              // A normal partner keeps the fast branch reachable. Bit 15
              // belongs to the tag in the low half and the sign in the high half.
              if ((i & 0x7c00u) == 0x7c00u) return;
              const float2 a = dory2_g32_paired_scales(0xb4000000u | i, 80u);
              const float2 b = dory2_g32_paired_scales((i << 16u) | 0xb800u, 95u);
              out[i] = float4(a, b);
          }
          METAL
        output = ML::MetalBuffer.from_array(Array.new(65536 * 4, Float32::NAN))
        pipeline = ML::Metal::PipelineCache.get_or_compile("dory2_g32_paired_scale_test", source)
        command = ML::Metal::CommandBuffer.new
        encoder = ML::Metal::ComputeEncoder.new(command)
        begin
          encoder.set_pipeline(pipeline)
          encoder.set_buffer(output, 0, ML::Metal::BufferAccess::Write)
          encoder.dispatch_threadgroups({2048, 1, 1}, {32, 1, 1})
        ensure
          encoder.end_encoding
        end
        command.commit_and_wait
        values = output.read(65536 * 4)
        65536.times do |bits|
          exponent = (bits >> 10) & 31
          next if exponent == 31
          fraction = bits & 1023
          magnitude = if exponent == 0
                        fraction / 16777216_f32
                      else
                        ((1024 + fraction) * (2.0 ** (exponent - 25))).to_f32
                      end
          signed = bits.bit(15) == 1 ? -magnitude : magnitude
          values[4 * bits].unsafe_as(UInt32).should eq(magnitude.unsafe_as(UInt32))
          values[4 * bits + 1].should eq(-0.25_f32)
          values[4 * bits + 2].should eq(0.5_f32)
          values[4 * bits + 3].unsafe_as(UInt32).should eq(signed.unsafe_as(UInt32))
        end
      ensure
        output.try &.release
        lease.close
      end
    end

    it "recovers raw group IDs and descriptors across masks and stream boundaries" do
      pending!("Set DORY2_GPU_TESTS=1 to run the G32 Metal test") unless ENV["DORY2_GPU_TESTS"]? == "1"
      lease = ML::Metal::ProcessLease.acquire
      buffers = [] of ML::MetalBuffer
      begin
        pending!("Metal device unavailable") unless ML::Metal::Device.init!
        # Cover every block mask with different neighbours, an untagged
        # low-scale row, every linear count, and edge distributions.
        rows = 418
        edge_counts = StaticArray[0, 1, 15, 16, 79, 80, 81, 96]
        raw = Bytes.new(rows * 1728, 0_u8)
        rows.times do |r|
          12.times do |block|
            pos = r * 1728 + block * 144
            tagged = r != 256 && (r < 386 || ((r * 7 + block * 11) & 3) != 0)
            raw[pos + 1] = tagged ? 0x98_u8 : 0x18_u8
            raw[pos + 3] = 0x14_u8
            mask = if r < 256
                     (r + 73 * block) & 255
                   elsif r == 256
                     255
                   elsif r < 354
                     # Row 257+n has exactly n linear groups.
                     m = 0
                     8.times { |g| m |= 1 << g if block * 8 + g >= r - 257 }
                     m
                   elsif r < 386
                     count = edge_counts[(r - 354) // 4]
                     pattern = (r - 354) % 4
                     m = 0
                     8.times do |g|
                       id = block * 8 + g
                       gaussian = case pattern
                                  when 0 then id >= count
                                  when 1 then id < 96 - count
                                  when 2 then (37 * id + 13) % 96 >= count
                                  else        (17 * id + 29) % 96 >= count
                                  end
                       m |= 1 << g if gaussian
                     end
                     m
                   else
                     (r * 53 + 73 * block) & 255
                   end
            sc = Array(Int32).new(8) do |g|
              mask.bit(g) == 1 ? (r + block + g) & 7 : 8 + (r * 17 + block * 11 + g * 7) % 56
            end
            mn = Array(Int32).new(8) { |g| (r * 29 + block * 17 + g * 13) & 63 }
            # Encode the native Q4_K scale table, including all six bits.
            4.times do |i|
              raw[pos + 4 + i] = (sc[i] | ((sc[i + 4] >> 4) << 6)).to_u8
              raw[pos + 8 + i] = (mn[i] | ((mn[i + 4] >> 4) << 6)).to_u8
              raw[pos + 12 + i] = ((sc[i + 4] & 15) | ((mn[i + 4] & 15) << 4)).to_u8
            end
          end
        end
        split = Bytes.new(rows * Dory2Reference::G32::Split::ROW_BYTES)
        Dory2Reference::G32::Split.pack!(raw, split)
        expected = Array(UInt32).new(rows * 97, 0_u32)
        rows.times do |r|
          base = r * Dory2Reference::G32::Split::ROW_BYTES
          count = (split[base + 145].to_i >> 4) | (split[base + 147].to_i & 240)
          count.should eq(r - 257) if r >= 257 && r < 354
          count.should eq(edge_counts[(r - 354) // 4]) if r >= 354 && r < 386
          # With 15 leading Gaussian groups, the first 80 linear entries
          # have the maximum hot-path native-ID lag of 15.
          (split[base + 48 + 64].to_i - 64).should eq(15) if r == 379
          expected[97 * r] = count.to_u32
          96.times do |g|
            id = split[base + 48 + g].to_u32
            desc = split[base + 144 + g * 2].to_u32 | ((split[base + 145 + g * 2].to_u32 & 15) << 8)
            expected[97 * r + 1 + g] = (id << 12) | desc
          end
        end
        [
          {"dense", G32Sources::DENSE, Dory2Reference::G32::Dense::ROW_BYTES},
          {"fold", G32Sources::FOLD, Dory2Reference::G32::Dense::ROW_BYTES},
          {"prime", G32Sources::PRIME, Dory2Reference::G32::Prime::STORAGE_PER_ROW},
          {"routes", G32Sources::ROUTES, Dory2Reference::G32::Dense::ROW_BYTES},
          {"stripe", G32Sources::STRIPE, Dory2Reference::G32::Stripe::ROW_BYTES},
          {"six_direct", G32Sources::SIX_DIRECT, Dory2Reference::G32::SixDirect::ROW_BYTES},
          {"six_mask", G32Sources::SIX_MASK, Dory2Reference::G32::SixMask::ROW_BYTES},
          {"transition", G32Sources::TRANSITION, Dory2Reference::G32::Transition::ROW_BYTES},
          {"six_fold", G32Sources::SIX_FOLD, Dory2Reference::G32::Transition::ROW_BYTES},
        ].each do |layout, body, stride|
          size = rows * stride
          weights = ML::MetalBuffer.new(size.to_i64)
          buffers << weights
          packed_weights = Bytes.new(weights.contents.as(UInt8*), size)
          if layout == "prime"
            Dory2Reference::G32::Prime.pack!(raw, packed_weights)
          elsif layout == "stripe"
            Dory2Reference::G32::Stripe.pack!(raw, packed_weights)
          elsif layout == "six_direct"
            Dory2Reference::G32::SixDirect.pack!(raw, packed_weights)
          elsif layout == "six_mask"
            Dory2Reference::G32::SixMask.pack!(raw, packed_weights)
          elsif layout.in?("transition", "six_fold")
            Dory2Reference::G32::Transition.pack!(raw, packed_weights)
          else
            Dory2Reference::G32::Dense.pack!(raw, packed_weights)
          end
          output = ML::MetalBuffer.from_array(Array.new(rows * 97, Float32::NAN))
          buffers << output
          name = "dory2_g32_#{layout}_scatter_test"
          source = body + <<-METAL

            kernel void #{name}(
              device const uchar* weights [[buffer(0)]],
              device uint* out [[buffer(1)]],
              uint row [[threadgroup_position_in_grid]],
              uint grid [[threadgroups_per_grid]],
              ushort lane [[thread_index_in_simdgroup]]) {
            #ifdef DORY2_G32_SIX_DIRECT
              device const uchar* packed = weights + row * 1840u;
              const uint count = dory2_g32_six_direct_record(packed, uint(lane) >> 1u).w >> 24u;
            #elif defined(DORY2_G32_SIX_MASK)
              device const uchar* packed = weights + row * 1792u;
              const uint count = (dory2_g32_stripe_record(packed, 0u, uint(lane)).w >> 18u) & 127u;
            #elif defined(DORY2_G32_TRANSITION)
              device const uchar* packed = weights + row * 1784u;
            #ifdef DORY2_G32_SIX_FOLD
              const uint count = dory2_g32_stripe_record(packed, uint(lane) >> 1u, uint(lane)).w >> 18u;
            #else
              const uint count = uint(packed[245u]);
            #endif
            #elif defined(DORY2_G32_STRIPE)
              device const uchar* packed = weights + row * 1840u;
              const uint count = dory2_g32_stripe_record(packed, 0u, uint(lane)).w >> 18u;
            #else
              device const uchar* packed = weights + row * 1728u;
            #ifdef DORY2_G32_ROUTES
              const Dory2G32IDs ids = dory2_g32_dense_routes(packed, lane);
              const uint count = ids.linear_count;
            #else
              threadgroup uint entries[96];
              for (uint i = lane; i < 96u; i += 32u) entries[i] = 0xffffffffu;
              simdgroup_barrier(mem_flags::mem_threadgroup);
            #ifdef DORY2_G32_PRIME
              const uint offsets = dory2_g32_prime_offsets(weights, grid, row);
            #else
              const uint offsets = 0u;
            #endif
              const uint count = dory2_g32_dense_scatter(packed, entries, lane, offsets);
              simdgroup_barrier(mem_flags::mem_threadgroup);
            #endif
            #endif
              if (lane == 0u) out[row * 97u] = count;
              // 37 is coprime to 96. Request all three planes at once.
              for (uint i = lane; i < 96u; i += 32u) {
                  const uint group = (37u * i + 11u) % 96u;
              #ifdef DORY2_G32_STRIPE
                #ifdef DORY2_G32_SIX_DIRECT
                  const Dory2G32IDs ids = dory2_g32_six_direct_record(packed, group & 15u);
                #else
                  const Dory2G32IDs ids = dory2_g32_stripe_record(packed, group & 15u, uint(lane));
                #endif
                  const uint2 entry = dory2_g32_entry(packed, ids, group);
                  out[row * 97u + 1u + group] = (entry.y << 12u) | entry.x;
              #elif defined(DORY2_G32_ROUTES)
                  out[row * 97u + 1u + group] = dory2_g32_route_entry(ids, group);
              #else
                  out[row * 97u + 1u + group] = entries[group];
              #endif
              }
          }
          METAL
          pipeline = ML::Metal::PipelineCache.get_or_compile(name, source)
          pipeline.thread_execution_width.should eq(32)
          command = ML::Metal::CommandBuffer.new
          encoder = ML::Metal::ComputeEncoder.new(command)
          begin
            encoder.set_pipeline(pipeline)
            encoder.set_buffer(weights, 0)
            encoder.set_buffer(output, 1, ML::Metal::BufferAccess::Write)
            encoder.dispatch_threadgroups({rows, 1, 1}, {32, 1, 1})
          ensure
            encoder.end_encoding
          end
          command.commit_and_wait
          words = Slice.new(output.contents.as(UInt32*), rows * 97)
          words.each_with_index do |word, i|
            raise "#{layout} scatter row #{i // 97}, entry #{i % 97}: #{word} != #{expected[i]}" unless word == expected[i]
          end
        end
      ensure
        buffers.reverse_each &.release
        lease.close
      end
    end

    it "preserves each FP32 lane before reduction and squared ReLU" do
      pending!("Set DORY2_GPU_TESTS=1 to run the G32 Metal test") unless ENV["DORY2_GPU_TESTS"]? == "1"
      lease = ML::Metal::ProcessLease.acquire
      buffers = [] of ML::MetalBuffer
      begin
        pending!("Metal device unavailable") unless ML::Metal::Device.init!
        raw, inputs, dots = g32_fixture
        rows = dots.size
        input = ML::MetalBuffer.from_array(inputs)
        buffers << input
        reference = nil.as(Array(Float32)?)
        layouts = [
          {"paired", Dory2Reference::G32::Compact::ROW_BYTES, G32Sources::PAIRED},
          {"wide", Dory2Reference::G32::Split::ROW_BYTES, G32Sources::WIDE},
          {"stream", Dory2Reference::G32::Split::ROW_BYTES, G32Sources::STREAM},
          {"shift", Dory2Reference::G32::Split::ROW_BYTES, G32Sources::SHIFT},
          {"mantissa", Dory2Reference::G32::Split::ROW_BYTES, G32Sources::MANTISSA},
          {"stripe", Dory2Reference::G32::Stripe::ROW_BYTES, G32Sources::STRIPE},
          {"six_stripe", Dory2Reference::G32::Stripe::ROW_BYTES, SIX_STRIPE},
          {"six_direct", Dory2Reference::G32::SixDirect::ROW_BYTES, G32Sources::SIX_DIRECT},
          {"six_mask", Dory2Reference::G32::SixMask::ROW_BYTES, G32Sources::SIX_MASK},
          {"six", SIX_ROW_BYTES, G32Sources::SIX},
          {"transition", Dory2Reference::G32::Transition::ROW_BYTES, G32Sources::TRANSITION},
          {"dense", Dory2Reference::G32::Dense::ROW_BYTES, G32Sources::DENSE},
          {"fold", Dory2Reference::G32::Dense::ROW_BYTES, G32Sources::FOLD},
          {"prime", Dory2Reference::G32::Dense::ROW_BYTES, G32Sources::PRIME},
          {"routes", Dory2Reference::G32::Dense::ROW_BYTES, G32Sources::ROUTES},
          {"direct", Dory2Reference::G32::Direct::ROW_BYTES, G32Sources::DIRECT},
        ]
        layouts.each do |layout, stride, body|
          size = rows * (layout == "prime" ? Dory2Reference::G32::Prime::STORAGE_PER_ROW : stride)
          weights = ML::MetalBuffer.new(size.to_i64)
          buffers << weights
          packed = Bytes.new(weights.contents.as(UInt8*), size)
          if layout == "direct"
            Dory2Reference::G32::Direct.pack!(raw, packed)
          elsif layout == "six_direct" || (layout == "six" && SIX_DIRECT_ENABLED)
            Dory2Reference::G32::SixDirect.pack!(raw, packed)
          elsif layout == "six_mask" || (layout == "six" && SIX_MASK_ENABLED)
            Dory2Reference::G32::SixMask.pack!(raw, packed)
          elsif layout == "six" && SIX_FOLD_ENABLED
            Dory2Reference::G32::Transition.pack!(raw, packed)
          elsif layout == "six" && SIX_SLIM_ENABLED
            Dory2Reference::G32::Compact.pack!(raw, packed)
          elsif layout.in?("stripe", "six", "six_stripe")
            Dory2Reference::G32::Stripe.pack!(raw, packed)
          elsif layout == "transition"
            Dory2Reference::G32::Transition.pack!(raw, packed)
          elsif layout == "prime"
            Dory2Reference::G32::Prime.pack!(raw, packed)
          elsif layout.in?("dense", "fold", "routes")
            Dory2Reference::G32::Dense.pack!(raw, packed)
          elsif layout.in?("wide", "stream", "shift", "mantissa")
            Dory2Reference::G32::Split.pack!(raw, packed)
          else
            Dory2Reference::G32::Compact.pack!(raw, packed)
          end
          # Compare the general two-stream loop to the specialized tail. A
          # sum over lanes or the activation could hide a routing mistake.
          name = "dory2_g32_#{layout}_lane_test"
          source = body + <<-METAL

            kernel void #{name}(
                device const uchar* weights [[buffer(0)]],
                device const float* input [[buffer(1)]],
                device float2* out [[buffer(2)]],
                uint2 group [[threadgroup_position_in_grid]],
                uint2 grid [[threadgroups_per_grid]],
                ushort lane [[thread_index_in_simdgroup]]) {
                device const uchar* row = weights + group.x * #{stride}u;
                device const float* x = input + group.y * 3072u;
            #ifdef DORY2_G32_DIRECT
                const Dory2G32IDs ids = dory2_g32_direct_ids(row);
                const uint count = ids.linear_count;
            #elif defined(DORY2_G32_SIX_DIRECT)
                const Dory2G32IDs ids = dory2_g32_six_direct_record(row, uint(lane) >> 1u);
                const uint count = ids.w >> 24u;
            #elif defined(DORY2_G32_SIX_MASK)
                const Dory2G32IDs ids = dory2_g32_stripe_record(row, uint(lane) >> 1u, uint(lane));
                const uint count = (ids.w >> 18u) & 127u;
            #elif defined(DORY2_G32_TRANSITION)
                const Dory2G32IDs ids = dory2_g32_stripe_record(row, uint(lane) >> 1u, uint(lane));
                const uint count = uint(row[245u]);
            #elif defined(DORY2_G32_STRIPE)
                const Dory2G32IDs ids = dory2_g32_stripe_record(row, uint(lane) >> 1u, uint(lane));
                const uint count = ids.w >> 18u;
            #elif defined(DORY2_G32_WIDE)
                const uint count = (uint(row[145]) >> 4u) | (uint(row[147]) & 240u);
                Dory2G32IDs ids = row + 48u;
            #elif defined(DORY2_G32_ROUTES)
                const Dory2G32IDs ids = dory2_g32_dense_routes(row, lane);
                const uint count = ids.linear_count;
            #elif defined(DORY2_G32_DENSE)
                threadgroup uint ids[96];
            #ifdef DORY2_G32_PRIME
                const uint offsets = dory2_g32_prime_offsets(weights, grid.x, group.x);
            #else
                const uint offsets = 0u;
            #endif
                const uint count = dory2_g32_dense_scatter(row, ids, lane, offsets);
                simdgroup_barrier(mem_flags::mem_threadgroup);
            #else
                threadgroup uint ids[96];
                const uint count = row[60];
                dory2_g32_compact_scatter(row, ids, lane, count);
                simdgroup_barrier(mem_flags::mem_threadgroup);
            #endif
                const uint h = reinterpret_cast<device const uint*>(row)[min(uint(lane), 11u)];
                const float2 ref = float2(dory2_g32_half(ushort(h & 0x7fffu)), dory2_g32_half(ushort(h >> 16u)));
                const float2 scales = dory2_g32_paired_scales(h, count);
                const float a = dory2_g32_compact_lane(row, x, ids, lane, count, ref);
                const float b = dory2_g32_five_lane(row, x, ids, lane, count, scales);
                out[(2u * group.x + group.y) * 32u + lane] = float2(a, b);
            }
            METAL
          floats = rows * 2 * 32 * 2
          output = ML::MetalBuffer.from_array(Array.new(floats, Float32::NAN))
          buffers << output
          pipeline = ML::Metal::PipelineCache.get_or_compile(name, source)
          pipeline.thread_execution_width.should eq(32)
          command = ML::Metal::CommandBuffer.new
          encoder = ML::Metal::ComputeEncoder.new(command)
          begin
            encoder.set_pipeline(pipeline)
            encoder.set_buffer(weights, 0)
            encoder.set_buffer(input, 1)
            encoder.set_buffer(output, 2, ML::Metal::BufferAccess::Write)
            encoder.dispatch_threadgroups({rows, 2, 1}, {32, 1, 1})
          ensure
            encoder.end_encoding
          end
          command.commit_and_wait
          values = output.read(floats)
          (floats // 2).times do |i|
            values[2 * i].finite?.should be_true
            if expected = reference
              values[2 * i].unsafe_as(UInt32).should eq(expected[2 * i].unsafe_as(UInt32))
            end
            values[2 * i + 1].unsafe_as(UInt32).should eq(values[2 * i].unsafe_as(UInt32))
          end
          reference = values
        end
      ensure
        buffers.reverse_each &.release
        lease.close
      end
    end

    it "matches FP64 products at all 97 stream boundaries and preserves output guards" do
      pending!("Set DORY2_GPU_TESTS=1 to run the G32 Metal test") unless ENV["DORY2_GPU_TESTS"]? == "1"
      lease = ML::Metal::ProcessLease.acquire
      buffers = [] of ML::MetalBuffer
      begin
        pending!("Metal device unavailable") unless ML::Metal::Device.init!
        # Complete both two- and three-SIMD grids without dropping edge cases.
        raw, inputs, dots = g32_fixture(102)
        input = ML::MetalBuffer.from_array(inputs)
        buffers << input
        reference = nil.as(Array(Float32)?)
        layouts = [
          {"split", Dory2Reference::G32::Split::ROW_BYTES, G32Sources::SPLIT},
          {"compact", Dory2Reference::G32::Compact::ROW_BYTES, G32Sources::COMPACT},
          {"five", Dory2Reference::G32::Compact::ROW_BYTES, G32Sources::FIVE},
          {"table", Dory2Reference::G32::Compact::ROW_BYTES, G32Sources::TABLE},
          {"u16", Dory2Reference::G32::Compact::ROW_BYTES, G32Sources::U16},
          {"paired", Dory2Reference::G32::Compact::ROW_BYTES, G32Sources::PAIRED},
          {"wide", Dory2Reference::G32::Split::ROW_BYTES, G32Sources::WIDE},
          {"stream", Dory2Reference::G32::Split::ROW_BYTES, G32Sources::STREAM},
          {"shift", Dory2Reference::G32::Split::ROW_BYTES, G32Sources::SHIFT},
          {"mantissa", Dory2Reference::G32::Split::ROW_BYTES, G32Sources::MANTISSA},
          {"palette", Dory2Reference::G32::Palette::ROW_BYTES, G32Sources::PALETTE},
          {"stripe", Dory2Reference::G32::Stripe::ROW_BYTES, G32Sources::STRIPE},
          {"six_stripe", Dory2Reference::G32::Stripe::ROW_BYTES, SIX_STRIPE},
          {"six_direct", Dory2Reference::G32::SixDirect::ROW_BYTES, G32Sources::SIX_DIRECT},
          {"six_mask", Dory2Reference::G32::SixMask::ROW_BYTES, G32Sources::SIX_MASK},
          {"six", SIX_ROW_BYTES, G32Sources::SIX},
          {"transition", Dory2Reference::G32::Transition::ROW_BYTES, G32Sources::TRANSITION},
          {"dense", Dory2Reference::G32::Dense::ROW_BYTES, G32Sources::DENSE},
          {"fold", Dory2Reference::G32::Dense::ROW_BYTES, G32Sources::FOLD},
          {"prime", Dory2Reference::G32::Dense::ROW_BYTES, G32Sources::PRIME},
          {"routes", Dory2Reference::G32::Dense::ROW_BYTES, G32Sources::ROUTES},
          {"direct", Dory2Reference::G32::Direct::ROW_BYTES, G32Sources::DIRECT},
        ]
        layouts.each do |layout, stride, source|
          size = dots.size * (layout == "prime" ? Dory2Reference::G32::Prime::STORAGE_PER_ROW : stride)
          size += Dory2Reference::G32::Palette::TABLE_BYTES if layout == "palette"
          weights = ML::MetalBuffer.new(size.to_i64)
          buffers << weights
          view = Bytes.new(weights.contents.as(UInt8*), size)
          if layout == "direct"
            Dory2Reference::G32::Direct.pack!(raw, view)
          elsif layout == "palette"
            Dory2Reference::G32::Palette.pack?(raw, view).should be_true
          elsif layout == "six_direct" || (layout == "six" && SIX_DIRECT_ENABLED)
            Dory2Reference::G32::SixDirect.pack!(raw, view)
          elsif layout == "six_mask" || (layout == "six" && SIX_MASK_ENABLED)
            Dory2Reference::G32::SixMask.pack!(raw, view)
          elsif layout == "six" && SIX_FOLD_ENABLED
            Dory2Reference::G32::Transition.pack!(raw, view)
          elsif layout == "six" && SIX_SLIM_ENABLED
            Dory2Reference::G32::Compact.pack!(raw, view)
          elsif layout.in?("stripe", "six", "six_stripe")
            Dory2Reference::G32::Stripe.pack!(raw, view)
          elsif layout == "transition"
            Dory2Reference::G32::Transition.pack!(raw, view)
          elsif layout == "prime"
            Dory2Reference::G32::Prime.pack!(raw, view)
          elsif layout.in?("dense", "fold", "routes")
            Dory2Reference::G32::Dense.pack!(raw, view)
          elsif layout.in?("compact", "five", "table", "u16", "paired")
            Dory2Reference::G32::Compact.pack!(raw, view)
          else
            Dory2Reference::G32::Split.pack!(raw, view)
          end
          output = ML::MetalBuffer.from_array(Array.new(2 * 12288, -1_f32))
          buffers << output
          name = "dory2_g32_#{layout}_up"
          function_name = layout.in?("six_stripe", "six_mask", "six_direct") ? "dory2_g32_six_up" : name
          pipeline = ML::Metal::PipelineCache.get(name) do
            ML::Metal::ComputePipeline.new(name, source, function_name)
          end
          pipeline.thread_execution_width.should eq(32)
          threads = layout == "six" ? G32Sources::SIX_THREADS : 64
          pipeline.max_total_threads_per_threadgroup.should be >= threads
          (dots.size % (threads // 32)).should eq(0)
          command = ML::Metal::CommandBuffer.new
          encoder = ML::Metal::ComputeEncoder.new(command)
          begin
            encoder.set_pipeline(pipeline)
            encoder.set_buffer(weights, 0)
            encoder.set_buffer(input, 1)
            encoder.set_buffer(output, 2, ML::Metal::BufferAccess::Write)
            encoder.dispatch_threadgroups({2, dots.size // (threads // 32), 1}, {threads, 1, 1})
          ensure
            encoder.end_encoding
          end
          command.commit_and_wait
          actual = output.read(2 * 12288)
          if previous = reference
            actual_bytes = Slice.new(actual.to_unsafe, actual.size).to_unsafe_bytes
            previous_bytes = Slice.new(previous.to_unsafe, previous.size).to_unsafe_bytes
            (actual_bytes == previous_bytes).should be_true
          end
          reference = actual
          actual.each_with_index do |value, i|
            r = i % 12288
            if r >= dots.size
              value.should eq(-1_f32)
            else
              expected = Math.max(i < 12288 ? dots[r] : -dots[r], 0.0) ** 2
              value.should be_close(expected, 2e-5 * (1.0 + expected))
            end
          end
        end
      ensure
        buffers.reverse_each &.release
        lease.close
      end
    end

    it "addresses Prime sidecars at the dispatched row width" do
      pending!("Set DORY2_GPU_TESTS=1 to run the G32 Metal test") unless ENV["DORY2_GPU_TESTS"]? == "1"
      lease = ML::Metal::ProcessLease.acquire
      buffers = [] of ML::MetalBuffer
      begin
        pending!("Metal device unavailable") unless ML::Metal::Device.init!
        raw, inputs, dots = g32_fixture
        input = ML::MetalBuffer.from_array(inputs)
        buffers << input
        pipeline = ML::Metal::PipelineCache.get_or_compile("dory2_g32_prime_up", G32Sources::PRIME)
        pipeline.thread_execution_width.should eq(32)
        [{2, 1}, {6, 2}, {32, 1}, {98, 2}].each do |width, tokens|
          size = width * Dory2Reference::G32::Prime::STORAGE_PER_ROW
          weights = ML::MetalBuffer.new(size.to_i64)
          buffers << weights
          Dory2Reference::G32::Prime.pack!(raw[0, width * 1728], Bytes.new(weights.contents.as(UInt8*), size))
          output = ML::MetalBuffer.from_array(Array.new(2 * 12288 + 8, -1_f32))
          buffers << output
          command = ML::Metal::CommandBuffer.new
          encoder = ML::Metal::ComputeEncoder.new(command)
          begin
            encoder.set_pipeline(pipeline)
            encoder.set_buffer(weights, 0)
            encoder.set_buffer(input, 1)
            encoder.set_buffer(output, 2, ML::Metal::BufferAccess::Write)
            encoder.dispatch_threadgroups({tokens, width // 2, 1}, {64, 1, 1})
          ensure
            encoder.end_encoding
          end
          command.commit_and_wait
          output.read(2 * 12288 + 8).each_with_index do |value, i|
            token, row = i // 12288, i % 12288
            if token >= tokens || row >= width
              value.should eq(-1_f32)
            else
              expected = Math.max(token == 0 ? dots[row] : -dots[row], 0.0) ** 2
              value.should be_close(expected, 2e-5 * (1.0 + expected))
            end
          end
        end
      ensure
        buffers.reverse_each &.release
        lease.close
      end
    end
  end
{% end %}
