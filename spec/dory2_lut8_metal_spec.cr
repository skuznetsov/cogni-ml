require "spec"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  require "../src/ml/models/dory2/metal/ops"
  require "../src/ml/metal/process_lease"
  require "../src/ml/formats/gguf/dequant"

  struct ML::Metal::ComputeEncoder
    def dory2_lut8_spec_pipeline_name : String
      @pipeline.not_nil!.name
    end
  end

  private alias LutRows = ML::Dory2::Metal::Rows
  private LUT_GUARD  = -12345.25_f32
  private LUT_PREFIX =            16
  private LUT_BYTES  =    20_055_040

  # Three distinct sparse vectors exercise both nibbles in all 96 groups.
  private def lut_input(pattern : Int32) : Array(Float32)
    x = Array(Float32).new(3072, 0.0_f32)
    96.times do |g|
      a = (g * 13 + pattern * 7) % 32
      b = (a + 11) % 32
      x[g * 32 + a] = ((g * 17 + pattern * 3) % 29 + 1).to_f32 / 64
      x[g * 32 + b] = -((g * 11 + pattern * 5) % 23 + 1).to_f32 / 64
    end
    x
  end

  # Decode the physical sidecar independently of the GPU's packed dot product.
  private def lut_reference(data : Bytes, table : Array(Float32), entries : Array({Int32, Float32}), row : Int32) : Float64
    codes_start = 1024 + 12288 * 12 * 8
    sum = 0.0_f64
    entries.each do |k, value|
      block = row * 12 + k // 256
      group = (k % 256) // 32
      selector = data[1024 + block * 8 + group].to_i32
      packed = data[codes_start + block * 128 + (group // 2) * 32 + k % 32]
      code = group.even? ? packed & 15_u8 : packed >> 4
      w = table[selector * 2].to_f64 * code.to_f64 - table[selector * 2 + 1].to_f64
      sum += w * value.to_f64
    end
    sum > 0 ? sum * sum : 0.0_f64
  end

  describe "Dory2 opt-in LUT8 Metal FFN" do
    it "decodes selected matrices consistently in single, prefill and verifier rows" do
      pending!("Set DORY2_GPU_TESTS=1, DORY2_Q4_GGUF and DORY2_LUT8_PATH") unless ENV["DORY2_GPU_TESTS"]? == "1" && ENV["DORY2_Q4_GGUF"]? && ENV["DORY2_LUT8_PATH"]?
      lease = ML::Metal::ProcessLease.acquire
      begin
        weights = ML::Dory2::Metal::Weights.new(ENV["DORY2_Q4_GGUF"], lut8_path: ENV["DORY2_LUT8_PATH"])
        begin
          names = (0...52).map { |i| "blk.#{i}.ffn_up.weight" }.select { |name| !!weights.lut8?(name) }
          names.empty?.should be_false
          # Check the complete native down payload independently of both
          # Metal quantized matmul and the optional sparse repack.
          base = ENV["DORY2_Q4_GGUF"]
          digest = File.open(base) { |f| Digest::SHA256.hexdigest(f).hexbytes }
          File.open(ENV["DORY2_LUT8_PATH"]) do |file|
            ML::Dory2::LUT8Bundle.read_pairs(file, digest, (0...52).to_a) do |id, _, patch|
              name = "blk.#{id}.ffn_down.weight"
              tensor = weights.inspector.tensor(name)
              expected = Bytes.new(tensor.data_bytes.to_i)
              File.open(base) do |f|
                f.seek(weights.inspector.gguf.data_offset + tensor.offset.to_i64)
                f.read_fully(expected)
              end
              patch.try(&.apply(expected))
              view = weights[name]
              view.size.should eq(expected.size)
              actual = Bytes.new(view.buffer.contents.as(UInt8*) + view.offset, expected.size)
              (actual == expected).should be_true
            end
          end
          names.each do |name|
            packed = weights.lut8?(name).not_nil!
            copy = ML::MetalBuffer.new(LUT_BYTES.to_i64)
            buffers = [] of ML::MetalBuffer
            begin
              ML::Metal::Dispatch.execute_blit do |blit|
                blit.copy_buffer(packed.buffer, packed.offset.to_i32, copy, 0, LUT_BYTES)
              end
              data = Bytes.new(copy.contents.as(UInt8*), LUT_BYTES)
              table = Array(Float32).new(512) do |i|
                ML::GGUF::Dequant.fp16_to_f32(IO::ByteFormat::LittleEndian.decode(UInt16, data[i * 2, 2]))
              end
              vectors = Array.new(3) { |p| lut_input(p) }
              entries = vectors.map do |v|
                v.each_with_index.compact_map { |value, k| value == 0 ? nil : {k, value} }.to_a
              end
              single = [] of Array(Float32)
              # Different flags exercise strict verification and the normal decode path.
              [{1, false, false}, {1, false, false}, {1, false, false},
               {3, false, false}, {65, false, false}, {3, true, false}, {3, false, true},
               {65, true, false}, {65, false, true}].each_with_index do |(n, strict, verify), test|
                input_values = Array(Float32).new(LUT_PREFIX + n * 3072 + LUT_PREFIX, LUT_GUARD)
                n.times do |t|
                  pattern = test < 3 ? test : t % 3
                  vectors[pattern].each_with_index { |v, k| input_values[LUT_PREFIX + t * 3072 + k] = v }
                end
                input_buffer = ML::MetalBuffer.from_array(input_values)
                buffers << input_buffer
                size = LUT_PREFIX * 2 + n * 12288
                out_buffer = ML::MetalBuffer.from_array(Array(Float32).new(size, LUT_GUARD))
                buffers << out_buffer
                input = LutRows.new(ML::Dory2::View.new(input_buffer, LUT_PREFIX.to_i64 * 4, n.to_i64 * 3072 * 4), n, 3072, 3072)
                output = LutRows.new(ML::Dory2::View.new(out_buffer, LUT_PREFIX.to_i64 * 4, n.to_i64 * 12288 * 4), n, 12288, 12288)
                cmd = ML::Metal::CommandBuffer.new
                enc = ML::Metal::ComputeEncoder.new(cmd)
                begin
                  op = ML::Dory2::Metal::Ops.new(enc, weights, strict_prefill: strict, decode_rows: verify)
                  op.ffn_up(name, input, output)
                  tiled = n >= 64 && !strict && !verify
                  expected_pipeline = tiled ? "dory2_lut8_mm_64x64_relu2" : "dory2_lut8_up_relu2"
                  op.encoder.dory2_lut8_spec_pipeline_name.should eq(expected_pipeline)
                ensure
                  enc.end_encoding
                end
                cmd.commit_and_wait
                result = out_buffer.read(size)
                result.first(LUT_PREFIX).all? { |v| v == LUT_GUARD }.should be_true
                result.last(LUT_PREFIX).all? { |v| v == LUT_GUARD }.should be_true
                if test < 3
                  values = result[LUT_PREFIX, 12288]
                  single << values
                  # Check every output row against a separately reconstructed dot.
                  values.each_with_index do |v, row|
                    expected = lut_reference(data, table, entries[test], row)
                    unless v.finite? && v >= 0 && (v.to_f64 - expected).abs <= 0.00005 * Math.max(1.0, expected)
                      raise "LUT8 CPU mismatch #{name} pattern=#{test} row=#{row}: #{v} vs #{expected}"
                    end
                  end
                  values.any? { |v| v > 0 }.should be_true
                  values.any?(&.zero?).should be_true
                else
                  n.times do |t|
                    ref = single[t % 3]
                    12288.times do |row|
                      v = result[LUT_PREFIX + t * 12288 + row]
                      # Matrix multiplication changes the FP32 reduction order.
                      # Strict and verifier paths must retain the decode bits.
                      matches = if n >= 64 && !strict && !verify
                                  v.finite? && (v.to_f64 - ref[row].to_f64).abs <= 0.0002 * Math.max(1.0, ref[row].to_f64.abs)
                                else
                                  v.unsafe_as(UInt32) == ref[row].unsafe_as(UInt32)
                                end
                      raise "LUT8 token mismatch #{name} n=#{n} token=#{t} row=#{row}" unless matches
                    end
                  end
                end
                input_buffer.release
                out_buffer.release
                buffers.clear
              end
            ensure
              buffers.each(&.release)
              copy.release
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
