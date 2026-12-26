require "spec"
require "../scripts/dory2_reference/weight_calibration"

private alias WCal = Dory2Reference::WeightCalibration

describe WCal do
  it "charges the BF16 value and its position and removes the largest squared errors first" do
    values = Array.new(256, 0_f32)
    values[17] = 0.5_f32
    values[255] = 0.25_f32
    costs = WCal.curve(values, Array.new(256, 0_f32), 136)
    costs[0].bytes.should eq(136)
    costs[0].error.should eq(0.3125)
    costs[1].bytes.should eq(139)
    costs[1].error.should eq(0.0625)
    costs[2].bytes.should eq(142)
    costs[2].error.should eq(0)
    WCal.curve(values, values, 200)[3].bytes.should eq(209)
  end

  it "charges actual GGML block sizes and treats a relative L2 tolerance as a squared error budget" do
    values = Array.new(256, 1_f32)
    decoded = Array.new(256, 0_f32)
    WCal.curve(values, decoded, 144)[22].bytes.should eq(210)
    WCal.curve(values, decoded, 176)[11].bytes.should eq(209)
    expect_raises(ArgumentError) { WCal.curve(values, decoded, 0) }
    expect_raises(ArgumentError) { WCal.curve(values, decoded, 512) }
    pts = [WCal::Point.new(176, 121.0), WCal::Point.new(210, 100.0), WCal::Point.new(512, 0.0)]
    WCal.budget([pts], 100.0, 210_i64, 1.1).upper.should eq(176)
    WCal.budget([pts], 100.0, 210_i64).upper.should eq(210)
    expect_raises(ArgumentError) { WCal.budget([pts], 100.0, 210_i64, -1.0) }
  end

  it "uses the lower hull, including a dominated tier and a fractional last upgrade" do
    a = [{136, 13.0}, {139, 12.0}, {140, 5.0}, {143, 6.0}, {150, 0.0}]
    b = [{136, 6.0}, {142, 0.0}]
    curves = [a, b].map { |pts| pts.map { |p| WCal::Point.new(*p) } }
    # Spend four bytes in A, then half of the six-byte upgrade in B.
    result = WCal.budget(curves, 8.0, 279_i64)
    result.equal_bytes_error.should be_close(8.0, 1e-8)
    expect_raises(ArgumentError) { WCal.budget(curves, 8.0, 271_i64) }
    result.lower.should be_close(279.0, 1e-8)
    result.upper.should eq(282)
    result.error.should be_close(5.0, 1e-8)
    WCal.budget(curves, 19.0, 292_i64).upper.should eq(272)
    WCal.budget(curves, 0.0, 292_i64).upper.should eq(292)
  end

  it "brackets the exact discrete optimum on small enumerated problems" do
    rng = Random.new(456)
    30.times do
      curves = Array.new(3) do
        points = Array.new(5) { |i| WCal::Point.new(136 + i * 3, rng.rand(1..40).to_f64) }
        points + [WCal::Point.new(160, 0.0)]
      end
      limit = rng.rand(0..125).to_f64
      available = rng.rand(408..480).to_i64
      result = WCal.budget(curves, limit, available)
      best_error = Float64::INFINITY
      best = Int32::MAX
      curves[0].each do |a|
        curves[1].each do |b|
          curves[2].each do |c|
            bytes = a.bytes + b.bytes + c.bytes
            error = a.error + b.error + c.error
            best_error = Math.min(best_error, error) if bytes <= available
            best = Math.min(best, bytes) if error <= limit
          end
        end
      end
      result.equal_bytes_error.should be <= best_error + 1e-7
      result.lower.should be <= best + 1e-7
      result.upper.should be >= best
      result.error.should be <= limit + 1e-7
    end
  end

  it "agrees with explicit replacement on the actual Gaussian codec" do
    codec = ML::GGUF::QwenQBitGaussianCodec
    source = Array.new(256) { |i| ((37 * i) % 255 - 130).to_f32 / 64 }
    source[221] = 20_f32
    (4..6).each do |bits|
      encoded = codec.encode(source, 256, bits)
      decoded = codec.decode(encoded)
      costs = WCal.curve(source, decoded, encoded.payload.size)
      order = (0...256).to_a.sort_by { |i| -(decoded[i].to_f64 - source[i]).abs }
      [0, 1, 3, 24, costs.size - 1].each do |k|
        order.first(k).each { |i| decoded[i] = source[i] }
        residual = source.each_with_index.sum(0.0) { |x, i| (x.to_f64 - decoded[i]) ** 2 }
        costs[k].bytes.should eq(encoded.payload.size + 3 * k)
        costs[k].error.should be_close(residual, 1e-10)
      end
    end
  end

  it "handles exact constant blocks and rejects malformed inputs" do
    a = Array.new(256, 1.25_f32)
    WCal.block(a).first.error.should eq(0)
    expect_raises(ArgumentError) { WCal.block(a[1..]) }
    a[0] = Float32::NAN
    expect_raises(ArgumentError) { WCal.block(a) }
    expect_raises(ArgumentError) { WCal.budget([] of Array(WCal::Point), 1.0, 144_i64) }
  end
end
