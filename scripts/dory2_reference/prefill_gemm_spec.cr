require "spec"
require "./prefill_gemm"

private alias Gemm = Dory2Reference::PrefillGemm

describe Gemm do
  it "counts both FFN directions at PP2048 using the dispatched grid" do
    up = Gemm.flops("dory2_q4_k_mm_64x128_relu2_tiled", {192, 16, 1}, {512, 1, 1})
    up.should eq(2_i64 * 2048 * 3072 * 12288)
    Gemm.flops("dory2_q4_k_mm_64x128_relu2_tiled_k8", {192, 16, 1}, {512, 1, 1}).should eq(up)
    %w(dory2_q4_k_mm_64x128_down_tiled dory2_q6_k_mm_64x128_tiled).each do |name|
      Gemm.flops(name, {48, 16, 1}, {512, 1, 1}).should eq(up)
    end
    Gemm.flops("dory2_q4_k_mm_64x128_tiled", {48, 2, 1}, {512, 1, 1}).should eq(2_i64 * 3072 * 3072 * 256)
  end

  it "includes both padded GDP half tiles in executed matrix work" do
    %w(dory2_gdp_q4_k_mm_64x128_tiled dory2_gdp_q6_k_mm_64x128_tiled).each do |name|
      Gemm.flops(name, {231, 16, 1}, {512, 1, 1}).should eq(2_i64 * 14784 * 2048 * 3072)
    end
  end

  it "excludes unrecognized pipelines and refuses incompatible launches" do
    %w(dory2_q4_k_mm_64x128_tiled_stage dory2_q6_k_mm_32x128_tiled_sg8 dory2_q4_k_mm_64x64_tiled).each do |name|
      Gemm.flops(name, {1, 1, 1}, {256, 1, 1}).should be_nil
    end
    name = "dory2_gdp_q4_k_mm_64x128_tiled"
    expect_raises(ArgumentError) { Gemm.flops(name, {231, 16, 1}, {256, 1, 1}) }
    expect_raises(ArgumentError) { Gemm.flops(name, {231, 0, 1}, {512, 1, 1}) }
    expect_raises(ArgumentError) { Gemm.flops(name, {231, 16, 2}, {512, 1, 1}) }
  end

  it "converts operations to TFLOP/s using calibrated, positive time" do
    Gemm.tflops(50_000_000_000_i64, 2_000_000_u64, 2.5).should eq(10.0)
    expect_raises(ArgumentError) { Gemm.tflops(100_i64, 0_u64, 1.0) }
    expect_raises(ArgumentError) { Gemm.tflops(100_i64, 1_u64, Float64::NAN) }
  end
end
