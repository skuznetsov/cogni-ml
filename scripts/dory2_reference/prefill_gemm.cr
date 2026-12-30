# Count FP32 matrix operations executed by the direct 64x128 kernels.
# Every SIMD column reaches the final K panel, even when GDP masks the
# output store. This excludes packing, unpacking, activation and epilogue
# work. The resulting rate is not a hardware occupancy counter.
module Dory2Reference::PrefillGemm
  def self.flops(name : String, grid : {Int32, Int32, Int32}, threads : {Int32, Int32, Int32}) : Int64?
    width = case name.chomp("_k8")
            when "dory2_q4_k_mm_64x128_relu2_tiled", "dory2_q4_k_mm_64x128_tiled",
                 "dory2_gdp_q4_k_mm_64x128_tiled", "dory2_gdp_q6_k_mm_64x128_tiled"
              3072
            when "dory2_q4_k_mm_64x128_down_tiled", "dory2_q6_k_mm_64x128_tiled"
              12288
            else
              return
            end
    unless threads == {512, 1, 1} && grid[0] > 0 && grid[1] > 0 && grid[2] == 1
      raise ArgumentError.new("Unexpected direct GEMM geometry for #{name}")
    end
    2_i64 * 64 * 128 * width * grid[0] * grid[1]
  end

  def self.tflops(flops : Int64, ticks : UInt64, ns_per_tick : Float64) : Float64
    ns = ticks * ns_per_tick
    raise ArgumentError.new("Invalid GEMM sample") unless flops > 0 && ns.finite? && ns > 0
    flops / ns / 1000
  end
end
