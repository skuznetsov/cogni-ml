require "spec"

# Mirror the tile-index transformation in gdp_q4_decode.metal. Check the
# dispatch geometry as well as the per-projection row ownership.
private def gdp_tile_order(q6_v : Bool, rows : Int32, threads : Int32) : Array(Int32)
  tile = 2 * rows
  v_tiles = q6_v ? 9216 // 6 : 0
  tiles = q6_v ? v_tiles + (1536 + 512 + 3072 + 96 + 288) // tile : 14720 // tile
  raise "Incomplete GDP tile dispatch" unless tiles % 16 == 0 && tiles % (threads // 64) == 0

  order = [] of Int32
  (tiles // (threads // 64)).times do |group|
    (threads // 32).times do |simd|
      # Fold four SIMD groups into two original two-SIMD tiles.
      logical = threads == 128 ? group * 2 + (simd >> 1) : group
      next unless simd.even?
      order << ((logical & 15) * (tiles // 16) + (logical >> 4))
    end
  end
  order
end

describe "Dory2 GDP tile transpose" do
  it "covers each Q4 and mixed Q6/Q4 projection row once for both SIMD schedules" do
    [false, true].each do |q6_v|
      [2, 4].each do |rows|
        [64, 128].each do |threads|
          tile = 2 * rows
          order = gdp_tile_order(q6_v, rows, threads)
          order.sort.should eq((0...order.size).to_a)
          # Check the inverse independently of the coverage assertion.
          order.each_with_index do |mapped, original|
            inverse = (mapped % (order.size // 16)) * 16 + mapped // (order.size // 16)
            inverse.should eq(original)
          end

          dimensions = [9216, 1536, 512, 3072, 96, 288]
          seen = Array.new(dimensions.sum, 0)
          order.each do |mapped|
            if q6_v && mapped < 9216 // 6
              first = mapped * 6
              width = 6
            else
              first = (q6_v ? 9216 + (mapped - 9216 // 6) * tile : mapped * tile)
              width = tile
            end
            start = 0
            dimensions.each do |size|
              if first < start + size
                (first...first + width).each do |row|
                  (start <= row < start + size).should be_true
                  seen[row] += 1
                end
                break
              end
              start += size
            end
          end
          seen.all? { |visits| visits == 1 }.should be_true
        end
      end
    end
  end
end

describe "Dory2 GDP vector loads" do
  it "reads each aligned input vector once and preserves the scalar fragment order" do
    q4 = [] of Int32
    q6 = [] of Int32
    32.times do |lane|
      3.times do |wave|
        origin = wave * 1024 + (lane // 8) * 256 + (lane % 8 // 4) * 64 + (lane % 4) * 8
        (origin % 4).should eq(0)
        {0, 8, 32, 40}.each_with_index do |vec, j|
          8.times do |i|
            offset = origin + (vec + i // 4) * 4 + i % 4
            offset.should eq(origin + {0, 32, 128, 160}[j] + i)
            q4 << offset
          end
        end
      end

      (lane % 2).step(to: 11, by: 2) do |block|
        origin = block * 256 + (lane // 16) * 128 + (lane // 2 % 8) * 4
        (origin % 4).should eq(0)
        4.times do |i|
          {0, 8, 16, 24}.each_with_index do |vec, j|
            offset = origin + vec * 4 + i
            offset.should eq(origin + i + j * 32)
            q6 << offset
          end
        end
      end
    end
    q4.sort.should eq((0...3072).to_a)
    q6.sort.should eq((0...3072).to_a)
  end
end
