require "spec"

private def dory2_up_row_visits(simd_groups : Int32, group_stride : Int32 = simd_groups) : Array(Int32)
  output_rows = 12_288
  threadgroups = output_rows // (simd_groups * 2)
  visits = Array(Int32).new(output_rows, 0)
  threadgroups.times do |group|
    simd_groups.times do |simd|
      first_row = (group * group_stride + simd) * 2
      2.times { |row| visits[first_row + row] += 1 }
    end
  end
  visits
end

describe "Dory2 FFN up SIMD-group schedules" do
  it "covers each two-row output once with 64, 96, and 128 threads" do
    control = dory2_up_row_visits(2)
    trio = dory2_up_row_visits(3)
    quad = dory2_up_row_visits(4)

    control.all? { |visits| visits == 1 }.should be_true
    trio.should eq(control)
    quad.should eq(control)
  end

  it "detects the old two-SIMD stride under a three-SIMD dispatch" do
    wrong_stride = dory2_up_row_visits(3, 2)

    wrong_stride.any? { |visits| visits == 0 }.should be_true
    wrong_stride.any? { |visits| visits > 1 }.should be_true
  end
end
