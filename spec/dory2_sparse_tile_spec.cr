require "spec"

describe "Dory2 sparse Q6 reduction tile" do
  it "covers every scale, partial and transposed output once in both schedules" do
    {16, 32}.each do |groups|
      scales = Array.new(48 * 32, 0)
      partial = Array.new(32 * 32, -1)
      outputs = Array.new(32, 0)
      groups.times do |sg|
        32.times do |lane|
          (sg * 32 + lane).step(to: scales.size - 1, by: groups * 32) { |i| scales[i] += 1 }
          (32 // groups).times do |stream|
            col = sg + stream * groups
            (sg & 1).should eq(col & 1)
            index = col * 32 + lane
            partial[index].should eq(-1)
            # Encode the reduction lane and physical output row separately.
            partial[index] = lane * 32 + col
          end
        end
      end
      scales.all? { |n| n == 1 }.should be_true

      groups.times do |sg|
        columns = groups == 16 ? [sg, sg + 16] : [sg]
        columns.each do |dst|
          outputs[dst] += 1
          32.times do |lane|
            partial[lane * 32 + dst].should eq(dst * 32 + lane)
          end
        end
      end
      outputs.all? { |n| n == 1 }.should be_true
    end
  end
end
