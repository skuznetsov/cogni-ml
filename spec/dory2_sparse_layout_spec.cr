require "spec"

private def sparse_group(layout : Symbol, sg : Int32, k : Int32, g : Int32) : Int32
  case layout
  when :stripe
    (((sg // 4) * 24 + k) * 4 + g) * 4 + sg % 4
  when :plane
    (k * 4 + g) * 32 + sg
  when :original
    (sg * 24 + k) * 4 + g
  else
    raise ArgumentError.new("Unknown sparse layout")
  end
end

describe "Dory2 sparse Q6 code layouts" do
  it "covers each code group once" do
    [:stripe, :plane, :original].each do |layout|
      seen = Array(Int32).new(32 * 24 * 4, 0)
      32.times do |sg|
        24.times do |k|
          4.times { |g| seen[sparse_group(layout, sg, k, g)] += 1 }
        end
      end
      seen.all? { |n| n == 1 }.should be_true
    end
  end

  it "keeps four groups adjacent and bounds the code-group stride" do
    [:stripe, :plane, :original].each do |layout|
      stride = case layout
               when :stripe then 512
               when :plane  then 4096
               else              128
               end
      # Noncompact code groups contain 32 four-byte words.
      ((sparse_group(layout, 0, 0, 1) - sparse_group(layout, 0, 0, 0)) * 128).should eq(stride)
    end
    24.times do |k|
      4.times do |g|
        8.times do |stripe|
          first = sparse_group(:stripe, stripe * 4, k, g)
          4.times { |j| sparse_group(:stripe, stripe * 4 + j, k, g).should eq(first + j) }
        end
      end
    end
  end
end
