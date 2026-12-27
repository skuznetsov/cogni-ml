require "spec"
require "./g32_command_capture"

private alias Capture = Dory2Reference::G32::CommandCapture

describe Capture do
  it "restores ordinary command handling on success and on failure" do
    capture = Capture.new(1)
    capture.run { Capture.active }.should be(capture)
    Capture.active.should be_nil
    expect_raises(Exception, "Nested command capture is unsupported") do
      capture.run { Capture.new(1).run { 42 } }
    end
    Capture.active.should be_nil
    expect_raises(Exception, "encode failed") do
      capture.run { raise "encode failed" }
    end
    Capture.active.should be_nil
  end

  it "bounds capture capacity and clears prior records on reuse" do
    expect_raises(ArgumentError) { Capture.new(-1) }
    capture = Capture.new(1)
    timeline = ML::Metal::CommandTimeline.new(0, 1.0, 1.1, 1.3, 2.0, 1.2, 1.9, true)
    expect_raises(Exception, "Command capture capacity exceeded") do
      capture.run do
        capture.record(timeline)
        capture.record(timeline)
      end
    end
    Capture.active.should be_nil
    capture.timelines.should eq([timeline])
    capture.run { capture.timelines.empty? }.should be_true
  end
end
