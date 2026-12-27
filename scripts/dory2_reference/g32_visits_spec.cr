require "spec"
require "./g32_trial"

describe Dory2Reference::G32 do
  it "accounts for only the terminal MLP rows skipped by a default quantized append" do
    # Check both sides of tile boundaries and the first split command.
    # A short last command keeps its full suffix. An aligned end can
    # consume a single 64-row tile even when the prompt spans 256 rows.
    {1 => 1, 64 => 64, 127 => 127, 128 => 64, 129 => 129, 192 => 64,
     255 => 255, 256 => 64, 257 => 1, 300 => 44, 319 => 63, 320 => 64,
     321 => 65, 384 => 64, 448 => 64, 511 => 255, 512 => 64}.each do |prompt, terminal|
      {prompt, Math.min(512, prompt + 1), 512}.each do |total|
        skips = Dory2Reference::G32.skipped_terminal_rows(total, prompt)
        (total - skips).should eq(terminal + total - prompt)
      end
    end
  end

  it "rejects inconsistent visit inputs" do
    [{0, 0}, {1, -1}, {128, 129}, {513, 512}].each do |total, prompt|
      expect_raises(ArgumentError) { Dory2Reference::G32.skipped_terminal_rows(total, prompt) }
    end
  end
end
