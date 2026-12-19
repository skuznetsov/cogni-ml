require "spec"
require "../src/ml/models/ideogram46/metal/vae_decode"

describe ML::Ideogram46::Metal::VaeDecode::Latent do
  it "matches reference packing after reordering 4x4 tokens into 2x2 tokens at 512 pixels" do
    latent = ML::Ideogram46::Metal::VaeDecode::Latent
    moments = Array(Float32).new(64 * 64 * 64) do |i|
      latent.bf16(((i * 37 % 2003) - 1001).to_f32 / 117_f32)
    end
    reference = latent.pack_reference(moments)
    packed = latent.pack_decoder(moments, 32, 32)
    packed.size.should eq(32 * 32 * 128)
    packed.each_with_index do |value, i|
      token, slot = i.divmod(128)
      ty, tx = token.divmod(32)
      patch, channel = slot.divmod(32)
      py, px = patch.divmod(2)
      y = ty * 2 + py
      x = tx * 2 + px
      ref_token = (y // 4) * 16 + x // 4
      ref_slot = ((y % 4) * 4 + x % 4) * 32 + channel
      value.unsafe_as(UInt32).should eq(reference[ref_token * 512 + ref_slot].unsafe_as(UInt32))
    end
  end

  it "packs rectangular posterior means with the correct stride and BF16 decoder rounding" do
    latent = ML::Ideogram46::Metal::VaeDecode::Latent
    moments = Array(Float32).new(4 * 6 * 64) do |i|
      pixel, channel = i.divmod(64)
      channel < 32 ? latent.bf16((pixel * 32 + channel + 1).to_f32 / 31_f32) : -999_f32
    end
    packed = latent.pack_decoder(moments, 2, 3)
    # Token (1,1), patch (1,0), channel 0 corresponds to pixel (3,2).
    slot = 64
    mean = moments[(3 * 6 + 2) * 64]
    expected = (mean - 0.01924137_f32) / 1.64710857_f32
    packed[4 * 128 + slot].unsafe_as(UInt32).should eq(expected.unsafe_as(UInt32))
    unpacked = latent.unpack(packed, 2, 3)
    unpacked[(3 * 6 + 2) * 32].should eq(latent.bf16(expected * 1.64710857_f32 + 0.01924137_f32))
    unpacked.size.should eq(4 * 6 * 32)
    packed.all?(&.finite?).should be_true
  end

  it "rejects incorrect posterior lengths and invalid grids" do
    latent = ML::Ideogram46::Metal::VaeDecode::Latent
    moments = Array(Float32).new(2 * 3 * 128 * 2, 0_f32)
    expect_raises(ArgumentError) { latent.pack_decoder(moments[0...-1], 2, 3) }
    expect_raises(ArgumentError) { latent.pack_decoder(moments, 3, 3) }
    expect_raises(ArgumentError) { latent.pack_decoder(moments, 0, 3) }
    expect_raises(ArgumentError) { latent.pack_decoder(moments, -2, -3) }
    expect_raises(ArgumentError) { latent.pack_decoder(moments, 4097, 1) }
  end
end
