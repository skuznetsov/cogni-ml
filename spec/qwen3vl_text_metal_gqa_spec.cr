require "spec"
require "../src/ml/models/qwen3vl/metal_streamed_projections"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  describe ML::GGUF::Qwen3VLTextMetalProjections do
    it "preserves ordered SDPA through exp patch overflow and tile reuse" do
      pending!("requires an Apple M2 Max Metal device") unless ML::Metal::Device.init! &&
                                                               ML::Metal::Device.instance.name == "Apple M2 Max"
      key = ML::GGUF::Qwen3VLTextMetalProjections::LONG_GQA_ENV
      prior = ENV[key]?
      bridge = nil.as(ML::GGUF::Qwen3VLTextMetalProjections?)
      begin
        ENV[key] = "1"
        rows, heads, kv_heads, channels = 257, 32, 8, 128
        bridge = ML::GGUF::Qwen3VLTextMetalProjections.for_rows(rows).not_nil!
        attention = bridge.gqa_attention
        scale = 1.0_f32 / Math.sqrt(channels.to_f64).to_f32
        q = Array(Float32).new(rows * heads * channels) { |i| i % channels == 0 ? 1.0_f32 : 0.0_f32 }
        mask = Array(Bool).new(rows) { |row| row >= 8 && row % 11 != 0 }
        k = Array(Float32).new(rows * kv_heads * channels) do |i|
          # Key 8 is the score maximum. Each later visible key lands
          # within the exp guard's error budget of a rounding midpoint.
          i % channels == 0 && i // (kv_heads * channels) != 8 ? 0xc1f5198e_u32.unsafe_as(Float32) : 0.0_f32
        end
        v = Array(Float32).new(k.size) { |i| (i % 11 - 5).to_f32 * 0.03125_f32 }
        expected = Array(Float32).new(q.size, 0.0_f32)
        rows.times do |query|
          heads.times do |head|
            ML::GGUF::Qwen3VLTextBlock.sdpa_f32_causal_gqa_row(q, k, v, mask, expected,
              query, head, heads, kv_heads, channels, scale)
          end
        end

        actual = attention.call(q, k, v, mask)
        bytes = q.size * sizeof(Float32)
        (Slice.new(actual.to_unsafe.as(UInt8*), bytes) ==
          Slice.new(expected.to_unsafe.as(UInt8*), bytes)).should be_true
        bridge.gqa_exp_patches.should be > 0
        bridge.gqa_fallback_rows.should be > 0
        bridge.gqa_fallback_rows.should be < (rows - 8) * heads

        # A second call through the same scratch has no visible keys and
        # must overwrite the preceding results without using old patches.
        patches_before = bridge.gqa_exp_patches
        fallback_before = bridge.gqa_fallback_rows
        empty = attention.call(q, k, v, Array(Bool).new(rows, false))
        empty.all? { |value| value.unsafe_as(UInt32) == 0_u32 }.should be_true
        bridge.gqa_count.should eq(2)
        bridge.gqa_exp_patches.should eq(patches_before)
        bridge.gqa_fallback_rows.should eq(fallback_before)
      ensure
        bridge.try(&.close)
        ENV[key] = prior
      end
    end
  end
{% end %}
