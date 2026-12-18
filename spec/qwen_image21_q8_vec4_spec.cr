require "./spec_helper"
require "../src/ml/gguf/qwen_image21_metal"

describe ML::GGUF::QwenImage21MetalQ8 do
  it "limits four-channel Q8 to opt-in resident square cache hits" do
    q8 = ML::GGUF::QwenImage21MetalQ8
    square = StaticArray[1, 64, 64]
    q8.vec4_enabled?(true, square, "1").should be_true
    q8.vec4_enabled?(false, square, "1").should be_false
    q8.vec4_enabled?(true, nil, "1").should be_false
    q8.vec4_enabled?(true, StaticArray[1, 32, 128], "1").should be_false
    q8.vec4_enabled?(true, StaticArray[2, 64, 64], "1").should be_false
    {nil, "0", "yes"}.each { |flag| q8.vec4_enabled?(true, square, flag).should be_false }
    ML::GGUF::QwenImage21MetalQ8::VEC4_BYTES.should eq(17_i64 * 1024 * 1024)
  end
end

describe ML::GGUF::QwenImage21MetalAttentionRouteTrace do
  it "separates Q8 scratch allocation and encoded projection counts per request" do
    trace = ML::GGUF::QwenImage21MetalAttentionRouteTrace.new(enabled: true)
    trace.record_vec4_allocation
    2.times { trace.record_vec4_q8 }
    trace.summary_lines(reset: true).should eq([
      "qwen_image21_q8_vec4_dispatches count=2 allocations=1 scratch_bytes=17825792",
    ])
    trace.summary_lines.should be_empty
  end
end
