require "./spec_helper"
require "../src/ml/gguf/qwen35_metal"

lib LibQwenWindowSpecMemory
  fun posix_memalign(ptr : Void**, alignment : LibC::SizeT, size : LibC::SizeT) : LibC::Int
  fun free(ptr : Void*) : Void
end

{% unless flag?(:cpu_only) %}
  private QWEN_WINDOW_SPEC_PAGE = 16384_i64

  private def with_qwen_window_memory(& : Pointer(UInt8) ->)
    ptr = Pointer(Void).null
    result = LibQwenWindowSpecMemory.posix_memalign(
      pointerof(ptr), QWEN_WINDOW_SPEC_PAGE.to_u64, (5 * QWEN_WINDOW_SPEC_PAGE).to_u64
    )
    raise "aligned allocation failed" unless result == 0
    begin
      bytes = ptr.as(UInt8*)
      (5 * QWEN_WINDOW_SPEC_PAGE).times { |i| bytes[i] = (i % 251).to_u8 }
      yield bytes
    ensure
      ML::GGUF::Qwen35Metal.unregister_mmap(ptr.as(UInt8*))
      LibQwenWindowSpecMemory.free(ptr)
    end
  end

  private def qwen_window_weight(ptr : Pointer(UInt8), size : Int32)
    ML::GGUF::QuantWeight.new(Slice.new(ptr, size), ML::GGUF::TensorType::BF16, 1, size // 2)
  end
{% end %}

describe "Qwen Image mmap weight windows" do
  it "maps cross-page slices with relative offsets and reuses the same window" do
    {% if flag?(:cpu_only) %}
      pending!("Metal unavailable in cpu_only builds")
    {% else %}
      pending!("Metal unavailable") unless ML::GGUF::Qwen35Metal.available?
      with_qwen_window_memory do |base|
        page = QWEN_WINDOW_SPEC_PAGE
        ML::GGUF::Qwen35Metal.register_mmap(base, (4 * page).to_u64, windowed: true)
        start = page - 6
        weight = qwen_window_weight(base + start, 20)
        ML::GGUF::Qwen35Metal.windowed_mmap?(weight.raw).should be_true
        buffer, offset = ML::GGUF::Qwen35Metal.weight_buffer_slot(weight)
        buffer.size.should eq(2 * page)
        offset.should eq(start)
        (buffer.contents.as(UInt8*) + offset).should eq(base + start)
        (buffer.contents.as(UInt8*) + offset + 19).value.should eq(((start + 19) % 251).to_u8)
        again, again_offset = ML::GGUF::Qwen35Metal.weight_buffer_slot(weight)
        again.same?(buffer).should be_true
        again_offset.should eq(offset)

        # A window starting on a later page has an offset relative to that page.
        later = qwen_window_weight(base + 2 * page + 18, 32)
        later_buffer, later_offset = ML::GGUF::Qwen35Metal.weight_buffer_slot(later)
        later_buffer.size.should eq(page)
        later_offset.should eq(18)
        (later_buffer.contents.as(UInt8*) + later_offset).should eq(base + 2 * page + 18)
      end
    {% end %}
  end

  it "accepts the exact final page and falls back for partial or outside ranges" do
    {% if flag?(:cpu_only) %}
      pending!("Metal unavailable in cpu_only builds")
    {% else %}
      pending!("Metal unavailable") unless ML::GGUF::Qwen35Metal.available?
      with_qwen_window_memory do |base|
        page = QWEN_WINDOW_SPEC_PAGE
        ML::GGUF::Qwen35Metal.register_mmap(base, (3 * page + 100).to_u64, windowed: true)
        exact = qwen_window_weight(base + 3 * page - 16, 16)
        buffer, offset = ML::GGUF::Qwen35Metal.weight_buffer_slot(exact)
        buffer.size.should eq(page)
        offset.should eq(page - 16)
        (buffer.contents.as(UInt8*) + offset).should eq(base + 3 * page - 16)

        # A slice extending into the unregistered partial page must be copied.
        [base + 3 * page - 8, base + 4 * page].each do |ptr|
          weight = qwen_window_weight(ptr, 16)
          ML::GGUF::Qwen35Metal.windowed_mmap?(weight.raw).should be_false
          fallback, fallback_offset = ML::GGUF::Qwen35Metal.weight_buffer_slot(weight)
          fallback_offset.should eq(0)
          fallback.contents.as(UInt8*).should_not eq(ptr)
          fallback.contents.as(UInt8*).value.should eq(ptr.value)
          fallback.release
        end
      end
    {% end %}
  end

  it "switches only live owner windows to the same whole mapping exactly once" do
    {% if flag?(:cpu_only) %}
      pending!("Metal unavailable in cpu_only builds")
    {% else %}
      pending!("Metal unavailable") unless ML::GGUF::Qwen35Metal.available?
      with_qwen_window_memory do |base|
        with_qwen_window_memory do |stale|
          page = QWEN_WINDOW_SPEC_PAGE
          ML::GGUF::Qwen35Metal.register_mmap(base, (3 * page + 80).to_u64, windowed: true)
          weight = qwen_window_weight(base + page + 12, 32)
          old, offset = ML::GGUF::Qwen35Metal.weight_buffer_slot(weight)
          offset.should eq(12)
          ptr = old.contents.as(UInt8*) + offset
          ML::GGUF::Qwen35Metal.bind_whole_mmap(stale).should be_false
          old.valid?.should be_true
          ML::GGUF::Qwen35Metal.bind_whole_mmap(base).should be_true
          old.valid?.should be_false
          ML::GGUF::Qwen35Metal.windowed_mmap?(weight.raw).should be_false
          whole, offset = ML::GGUF::Qwen35Metal.weight_buffer_slot(weight)
          whole.size.should eq(3 * page)
          offset.should eq(page + 12)
          (whole.contents.as(UInt8*) + offset).should eq(ptr)
          ML::GGUF::Qwen35Metal.bind_whole_mmap(base).should be_false
          whole.valid?.should be_true
          ML::GGUF::Qwen35Metal.unregister_mmap(base).should be_true
          whole.valid?.should be_false
          ML::GGUF::Qwen35Metal.bind_whole_mmap(base).should be_false
        end
      end
    {% end %}
  end

  it "releases replaced windows and protects the new registration from stale owners" do
    {% if flag?(:cpu_only) %}
      pending!("Metal unavailable in cpu_only builds")
    {% else %}
      pending!("Metal unavailable") unless ML::GGUF::Qwen35Metal.available?
      with_qwen_window_memory do |first|
        with_qwen_window_memory do |second|
          page = QWEN_WINDOW_SPEC_PAGE
          ML::GGUF::Qwen35Metal.register_mmap(first, (3 * page).to_u64, windowed: true)
          a, _ = ML::GGUF::Qwen35Metal.weight_buffer_slot(qwen_window_weight(first + 4, 16))
          b, _ = ML::GGUF::Qwen35Metal.weight_buffer_slot(qwen_window_weight(first + page + 4, 16))
          # Default registration must retain whole-region behavior.
          ML::GGUF::Qwen35Metal.register_mmap(second, (3 * page).to_u64)
          a.valid?.should be_false
          b.valid?.should be_false
          ML::GGUF::Qwen35Metal.unregister_mmap(first).should be_false
          whole, offset = ML::GGUF::Qwen35Metal.weight_buffer_slot(qwen_window_weight(second + page + 8, 16))
          whole.size.should eq(3 * page)
          offset.should eq(page + 8)
          (whole.contents.as(UInt8*) + offset).should eq(second + page + 8)
          ML::GGUF::Qwen35Metal.unregister_mmap(second).should be_true
          whole.valid?.should be_false
          ML::GGUF::Qwen35Metal.unregister_mmap(second).should be_false
        end
      end
    {% end %}
  end
end
