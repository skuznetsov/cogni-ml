require "spec"
require "../src/ml/models/inkling2/engine"

describe "Inkling 2 QBit P4 request configuration" do
  it "requires QBit P4 for progressive decode before opening a model" do
    expect_raises(ArgumentError, /Progressive P4 requires the qbit-p4 KV cache/) do
      ML::GGUF::Inkling2Engine.new("", 2048, metal: true, fast_prefill: true,
        kv_cache: ML::GGUF::Inkling2KVCache::F32, progressive_p4: true)
    end
  end

  it "rejects unsupported backends and shared or speculative state" do
    cache = ML::GGUF::Inkling2KVCache.parse_name("qbit-p4")
    expect_raises(ArgumentError, /requires fixed three-pass resident Metal/) do
      ML::GGUF::Inkling2Engine.new("", 2048, metal: false, fast_prefill: true, kv_cache: cache)
    end
    expect_raises(ArgumentError, /requires scalar decode/) do
      ML::GGUF::Inkling2Engine.new("", 2048, metal: true, fast_prefill: true, kv_cache: cache, prefix_cache_step: 1024)
    end
    expect_raises(ArgumentError, /requires scalar decode/) do
      ML::GGUF::Inkling2Engine.new("", 2048, metal: true, fast_prefill: true, kv_cache: cache, greedy_verifier: true)
    end
  end
end

{% if flag?(:darwin) && !flag?(:cpu_only) %}
  class ML::GGUF::Inkling2ResidentAttention
    def qbit_spec_poison_key : Nil
      @k_cache.not_nil!.contents.as(UInt16*)[0] = 0x7e00_u16
    end

    def qbit_spec_packed? : Bool
      !@cold_p4.nil?
    end

    def qbit_spec_allocated_rows : Int32
      @cache_capacity
    end
  end

  class ML::GGUF::Inkling2Resident
    def qbit_spec_poison_last_global : Nil
      @visits.reverse_each do |visit|
        next if visit.attention.sliding
        visit.attention.qbit_spec_poison_key
        break
      end
    end

    def qbit_spec_packed_visits : Int32
      @visits.count(&.attention.qbit_spec_packed?)
    end

    def qbit_spec_allocated_global_rows : Array(Int32)
      @visits.reject(&.attention.sliding).map(&.attention.qbit_spec_allocated_rows)
    end
  end

  private class Inkling2QBitRecoveryEngine < ML::GGUF::Inkling2Engine
    property? poison_last_global : Bool = false
    getter reserved_global_rows = [] of Int32

    def prefill(tokens : Indexable(Int32)) : Array(Float32)
      @reserved_global_rows = @resident.not_nil!.qbit_spec_allocated_global_rows
      logits = super
      @resident.not_nil!.qbit_spec_poison_last_global if poison_last_global?
      logits
    end

    def packed_visits : Int32
      @resident.not_nil!.qbit_spec_packed_visits
    end
  end

  if qbit_model = ENV["INKLING2_QBIT_P4_TEST_MODEL"]?
    describe "Inkling 2 QBit P4 resident requests" do
      it "rejects a partial conversion until reset and rebuilds cleanly on the next request" do
        engine = Inkling2QBitRecoveryEngine.new(qbit_model, 2048, metal: true, fast_prefill: true,
          kv_cache: ML::GGUF::Inkling2KVCache::QbitP4, greedy_verifier: nil)
        begin
          engine.greedy_verifier?.should be_false
          prompt = Array(Int32).new(1_037) { |i| 256 + (i * 79) % 8192 }
          bits = ->(logits : Array(Float32)) { logits.map(&.unsafe_as(UInt32)) }
          short = engine.prefill_request(prompt.first(127), completion_tokens: 2)[0]
          engine.packed_visits.should eq(0)
          engine.reserved_global_rows.should eq(Array.new(8, 0))

          # Replacing a shorter unpacked request still grows directly to
          # the new prompt length at the reset boundary.
          engine.poison_last_global = true
          expect_raises(ArgumentError, /values must be finite/) do
            engine.prefill_request(prompt, completion_tokens: 2)
          end
          engine.reserved_global_rows.should eq(Array.new(8, prompt.size))
          engine.packed_visits.should eq(7)
          expect_raises(Exception, /must be reset/) { engine.forward(ML::GGUF::Inkling2Engine.greedy_token_id(short)) }
          engine.poison_last_global = false

          recovered, hit = engine.prefill_request(prompt, completion_tokens: 2)
          hit.should be_nil
          engine.position.should eq(prompt.size)
          engine.packed_visits.should eq(8)
          first = ML::GGUF::Inkling2Engine.greedy_token_id(recovered)
          expect_raises(ArgumentError, /sealed this prompt/) { engine.prefill([first]) }
          next_logits = bits.call(engine.forward(first).not_nil!)
          engine.forward(first, logits: false)
          expect_raises(ArgumentError, /completion reserve is full/) { engine.forward(first) }
          engine.position.should eq(prompt.size + 2)

          repeated, _ = engine.prefill_request(prompt, completion_tokens: 2)
          engine.reserved_global_rows.should eq(Array.new(8, prompt.size))
          bits.call(repeated).should eq(bits.call(recovered))
          bits.call(engine.forward(first).not_nil!).should eq(next_logits)

          fp16 = engine.prefill_request(prompt, completion_tokens: 1)[0]
          engine.packed_visits.should eq(0)
          engine.reserved_global_rows.should eq(Array.new(8, 0))
          bits.call(recovered).should eq(bits.call(fp16))
        ensure
          engine.close
        end
      end
    end
  end
{% end %}
