require "spec"
require "../src/ml/models/inkling2/engine"

{% if flag?(:darwin) && !flag?(:cpu_only) %}
  if model = ENV["INKLING2_PREFIX_CACHE_TEST_MODEL"]?
    describe "Inkling 2 resident request prefix cache" do
      it "restores across a ring wrap and discards a divergent snapshot before writing" do
        step = ENV["INKLING2_PREFIX_CACHE_TEST_STEP"]?.try(&.to_i) || 1024
        draft = ENV["INKLING2_PREFIX_CACHE_TEST_DSPARK"]?
        engine = ML::GGUF::Inkling2Engine.new(model, step * 3, metal: true, fast_prefill: true,
          kv_cache: ML::GGUF::Inkling2KVCache::F16All, dspark_path: draft, greedy_verifier: draft.nil?,
          prefix_cache_step: step)
        begin
          original = Array(Int32).new(2 * step + 64) { |i| 256 + (i * 79) % 8192 }
          divergent = original.dup
          (step + 17...divergent.size).each { |i| divergent[i] += 8192 }
          exact = original.first(2 * step)
          bits = ->(logits : Array(Float32)) { logits.map(&.unsafe_as(UInt32)) }
          verify = ->(logits : Array(Float32)) do
            first = ML::GGUF::Inkling2Engine.greedy_token_id(logits)
            if draft
              verified = engine.verify_dspark(first, 4, eos_id: -1)
              {verified, bits.call(engine.forward(verified[2]).not_nil!)}
            else
              verified = engine.verify_greedy_block4(StaticArray[first, 17, 25, 31])
              {verified, bits.call(engine.forward(verified[1]).not_nil!)}
            end
          end

          cold_divergent, hit = engine.prefill_request(divergent)
          hit.should eq(0)
          cold_divergent_decode = verify.call(cold_divergent)
          engine.reset

          cold_original, hit = engine.prefill_request(original)
          hit.should eq(0)
          cold_original_decode = verify.call(cold_original)

          warm_divergent, hit = engine.prefill_request(divergent)
          hit.should eq(step)
          bits.call(warm_divergent).should eq(bits.call(cold_divergent))
          verify.call(warm_divergent).should eq(cold_divergent_decode)

          warm_original, hit = engine.prefill_request(original)
          hit.should eq(step)
          bits.call(warm_original).should eq(bits.call(cold_original))
          verify.call(warm_original).should eq(cold_original_decode)

          exact_logits, hit = engine.prefill_request(exact)
          hit.should eq(exact.size)
          engine.position.should eq(exact.size)
          exact_bits = bits.call(exact_logits)
          exact_logits[0] = Float32::NAN
          again, hit = engine.prefill_request(exact)
          hit.should eq(exact.size)
          bits.call(again).should eq(exact_bits)
          exact_decode = verify.call(again)

          engine.reset
          cold_exact, hit = engine.prefill_request(exact)
          hit.should eq(0)
          bits.call(cold_exact).should eq(exact_bits)
          verify.call(cold_exact).should eq(exact_decode)
        ensure
          engine.close
        end
      end
    end
  end
{% end %}
