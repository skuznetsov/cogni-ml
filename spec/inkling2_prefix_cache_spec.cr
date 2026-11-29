require "spec"
require "../src/ml/models/inkling2/engine"

{% if flag?(:darwin) && !flag?(:cpu_only) %}
  private class Inkling2PrefixRecoveryEngine < ML::GGUF::Inkling2Engine
    def fail_decode_after_write(token : Int32) : Nil
      evaluate_token(token) do
        @resident.not_nil!.forward(token, @position, false)
        raise "Injected decode failure"
      end
    end
  end

  if model = ENV["INKLING2_PREFIX_CACHE_TEST_MODEL"]?
    describe "Inkling 2 resident request prefix cache" do
      it "rebuilds the prompt after a decode failure" do
        step = 512
        draft = ENV["INKLING2_PREFIX_CACHE_TEST_DSPARK"]?
        engine = Inkling2PrefixRecoveryEngine.new(model, 2 * step, metal: true, fast_prefill: true,
          kv_cache: ML::GGUF::Inkling2KVCache::F16All, dspark_path: draft, prefix_cache_step: step)
        begin
          prompt = Array(Int32).new(step) { |i| 256 + (i * 79) % 8192 }
          expected, hit = engine.prefill_request(prompt)
          hit.should eq(0)
          token = ML::GGUF::Inkling2Engine.greedy_token_id(expected)
          expected_next = engine.forward(token).not_nil!
          _, hit = engine.prefill_request(prompt)
          hit.should eq(prompt.size)
          expect_raises(Exception, "Injected decode failure") { engine.fail_decode_after_write(token) }
          expect_raises(Exception, /must be reset/) { engine.forward(token) }

          recovered, hit = engine.prefill_request(prompt)
          hit.should eq(0)
          engine.position.should eq(prompt.size)
          recovered.map(&.unsafe_as(UInt32)).should eq(expected.map(&.unsafe_as(UInt32)))
          engine.forward(token).not_nil!.map(&.unsafe_as(UInt32)).should eq(expected_next.map(&.unsafe_as(UInt32)))
        ensure
          engine.close
        end
      end

      it "restores across a ring wrap and discards a divergent snapshot before writing" do
        step = ENV["INKLING2_PREFIX_CACHE_TEST_STEP"]?.try(&.to_i) || 1024
        draft = ENV["INKLING2_PREFIX_CACHE_TEST_DSPARK"]?
        # Include a full span older than the first retained DSpark window.
        oldest = step == 512 ? 3 * step : 2 * step
        latest = oldest + step
        engine = ML::GGUF::Inkling2Engine.new(model, latest + 128, metal: true, fast_prefill: true,
          kv_cache: ML::GGUF::Inkling2KVCache::F16All, dspark_path: draft, greedy_verifier: draft.nil?,
          prefix_cache_step: step)
        begin
          original = Array(Int32).new(latest + 64) { |i| 256 + (i * 79) % 8192 }
          divergent = original.dup
          (oldest + 17...divergent.size).each { |i| divergent[i] += 8192 }
          exact = original.first(oldest)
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

          cold_divergent = engine.prefill(divergent)
          cold_divergent_decode = verify.call(cold_divergent)
          engine.reset

          cold_original, hit = engine.prefill_request(original)
          hit.should eq(0)
          cold_original_decode = verify.call(cold_original)

          warm_divergent, hit = engine.prefill_request(divergent)
          hit.should eq(oldest)
          bits.call(warm_divergent).should eq(bits.call(cold_divergent))
          verify.call(warm_divergent).should eq(cold_divergent_decode)

          warm_original, hit = engine.prefill_request(original)
          hit.should eq(oldest)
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
          cold_exact = engine.prefill(exact)
          bits.call(cold_exact).should eq(exact_bits)
          verify.call(cold_exact).should eq(exact_decode)
        ensure
          engine.close
        end
      end
    end
  end
{% end %}
