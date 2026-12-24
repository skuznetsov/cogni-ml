require "spec"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  require "../src/ml/models/dory2/metal/speculative"
  require "../src/ml/metal/process_lease"

  private alias Session = ML::Dory2::Metal::Session
  private alias Decoder = ML::Dory2::Metal::SpeculativeDecoder
  private alias Weights = ML::Dory2::Metal::Weights

  private def expect_same_logits(actual : Array(Float32), expected : Array(Float32)) : Nil
    actual.size.should eq(expected.size)
    a = actual.to_unsafe.as(UInt32*)
    b = expected.to_unsafe.as(UInt32*)
    actual.size.times do |i|
      raise "Dory2 logit differs at vocabulary index #{i}" unless a[i] == b[i]
    end
  end

  private def logit_argmax(logits : Array(Float32)) : Int32
    best = 0
    logits.each_with_index do |value, i|
      raise "Nonfinite Dory2 logit" unless value.finite?
      best = i if value > logits[best]
    end
    best
  end

  # Find a prompt whose first window plus one greedy tokens precede EOS.
  # Each candidate is deterministic and the search is bounded.
  private def greedy_fixture(serial : Session, window : Int32) : {Array(Int32), Array(Int32)}
    16.times do |seed|
      prompt = [1, 42, 123, 456, 789, 100 + seed]
      serial.reset
      next_id = serial.append(prompt, 1)
      tokens = [] of Int32
      (window + 1).times do
        break if next_id.in?(Decoder::EOS)
        tokens << next_id
        next_id = serial.append([next_id])
      end
      return {prompt, tokens} if tokens.size == window + 1
    end
    raise "Could not find a greedy fixture without early EOS"
  end

  describe Decoder do
    it "restores every rejection position and matches every serial logit and argmax" do
      pending!("Set DORY2_GPU_TESTS=1 and DORY2_GGUF") unless ENV["DORY2_GPU_TESTS"]? == "1"
      lease = ML::Metal::ProcessLease.acquire
      begin
        weights = Weights.new(ENV["DORY2_GGUF"])
        begin
          window = 4
          serial = Session.new(weights, 4, 64, strict_prefill: true)
          begin
            prompt, canonical = greedy_fixture(serial, window)
            decoder = Decoder.new(weights, 64, window)
            begin
              expect_raises(IO::Error) { decoder.next_token }
              (0..window).each do |reject|
                # The strict batched prompt must match serial ingestion too.
                initial = decoder.prime(prompt, Session::MAX_CHUNK)
                serial.reset
                serial.append(prompt, 1).should eq(initial)
                expect_same_logits(decoder.logits, serial.logits)

                candidates = canonical.first(window)
                if reject < window
                  candidates[reject] = candidates[reject] == 42 ? 43 : 42
                end
                result = decoder.verify_candidates(candidates, capture_logits: true)
                result.accepted.should eq(reject)
                result.proposed.should eq(window)
                result.tokens.should eq(canonical.first(reject < window ? reject + 1 : window))

                # Compare all batched rows, including the rejected suffix, to
                # serial teacher forcing on the exact same candidate sequence.
                captured = result.verification_logits.not_nil!
                candidates.each_with_index do |token, i|
                  expected_next = serial.append([token])
                  expect_same_logits(captured[i], serial.logits)
                  logit_argmax(captured[i]).should eq(expected_next)
                end

                # Replay only emitted tokens and check the restored state,
                # then check one more continuation through the normal path.
                serial.reset
                expected_next = serial.append(prompt, 1)
                result.tokens.each do |token|
                  token.should eq(expected_next)
                  expected_next = serial.append([token])
                end
                decoder.next_token.should eq(expected_next)
                expect_same_logits(decoder.logits, serial.logits)
                continuation = decoder.step(1)
                continuation.tokens.should eq([expected_next])
                serial.append([expected_next]).should eq(decoder.next_token)
                expect_same_logits(decoder.logits, serial.logits)
              end

              # Natural proposals must preserve IDs and both histories across
              # multiple rounds. A one-token tail takes the blit-free path.
              [1, 2, 4].each do |limit|
                decoder.prime(prompt)
                serial.reset
                expected = serial.append(prompt, 1)
                while decoder.position < prompt.size + window
                  count = Math.min(limit, prompt.size + window - decoder.position)
                  result = decoder.step(count)
                  result.tokens.each do |id|
                    id.should eq(expected)
                    expected = serial.append([id])
                  end
                  decoder.position.should eq(serial.position)
                  decoder.next_token.should eq(expected)
                  expect_same_logits(decoder.logits, serial.logits)
                end
              end

              # Reject invalid proposals before they can change either state.
              decoder.prime(prompt)
              before = decoder.logits
              expect_raises(ArgumentError) { decoder.verify_candidates([] of Int32) }
              expect_raises(ArgumentError) { decoder.verify_candidates([-1]) }
              expect_raises(ArgumentError) { decoder.verify_candidates([2, 42]) }
              expect_raises(ArgumentError) { decoder.verify_candidates([131072]) }
              expect_raises(ArgumentError) { decoder.step(window + 1) }
              expect_raises(ArgumentError) { decoder.step(0) }
              expect_same_logits(decoder.logits, before)
            ensure
              decoder.close
            end

            expect_raises(IO::Error) { decoder.step }
          ensure
            serial.close
          end
        ensure
          weights.close
        end
      ensure
        lease.close
      end
    end
  end
{% end %}
