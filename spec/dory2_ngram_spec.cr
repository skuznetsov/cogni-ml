require "spec"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  require "../src/ml/models/dory2/metal/ngram"
  require "../src/ml/metal/process_lease"

  private alias NgramRefSession = ML::Dory2::Metal::Session
  private alias NgramPredictionSession = ML::Dory2::Metal::PredictionSession
  private alias NgramVerifier = ML::Dory2::Metal::NgramSession
  private alias TestedNgramDecoder = ML::Dory2::Metal::NgramDecoder
  private alias NgramTestWeights = ML::Dory2::Metal::Weights

  private def expect_ngram_logits(actual : Array(Float32), expected : Array(Float32), next_id : Int32) : Nil
    actual.size.should eq(expected.size)
    a = actual.to_unsafe.as(UInt32*)
    b = expected.to_unsafe.as(UInt32*)
    best = 0
    actual.each_with_index do |value, i|
      raise "Nonfinite Dory2 logit at #{i}" unless value.finite? && expected[i].finite?
      raise "Dory2 logit differs at vocabulary index #{i}" unless a[i] == b[i]
      best = i if value > actual[best]
    end
    best.should eq(next_id)
  end

  # Find a bounded, deterministic prompt with enough non-EOS greedy tokens
  # to exercise every rejection position and the full-accept path.
  private def ngram_greedy_fixture(serial : NgramRefSession) : {Array(Int32), Array(Int32)}
    16.times do |seed|
      prompt = [1, 42, 123, 456, 789, 100 + seed]
      serial.reset
      next_id = serial.append(prompt, 1)
      tokens = [] of Int32
      8.times do
        break if next_id.in?({2, 11})
        tokens << next_id
        next_id = serial.append([next_id])
      end
      return {prompt, tokens} if tokens.size == 8
    end
    raise "Could not find an eight-token greedy fixture without EOS"
  end

  describe NgramPredictionSession do
    it "matches scalar logits across the attention split and a second prediction block" do
      pending!("Set DORY2_GPU_TESTS=1 and DORY2_GGUF") unless ENV["DORY2_GPU_TESTS"]? == "1"
      lease = ML::Metal::ProcessLease.acquire
      begin
        weights = NgramTestWeights.new(ENV["DORY2_GGUF"])
        begin
          serial = NgramRefSession.new(weights, 2, 146)
          begin
            batch = NgramPredictionSession.new(weights, 2, 146)
            begin
              # The first block spans positions 125..132, including the
              # single-token attention split threshold at position 128.
              prompt = Array(Int32).new(125) { |i| (i * 137 + 1) % 131072 }
              # Keep prompt scratch small so the second block also tests
              # reserving enough split-attention partials for all its rows.
              initial = serial.append(prompt, 8)
              batch.append(prompt, 8).should eq(initial)
              before = batch.logits
              expect_ngram_logits(before, serial.logits, initial)
              expect_raises(ArgumentError) { batch.append_predictions([] of Int32) }
              expect_raises(ArgumentError) { batch.append_predictions(Array(Int32).new(9, 42)) }
              expect_raises(ArgumentError) { batch.append_predictions([42, -1]) }
              expect_raises(ArgumentError) { batch.append_predictions([131072]) }
              batch.position.should eq(125)
              expect_ngram_logits(batch.logits, before, initial)

              [[17, 42, 123, 456, 789, 987, 1234, 131071], [0, 131070, 77, 99, 42]].each do |ids|
                predictions = batch.append_predictions(ids)
                predictions.size.should eq(ids.size)
                ids.each_with_index do |id, i|
                  next_id = serial.append([id])
                  predictions[i].should eq(next_id)
                  expect_ngram_logits(batch.prediction_logits(i), serial.logits, next_id)
                end
                batch.position.should eq(serial.position)
                expect_raises(IndexError) { batch.prediction_logits(-1) }
                expect_raises(IndexError) { batch.prediction_logits(ids.size) }
              end
              next_id = serial.append([31])
              batch.append([31]).should eq(next_id)
              expect_ngram_logits(batch.logits, serial.logits, next_id)
              expect_raises(IndexError) { batch.prediction_logits(0) }
            ensure
              batch.close
            end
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

  describe NgramVerifier do
    it "restores each rejected suffix and preserves full-hit and continuation logits" do
      pending!("Set DORY2_GPU_TESTS=1 and DORY2_GGUF") unless ENV["DORY2_GPU_TESTS"]? == "1"
      lease = ML::Metal::ProcessLease.acquire
      begin
        weights = NgramTestWeights.new(ENV["DORY2_GGUF"])
        begin
          serial = NgramRefSession.new(weights, 2, 32)
          begin
            verifier = NgramVerifier.new(weights, 2, 32)
            begin
              prompt, greedy = ngram_greedy_fixture(serial)
              # The final iteration accepts all seven draft tokens.
              (0..7).each do |reject|
                serial.reset
                verifier.reset
                pending = serial.append(prompt, 1)
                verifier.append(prompt, 1).should eq(pending)
                pending.should eq(greedy[0])
                draft = greedy[1, 7]
                if reject == 0
                  expect_raises(ArgumentError) { verifier.verify_ngram(pending, [] of Int32) }
                  expect_raises(ArgumentError) { verifier.verify_ngram(pending, [42, 11]) }
                  expect_raises(ArgumentError) { verifier.verify_ngram(2, draft) }
                  expect_raises(ArgumentError) { verifier.verify_ngram(pending, draft + [42]) }
                  verifier.position.should eq(serial.position)
                  expect_ngram_logits(verifier.logits, serial.logits, pending)
                end
                draft[reject] = draft[reject] == 42 ? 43 : 42 if reject < draft.size

                accepted, predicted = verifier.verify_ngram(pending, draft)
                accepted.should eq(reject)
                next_id = serial.append([pending])
                greedy[1, accepted].each do |id|
                  next_id.should eq(id)
                  next_id = serial.append([id])
                end
                verifier.position.should eq(serial.position)
                predicted.should eq(next_id)
                expect_ngram_logits(verifier.logits, serial.logits, next_id)
                expect_ngram_logits(verifier.prediction_logits(accepted), serial.logits, next_id)
                expect_raises(IndexError) { verifier.prediction_logits(accepted + 1) }

                following = serial.append([next_id])
                verifier.append([next_id]).should eq(following)
                expect_ngram_logits(verifier.logits, serial.logits, following)
              end
            ensure
              verifier.close
            end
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

  describe TestedNgramDecoder do
    it "matches scalar generation, respects the context boundary, and can be primed again" do
      pending!("Set DORY2_GPU_TESTS=1 and DORY2_GGUF") unless ENV["DORY2_GPU_TESTS"]? == "1"
      lease = ML::Metal::ProcessLease.acquire
      begin
        weights = NgramTestWeights.new(ENV["DORY2_GGUF"])
        begin
          serial = NgramRefSession.new(weights, 2, 32)
          begin
            decoder = TestedNgramDecoder.new(weights, 2, 32, max_rows: 8)
            begin
              expect_raises(IO::Error) { decoder.generate(1) }
              expect_raises(IO::Error) { decoder.logits }
              decoder.position.should eq(0)
              expect_raises(ArgumentError) { decoder.prime([] of Int32) }

              # Repeated IDs provide a real n-gram candidate when the model's
              # next token continues the pattern. Greediness is model dependent.
              prompt = Array(Int32).new(25) { |i| [42, 43, 44, 45][i % 4] }
              [1, 3, 8].each do |limit|
                next_id = decoder.prime(prompt, 5)
                serial.reset
                serial.append(prompt, 5).should eq(next_id)
                expect_ngram_logits(decoder.logits, serial.logits, next_id)
                expect_raises(ArgumentError) { decoder.generate(0) }
                expect_raises(ArgumentError) { decoder.generate(9) }

                result = decoder.generate(limit)
                expected = [] of Int32
                limit.times do |i|
                  expected << next_id
                  break if next_id.in?({2, 11}) || i + 1 == limit
                  next_id = serial.append([next_id])
                end
                result.ids.should eq(expected)
                result.ids.size.should be > 0
                result.accepted.should be <= result.proposed
                result.rollbacks.should be >= 0
                result.rollbacks.should be <= result.blocks
                result.blocks.should be <= result.proposed
                (result.rollbacks == 0).should eq(result.accepted == result.proposed)
                decoder.position.should eq(prompt.size + result.ids.size - 1)
                decoder.position.should eq(serial.position)
                expect_ngram_logits(decoder.logits, serial.logits, next_id)
                expect_raises(IO::Error) { decoder.generate(1) }
              end
            ensure
              decoder.close
            end
            expect_raises(IO::Error) { decoder.generate(1) }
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
