require "spec"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  require "../src/ml/models/dory2/metal/first_pass"
  require "../src/ml/metal/process_lease"

  private alias FirstPassSession = ML::Dory2::Metal::FirstPassSession
  private alias FirstPassDecoder = ML::Dory2::Metal::FirstPassDecoder
  private alias FirstPassReference = ML::Dory2::Metal::Session

  private class FirstPassScratchProbe < ML::Dory2::Metal::FirstPassSession
    def loop_buffers
      {@scratch[:input_h].buffer, @scratch[:state].buffer}
    end
  end

  private def expect_first_pass_logits(actual : Array(Float32), expected : Array(Float32), next_id : Int32) : Nil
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

  # Find enough consecutive non-EOS target IDs for the requested windows.
  private def first_pass_fixture(serial : FirstPassReference, prefix : Array(Int32), chunk : Int32,
                                 count : Int32 = 8) : {Array(Int32), Array(Int32)}
    16.times do |seed|
      prompt = prefix + [100 + seed]
      serial.reset
      next_id = serial.append(prompt, chunk)
      tokens = [] of Int32
      count.times do
        break if next_id.in?({2, 11})
        tokens << next_id
        next_id = serial.append([next_id])
      end
      return {prompt, tokens} if tokens.size == count
    end
    raise "Could not find a #{count}-token greedy Dory2 fixture without EOS"
  end

  # Audit all authorized rows, including the correction or bonus logit row.
  # A rejected suffix must not remain visible through the prediction API.
  private def check_first_pass_rows(serial : FirstPassReference, verifier : FirstPassSession,
                                    pending : Int32, forced : Array(Int32), matches : Int32) : Int32
    proposed, accepted, predicted = verifier.verify_first_pass(pending, forced.size, forced)
    expected = forced.last.in?(2, 11) ? forced[0...-1] : forced
    proposed.should eq(expected)
    accepted.should eq(matches)
    next_id = pending
    (accepted + 1).times do |row|
      next_id.should eq(expected[row - 1]) if row > 0
      next_id = serial.append([next_id])
      expect_first_pass_logits(verifier.prediction_logits(row), serial.logits, next_id)
    end
    expect_raises(IndexError) { verifier.prediction_logits(accepted + 1) }
    predicted.should eq(next_id)
    verifier.position.should eq(serial.position)
    expect_first_pass_logits(verifier.logits, serial.logits, next_id)
    next_id
  end

  private def check_first_pass_window(serial : FirstPassReference, verifier : FirstPassSession,
                                      pending : Int32, forced : Array(Int32), matches : Int32) : Nil
    next_id = check_first_pass_rows(serial, verifier, pending, forced, matches)
    following = serial.append([next_id])
    verifier.append([next_id]).should eq(following)
    expect_first_pass_logits(verifier.logits, serial.logits, following)
  end

  describe FirstPassSession do
    it "restores each rejected suffix and matches scalar logits through full acceptance" do
      pending!("Set DORY2_GPU_TESTS=1 and DORY2_GGUF") unless ENV["DORY2_GPU_TESTS"]? == "1"
      lease = ML::Metal::ProcessLease.acquire
      begin
        weights = ML::Dory2::Metal::Weights.new(ENV["DORY2_GGUF"])
        begin
          expect_raises(ArgumentError) { FirstPassSession.new(weights, 1, 32) }
          serial = FirstPassReference.new(weights, 2, 32)
          begin
            verifier = FirstPassSession.new(weights, 2, 32)
            begin
              prompt, greedy = first_pass_fixture(serial, [1, 42, 123, 456, 789], 1)
              (0..7).each do |reject|
                serial.reset
                verifier.reset
                pending = serial.append(prompt, 1)
                verifier.append(prompt, 1).should eq(pending)
                pending.should eq(greedy[0])
                if reject == 0
                  expect_raises(ArgumentError) { verifier.verify_first_pass(pending, 0) }
                  expect_raises(ArgumentError) { verifier.verify_first_pass(pending, 8) }
                  expect_raises(ArgumentError) { verifier.verify_first_pass(2, 7) }
                  expect_raises(ArgumentError) { verifier.verify_first_pass(pending, 7, [] of Int32) }
                  expect_raises(ArgumentError) { verifier.verify_first_pass(pending, 1, [131072]) }
                  [2, 11].each do |eos|
                    expect_raises(ArgumentError) { verifier.verify_first_pass(pending, 2, [eos, 42]) }
                  end
                  verifier.position.should eq(serial.position)
                  expect_first_pass_logits(verifier.logits, serial.logits, pending)
                end

                draft = greedy[1, 7]
                draft[reject] = draft[reject] == 42 ? 43 : 42 if reject < 7
                check_first_pass_window(serial, verifier, pending, draft, reject)
              end

              # A draft EOS is excluded from the proposal, including when it
              # is the first guess. The target correction remains unconsumed.
              [[2], [greedy[1], 11]].each do |forced|
                serial.reset
                verifier.reset
                pending = serial.append(prompt, 1)
                verifier.append(prompt, 1).should eq(pending)
                check_first_pass_window(serial, verifier, pending, forced, forced.size - 1)
              end

              verifier.reset
              next_id = verifier.append(Array(Int32).new(31, 42), 32)
              before = verifier.logits
              expect_raises(ArgumentError) { verifier.verify_first_pass(42, 1) }
              verifier.position.should eq(31)
              expect_first_pass_logits(verifier.logits, before, next_id)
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

    it "reuses the first loop through deeper targets and subsequent decode" do
      pending!("Set DORY2_GPU_TESTS=1 and DORY2_GGUF") unless ENV["DORY2_GPU_TESTS"]? == "1"
      lease = ML::Metal::ProcessLease.acquire
      begin
        weights = ML::Dory2::Metal::Weights.new(ENV["DORY2_GGUF"])
        begin
          [3, 4].each do |loops|
            serial = FirstPassReference.new(weights, loops, 32)
            begin
              verifier = FirstPassSession.new(weights, loops, 32)
              begin
                prompt, greedy = first_pass_fixture(serial, [1, 42, 123, 456, 789], 1)
                [4, 7].each do |reject|
                  serial.reset
                  verifier.reset
                  pending = serial.append(prompt, 1)
                  verifier.append(prompt, 1).should eq(pending)
                  draft = greedy[1, 7]
                  draft[reject] = draft[reject] == 42 ? 43 : 42 if reject < 7
                  check_first_pass_window(serial, verifier, pending, draft, reject)
                end
              ensure
                verifier.close
              end
            ensure
              serial.close
            end
          end
        ensure
          weights.close
        end
      ensure
        lease.close
      end
    end

    it "preserves and reuses the accepted prefix across the attention split at position 128" do
      pending!("Set DORY2_GPU_TESTS=1 and DORY2_GGUF") unless ENV["DORY2_GPU_TESTS"]? == "1"
      lease = ML::Metal::ProcessLease.acquire
      begin
        weights = ML::Dory2::Metal::Weights.new(ENV["DORY2_GGUF"])
        begin
          serial = FirstPassReference.new(weights, 2, 144)
          begin
            verifier = FirstPassScratchProbe.new(weights, 2, 144)
            begin
              prefix = Array(Int32).new(124) { |i| (i * 137 + 1) % 131072 }
              # Keep the initial eight-row scratch. The first full window
              # needs a larger attention workspace while its loop rows live.
              prompt, greedy = first_pass_fixture(serial, prefix, 8, count: 16)
              serial.reset
              pending = serial.append(prompt, 8)
              verifier.append(prompt, 8).should eq(pending)
              verifier.position.should eq(125)
              buffers = verifier.loop_buffers
              draft = greedy[1, 7]
              draft[4] = draft[4] == 42 ? 43 : 42
              check_first_pass_window(serial, verifier, pending, draft, 4)
              verifier.loop_buffers.should eq(buffers)

              # A rejected window leaves speculative KV beyond the frontier.
              # Verify again immediately with different tokens at every stale
              # position, before any ordinary append can overwrite them.
              [0, 4].each do |reject|
                serial.reset
                verifier.reset
                pending = serial.append(prompt, 8)
                verifier.append(prompt, 8).should eq(pending)
                pending.should eq(greedy[0])
                stale = Array(Int32).new(7) do |i|
                  i < reject ? greedy[i + 1] : (greedy[i + 1] == 42 ? 43 : 42)
                end
                pending = check_first_pass_rows(serial, verifier, pending, stale, reject)
                pending.should eq(greedy[reject + 1])
                check_first_pass_window(serial, verifier, pending, greedy[reject + 2, 7], 7)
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

  describe FirstPassDecoder do
    it "matches scalar free-running generation in fixed and adaptive modes after reprime" do
      pending!("Set DORY2_GPU_TESTS=1 and DORY2_GGUF") unless ENV["DORY2_GPU_TESTS"]? == "1"
      lease = ML::Metal::ProcessLease.acquire
      begin
        weights = ML::Dory2::Metal::Weights.new(ENV["DORY2_GGUF"])
        begin
          expect_raises(ArgumentError) { FirstPassDecoder.new(weights, 1, 16) }
          expect_raises(ArgumentError) { FirstPassDecoder.new(weights, 2, 16, max_rows: 0) }
          expect_raises(ArgumentError) { FirstPassDecoder.new(weights, 2, 16, max_rows: 9) }
          serial = FirstPassReference.new(weights, 2, 16)
          begin
            prompt, _ = first_pass_fixture(serial, [1, 42, 123, 456, 789], 1)
            [{false, 8}, {true, 8}, {true, 1}].each do |adaptive, max_rows|
              decoder = FirstPassDecoder.new(weights, 2, 16, max_rows: max_rows, adaptive: adaptive)
              begin
                expect_raises(IO::Error) { decoder.generate(1) }
                expect_raises(IO::Error) { decoder.logits }
                decoder.position.should eq(0)
                expect_raises(ArgumentError) { decoder.prime([] of Int32) }

                # Include a single token, a short window, the widest window,
                # and the exact context limit (the last prediction is unconsumed).
                max_limit = 16 - prompt.size + 1
                limits = max_rows == 1 ? [3] : [1, 3, 8, max_limit]
                limits.each do |limit|
                  current_prompt = limit == 3 ? [45497, 13745, 1044, 50430, 1033, 777] : prompt
                  first = decoder.prime(current_prompt, 1)
                  serial.reset
                  next_id = serial.append(current_prompt, 1)
                  first.should eq(next_id)
                  expect_first_pass_logits(decoder.logits, serial.logits, next_id)
                  expect_raises(ArgumentError) { decoder.generate(0) }
                  expect_raises(ArgumentError) { decoder.generate(max_limit + 1) }
                  result = decoder.generate(limit)
                  expected = [] of Int32
                  limit.times do |i|
                    expected << next_id
                    break if next_id.in?({2, 11}) || i + 1 == limit
                    next_id = serial.append([next_id])
                  end
                  result.ids.should eq(expected)
                  result.accepted.should be <= result.proposed
                  result.rollbacks.should be <= result.blocks
                  result.blocks.should be <= result.proposed
                  result.blocks.should eq(0) if max_rows == 1 || limit == 1
                  result.blocks.should be > 0 if max_rows > 1 && limit == 8
                  decoder.position.should eq(current_prompt.size + result.ids.size - 1)
                  decoder.position.should eq(serial.position)
                  expect_first_pass_logits(decoder.logits, serial.logits, next_id)
                  expect_raises(IO::Error) { decoder.generate(1) }
                end
              ensure
                decoder.close
              end
              expect_raises(IO::Error) { decoder.generate(1) }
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
{% end %}
