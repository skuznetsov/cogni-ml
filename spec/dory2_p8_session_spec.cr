require "spec"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  require "../src/ml/models/dory2/metal/p8_session"
  require "../src/ml/metal/process_lease"

  # Fail after the first isolated slot has actually run. A subsequent
  # retry must still see an intact, uncompressed session and no checkpoint.
  private class P8ReadbackFailure < ML::Dory2::Metal::P8Session
    @reads = 0

    def logits : Array(Float32)
      @reads += 1
      raise IO::Error.new("Injected P8 readback failure") if @reads == 3
      super
    end
  end

  private def p8_session_logits(session : ML::Dory2::Metal::P8Session) : Array(UInt32)
    session.logits.map do |value|
      raise "Nonfinite Dory2 logit" unless value.finite?
      value.unsafe_as(UInt32)
    end
  end

  describe ML::Dory2::Metal::P8Session do
    it "retries the whole slot when the final staging chunk needs eight exceptions" do
      pending!("Set DORY2_GPU_TESTS=1") unless ENV["DORY2_GPU_TESTS"]? == "1"
      lease = ML::Metal::ProcessLease.acquire
      buffers = [] of ML::MetalBuffer
      begin
        pending!("Metal device unavailable") unless ML::Metal::Device.init!
        baseline = ML::MetalBuffer.stats[:live_bytes]
        count = 257
        source = ML::MetalBuffer.new(count.to_i64 * 4096)
        buffers << source
        levels = ML::MetalBuffer.from_array(ML::Dory2::Metal::P8Codec.levels)
        buffers << levels
        halves = Slice.new(source.contents.as(UInt16*), count * 2048)
        halves.fill(0_u16)
        8.times { |i| halves[256 * 2048 + i] = i.even? ? 0x5641_u16 : 0xd641_u16 }
        prefix = ML::Dory2::Metal::P8Prefix.pack(ML::Dory2::View.new(source), ML::Dory2::View.new(levels), count)
        buffers << prefix.packed.buffer
        prefix.compact?.should be_false
        prefix.rows.should eq(count)
        expected = Bytes.new(count * 2560)
        ML::Dory2::Metal::P8Codec.pack!(halves, expected)
        Slice.new(prefix.packed.buffer.contents.as(UInt8*), expected.size).should eq(expected)
        ML::MetalBuffer.stats[:live_bytes].should eq(baseline + buffers.sum(0_i64, &.size))
      ensure
        buffers.reverse_each(&.release)
        lease.close
      end
    end

    it "releases dense KV, preserves protected slots, and replays a checkpoint" do
      path = ENV["DORY2_Q4_GGUF"]?
      pending!("Set DORY2_GPU_TESTS=1 and DORY2_Q4_GGUF") unless path && ENV["DORY2_GPU_TESTS"]? == "1"
      lease = ML::Metal::ProcessLease.acquire
      begin
        pending!("Metal device unavailable") unless ML::Metal::Device.init!
        weights = ML::Dory2::Metal::Weights.new(path.not_nil!)
        begin
          baseline = ML::MetalBuffer.stats[:live_bytes]
          prompt = Array(Int32).new(192) { |i| (193 * i + 7) % 131072 }
          context = 208
          hot = 16
          session = ML::Dory2::Metal::P8Session.new(weights, 2, context)
          begin
            slots = session.layout.kv_slots
            slots.should be > 2
            expect_raises(ArgumentError) { session.freeze_p8!(hot) }
            session.append(prompt, 32)
            session.position.should eq(prompt.size)
            before_logits = p8_session_logits(session)
            dense_bytes = slots.to_i64 * context * 4096
            session.kv_bytes.should eq(dense_bytes)
            before = ML::MetalBuffer.stats[:live_bytes]
            expect_raises(ArgumentError) { session.freeze_p8!(-1) }
            expect_raises(ArgumentError) { session.freeze_p8!(prompt.size) }
            {0, -1, ML::Dory2::Metal::Session::MAX_CONTEXT}.each do |bad|
              expect_raises(ArgumentError) { session.freeze_p8!(hot, wide_from_cold_rows: bad) }
            end
            {[0, 0], [-1], [slots], Array(Int32).new(slots) { |i| i }}.each do |invalid|
              expect_raises(ArgumentError) { session.freeze_p8!(hot, fp16_slots: invalid) }
            end
            expect_raises(ArgumentError) { session.freeze_p8!(hot, protect: slots) }
            expect_raises(ArgumentError) { session.freeze_p8!(hot, protect: 1, fp16_slots: [0]) }
            session.save_checkpoint
            expect_raises(IO::Error) { session.freeze_p8!(hot, fp16_slots: [0, 2]) }
            session.discard_checkpoint
            ML::MetalBuffer.stats[:live_bytes].should eq(before)
            session.position.should eq(prompt.size)
            p8_session_logits(session).should eq(before_logits)

            # The cutoff excludes hot rows, even at this prompt length.
            session.freeze_p8!(hot, fp16_slots: [0, 2], wide_from_cold_rows: prompt.size)
            cold = prompt.size - hot
            compact = session.compact_slots
            compact.should_not be_empty
            (compact & [0, 2]).should be_empty
            active = slots - 2
            packed = cold.to_i64 * (compact.size * 2304 + (active - compact.size) * 2560)
            expected = 2_i64 * context * 4096 + active * (context - cold).to_i64 * 4096 + packed + 1024
            session.kv_bytes.should eq(expected)
            # No original dense buffers remain for the converted slots.
            ML::MetalBuffer.stats[:live_bytes].should eq(before - dense_bytes + expected)
            expect_raises(IO::Error) { session.freeze_p8!(hot) }
            expect_raises(IO::Error) { session.reset }
            expect_raises(ArgumentError) { session.append([1, 2]) }
            expect_raises(ArgumentError) { session.append_predictions([1, 2]) }

            session.save_checkpoint
            expect_raises(IO::Error) { session.save_checkpoint }
            ids = [921, 42, 131071]
            expected_rows = ids.map do |id|
              token = session.append([id])
              {token, p8_session_logits(session)}
            end
            session.restore_checkpoint
            session.position.should eq(prompt.size)
            expect_raises(IO::Error) { session.restore_checkpoint }
            ids.each_with_index do |id, i|
              session.append([id]).should eq(expected_rows[i][0])
              p8_session_logits(session).should eq(expected_rows[i][1])
            end
            session.position.should eq(prompt.size + ids.size)
          ensure
            session.close
          end
          ML::MetalBuffer.stats[:live_bytes].should eq(baseline)

          failing = P8ReadbackFailure.new(weights, 2, context)
          begin
            failing.append(prompt)
            before_failure = ML::MetalBuffer.stats[:live_bytes]
            expect_raises(IO::Error, "Injected P8 readback failure") { failing.freeze_p8!(hot, protect: 2) }
            failing.position.should eq(prompt.size)
            ML::MetalBuffer.stats[:live_bytes].should eq(before_failure)
            failing.kv_bytes.should eq(failing.layout.kv_slots.to_i64 * context * 4096)
            failing.freeze_p8!(hot, protect: 2).size.should eq(2)
          ensure
            failing.close
          end

          # The calibration probes must leave the original frontier intact.
          # Straddle the inclusive cutoff with no pre-existing hot rows.
          # Wide must preserve both calibration and every decode logit.
          # Replay the selected map with default CPU packing as a control.
          keep = [] of Int32
          reference = [] of Array(UInt32)
          cold = prompt.size
          compact_slots = [] of Int32
          packed_bytes = 0_i64
          3.times do |pass|
            trial = ML::Dory2::Metal::P8Session.new(weights, 2, context)
            begin
              token = trial.append(prompt)
              untouched = p8_session_logits(trial)
              case pass
              when 0
                keep = trial.freeze_p8!(0, protect: 2, refine: true, wide_from_cold_rows: cold + 1)
                keep.uniq.size.should eq(2)
                compact_slots = trial.compact_slots
                compact_slots.should_not be_empty
                packed_bytes = trial.kv_bytes
              when 1
                trial.freeze_p8!(0, protect: 2, refine: true, wide_from_cold_rows: cold).should eq(keep)
                trial.compact_slots.should be_empty
                trial.kv_bytes.should eq(packed_bytes + 256_i64 * cold * compact_slots.size)
              else
                trial.freeze_p8!(0, fp16_slots: keep, refine: true, gpu: false).should eq(keep)
                trial.compact_slots.should eq(compact_slots)
                trial.kv_bytes.should eq(packed_bytes)
              end
              trial.position.should eq(prompt.size)
              p8_session_logits(trial).should eq(untouched)
              3.times do |i|
                token = trial.append([token])
                if pass == 0
                  reference << p8_session_logits(trial)
                else
                  p8_session_logits(trial).should eq(reference[i])
                end
              end
            ensure
              trial.close
            end
            ML::MetalBuffer.stats[:live_bytes].should eq(baseline)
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
