require "spec"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  require "../src/ml/models/dory2/metal/queued_k6"
  require "../src/ml/metal/process_lease"

  describe ML::Dory2::Metal::QueuedK6Session do
    it "preserves the hot frontier through a partial page, odd queued steps and rollback" do
      path = ENV["DORY2_Q4_GGUF"]?
      pending!("Set DORY2_GPU_TESTS=1 and DORY2_Q4_GGUF") unless path && ENV["DORY2_GPU_TESTS"]? == "1"
      lease = ML::Metal::ProcessLease.acquire
      begin
        pending!("Metal device unavailable") unless ML::Metal::Device.init!
        baseline = ML::MetalBuffer.stats[:live_bytes]
        weights = ML::Dory2::Metal::Weights.new(path.not_nil!)
        begin
          session = ML::Dory2::Metal::QueuedK6Session.new(weights, 2, 210, prepare_sparse: false)
          begin
            ids = Array(Int32).new(171) { |i| (i * 193 + 7) % 131072 }
            first = session.append(ids)
            dense = session.logits
            session.kv_bytes.should eq(9_i64 * 210 * 4096)
            session.save_checkpoint
            expect_raises(IO::Error, /checkpoint/) { session.freeze_k6!(40) }
            session.restore_checkpoint
            expect_raises(ArgumentError) { session.freeze_k6!(171) }
            expect_raises(ArgumentError) { session.freeze_k6!(-1) }
            session.freeze_k6!(40)
            session.kv_bytes.should eq(9_i64 * (3 * 8 * 13824 + (210 - 131) * 4096))
            session.position.should eq(171)
            session.logits.should eq(dense)
            expect_raises(IO::Error, /already frozen/) { session.freeze_k6!(40) }
            expect_raises(IO::Error, /reset/) { session.reset }
            expect_raises(ArgumentError) { session.append([first, first]) }
            expect_raises(ArgumentError) { session.append_predictions([first]) }

            session.save_checkpoint
            queued = session.greedy_steps(3)
            target = session.logits
            session.position.should eq(174)
            session.restore_checkpoint
            session.position.should eq(171)
            session.logits.should eq(dense)
            pending = first
            scalar = Array(Int32).new(3) { pending = session.append([pending]) }
            scalar.should eq(queued)
            session.logits.should eq(target)
            session.save_checkpoint
            final = session.greedy_steps(1)
            session.restore_checkpoint
            session.logits.should eq(target)
            session.greedy_steps(1).should eq(final)
          ensure
            session.close
          end
        ensure
          weights.close
        end
        ML::MetalBuffer.stats[:live_bytes].should eq(baseline)
      ensure
        lease.close
      end
    end
  end
{% end %}
