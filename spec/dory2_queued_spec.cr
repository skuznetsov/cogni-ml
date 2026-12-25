require "spec"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  require "../src/ml/models/dory2/metal/queued"
  require "../src/ml/metal/process_lease"

  private class QueuedDoryProbe < ML::Dory2::Metal::QueuedSession
    getter submitted : ML::Metal::CommandBuffer?
    property interrupt = false
    property invalid_scores : ML::MetalBuffer?

    private def submit(*, decode_rows : Bool = false, & : ML::Dory2::Metal::Ops ->) : ML::Metal::CommandBuffer
      cmd = super(decode_rows: decode_rows) do |op|
        yield op
        raise IO::Error.new("Injected queued encode failure") if @interrupt && @submitted
        if buffer = @invalid_scores
          scores = ML::GGUF::Qwen4::Metal::ExpertProjection::View.new(buffer, 0_i64, 131072_i64 * 4)
          @argmax.not_nil!.encode(op.encoder, scores)
          @invalid_scores = nil
        end
      end
      @submitted = cmd if @prior_gdp
      cmd
    end
  end

  private def same_queued_frontier(serial : ML::Dory2::Metal::Session, queued : QueuedDoryProbe)
    queued.position.should eq(serial.position)
    expected, actual = serial.logits, queued.logits
    expected.size.should eq(131072)
    actual.size.should eq(expected.size)
    a, b = expected.to_unsafe.as(UInt32*), actual.to_unsafe.as(UInt32*)
    expected.each_with_index do |value, i|
      raise "Queued logit mismatch at #{i}" unless value.finite? && a[i] == b[i]
    end
  end

  private def queued_replay(serial : ML::Dory2::Metal::Session, queued : QueuedDoryProbe,
                            prompt : Array(Int32), limit : Int32)
    serial.reset
    queued.reset
    token = serial.append(prompt)
    queued.append(prompt).should eq(token)
    expected = [token]
    while expected.size < limit && !expected.last.in?(2, 11)
      expected << serial.append([expected.last])
    end
    actual = queued.greedy(limit)
    actual.should eq(expected)
    same_queued_frontier(serial, queued)
    # Overwrite any speculative KV slot with a different input. A leaked
    # suffix can have the right position and logits but the wrong recurrence.
    [42, 1024, 1152, 13].each do |id|
      break if queued.position == queued.context
      queued.append([id]).should eq(serial.append([id]))
      same_queued_frontier(serial, queued)
    end
    actual
  end

  describe ML::Dory2::Metal::QueuedSession do
    it "keeps the scalar frontier on both banks, drains failed work and stops exactly at EOS" do
      path = ENV["DORY2_Q4_GGUF"]?
      pending!("Set DORY2_GPU_TESTS=1 and DORY2_Q4_GGUF") unless path && ENV["DORY2_GPU_TESTS"]? == "1"
      lease = ML::Metal::ProcessLease.acquire
      begin
        weights = ML::Dory2::Metal::Weights.new(path.not_nil!)
        begin
          serial = ML::Dory2::Metal::Session.new(weights, 2, 136)
          begin
            queued = QueuedDoryProbe.new(weights, 2, 136)
            begin
              prompt = [10, 25708, 1010, 11, 1010, 10, 3263, 1010, 88427, 2342, 1593, 3403,
                        10693, 1058, 35858, 119685, 1152, 1138, 30549, 11449, 11, 1010, 10, 1503,
                        19464, 1010, 12, 13]
              expect_raises(IO::Error, /No Dory2 output/) { queued.greedy(2) }
              first = queued.append(prompt)
              expect_raises(ArgumentError) { queued.greedy(0) }
              expect_raises(ArgumentError) { queued.greedy(queued.context - queued.position + 2) }
              queued.greedy(1).should eq([first])
              queued.interrupt = true
              expect_raises(IO::Error, /Injected queued encode failure/) { queued.greedy(3) }
              queued.submitted.not_nil!.completed_successfully?.should be_true
              expect_raises(IO::Error, /Reset Dory2 session/) { queued.logits }
              expect_raises(IO::Error, /Reset Dory2 session/) { queued.append([42]) }
              queued.interrupt = false

              # The embedding may see an invalid ID before CPU validation.
              # Even then the successor must finish safely and be discarded.
              queued.reset
              queued.append(prompt)
              bad = ML::MetalBuffer.from_array(Array(Float32).new(131072, Float32::NAN))
              begin
                queued.invalid_scores = bad
                expect_raises(IO::Error, /non-finite logit/) { queued.greedy(3) }
                queued.submitted.not_nil!.completed_successfully?.should be_true
                expect_raises(IO::Error, /Reset Dory2 session/) { queued.greedy(1) }
              ensure
                bad.release
              end

              [1, 2, 3, 8, 9, 10, 43].each do |limit|
                ids = queued_replay(serial, queued, prompt, limit)
                ids.size.should eq(Math.min(limit, 9))
                ids.last.should eq(11) if limit >= 9
              end
              # Shift EOS by one position, then put it at the prefill head.
              ids = queued_replay(serial, queued, prompt + [first], 43)
              ids.size.should eq(8)
              ids.last.should eq(11)
              queued_replay(serial, queued, prompt + [first] + ids[0...-1], 3).should eq([11])

              # Cross the split-attention threshold and fill the final KV slot.
              long = Array(Int32).new(127) { |i| [22177, 1044, 4304, 1033, 3149][i % 5] }
              queued_replay(serial, queued, long, 10).size.should eq(10)
              queued.position.should eq(queued.context)
            ensure
              queued.close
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
