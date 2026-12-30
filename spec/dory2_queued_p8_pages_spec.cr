require "spec"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  require "../src/ml/models/dory2/metal/queued_p8_pages"
  require "../src/ml/metal/process_lease"

  private class QueuedPagedP8Probe < ML::Dory2::Metal::QueuedPagedP8Session
    getter submitted : ML::Metal::CommandBuffer?
    property interrupt = false

    private def submit(*, decode_rows : Bool = false, & : ML::Dory2::Metal::Ops ->) : ML::Metal::CommandBuffer
      cmd = super(decode_rows: decode_rows) do |op|
        yield op
        raise IO::Error.new("Injected queued P8 encode failure") if @interrupt && @submitted
      end
      @submitted = cmd if @prior_gdp
      cmd
    end
  end

  private def same_queued_p8_frontier(serial : ML::Dory2::Metal::PagedP8Session,
                                      queued : QueuedPagedP8Probe) : Nil
    queued.position.should eq(serial.position)
    expected = serial.logits
    actual = queued.logits
    expected.size.should eq(131072)
    actual.size.should eq(expected.size)
    a = expected.to_unsafe.as(UInt32*)
    b = actual.to_unsafe.as(UInt32*)
    expected.each_with_index do |value, i|
      raise "Queued P8 logit mismatch at #{i}" unless value.finite? && a[i] == b[i]
    end
  end

  private def scalar_successors(session : ML::Dory2::Metal::PagedP8Session,
                                pending : Int32, count : Int32) : Array(Int32)
    Array(Int32).new(count) do
      pending = session.append([pending])
    end
  end

  describe ML::Dory2::Metal::QueuedPagedP8Session do
    it "preserves dense and paged frontiers across queued steps, checkpoints and failure" do
      path = ENV["DORY2_Q4_GGUF"]?
      pending!("Set DORY2_GPU_TESTS=1 and DORY2_Q4_GGUF") unless path && ENV["DORY2_GPU_TESTS"]? == "1"
      lease = ML::Metal::ProcessLease.acquire
      begin
        pending!("Metal device unavailable") unless ML::Metal::Device.init!
        baseline = ML::MetalBuffer.stats[:live_bytes]
        serial_weights = ML::Dory2::Metal::Weights.new(path.not_nil!)
        begin
          queued_weights = ML::Dory2::Metal::Weights.new(path.not_nil!)
          begin
            serial = ML::Dory2::Metal::PagedP8Session.new(serial_weights, 2, 160)
            begin
              queued = QueuedPagedP8Probe.new(queued_weights, 2, 160)
              begin
                prompt = [10, 25708, 1010, 11, 1010, 10, 3263, 1010, 88427, 2342, 1593, 3403,
                          10693, 1058, 35858, 119685, 1152, 1138, 30549, 11449, 11, 1010, 10, 1503,
                          19464, 1010, 12, 13]

                serial.append(prompt).should eq(queued.append(prompt))
                queued.interrupt = true
                expect_raises(IO::Error, /Injected queued P8 encode failure/) { queued.greedy_steps(3) }
                queued.submitted.not_nil!.completed_successfully?.should be_true
                expect_raises(IO::Error, /Reset Dory2 session/) { queued.logits }
                queued.interrupt = false
                queued.reset
                serial.reset

                first = serial.append(prompt)
                queued.append(prompt).should eq(first)
                expected = [first]
                while expected.size < 10 && !expected.last.in?(2, 11)
                  expected << serial.append([expected.last])
                end
                queued.greedy(10).should eq(expected)
                expected.size.should eq(9)
                expected.last.should eq(11)
                same_queued_p8_frontier(serial, queued)

                # Fixed-step generation continues through EOS and excludes the prefill prediction.
                queued.reset
                serial.reset
                first = serial.append(prompt)
                queued.append(prompt).should eq(first)
                scalar = scalar_successors(serial, first, 12)
                actual = queued.greedy_steps(12)
                actual.should eq(scalar)
                actual.size.should eq(12)
                eos = actual.index(11).not_nil!
                eos.should be < actual.size - 1
                same_queued_p8_frontier(serial, queued)

                serial.reset
                queued.reset
                page_prompt = Array(Int32).new(129) { |i| (i * 193 + 7) % 131072 }
                first = serial.append_and_freeze_p8_pages!(page_prompt, 32, wide_percent: 10,
                  query_rows: 1, chunk: 32)
                queued.append_and_freeze_p8_pages!(page_prompt, 32, wide_percent: 10,
                  query_rows: 1, chunk: 32).should eq(first)
                serial.wide_pages.should eq(queued.wide_pages)
                queued.cold_rows.should eq(96)
                same_queued_p8_frontier(serial, queued)
                expect_raises(ArgumentError) { queued.append_predictions([first]) }
                expect_raises(ArgumentError) { queued.greedy_steps(-1) }
                expect_raises(ArgumentError) { queued.greedy_steps(32) }

                serial.save_checkpoint
                queued.save_checkpoint
                checkpoint_logits = queued.logits
                expected_one = serial.append([first])
                queued.greedy_steps(1).should eq([expected_one])
                same_queued_p8_frontier(serial, queued)
                serial.restore_checkpoint
                queued.restore_checkpoint
                queued.logits.should eq(checkpoint_logits)
                queued.position.should eq(129)
                same_queued_p8_frontier(serial, queued)

                # Saving after the odd swap exercises the opposite active bank.
                serial.save_checkpoint
                queued.save_checkpoint
                expected_two = scalar_successors(serial, first, 2)
                queued.greedy_steps(2).should eq(expected_two)
                same_queued_p8_frontier(serial, queued)
                serial.restore_checkpoint
                queued.restore_checkpoint
                same_queued_p8_frontier(serial, queued)
                position = queued.position
                saved_logits = queued.logits
                queued.greedy_steps(0).should be_empty
                queued.position.should eq(position)
                queued.logits.should eq(saved_logits)

                # A fresh owner can run the same queue without allocating a
                # second representation of the FFN down weights.
                dense = QueuedPagedP8Probe.new(serial_weights, 2, 160, prepare_sparse: false)
                begin
                  dense.layout.layers.each do |layer|
                    serial_weights.sparse_down?("blk.#{layer.physical}.ffn_down.weight").should be_nil
                  end
                  dense.append_and_freeze_p8_pages!(page_prompt, 32, wide_percent: 10,
                    query_rows: 1, chunk: 32).should eq(first)
                  dense.wide_pages.should eq(serial.wide_pages)
                  dense.greedy_steps(2).should eq(scalar_successors(serial, first, 2))
                  same_queued_p8_frontier(serial, dense)
                ensure
                  dense.close
                end
              ensure
                queued.close
              end
            ensure
              serial.close
            end
          ensure
            queued_weights.close
          end
        ensure
          serial_weights.close
        end
        ML::MetalBuffer.stats[:live_bytes].should eq(baseline)
      ensure
        lease.close
      end
    end
  end
{% end %}
