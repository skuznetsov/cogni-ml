require "spec"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  require "../src/ml/models/dory2/metal/session"
  require "../src/ml/metal/process_lease"

  private alias DorySession = ML::Dory2::Metal::Session

  private def dory_bytes(session : DorySession) : Bytes
    row = session.logits
    row.all?(&.finite?).should be_true
    Slice.new(row.to_unsafe, row.size).to_unsafe_bytes.dup
  end

  describe DorySession do
    it "isolates interleaved requests and replays every logit bit after reset and uneven chunks" do
      pending!("Set DORY2_GPU_TESTS=1 and DORY2_GGUF") unless ENV["DORY2_GPU_TESTS"]? == "1"
      lease = ML::Metal::ProcessLease.acquire
      begin
        weights = ML::Dory2::Metal::Weights.new(ENV["DORY2_GGUF"])
        begin
          expect_raises(ArgumentError) { DorySession.new(weights, 0) }
          expect_raises(ArgumentError) { DorySession.new(weights, 2, 4097) }
          a = [1, 42, 123, 456, 789]
          b = [45497, 13745, 1044, 50430, 1033]
          first = DorySession.new(weights, 2, 5)
          begin
            expect_raises(IO::Error) { weights.close }
            expect_raises(IO::Error) { first.logits }
            expect_raises(ArgumentError) { first.append([1, -1]) }
            expect_raises(ArgumentError) { first.append([131072]) }
            expect_raises(ArgumentError) { first.append(a, 17) }
            expect_raises(ArgumentError) { first.append(a, trace: true) }
            first.position.should eq(0)
            first.append(a, 5).should eq(1258)
            fresh = dory_bytes(first)
            expect_raises(ArgumentError) { first.append([42]) }
            first.position.should eq(5)
            first.reset
            expect_raises(IO::Error) { first.logits }
            first.append(b, 3)
            other = dory_bytes(first)
            other.should_not eq(fresh)
            first.reset
            first.append(a, 2).should eq(1258)
            dory_bytes(first).should eq(fresh)
            first.reset
            second = DorySession.new(weights, 2, 5)
            begin
              expected = [1784, 1010, 1063, 11, 1258]
              a.each_with_index do |token, i|
                first.append([token], trace: i == 0).should eq(expected[i])
                if i == 0
                  first.trace_values["result_norm"].size.should eq(3072)
                else
                  expect_raises(IO::Error) { first.trace_values }
                end
                second.append([b[i]])
              end
              dory_bytes(first).should eq(fresh)
              dory_bytes(second).should eq(other)
            ensure
              second.close
            end
          ensure
            first.close
          end
          expect_raises(IO::Error) { first.append([1]) }
        ensure
          weights.close
        end
        expect_raises(IO::Error) { DorySession.new(weights) }
      ensure
        lease.close
      end
    end
  end
{% end %}
