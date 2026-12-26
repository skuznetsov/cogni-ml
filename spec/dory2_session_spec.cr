require "spec"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  require "../src/ml/models/dory2/metal/session"
  require "../src/ml/metal/process_lease"

  private alias DorySession = ML::Dory2::Metal::Session

  # Test-only control that encodes the same wide append in one command buffer.
  private class SingleCommandDorySession < DorySession
    def append_single_command(ids : Array(Int32)) : Nil
      raise "Expected a wide append past 4096" unless ids.size > 1 && @position + ids.size > 4096
      reserve_rows(ids.size)
      command do |op|
        forward(op, ids, @position, :last, false)
      end
      @position += ids.size
      nil
    end
  end

  private def dory_bytes(session : DorySession) : Bytes
    row = session.logits
    row.all?(&.finite?).should be_true
    Slice.new(row.to_unsafe, row.size).to_unsafe_bytes.dup
  end

  private def compare_dory_logits(actual : Array(Float32), expected : Array(Float32)) : Nil
    actual.size.should eq(expected.size)
    max_abs = delta_sq = ref_sq = 0.0
    actual.each_with_index do |value, i|
      ref = expected[i].to_f64
      raise "Nonfinite Dory2 logit" unless ref.finite? && value.finite?
      diff = value.to_f64 - ref
      max_abs = Math.max(max_abs, diff.abs)
      delta_sq += diff * diff
      ref_sq += ref * ref
    end
    max_abs.should be <= 0.02
    Math.sqrt(delta_sq / ref_sq).should be <= 0.0005
  end

  private alias DoryRows = ML::Dory2::Metal::Rows

  describe DoryRows do
    it "bounds each strided column range even when later rows fit the buffer" do
      too_many = DoryRows::MAX_COUNT + 1
      buf = ML::MetalBuffer.new(too_many.to_i64 * 4)
      begin
        full = ML::Dory2::View.new(buf)
        view = full.slice(0, 64)
        rows = DoryRows.new(view, 4, 16, 16)
        part = rows.slice(4, 8).slice(3, 5)
        part[3].offset.should eq(220)
        part[3].size.should eq(20)
        expect_raises(IndexError) { rows[4] }
        expect_raises(IndexError) { rows[-1] }
        expect_raises(ArgumentError) { part.slice(1, 5) }
        expect_raises(ArgumentError) { rows.slice(-1, 1) }
        expect_raises(ArgumentError) { DoryRows.new(view, 4, 8, 16) }
        expect_raises(ArgumentError) { DoryRows.new(view, 4, 16, 17) }
        expect_raises(ArgumentError) { DoryRows.new(view, 4, 17, 16) }
        expect_raises(ArgumentError) { DoryRows.new(full, too_many, 1, 1) }
      ensure
        buf.release
      end
    end
  end

  describe DorySession do
    it "captures projection inputs on both loop visits without changing BF16 outputs" do
      path = ENV["DORY2_GGUF"]?
      pending!("Set DORY2_GPU_TESTS=1 and DORY2_GGUF") unless path && ENV["DORY2_GPU_TESTS"]? == "1"
      lease = ML::Metal::ProcessLease.acquire
      begin
        weights = ML::Dory2::Metal::Weights.new(path.not_nil!)
        begin
          base = DorySession.new(weights, 2, 4)
          begin
            probe = DorySession.new(weights, 2, 4, trace_projection_inputs: true)
            begin
              [10, 25708].each do |token|
                probe.append([token], trace: true).should eq(base.append([token], trace: true))
                (dory_bytes(probe) == dory_bytes(base)).should be_true
                original = base.trace_values
                actual = probe.trace_values
                original.each { |name, values| (actual[name] == values).should be_true }
                (actual["projection-0"] == original["dory_gdp_input-0"]).should be_true
                (actual["ssm_out-0"] == original["dory_gdp_gated_norm-0"]).should be_true
                extra = actual.keys - original.keys
                extra.size.should eq(134)
                probe.layout.layers.each do |layer|
                  next if layer.kind.attention?
                  projection = "projection-#{layer.logical}"
                  key = layer.kind.gdp? ? "ssm_out" : "ffn_down"
                  second = "#{key}-#{layer.logical}"
                  extra.should contain(projection)
                  extra.should contain(second)
                  actual[projection].size.should eq(3072)
                  actual[second].size.should eq(layer.kind.gdp? ? 3072 : 12288)
                  actual[projection].all?(&.finite?).should be_true
                  actual[second].all?(&.finite?).should be_true
                end
              end
              probe.reset
              expect_raises(IO::Error) { probe.trace_values }
              probe.append([10])
              expect_raises(IO::Error) { probe.trace_values }
            ensure
              probe.close
            end
          ensure
            base.close
          end
        ensure
          weights.close
        end
      ensure
        lease.close
      end
    end

    it "replays strict Q4_K_M chunks bitwise and bounds fast prefill and decode errors" do
      path = ENV["DORY2_Q4_GGUF"]?
      pending!("Set DORY2_GPU_TESTS=1 and DORY2_Q4_GGUF") unless path && ENV["DORY2_GPU_TESTS"]? == "1"
      lease = ML::Metal::ProcessLease.acquire
      begin
        weights = ML::Dory2::Metal::Weights.new(path.not_nil!)
        begin
          weights.inspector.quantized?.should be_true
          strict = DorySession.new(weights, 2, 258, strict_prefill: true)
          begin
            fast = DorySession.new(weights, 2, 258)
            begin
              stream = Array(Int32).new(257) { |i| (i * 137 + 1) % 131072 }
              strict.append(stream.first(33), 1)
              serial = dory_bytes(strict)
              strict.reset
              strict.append([131071, 0, 42, 42])
              strict.reset
              strict.append(stream.first(33), 8)
              (dory_bytes(strict) == serial).should be_true
              [2, 7, 8, 9, 16, 17, 28, 31, 32, 33, 63, 64, 65, 96, 128, 257].each do |n|
                strict.reset
                fast.reset
                ids = stream.first(n)
                fast.append(ids).should eq(strict.append(ids))
                compare_dory_logits(fast.logits, strict.logits)
                fast.append([42]).should eq(strict.append([42]))
                compare_dory_logits(fast.logits, strict.logits)
              end
            ensure
              fast.close
            end
          ensure
            strict.close
          end
        ensure
          weights.close
        end
      ensure
        lease.close
      end
    end

    it "coalesces long Q4_K_M commands without changing the tail or subsequent decode" do
      path = ENV["DORY2_Q4_GGUF"]?
      pending!("Set DORY2_GPU_TESTS=1 and DORY2_Q4_GGUF") unless path && ENV["DORY2_GPU_TESTS"]? == "1"
      lease = ML::Metal::ProcessLease.acquire
      begin
        weights = ML::Dory2::Metal::Weights.new(path.not_nil!)
        begin
          baseline = ML::MetalBuffer.stats[:live_bytes]
          session = DorySession.new(weights, 2, 770)
          begin
            ids = Array(Int32).new(769) { |i| (i * 193 + 7) % 131072 }
            # Materialize both terminal outputs, then request only the last
            # one. Dropping the first FFN must leave every state slot intact.
            session.append(ids.first(256))
            session.append(ids[256, 128])
            tail = dory_bytes(session)
            session.append([42])
            continuation = dory_bytes(session)
            session.reset
            session.append(ids.first(384), 256)
            (dory_bytes(session) == tail).should be_true
            session.append([42])
            (dory_bytes(session) == continuation).should be_true
            session.reset
            session.append(ids, 256)
            before = dory_bytes(session)
            session.append([42])
            after = dory_bytes(session)
            small = ML::MetalBuffer.stats[:live_bytes]
            # A non-multiple limit must keep the final one-token reduction.
            session.reset
            session.append(ids, 257)
            (dory_bytes(session) == before).should be_true
            session.append([42])
            (dory_bytes(session) == after).should be_true
            ML::MetalBuffer.stats[:live_bytes].should eq(small)
            session.reset
            session.append(ids)
            session.position.should eq(ids.size)
            (dory_bytes(session) == before).should be_true
            session.append([42])
            (dory_bytes(session) == after).should be_true
            large = ML::MetalBuffer.stats[:live_bytes]
            large.should be > small
            session.reset
            session.append(ids.first(32))
            ML::MetalBuffer.stats[:live_bytes].should eq(large)
          ensure
            session.close
          end
          ML::MetalBuffer.stats[:live_bytes].should eq(baseline)
        ensure
          weights.close
        end
      ensure
        lease.close
      end
    end

    it "splits inline token IDs inside wide Q4_K_M commands and preserves all continuation logits" do
      path = ENV["DORY2_Q4_GGUF"]?
      pending!("Set DORY2_GPU_TESTS=1 and DORY2_Q4_GGUF") unless path && ENV["DORY2_GPU_TESTS"]? == "1"
      lease = ML::Metal::ProcessLease.acquire
      begin
        weights = ML::Dory2::Metal::Weights.new(path.not_nil!)
        begin
          baseline = ML::MetalBuffer.stats[:live_bytes]
          session = DorySession.new(weights, 2, 2060)
          begin
            session.default_chunk.should eq(2048)
            ids = Array(Int32).new(2049) { |i| (i * 193 + 7) % 131072 }
            ids[1023], ids[1024] = 131071, 0
            # Exercise the 64-row GEMM tail, both full inline ID bindings,
            # and a one-token tail that must keep the decode reduction.
            [1088, 1344, 1920, 2048, 2049].each do |n|
              replay = ->(chunk : Int32) {
                session.reset
                session.append([1, 42, 17])
                session.append(ids.first(n), chunk)
                session.position.should eq(n + 3)
                rows = [dory_bytes(session)]
                [921, 42, 131071].each do |id|
                  session.append([id])
                  rows << dory_bytes(session)
                end
                rows
              }
              expected = replay.call(1024)
              small = ML::MetalBuffer.stats[:live_bytes]
              (replay.call(session.default_chunk) == expected).should be_true
              if n == 1088
                # Crossing 1024 rows must grow the workspace, with no second
                # allocation for the independent GDP and FFN layer outputs.
                growth = ML::MetalBuffer.stats[:live_bytes] - small
                growth.should be > 0
                growth.should be < 200_i64 * 1024 * 1024
              end
            end
          ensure
            session.close
          end
          ML::MetalBuffer.stats[:live_bytes].should eq(baseline)
        ensure
          weights.close
        end
      ensure
        lease.close
      end
    end

    it "crosses 4096 without changing the prefix or leaking stale KV after reset" do
      path = ENV["DORY2_Q4_GGUF"]?
      pending!("Set DORY2_GPU_TESTS=1 and DORY2_Q4_GGUF") unless path && ENV["DORY2_GPU_TESTS"]? == "1"
      lease = ML::Metal::ProcessLease.acquire
      begin
        weights = ML::Dory2::Metal::Weights.new(path.not_nil!)
        begin
          before = ML::MetalBuffer.stats[:live_bytes]
          prefix = Array(Int32).new(4096) { |i| (5743 * i + 97 + 41 * (i // 29)) % 131072 }
          control = DorySession.new(weights)
          begin
            control.context.should eq(4096)
            control.append(prefix)
            expected = dory_bytes(control)
          ensure
            control.close
          end
          long = DorySession.new(weights, 2, 4097)
          begin
            long.append(prefix)
            (dory_bytes(long) == expected).should be_true
            long.append([42])
            long.position.should eq(4097)
            last = dory_bytes(long)
            expect_raises(ArgumentError, "Dory2 context exceeded") { long.append([17]) }
            long.position.should eq(4097)
            (dory_bytes(long) == last).should be_true
            long.reset
            long.append(prefix)
            (dory_bytes(long) == expected).should be_true
            long.append([42])
            (dory_bytes(long) == last).should be_true
          ensure
            long.close
          end
          ML::MetalBuffer.stats[:live_bytes].should eq(before)
        ensure
          weights.close
        end
      ensure
        lease.close
      end
    end

    it "preserves wide long-context logits across split and single commands" do
      path = ENV["DORY2_Q4_GGUF"]?
      pending!("Set DORY2_GPU_TESTS=1 and DORY2_Q4_GGUF") unless path && ENV["DORY2_GPU_TESTS"]? == "1"
      lease = ML::Metal::ProcessLease.acquire
      begin
        weights = ML::Dory2::Metal::Weights.new(path.not_nil!)
        begin
          weights.inspector.quantized?.should be_true
          session = SingleCommandDorySession.new(weights, 2, 4225)
          begin
            prefix = Array(Int32).new(4096) { |i| (5743 * i + 97 + 41 * (i // 29)) % 131072 }
            tail = Array(Int32).new(128) { |i| (193 * i + 7) % 131072 }
            session.append(prefix)
            prefix_logits = dory_bytes(session)
            session.append_single_command(tail)
            session.position.should eq(4224)
            tail_logits = dory_bytes(session)
            next_token = session.append([42])
            next_logits = dory_bytes(session)

            session.reset
            session.append(prefix)
            (dory_bytes(session) == prefix_logits).should be_true
            session.append(tail)
            session.position.should eq(4224)
            (dory_bytes(session) == tail_logits).should be_true
            session.append([42]).should eq(next_token)
            (dory_bytes(session) == next_logits).should be_true
          ensure
            session.close
          end
        ensure
          weights.close
        end
      ensure
        lease.close
      end
    end

    it "isolates interleaved requests and replays every logit bit after reset and uneven chunks" do
      pending!("Set DORY2_GPU_TESTS=1 and DORY2_GGUF") unless ENV["DORY2_GPU_TESTS"]? == "1"
      lease = ML::Metal::ProcessLease.acquire
      begin
        weights = ML::Dory2::Metal::Weights.new(ENV["DORY2_GGUF"])
        begin
          expect_raises(ArgumentError) { DorySession.new(weights, 0) }
          expect_raises(ArgumentError) { DorySession.new(weights, 2, 0) }
          expect_raises(ArgumentError) { DorySession.new(weights, 2, 262145) }
          a = [1, 42, 123, 456, 789]
          b = [45497, 13745, 1044, 50430, 1033]
          first = DorySession.new(weights, 2, 5, strict_prefill: true)
          begin
            expect_raises(IO::Error) { weights.close }
            expect_raises(IO::Error) { first.logits }
            expect_raises(ArgumentError) { first.append([1, -1]) }
            expect_raises(ArgumentError) { first.append([131072]) }
            expect_raises(ArgumentError) { first.append(a, DorySession::MAX_CHUNK + 1) }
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
            second = DorySession.new(weights, 2, 5, strict_prefill: true)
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

          # Cross projection tiles and user-selected command boundaries.
          long = DorySession.new(weights, 2, 66, strict_prefill: true)
          begin
            ids = Array(Int32).new(65) { |i| 137 * i + 1 }
            long.append(ids, 1)
            expected = dory_bytes(long)
            long.append([42])
            after = dory_bytes(long)
            [3, 8, 9, 15, 16, 28, 31, 32, 33, 63, 64].each do |chunk|
              long.reset
              long.append(ids, chunk)
              (dory_bytes(long) == expected).should be_true
              long.append([42])
              (dory_bytes(long) == after).should be_true
            end
          ensure
            long.close
          end

          # Compare the optimized path and a subsequent decode against
          # strict execution. Include a one-row tail and a long attention prefix.
          strict = DorySession.new(weights, 2, 2049, strict_prefill: true)
          begin
            fast = DorySession.new(weights, 2, 2049)
            begin
              stream = Array(Int32).new(2048) { |i| (i * 137 + 1) % 131072 }
              [2, 5, 8, 9, 16, 17, 28, 32, 33, 48, 49, 64, 95, 96, 128, 255, 256, 257, 512, 824, 2048].each do |n|
                ids = stream.first(n)
                strict.reset
                fast.reset
                fast.append(ids).should eq(strict.append(ids))
                compare_dory_logits(fast.logits, strict.logits)
                fast.append([42]).should eq(strict.append([42]))
                compare_dory_logits(fast.logits, strict.logits)
              end
              replay = dory_bytes(fast)
              fast.reset
              fast.append(stream)
              fast.append([42])
              (dory_bytes(fast) == replay).should be_true
            ensure
              fast.close
            end
          ensure
            strict.close
          end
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
