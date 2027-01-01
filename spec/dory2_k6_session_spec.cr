require "spec"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  require "../src/ml/models/dory2/metal/queued_k6"
  require "../src/ml/metal/process_lease"

  private class K6SplitCaptureSession < ML::Dory2::Metal::QueuedK6Session
    def capture_counts
      @page_query_hits.dup
    end

    def early_capture_counts
      @early_query_hits.dup
    end

    def capture_bounds
      {@page_query_start, @page_query_span, @early_query_start, @early_query_span}
    end

    def split_capture_bounds
      {@early_query_start, @early_query_span, @page_query_start, @page_query_span}
    end

    def capture_buffer_ids
      {@early_queries.map { |view| view.buffer.object_id }, @page_queries.map { |view| view.buffer.object_id }}
    end

    def early_query_for_test(index : Int32) : ML::Dory2::View
      captured_early_queries(index)
    end

    def final_query_for_test(index : Int32) : ML::Dory2::View
      captured_page_queries(index)
    end

    def kv_for_test(index : Int32) : ML::Dory2::View
      @kv[index]
    end
  end

  private class K6ReadbackFailure < K6SplitCaptureSession
    property reads_until_failure = 0

    def logits : Array(Float32)
      row = super
      if @reads_until_failure > 0
        @reads_until_failure -= 1
        raise IO::Error.new("Injected K6 readback failure") if @reads_until_failure == 0
      end
      row
    end
  end

  describe ML::Dory2::Metal::K6SignedChoice do
    it "serializes only the signed trial summary fields" do
      choice = ML::Dory2::Metal::K6SignedChoice.new(
        [17, 5, 6], [5, 6, 7], [4, 3, 2], [1.0, 0.5, 0.25], [0.75, 0.25, -0.25],
        [] of Array(Float64), [] of Float64, [] of Array(Int32), 0, 0,
      )
      JSON.parse(choice.to_json).as_h.keys.sort.should eq(
        ["combined", "dense", "inputs", "proposal", "runner", "seed", "singles", "swaps", "top", "winner"],
      )
    end
  end

  describe ML::Dory2::Metal::QueuedK6Session do
    it "replays a known token on independent maps without advancing the queued frontier" do
      path = ENV["DORY2_Q4_GGUF"]?
      pending!("Set DORY2_GPU_TESTS=1 and DORY2_Q4_GGUF") unless path && ENV["DORY2_GPU_TESTS"]? == "1"
      lease = ML::Metal::ProcessLease.acquire
      begin
        pending!("Metal device unavailable") unless ML::Metal::Device.init!
        baseline = ML::MetalBuffer.stats[:live_bytes]
        weights = ML::Dory2::Metal::Weights.new(path.not_nil!)
        begin
          ids = Array(Int32).new(561) { |i| (i * 193 + 7) % 131072 }
          token = 103
          # The last page is partial. Compare all trial logits on a common
          # top-two pair and the entire subsequent trajectory after rollback.
          logits = {} of String => Array(Float32)
          maps = {} of String => Array(Array(UInt8))
          sequences = {} of String => Array(Int32)
          final = {} of String => Array(Float32)
          {"fp16", "k46-out", "k46-early", "k46-logit"}.each do |name|
            session = K6SplitCaptureSession.new(weights, 2, 601, prepare_sparse: false)
            begin
              if name == "k46-logit"
                session.capture_split_queries!(561, 40)
                session.append(ids)
                session.save_checkpoint
                expect_raises(IO::Error, /checkpoint/) { session.freeze_k6_logit!(40, token) }
                session.restore_checkpoint
                session.page_modes.should be_empty
                session.logit_choice.should be_nil
                session.reset

                session.capture_split_queries!(561, 40)
                session.append(ids)
                expect_raises(ArgumentError) { session.freeze_k6_logit!(40, 131072) }
                session.position.should eq(561)
                session.page_modes.should be_empty
                session.logit_choice.should be_nil
                session.reset

                session.capture_split_queries!(561, 40)
                session.append(ids)
                expect_raises(ArgumentError) { session.freeze_k6_pages!(40, name) }
                session.page_modes.should be_empty
                session.reset
              end
              if name == "k46-out"
                session.capture_page_queries!(561)
              elsif name != "fp16"
                session.capture_split_queries!(561, 40)
              end
              first = session.append(ids)
              before = session.logits
              if name == "k46-logit"
                session.freeze_k6_logit!(40, token)
                info = session.logit_choice.not_nil!
                info.token.should eq(token)
                ref = logits["fp16"]
                top = ref.index(ref.max).not_nil!
                runner = (0...ref.size).reject { |i| i == top }.max_by { |i| ref[i] }
                {info.top, info.runner}.should eq({top, runner})
                margins = logits.transform_values { |row| row[top].to_f64 - row[runner].to_f64 }
                dense = margins["fp16"]
                early = margins["k46-early"]
                late = margins["k46-out"]
                {info.dense_margin, info.early_margin, info.late_margin}.should eq({dense, early, late})
                winner = (early - dense).abs < (late - dense).abs ? "k46-early" : "k46-out"
                info.winner.should eq(winner)
                session.page_modes.should eq(maps[winner])
              elsif name == "k46-early"
                plan = ML::Dory2::Metal::K6PagePlan.new(521, 601, name)
                expected = Array.new(9) do |slot|
                  scores = ML::Dory2::Metal::K6PagesPrefix.output_scores(session.kv_for_test(slot),
                    521, 553, session.early_query_for_test(slot), 8)
                  plan.select(slot, scores)
                end
                session.freeze_k6_pages!(40, name)
                session.page_modes.should eq(expected)
                session.page_modes.should_not eq(maps["k46-out"])
              elsif name == "k46-out"
                session.freeze_k6_pages!(40, name)
              end
              session.logit_choice.should be_nil unless name == "k46-logit"
              session.page_modes_retained_bytes.should eq(name == "fp16" ? 0 : 9 * 9 * 8 // 4)
              session.position.should eq(561)
              session.logits.should eq(before)
              session.greedy(1).should eq([first])
              if name != "fp16"
                plan = ML::Dory2::Metal::K6PagePlan.new(521, 601, name)
                session.kv_bytes.should eq(9_i64 * (plan.bytes + 80 * 4096))
                maps[name] = session.page_modes
              end
              session.save_checkpoint
              session.append([token])
              logits[name] = session.logits
              session.restore_checkpoint
              sequences[name] = session.greedy_steps(3)
              final[name] = session.logits
              if info = session.logit_choice
                logits[name].should eq(logits[info.winner])
                sequences[name].should eq(sequences[info.winner])
                final[name].should eq(final[info.winner])
              end
            ensure
              session.close
            end
          end

          # Fail *after* the first packed forward. The session must still
          # own the dense cache, without a live checkpoint or trial state.
          failed = K6ReadbackFailure.new(weights, 2, 601, prepare_sparse: false)
          begin
            failed.capture_split_queries!(561, 40)
            failed.append(ids)
            dense = failed.logits
            failed.reads_until_failure = 2
            expect_raises(IO::Error, /Injected/) { failed.freeze_k6_logit!(40, token) }
            failed.position.should eq(561)
            failed.kv_bytes.should eq(9_i64 * 601 * 4096)
            failed.page_modes.should be_empty
            failed.page_modes_retained_bytes.should eq(0)
            failed.logit_choice.should be_nil
            failed.logits.should eq(dense)
            failed.save_checkpoint
            failed.append([token])
            failed.logits.should eq(logits["fp16"])
            failed.restore_checkpoint
            failed.greedy_steps(3).should eq(sequences["fp16"])
            failed.logits.should eq(final["fp16"])
          ensure
            failed.close
          end
        ensure
          weights.close
        end
        ML::MetalBuffer.stats[:live_bytes].should eq(baseline)
      ensure
        lease.close
      end
    end

    it "measures signed swaps on one fixed three-input replay and publishes only the measured winner" do
      path = ENV["DORY2_Q4_GGUF"]?
      pending!("Set DORY2_GPU_TESTS=1 and DORY2_Q4_GGUF") unless path && ENV["DORY2_GPU_TESTS"]? == "1"
      lease = ML::Metal::ProcessLease.acquire
      begin
        pending!("Metal device unavailable") unless ML::Metal::Device.init!
        baseline = ML::MetalBuffer.stats[:live_bytes]
        weights = ML::Dory2::Metal::Weights.new(path.not_nil!)
        begin
          session = K6SplitCaptureSession.new(weights, 2, 601, prepare_sparse: false)
          begin
            ids = Array(Int32).new(561) { |i| (i * 193 + 7) % 131072 }
            token = 103
            session.capture_split_queries!(561, 40)
            session.append(ids)
            dense = session.logits

            rows = 521
            plan = ML::Dory2::Metal::K6PagePlan.new(rows, 601, "k46-signed")
            early = Array.new(9) do |slot|
              scores = ML::Dory2::Metal::K6PagesPrefix.output_scores(session.kv_for_test(slot), rows,
                553, session.early_query_for_test(slot), 8)
              plan.select(slot, scores)
            end
            late = Array.new(9) do |slot|
              scores = ML::Dory2::Metal::K6PagesPrefix.output_scores(session.kv_for_test(slot), rows,
                561, session.final_query_for_test(slot), 8)
              plan.select(slot, scores)
            end
            swaps = ML::Dory2::Metal::K6SignedPlan.swaps(early, late)

            session.freeze_k6_signed!(40, token)
            choice = session.signed_choice.not_nil!
            choice.inputs[0].should eq(token)
            choice.inputs[1..2].should eq(choice.top[0..1])
            {choice.top.size, choice.runner.size, choice.dense.size, choice.seed.size}.should eq({3, 3, 3, 3})
            choice.top.each_with_index { |top, i| top.should_not eq(choice.runner[i]) }
            choice.swaps.should eq(swaps.map { |swap| [swap.visit, swap.left, swap.right] })
            choice.singles.size.should eq(swaps.size)
            choice.combined.size.should eq(choice.proposal.popcount > 1 ? 3 : 0)
            expected = ML::Dory2::Metal::K6SignedPlan.apply(early, swaps, choice.winner)
            session.page_modes.should eq(expected)
            session.page_modes_retained_bytes.should eq(9 * plan.entries // 4)
            session.kv_bytes.should eq(9_i64 * (plan.bytes + 80 * 4096))
            session.position.should eq(561)
            session.logits.should eq(dense)

            session.save_checkpoint
            session.append([token])
            actual = session.logits
            session.restore_checkpoint
            session.position.should eq(561)
            session.logits.should eq(dense)
            actual.size.should eq(131072)
          ensure
            session.close
          end

          tight = K6SplitCaptureSession.new(weights, 2, 601, prepare_sparse: false)
          begin
            ids = Array(Int32).new(599) { |i| (i * 193 + 7) % 131072 }
            tight.capture_split_queries!(599, 40)
            tight.append(ids)
            dense = tight.logits
            expect_raises(ArgumentError, /replay capacity/) { tight.freeze_k6_signed!(40, 103) }
            tight.position.should eq(599)
            tight.page_modes.should be_empty
            tight.signed_choice.should be_nil
            tight.logits.should eq(dense)
          ensure
            tight.close
          end

          failed = K6ReadbackFailure.new(weights, 2, 601, prepare_sparse: false)
          begin
            ids = Array(Int32).new(561) { |i| (i * 193 + 7) % 131072 }
            failed.capture_split_queries!(561, 40)
            failed.append(ids)
            dense = failed.logits
            failed.reads_until_failure = 5
            expect_raises(IO::Error, /Injected/) { failed.freeze_k6_signed!(40, 103) }
            failed.position.should eq(561)
            failed.kv_bytes.should eq(9_i64 * 601 * 4096)
            failed.page_modes.should be_empty
            failed.signed_choice.should be_nil
            failed.logits.should eq(dense)
            failed.save_checkpoint
            failed.append([103])
            failed.restore_checkpoint
            failed.position.should eq(561)
            failed.logits.should eq(dense)
          ensure
            failed.close
          end
        ensure
          weights.close
        end
        ML::MetalBuffer.stats[:live_bytes].should eq(baseline)
      ensure
        lease.close
      end
    end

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
          pages = ML::Dory2::Metal::QueuedK6Session.new(weights, 2, 601, prepare_sparse: false)
          begin
            seq = Array(Int32).new(561) { |i| (i * 193 + 7) % 131072 }
            token = pages.append(seq)
            dense_logits = pages.logits
            expect_raises(ArgumentError) { pages.freeze_k6_pages!(40, "invalid") }
            pages.kv_bytes.should eq(9_i64 * 601 * 4096)
            pages.page_modes.should be_empty
            expect_raises(IO::Error, /Incomplete/) { pages.freeze_k6_pages!(40, "k46-q") }
            expect_raises(ArgumentError, /queries/) { pages.freeze_k6_pages!(7, "k46-out") }
            expect_raises(IO::Error, /Incomplete/) { pages.freeze_k6_pages!(40, "k46-out") }
            expect_raises(ArgumentError, /queries/) { pages.freeze_k6_pages!(7, "k46-joint") }
            expect_raises(IO::Error, /Incomplete/) { pages.freeze_k6_pages!(40, "k46-joint") }
            pages.page_modes.should be_empty
            pages.logits.should eq(dense_logits)
            pages.freeze_k6_pages!(40, "k46")
            plan = ML::Dory2::Metal::K6PagePlan.new(521, 601, "k46")
            pages.kv_bytes.should eq(9_i64 * (plan.bytes + 80 * 4096))
            routing = pages.page_modes
            snapshot = pages.page_modes
            snapshot.size.should eq(9)
            snapshot[0].clear
            snapshot.pop
            pages.page_modes.size.should eq(9)
            pages.page_modes.each do |modes|
              modes.count(16_u8).should eq(plan.exact)
              modes.count(6_u8).should eq(plan.six)
              modes.count(4_u8).should eq(plan.entries - plan.exact - plan.six)
            end
            pages.logits.should eq(dense_logits)
            expect_raises(IO::Error, /already frozen/) { pages.freeze_k6!(40) }
            pages.save_checkpoint
            queued_pages = pages.greedy_steps(3)
            result = pages.logits
            pages.restore_checkpoint
            pages.logits.should eq(dense_logits)
            Array(Int32).new(3) { token = pages.append([token]) }.should eq(queued_pages)
            pages.logits.should eq(result)
          ensure
            pages.close
          end
          split = K6SplitCaptureSession.new(weights, 2, 601, prepare_sparse: false)
          begin
            expect_raises(ArgumentError) { split.capture_page_queries!(561, 7) }
            expect_raises(ArgumentError) { split.capture_page_queries!(561, 562) }
            split.capture_page_queries!(561, 40)
            # Break the prefill on both sides of every expected sample.
            # The next row alone must advance all nine visit counters.
            {521, 526, 532, 537, 543, 548, 554, 560}.each_with_index do |position, count|
              split.append(seq[split.position...position])
              split.capture_counts.should eq(Array.new(9, count))
              split.append([seq[position]])
              split.capture_counts.should eq(Array.new(9, count + 1))
            end
            expect_raises(ArgumentError, /span/) { split.freeze_k6_pages!(40, "k46-out") }
            # A rejected freeze consumes the capture. It must not leave
            # a usable stale sample for another policy or another prefill.
            expect_raises(IO::Error, /Incomplete/) { split.freeze_k6_pages!(40, "k46-first-spread") }
            split.reset
            split.capture_page_queries!(561, 40)
            split.append(seq)
            expect_raises(ArgumentError, /span/) { split.freeze_k6_pages!(39, "k46-first-spread") }
            split.page_modes.should be_empty
            split.logits.should eq(dense_logits)

            split.reset
            expect_raises(ArgumentError, /16 hot rows/) { split.capture_tie_queries!(561, 15) }
            split.capture_tie_queries!(561, 40)
            split.capture_bounds.should eq({553, 8, 521, 32})
            early_positions = [521, 525, 529, 534, 538, 543, 547, 552]
            final_positions = [553, 554, 555, 556, 557, 558, 559, 560]
            early_count = 0
            final_count = 0
            (early_positions + final_positions).each do |position|
              split.append(seq[split.position...position]) if split.position < position
              split.early_capture_counts.should eq(Array.new(9, early_count))
              split.capture_counts.should eq(Array.new(9, final_count))
              split.append([seq[position]])
              if position < 553
                early_count += 1
              else
                final_count += 1
              end
              split.early_capture_counts.should eq(Array.new(9, early_count))
              split.capture_counts.should eq(Array.new(9, final_count))
            end
            split_logits = split.logits
            expect_raises(ArgumentError, /k46-tie/) { split.freeze_k6_pages!(40, "k46-out") }
            expect_raises(IO::Error, /Incomplete/) { split.freeze_k6_pages!(40, "k46-tie") }
            split.page_modes.should be_empty
            split.logits.should eq(split_logits)

            # Chunking changes the GEMM path. Compare with an unarmed
            # session using exactly the same append boundaries.
            split.reset
            (early_positions + final_positions).each do |position|
              split.append(seq[split.position...position]) if split.position < position
              split.append([seq[position]])
            end
            split.logits.should eq(split_logits)

            # At a 16-row hot suffix the tie and split capture ranges coincide.
            # The capture mode must still be bound independently of the bounds.
            split.reset
            expect_raises(ArgumentError, /16 hot rows/) { split.capture_split_queries!(561, 15) }
            split.capture_tie_queries!(561, 16)
            split.append(seq)
            expect_raises(ArgumentError, /split policy requires split query capture/) do
              split.freeze_k6_pages!(16, "k46-split")
            end
            split.reset
            split.capture_split_queries!(561, 16)
            split.append(seq)
            expect_raises(ArgumentError, /tie policy requires/) { split.freeze_k6_pages!(16, "k46-tie") }

            # Verify the split sampler advances two disjoint blocks in order,
            # preserves the original hot boundary, and cannot be reused after
            # a rejected binding or incomplete/stale capture.
            split.reset
            split.capture_split_queries!(561, 40)
            split.split_capture_bounds.should eq({545, 8, 553, 8})
            early_buffers, final_buffers = split.capture_buffer_ids
            early_buffers.size.should eq(9)
            final_buffers.size.should eq(9)
            early_buffers.any? { |id| final_buffers.includes?(id) }.should be_false
            early_positions = (545..552).to_a
            final_positions = (553..560).to_a
            early_count = 0
            final_count = 0
            (early_positions + final_positions).each do |position|
              split.append(seq[split.position...position]) if split.position < position
              split.early_capture_counts.should eq(Array.new(9, early_count))
              split.capture_counts.should eq(Array.new(9, final_count))
              split.append([seq[position]])
              if position < 553
                early_count += 1
              else
                final_count += 1
              end
              split.early_capture_counts.should eq(Array.new(9, early_count))
              split.capture_counts.should eq(Array.new(9, final_count))
            end
            expect_raises(ArgumentError, /does not match/) { split.freeze_k6_pages!(39, "k46-split") }
            expect_raises(IO::Error, /Incomplete/) { split.freeze_k6_pages!(40, "k46-split") }

            split.reset
            split.capture_split_queries!(561, 40)
            split.append(seq[0...553])
            expect_raises(IO::Error, /Incomplete/) { split.freeze_k6_pages!(40, "k46-split") }
            split.reset
            split.capture_split_queries!(561, 40)
            split.append(Array(Int32).new(562) { |i| (i * 193 + 7) % 131072 })
            expect_raises(ArgumentError, /does not match/) { split.freeze_k6_pages!(40, "k46-split") }

            # Full split integration: seed and per-head proposal come only
            # from the earlier block at visible=end-8; strict rollback is
            # measured on the independent final block at visible=end.
            split.reset
            split.capture_split_queries!(561, 40)
            split.append(seq)
            split_plan = ML::Dory2::Metal::K6PagePlan.new(521, 601, "k46-split")
            early_queries = split.early_query_for_test(0)
            final_queries = split.final_query_for_test(0)
            split_slot = split.kv_for_test(0)
            seed_scores = ML::Dory2::Metal::K6PagesPrefix.output_scores(split_slot, 521, 553,
              early_queries, 8)
            split_seed = split_plan.select(0, seed_scores)
            replacement_scores = ML::Dory2::Metal::K6PagesPrefix.joint_scores(split_slot,
              521, 553, early_queries, split_seed)
            split_proposal = split_plan.joint_proposal(split_seed, replacement_scores)
            validation_errors = ML::Dory2::Metal::K6PagesPrefix.joint_errors(split_slot,
              521, 561, final_queries, split_seed, split_proposal)
            split_expected = split_plan.joint_accept(split_seed, split_proposal, validation_errors)
            split.freeze_k6_pages!(40, "k46-split")
            split.page_modes[0].should eq(split_expected)
            split.page_modes.each do |modes|
              modes.count(16_u8).should eq(split_plan.exact)
              modes.count(6_u8).should eq(split_plan.six)
              modes.count(4_u8).should eq(split_plan.entries - split_plan.exact - split_plan.six)
            end
            split.logits.should eq(dense_logits)
          ensure
            split.close
          end
          {"k46-q", "k46-out", "k46-first", "k46-spread", "k46-first-spread", "k46-tie", "k46-joint", "k46-split"}.each do |policy|
            projected = ML::Dory2::Metal::QueuedK6Session.new(weights, 2, 601, prepare_sparse: false)
            begin
              expect_raises(ArgumentError) { projected.capture_page_queries!(7) }
              projected.capture_page_queries!(561)
              expect_raises(IO::Error, /armed/) { projected.capture_page_queries!(561) }
              projected.reset
              if ML::Dory2::Metal::K6PagePlan.split_policy?(policy)
                projected.capture_split_queries!(561, 40)
              elsif ML::Dory2::Metal::K6PagePlan.tie_policy?(policy)
                projected.capture_tie_queries!(561, 40)
              else
                projected.capture_page_queries!(561, ML::Dory2::Metal::K6PagePlan.spread_policy?(policy) ? 40 : 8)
              end
              projected.append(Array(Int32).new(561) { |i| (i * 193 + 7) % 131072 })
              projected.logits.should eq(dense_logits)
              projected.freeze_k6_pages!(40, policy)
              projected.kv_bytes.should eq(9_i64 * (plan.bytes + 80 * 4096))
              projected.page_modes.size.should eq(9)
              projected.page_modes.should_not eq(routing) unless ML::Dory2::Metal::K6PagePlan.joint_policy?(policy)
              projected.page_modes.each do |modes|
                modes.count(6_u8).should eq(plan.six)
                modes.count(16_u8).should eq(plan.exact)
                if ML::Dory2::Metal::K6PagePlan.first_policy?(policy)
                  modes.first(8).count(16_u8).should eq(1)
                  modes.first(8).count(6_u8).should eq(7)
                end
              end
              projected.logits.should eq(dense_logits)
              projected.save_checkpoint
              steps = projected.greedy_steps(3)
              projected.restore_checkpoint
              projected.greedy_steps(3).should eq(steps)
            ensure
              projected.close
            end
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
