require "spec"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  require "../src/ml/models/dory2/metal/p8_pages_session"
  require "../src/ml/metal/process_lease"

  private class PageTestSession < ML::Dory2::Metal::PagedP8Session
    property fail_last = false
    getter captured_slots = 0

    def scratch_bytes : Int64
      @scratch.values.sum(0_i64, &.size)
    end

    # Force a malformed query view after eight slots have been converted.
    # The dense prompt and all original KV must still be usable on failure.
    private def freeze_pages(rows : Int32, query_rows : Int32, percent : Int32, uniform : Bool,
                             reconstruction_percent : Int32, stratified : Bool, query_weighted : Bool,
                             key_ranking : ML::Dory2::Metal::PagedP8KeyRanking?) : Nil
      @captured_slots = @queries.size
      @queries[-1] = @queries.last.slice(0, 1) if @fail_last
      super
    end

    # Replace a second session's dense prefix with the CPU-decoded pages.
    # Verify the first row against its pre-conversion KV before overwriting.
    def copy_decoded_to(other : PageTestSession) : Nil
      @prefixes.each_with_index do |prefix, slot|
        data = Bytes.new(prefix.packed.buffer.contents.as(UInt8*), prefix.packed.size.to_i32)
        decoded = ML::Dory2::Metal::PagedP8Codec.decode(data, cold_rows).to_unsafe_bytes
        stage = ML::MetalBuffer.new(decoded.size.to_i64, ML::StorageMode::Shared)
        begin
          view = other.original_slot(slot)
          ML::Metal::Dispatch.execute_blit do |blit|
            blit.copy_buffer(view.buffer, 0, stage, 0, 4096)
          end
          Bytes.new(stage.contents.as(UInt8*), 4096).should eq(decoded[0, 4096])
          stage.contents.as(UInt8*).copy_from(decoded.to_unsafe, decoded.size)
          ML::Metal::Dispatch.execute_blit do |blit|
            blit.copy_buffer(stage, 0, view.buffer, 0, decoded.size)
          end
          command { |op| op.diagnostic_unpack_p8_pages(prefix, ML::Dory2::View.new(stage)) }
          Bytes.new(stage.contents.as(UInt8*), decoded.size).should eq(decoded)
        ensure
          stage.release
        end
      end
    end

    def original_slot(slot : Int32) : ML::Dory2::View
      raise "Expected dense KV" unless cold_rows == 0
      @kv[slot]
    end
  end

  describe ML::Dory2::Metal::PagedP8Session do
    it "captures across chunks, releases dense KV and matches decoded replay through rollback" do
      path = ENV["DORY2_Q4_GGUF"]?
      pending!("Set DORY2_GPU_TESTS=1 and DORY2_Q4_GGUF") unless path && ENV["DORY2_GPU_TESTS"]? == "1"
      lease = ML::Metal::ProcessLease.acquire
      begin
        pending!("Metal device unavailable") unless ML::Metal::Device.init!
        weights = ML::Dory2::Metal::Weights.new(path.not_nil!)
        begin
          baseline = ML::MetalBuffer.stats[:live_bytes]
          context = 224
          prompt = Array(Int32).new(195) { |i| (i * 193 + 7) % 131072 }
          session = PageTestSession.new(weights, 2, context)
          begin
            dense = PageTestSession.new(weights, 2, context)
            begin
              expect_raises(ArgumentError) { session.append_and_freeze_p8_pages!(prompt, 7) }
              expect_raises(ArgumentError) { session.append_and_freeze_p8_pages!(prompt, 164) }
              expect_raises(ArgumentError) { session.append_and_freeze_p8_pages!(prompt, 16, wide_percent: 101) }
              expect_raises(ArgumentError) { session.append_and_freeze_p8_pages!(prompt, 16, reconstruction_percent: -1) }
              expect_raises(ArgumentError) { session.append_and_freeze_p8_pages!(prompt, 16, reconstruction_percent: 101) }
              expect_raises(ArgumentError) { session.append_and_freeze_p8_pages!(prompt, 16, uniform: true, reconstruction_percent: 50) }
              expect_raises(ArgumentError) { session.append_and_freeze_p8_pages!(prompt, 16, stratified: true) }
              expect_raises(ArgumentError) { session.append_and_freeze_p8_pages!(prompt, 16, query_weighted: true) }
              expect_raises(ArgumentError) { session.append_and_freeze_p8_pages!(prompt, 16, uniform: true, key_ranking: :raw) }
              expect_raises(ArgumentError) { session.append_and_freeze_p8_pages!(prompt, 16, reconstruction_percent: 50, key_ranking: :squared_probability) }
              session.position.should eq(0)
              decode_bytes = session.scratch_bytes
              session.append(prompt.first(32))
              prefill_excess = session.scratch_bytes - decode_bytes
              prefill_excess.should be > 0
              session.save_checkpoint
              expect_raises(IO::Error) { session.append_and_freeze_p8_pages!(prompt[32..], 16) }
              session.restore_checkpoint
              dense.append(prompt.first(32))
              dense.fail_last = true
              dense_before = ML::MetalBuffer.stats[:live_bytes]
              expect_raises(ArgumentError, /calibration views/) do
                dense.append_and_freeze_p8_pages!(prompt[32..], 16, chunk: 32, reconstruction_percent: 50)
              end
              dense.position.should eq(195)
              dense.cold_rows.should eq(0)
              dense.wide_pages.should be_empty
              dense.scratch_bytes.should eq(decode_bytes)
              ML::MetalBuffer.stats[:live_bytes].should eq(dense_before - prefill_excess)
              ref_logits = dense.logits
              expected = (0...ref_logits.size).max_by { |i| ref_logits[i] }
              before = ML::MetalBuffer.stats[:live_bytes]
              dense_bytes = session.kv_bytes
              session.append_and_freeze_p8_pages!(prompt[32..], 16, chunk: 32, wide_percent: 40,
                reconstruction_percent: 50, stratified: true).should eq(expected)
              session.logits.should eq(dense.logits)
              session.captured_slots.should eq(9)
              session.selection_seconds.should be <= session.freeze_seconds
              session.position.should eq(195)
              session.cold_rows.should eq(160)
              plans = session.wide_pages
              plans.size.should eq(9)
              expected_bytes = 1024_i64 + 9_i64 * (4096 + 32 + 160 * 2304 + (context - 160) * 4096)
              expected_bytes += plans.sum(&.size) * 32 * 256
              session.kv_bytes.should eq(expected_bytes)
              session.scratch_bytes.should eq(decode_bytes)
              ML::MetalBuffer.stats[:live_bytes].should eq(before - prefill_excess - dense_bytes + expected_bytes)
              session.copy_decoded_to(dense)
              expect_raises(IO::Error) { session.reset }
              expect_raises(IO::Error) { session.append_and_freeze_p8_pages!([1], 16) }
              expect_raises(ArgumentError) { session.append([1, 2]) }
              expect_raises(ArgumentError) { session.append_predictions([1, 2]) }
              session.save_checkpoint
              ids = [7, 912, 131071]
              replay = ids.map do |id|
                session.append([id]).should eq(dense.append([id]))
                logits = session.logits
                logits.all?(&.finite?).should be_true
                logits.should eq(dense.logits)
                logits
              end
              session.restore_checkpoint
              ids.each_with_index do |id, i|
                session.append([id])
                session.logits.should eq(replay[i])
              end
            ensure
              dense.close
            end
          ensure
            session.close
          end
          # Projected reconstruction consumes real Q even when no attention
          # ranks are needed. A zero Wide budget must skip both scorers.
          [{0, 0, false, 0}, {40, 100, false, 0}, {40, 0, false, 9},
           {0, 100, true, 0}, {40, 100, true, 9}, {40, 50, true, 9}].each do |percent, share, weighted, expected_slots|
            control = PageTestSession.new(weights, 2, context)
            begin
              control.append_and_freeze_p8_pages!(prompt, 16, wide_percent: percent,
                reconstruction_percent: share, query_weighted: weighted, chunk: 32)
              control.captured_slots.should eq(expected_slots)
              control.cold_rows.should eq(160)
              control.append([7])
              control.logits.all?(&.finite?).should be_true
            ensure
              control.close
            end
          end
          # The ranking changes the plan, never the direct decoder. Compare
          # every logit against dense replay of the same decoded cold prefix.
          ML::Dory2::Metal::PagedP8KeyRanking.values.each do |ranking|
            control = PageTestSession.new(weights, 2, context)
            begin
              dense = PageTestSession.new(weights, 2, context)
              begin
                control.append_and_freeze_p8_pages!(prompt, 16, chunk: 32, wide_percent: 40,
                  key_ranking: ranking).should eq(dense.append(prompt, 32))
                control.captured_slots.should eq(9)
                control.cold_rows.should eq(160)
                control.wide_pages.map(&.size).should eq(Array.new(9, 2))
                control.copy_decoded_to(dense)
                control.append([7]).should eq(dense.append([7]))
                control.logits.should eq(dense.logits)
              ensure
                dense.close
              end
            ensure
              control.close
            end
          end
          zero = PageTestSession.new(weights, 2, context)
          begin
            zero.append_and_freeze_p8_pages!(prompt, 16, wide_percent: 0, key_ranking: :squared_probability)
            zero.captured_slots.should eq(0)
            zero.cold_rows.should eq(160)
          ensure
            zero.close
          end
          # A bad last Q view must leave dense buffers usable after eight
          # conversions, including when only projected scores were requested.
          [false, true].each do |keys_only|
            failed = PageTestSession.new(weights, 2, context)
            begin
              # Rollback retains the dense prefix with the original decode arena.
              before = ML::MetalBuffer.stats[:live_bytes]
              failed.append(prompt.first(32))
              failed.fail_last = true
              expected_error = keys_only ? /projected-K views/ : /query reconstruction views/
              expect_raises(ArgumentError, expected_error) do
                if keys_only
                  failed.append_and_freeze_p8_pages!(prompt[32..], 16, chunk: 32, key_ranking: :squared_probability)
                else
                  failed.append_and_freeze_p8_pages!(prompt[32..], 16, chunk: 32,
                    reconstruction_percent: 100, query_weighted: true)
                end
              end
              failed.captured_slots.should eq(9)
              failed.position.should eq(prompt.size)
              failed.cold_rows.should eq(0)
              failed.wide_pages.should be_empty
              ML::MetalBuffer.stats[:live_bytes].should eq(before)
              failed.append([7])
              failed.logits.all?(&.finite?).should be_true
            ensure
              failed.close
            end
          end
          ML::MetalBuffer.stats[:live_bytes].should eq(baseline)
        ensure
          weights.close
        end
      ensure
        lease.close
      end
    end

    it "regrows prefill scratch after a late freeze failure and preserves dense replay" do
      path = ENV["DORY2_Q4_GGUF"]?
      pending!("Set DORY2_GPU_TESTS=1 and DORY2_Q4_GGUF") unless path && ENV["DORY2_GPU_TESTS"]? == "1"
      lease = ML::Metal::ProcessLease.acquire
      begin
        pending!("Metal device unavailable") unless ML::Metal::Device.init!
        weights = ML::Dory2::Metal::Weights.new(path.not_nil!)
        begin
          context = 224
          prompt = Array(Int32).new(195) { |i| (i * 193 + 7) % 131072 }
          continuation = Array(Int32).new(17) { |i| (i * 317 + 91) % 131072 }
          dense = PageTestSession.new(weights, 2, context)
          begin
            failed = PageTestSession.new(weights, 2, context)
            begin
              dense.append(prompt, chunk: 32)
              initial_bytes = failed.scratch_bytes
              failed.append(prompt.first(32), chunk: 32)
              prefill_scratch_bytes = failed.scratch_bytes
              failed.fail_last = true

              expect_raises(ArgumentError, /calibration views/) do
                failed.append_and_freeze_p8_pages!(prompt[32..], 16, chunk: 32, wide_percent: 40)
              end

              failed.position.should eq(prompt.size)
              failed.cold_rows.should eq(0)
              failed.wide_pages.should be_empty
              failed.scratch_bytes.should eq(initial_bytes)
              failed.scratch_bytes.should be < prefill_scratch_bytes
              failed.logits.should eq(dense.logits)

              failed_next = failed.append(continuation, chunk: continuation.size)
              dense_next = dense.append(continuation, chunk: continuation.size)
              failed_next.should eq(dense_next)
              failed.scratch_bytes.should eq(prefill_scratch_bytes)
              failed.logits.should eq(dense.logits)
            ensure
              failed.close
            end
          ensure
            dense.close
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
