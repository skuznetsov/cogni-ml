require "spec"
require "file_utils"
require "../src/ml/models/inkling2/engine"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  private alias Inkling2OfflinePrefixEngine = ML::GGUF::Inkling2Engine

  class ML::GGUF::Inkling2OfflinePrefix
    def self.spec_model_digest(gguf : GGUFFile) : String
      model_digest(gguf)
    end
  end

  class ML::GGUF::Inkling2Engine
    def spec_progressive_p4=(enabled : Bool) : Nil
      reset
      @progressive_p4 = enabled
    end
  end

  private def inkling2_offline_prefix_tokens(size : Int32, salt : Int32 = 0) : Array(Int32)
    Array(Int32).new(size) { |i| 256 + ((i * 79 + salt * 113) % 8192) }
  end

  private def inkling2_offline_prefix_bits(logits : Array(Float32)) : Array(UInt32)
    logits.map { |value| value.unsafe_as(UInt32) }
  end

  private def inkling2_offline_prefix_write_last_byte(path : String, byte : UInt8) : Nil
    File.open(path, "r+b") do |file|
      file.seek(-1, IO::Seek::End)
      file.write_byte(byte)
    end
  end

  private def inkling2_offline_prefix_reference(
    engine : Inkling2OfflinePrefixEngine,
    prefix : Array(Int32),
    suffix : Array(Int32),
    reserve : Int32,
  ) : Array(Float32)
    logits, cached = engine.prefill_request(prefix, completion_tokens: suffix.size + reserve + 1)
    cached.should be_nil
    return logits if suffix.empty?

    suffix[0, suffix.size - 1].each { |token| engine.forward(token, logits: false) }
    engine.forward(suffix.last).not_nil!
  end

  describe "Inkling 2 offline QBit P4 prefix snapshots" do
    it "fingerprints every byte of the opened GGUF after a path replacement" do
      contents = Bytes.new(8 * 1024 * 1024 + 19)
      "GGUF\x03".to_slice.copy_to(contents)
      contents[-1] = 42_u8
      expected = Digest::SHA256.hexdigest(contents)
      original = File.tempfile("inkling2-gguf", ".gguf") { |file| file.write(contents) }

      gguf = ML::GGUF::GGUFFile.new(original.path)
      ML::GGUF::Inkling2OfflinePrefix.spec_model_digest(gguf).should eq(expected)

      contents[-1] = 43_u8
      replacement_hash = Digest::SHA256.hexdigest(contents)
      replacement = File.tempfile("inkling2-replacement", ".gguf") { |file| file.write(contents) }
      File.rename(replacement.path, original.path)
      ML::GGUF::Inkling2OfflinePrefix.spec_model_digest(gguf).should eq(expected)

      fresh = ML::GGUF::GGUFFile.new(original.path)
      ML::GGUF::Inkling2OfflinePrefix.spec_model_digest(fresh).should eq(replacement_hash)
    ensure
      fresh.try &.close
      gguf.try &.close
      File.delete?(replacement.path) if replacement
      File.delete?(original.path) if original
    end

    it "rejects a GGUF that changed size since mapping" do
      file = File.tempfile("inkling2-resized", ".gguf") do |fixture|
        fixture.write("GGUF\x03\x00\x00\x00".to_slice)
        fixture.write(Bytes.new(16))
      end
      gguf = ML::GGUF::GGUFFile.new(file.path)
      File.open(file.path, "ab") { |append| append.write_byte(1_u8) }
      expect_raises(IO::Error, /GGUF file size changed/) do
        ML::GGUF::Inkling2OfflinePrefix.spec_model_digest(gguf)
      end
    ensure
      gguf.try &.close
      File.delete?(file.path) if file
    end

    if model = ENV["INKLING2_QBIT_P4_TEST_MODEL"]?
      it "keeps short caches in the v1 layout with Progressive P4 enabled" do
        archive = File.tempname("inkling2-offline-nibble")
        exported = File.tempname("inkling2-offline-bitplane-export")
        engine = Inkling2OfflinePrefixEngine.new(model, 4_096, metal: true, fast_prefill: true,
          kv_cache: ML::GGUF::Inkling2KVCache::QbitP4, prefill_tile: 128)

        begin
          prefix = inkling2_offline_prefix_tokens(2 * engine.weights.config.sliding_window - 6)
          cold_rows = prefix.size - ML::GGUF::Inkling2ColdP4Cache::HOT_ROWS
          (cold_rows % 16).should_not eq(0)
          shared = prefix + inkling2_offline_prefix_tokens(69, 3)
          prompt_a = shared + inkling2_offline_prefix_tokens(64, 5)
          prompt_b = shared + inkling2_offline_prefix_tokens(19, 11)

          ordinary = [false, true].map do |progressive|
            engine.spec_progressive_p4 = progressive
            engine.prefill_request(prefix, completion_tokens: 2)
            engine.progressive_p4_stats[:bitplane_bytes].should eq(0_i64)
            inkling2_offline_prefix_bits(engine.forward(901).not_nil!)
          end
          ordinary[1].should eq(ordinary[0])

          [archive, exported].each_with_index do |path, i|
            engine.spec_progressive_p4 = i == 1
            engine.save_prefix_snapshot(path, prefix)
          end
          File.read(File.join(exported, "manifest.json")).should eq(File.read(File.join(archive, "manifest.json")))

          results = [false, true].map do |progressive|
            engine.spec_progressive_p4 = progressive
            path = progressive ? exported : archive
            engine.load_prefix_snapshot(path, retain: true, suffix_lookback: 64, batch_suffix: true)
            first, cached = engine.prefill_request(prompt_a, completion_tokens: 8)
            cached.should eq(prefix.size)

            # B diverges after the checkpoint and requests a larger FP16 tail.
            second, cached = engine.prefill_request(prompt_b, completion_tokens: 700)
            cached.should eq(shared.size)
            next_logits = engine.forward(907).not_nil!
            engine.position.should eq(prompt_b.size + 1)
            engine.progressive_p4_stats.should eq({bitplane_bytes: 0_i64, calibration_bytes: 0_i64, selected_visits: 0, calls: 0_i64})

            global_visits = (0...engine.layer_visits).select { |visit| engine.kv_count(visit) == engine.position }
            global_visits.size.should eq(8)
            kv = global_visits.map do |visit|
              [0, 15, 16, cold_rows - 1, cold_rows, prefix.size, prompt_b.size].map do |row|
                k, v, position = engine.key_value_at(visit, row)
                {inkling2_offline_prefix_bits(k), inkling2_offline_prefix_bits(v), position}
              end
            end
            {[first, second, next_logits].map { |row| inkling2_offline_prefix_bits(row) }, kv}
          end
          results[1].should eq(results[0])
        ensure
          engine.close
          [archive, exported].each { |path| FileUtils.rm_rf(path) if Dir.exists?(path) }
        end
      end

      it "reuses a matching suffix checkpoint and discards it before a divergent write" do
        max_seq = 4_096
        archive = File.tempname("inkling2-offline-suffix")
        engine = Inkling2OfflinePrefixEngine.new(model, max_seq, metal: true, fast_prefill: true,
          kv_cache: ML::GGUF::Inkling2KVCache::QbitP4, prefill_tile: 128)

        begin
          window = engine.weights.config.sliding_window
          prefix = inkling2_offline_prefix_tokens(2 * window - 6)
          shared = inkling2_offline_prefix_tokens(8, 3)
          suffix_a = shared + inkling2_offline_prefix_tokens(5, 5)
          suffix_b = shared + inkling2_offline_prefix_tokens(5, 11)
          suffix_c = inkling2_offline_prefix_tokens(10, 17)
          checkpoint = prefix.size + shared.size
          checkpoint.should be > 2 * window
          engine.save_prefix_snapshot(archive, prefix)
          expected_b = inkling2_offline_prefix_bits(inkling2_offline_prefix_reference(engine, prefix, suffix_b, 4))
          expected_decode = Array.new(3) do |i|
            inkling2_offline_prefix_bits(engine.forward(900 + i).not_nil!)
          end
          expected_c = inkling2_offline_prefix_bits(inkling2_offline_prefix_reference(engine, prefix, suffix_c, 4))
          expected_shared = inkling2_offline_prefix_bits(inkling2_offline_prefix_reference(engine, prefix, shared, 4))
          expect_raises(ArgumentError, /suffix lookback requires retention/) do
            engine.load_prefix_snapshot(archive, suffix_lookback: 5)
          end
          expect_raises(ArgumentError, /positive token count/) do
            engine.load_prefix_snapshot(archive, retain: true, suffix_lookback: 0)
          end
          engine.load_prefix_snapshot(archive, retain: true, suffix_lookback: 5)

          _, cached = engine.prefill_request(prefix + suffix_a, completion_tokens: 512)
          cached.should eq(prefix.size)
          engine.forward(777, logits: false)

          actual, cached = engine.prefill_request(prefix + suffix_b, completion_tokens: 513)
          cached.should eq(checkpoint)
          inkling2_offline_prefix_bits(actual).should eq(expected_b)
          expected_decode.each_with_index do |expected, i|
            actual = engine.forward(900 + i).not_nil!
            inkling2_offline_prefix_bits(actual).should eq(expected)
          end

          # This short branch overwrites the shared global rows under the old
          # checkpoint. Its subsequent decode makes the tape long enough for
          # a stale checkpoint to look like a hit on a repeated request.
          _, cached = engine.prefill_request(prefix + suffix_c.first(4), completion_tokens: 6)
          cached.should eq(prefix.size)
          suffix_c[4..].each { |token| engine.forward(token, logits: false) }
          actual, cached = engine.prefill_request(prefix + suffix_c, completion_tokens: 4)
          cached.should eq(prefix.size)
          inkling2_offline_prefix_bits(actual).should eq(expected_c)

          # An interior checkpoint has no LM-head result. Reconstruct logits
          # from a prior position for a prompt that ends at the checkpoint.
          _, cached = engine.prefill_request(prefix + suffix_a, completion_tokens: 4)
          cached.should eq(prefix.size)
          actual, cached = engine.prefill_request(prefix + shared, completion_tokens: 4)
          cached.should eq(prefix.size)
          inkling2_offline_prefix_bits(actual).should eq(expected_shared)
        ensure
          engine.close
          FileUtils.rm_rf(archive) if Dir.exists?(archive)
        end
      end

      it "batches a retained suffix across ring wrap and reuses only its committed tokens" do
        archive = File.tempname("inkling2-offline-batched-suffix")
        engine = Inkling2OfflinePrefixEngine.new(model, 4_096, metal: true, fast_prefill: true,
          kv_cache: ML::GGUF::Inkling2KVCache::QbitP4, prefill_tile: 128)

        begin
          expect_raises(ArgumentError, /batched suffix prefill requires retention/) do
            engine.load_prefix_snapshot(archive, batch_suffix: true)
          end
          prefix = inkling2_offline_prefix_tokens(2 * engine.weights.config.sliding_window - 6)
          engine.save_prefix_snapshot(archive, prefix)
          short = inkling2_offline_prefix_tokens(4, 3)
          expected_short = inkling2_offline_prefix_reference(engine, prefix, short, 1)
          engine.load_prefix_snapshot(archive, retain: true, batch_suffix: true)

          actual, cached = engine.prefill_request(prefix + short, completion_tokens: 1)
          cached.should eq(prefix.size)
          inkling2_offline_prefix_bits(actual).should eq(inkling2_offline_prefix_bits(expected_short))

          # A full tile straddles ring wrap and the split-K partition boundary.
          # The remaining 35 queries exercise a masked partial Flash tile.
          prompt = prefix + inkling2_offline_prefix_tokens(99, 5)
          first, cached = engine.prefill_request(prompt, completion_tokens: 2)
          cached.should eq(prefix.size)
          engine.position.should eq(prompt.size)
          first.all?(&.finite?).should be_true
          engine.forward(701, logits: false)

          extended, cached = engine.prefill_request(prompt + [701, 702], completion_tokens: 1)
          cached.should eq(prompt.size + 1)
          engine.position.should eq(prompt.size + 2)
          engine.forward(703, logits: false)
          expect_raises(ArgumentError, /completion reserve is full/) { engine.forward(704, logits: false) }

          # Rewind across that tape and replay exactly the same tile schedule.
          replay, cached = engine.prefill_request(prompt, completion_tokens: 2)
          cached.should eq(prefix.size)
          inkling2_offline_prefix_bits(replay).should eq(inkling2_offline_prefix_bits(first))
          engine.forward(701, logits: false)
          replay_extended = engine.forward(702).not_nil!
          inkling2_offline_prefix_bits(replay_extended).should eq(inkling2_offline_prefix_bits(extended))
        ensure
          engine.close
          FileUtils.rm_rf(archive) if Dir.exists?(archive)
        end
      end

      it "batches across a lookback checkpoint and restores only matching branches" do
        archive = File.tempname("inkling2-offline-batched-lookback")
        engine = Inkling2OfflinePrefixEngine.new(model, 4_096, metal: true, fast_prefill: true,
          kv_cache: ML::GGUF::Inkling2KVCache::QbitP4, prefill_tile: 128)

        begin
          prefix = inkling2_offline_prefix_tokens(2 * engine.weights.config.sliding_window - 6)
          shared = prefix + inkling2_offline_prefix_tokens(69, 3)
          prompt_a = shared + inkling2_offline_prefix_tokens(64, 5)
          prompt_b = shared + inkling2_offline_prefix_tokens(19, 11)
          earlier = inkling2_offline_prefix_tokens(70, 17)
          checkpoint = shared.size
          engine.save_prefix_snapshot(archive, prefix)
          engine.load_prefix_snapshot(archive, retain: true, suffix_lookback: 64, batch_suffix: true)

          cold_a, cached = engine.prefill_request(prompt_a, completion_tokens: 8)
          cached.should eq(prefix.size)
          engine.position.should eq(prompt_a.size)

          # The live cursor already equals the new checkpoint when A extends
          # this request. The old checkpoint is 64 rows further back.
          engine.reset
          _, cached = engine.prefill_request(shared, completion_tokens: 8)
          cached.should eq(prefix.size)
          live_a, cached = engine.prefill_request(prompt_a, completion_tokens: 8)
          cached.should eq(checkpoint)
          live_decode = engine.forward(907).not_nil!

          # B exceeds the warm reserve by one row and diverges after the
          # checkpoint. The checkpoint must serve both B and the return to A.
          budget_b = shared.size + 8 + 512 + 1 - prompt_b.size
          branch_b, cached = engine.prefill_request(prompt_b, completion_tokens: budget_b)
          cached.should eq(checkpoint)
          engine.position.should eq(prompt_b.size)
          restored_a, cached = engine.prefill_request(prompt_a, completion_tokens: 8)
          cached.should eq(checkpoint)
          inkling2_offline_prefix_bits(restored_a).should eq(inkling2_offline_prefix_bits(live_a))
          inkling2_offline_prefix_bits(engine.forward(907).not_nil!).should eq(inkling2_offline_prefix_bits(live_decode))
          restored_b, cached = engine.prefill_request(prompt_b, completion_tokens: 8)
          cached.should eq(checkpoint)
          inkling2_offline_prefix_bits(restored_b).should eq(inkling2_offline_prefix_bits(branch_b))

          # Restore the sealed prefix and overwrite the global rows before
          # the checkpoint. A long enough matching tape on the new branch
          # would admit a stale checkpoint if the divergent write kept it.
          _, cached = engine.prefill_request(prefix + earlier.first(64), completion_tokens: 8)
          cached.should eq(prefix.size)
          earlier[64..].each { |token| engine.forward(token, logits: false) }
          _, cached = engine.prefill_request(prefix + earlier, completion_tokens: 8)
          cached.should eq(prefix.size)
          rebuilt_a, cached = engine.prefill_request(prompt_a, completion_tokens: 8)
          cached.should eq(prefix.size)
          engine.position.should eq(prompt_a.size)
          inkling2_offline_prefix_bits(rebuilt_a).should eq(inkling2_offline_prefix_bits(cold_a))

          # Match the two batch segments without using the lookback path.
          engine.reset
          engine.load_prefix_snapshot(archive, retain: true, batch_suffix: true)
          engine.prefill_request(shared, completion_tokens: 8)
          split_a, cached = engine.prefill_request(prompt_a, completion_tokens: 8)
          cached.should eq(checkpoint)
          inkling2_offline_prefix_bits(split_a).should eq(inkling2_offline_prefix_bits(cold_a))
        ensure
          engine.close
          FileUtils.rm_rf(archive) if Dir.exists?(archive)
        end
      end

      it "restores bitwise scalar trajectories across window wrap, misses, and corruption recovery" do
        max_seq = 4_096
        requested = 129
        archive = File.tempname("inkling2-offline-prefix")
        writer = Inkling2OfflinePrefixEngine.new(model, max_seq, metal: true, fast_prefill: true,
          kv_cache: ML::GGUF::Inkling2KVCache::QbitP4, greedy_verifier: nil, prefill_tile: 128)
        reader = Inkling2OfflinePrefixEngine.new(model, max_seq, metal: true, fast_prefill: true,
          kv_cache: ML::GGUF::Inkling2KVCache::QbitP4, greedy_verifier: nil, prefill_tile: 128)

        begin
          window = writer.weights.config.sliding_window
          wrap_margin = 45
          prefix_size = ((1_024 + wrap_margin) // window + 1) * window - wrap_margin
          prefix = inkling2_offline_prefix_tokens(prefix_size)
          suffix_a = inkling2_offline_prefix_tokens(60, 3)
          suffix_b = inkling2_offline_prefix_tokens(60, 11)
          (prefix.size + suffix_a.size + requested + 1).should be <= max_seq
          (prefix.size % window).should eq(window - wrap_margin)

          writer.save_prefix_snapshot(archive, prefix)
          File.exists?(File.join(archive, "manifest.json")).should be_true
          File.exists?(File.join(archive, "state.bin")).should be_true
          reader.load_prefix_snapshot(archive)

          # Exercise an earlier short QBit request that leaves ordinary FP16
          # allocations behind before the larger packed snapshot is restored.
          short, short_hit = reader.prefill_request(inkling2_offline_prefix_tokens(32, 17), completion_tokens: 2)
          short.empty?.should be_false
          short_hit.should be_nil

          # A request ending exactly at the sealed prefix is a hit too.
          expected_prefix = inkling2_offline_prefix_reference(writer, prefix, [] of Int32, requested)
          actual_prefix, cached = reader.prefill_request(prefix, completion_tokens: requested)
          cached.should eq(prefix.size)
          inkling2_offline_prefix_bits(actual_prefix).should eq(inkling2_offline_prefix_bits(expected_prefix))
          reader.position.should eq(prefix.size)

          # The prefix reserve stored on disk is only two rows. A restore must
          # grow it for this known suffix and another 129 decode rows; the
          # combined continuation is larger than the old 128-row reserve.
          expected_a = inkling2_offline_prefix_reference(writer, prefix, suffix_a, requested)
          actual_a, cached = reader.prefill_request(prefix + suffix_a, completion_tokens: requested)
          cached.should eq(prefix.size)
          inkling2_offline_prefix_bits(actual_a).should eq(inkling2_offline_prefix_bits(expected_a))
          (prefix.size + suffix_a.size).should eq(reader.position)
          continuation = inkling2_offline_prefix_tokens(requested, 23)
          expected_continuation = continuation.first(4).map do |token|
            reference = writer.forward(token).not_nil!
            restored = reader.forward(token).not_nil!
            expected_bits = inkling2_offline_prefix_bits(reference)
            inkling2_offline_prefix_bits(restored).should eq(expected_bits)
            expected_bits
          end
          continuation[4..].each { |token| reader.forward(token, logits: false) }
          (prefix.size + suffix_a.size + requested).should eq(reader.position)
          expect_raises(ArgumentError, /completion reserve is full/) { reader.forward(0, logits: false) }

          # A same-length request with one changed prefix token takes the
          # existing cold miss path and does not poison the saved exact prefix.
          miss = prefix.dup
          miss[-1] += 1
          _, miss_hit = reader.prefill_request(miss, completion_tokens: 2)
          miss_hit.should be_nil

          expected_b = inkling2_offline_prefix_reference(writer, prefix, suffix_b, requested)
          actual_b, cached = reader.prefill_request(prefix + suffix_b, completion_tokens: requested)
          cached.should eq(prefix.size)
          inkling2_offline_prefix_bits(actual_b).should eq(inkling2_offline_prefix_bits(expected_b))

          # The same sealed state can branch repeatedly, including after a
          # different suffix has been decoded.
          actual_a, cached = reader.prefill_request(prefix + suffix_a, completion_tokens: requested)
          cached.should eq(prefix.size)
          inkling2_offline_prefix_bits(actual_a).should eq(inkling2_offline_prefix_bits(expected_a))

          state_path = File.join(archive, "state.bin")
          original_byte = File.open(state_path, "rb") do |file|
            file.seek(-1, IO::Seek::End)
            file.read_byte.not_nil!
          end
          inkling2_offline_prefix_write_last_byte(state_path, original_byte ^ 1_u8)
          expect_raises(ArgumentError, /checksum mismatch/) do
            reader.prefill_request(prefix, completion_tokens: requested)
          end
          expect_raises(Exception, /must be reset/) { reader.forward(0, logits: false) }

          # Restore the artifact bytes; the next request must reset the failed
          # engine and reuse the clean startup index successfully.
          inkling2_offline_prefix_write_last_byte(state_path, original_byte)
          recovered, cached = reader.prefill_request(prefix, completion_tokens: requested)
          cached.should eq(prefix.size)
          inkling2_offline_prefix_bits(recovered).should eq(inkling2_offline_prefix_bits(expected_prefix))

          # Keep the verified image. Growing an append must still work when
          # the disk payload is no longer valid.
          reader.load_prefix_snapshot(archive, retain: true)
          actual_a, cached = reader.prefill_request(prefix + suffix_a, completion_tokens: requested)
          cached.should eq(prefix.size)
          inkling2_offline_prefix_bits(actual_a).should eq(inkling2_offline_prefix_bits(expected_a))
          inkling2_offline_prefix_write_last_byte(state_path, original_byte ^ 1_u8)

          reader.forward(continuation[0], logits: false)
          committed = reader.position
          extended = prefix + suffix_a + continuation.first(2)
          budget = prefix.size + 512 + 1 - extended.size
          actual, cached = reader.prefill_request(extended, completion_tokens: budget)
          cached.should eq(committed)
          reader.position.should eq(committed + 1)
          inkling2_offline_prefix_bits(actual).should eq(expected_continuation[1])

          actual_b, cached = reader.prefill_request(prefix + suffix_b, completion_tokens: requested)
          cached.should eq(prefix.size)
          inkling2_offline_prefix_bits(actual_b).should eq(inkling2_offline_prefix_bits(expected_b))

          actual_prefix, cached = reader.prefill_request(prefix, completion_tokens: 1)
          cached.should eq(prefix.size)
          inkling2_offline_prefix_bits(actual_prefix).should eq(inkling2_offline_prefix_bits(expected_prefix))
          actual_prefix[0] = 1234_f32
          reader.forward(continuation[0], logits: false)
          expect_raises(ArgumentError, /completion reserve is full/) { reader.forward(continuation[1], logits: false) }
          actual_prefix, _ = reader.prefill_request(prefix, completion_tokens: 1)
          inkling2_offline_prefix_bits(actual_prefix).should eq(inkling2_offline_prefix_bits(expected_prefix))

          # A request ending at the seal can also grow the retained cache.
          actual_prefix, cached = reader.prefill_request(prefix, completion_tokens: 1_025)
          cached.should eq(prefix.size)
          inkling2_offline_prefix_bits(actual_prefix).should eq(inkling2_offline_prefix_bits(expected_prefix))

          # Eviction forces the next matching request to validate the archive.
          _, short_hit = reader.prefill_request(inkling2_offline_prefix_tokens(32, 17), completion_tokens: 2)
          short_hit.should be_nil
          expect_raises(ArgumentError, /checksum mismatch/) do
            reader.prefill_request(prefix, completion_tokens: requested)
          end
        ensure
          writer.close
          reader.close
          FileUtils.rm_rf(archive) if Dir.exists?(archive)
        end
      end
    end
  end
{% end %}
