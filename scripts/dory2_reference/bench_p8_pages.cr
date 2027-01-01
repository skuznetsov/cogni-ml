# Direct Metal decode on a frozen prefix. Keep diagnostic unpack and all
# teacher-forced readbacks outside the greedy timing windows.
require "digest/sha256"
require "json"
require "../../src/ml/models/dory2/metal/queued_k6"
require "../../src/ml/models/dory2/metal/queued_p8_pages"
require "../../src/ml/metal/process_lease"

private alias Dory = ML::Dory2::Metal
private SUFFIX =   16
private HOT    = 1008

module ML::Dory2::Metal
  class PagedP8Session
    def packed_digests : Array(String)
      @prefixes.map do |prefix|
        packed = Slice.new(prefix.packed.buffer.contents.as(UInt8*) + prefix.packed.offset, prefix.packed.size.to_i32)
        Digest::SHA256.hexdigest(packed)
      end
    end

    def audit_pages(folder : String) : Array(String)
      raise "Expected a frozen two-pass Dory2" unless @prefixes.size == 9
      stage = ML::MetalBuffer.new(cold_rows.to_i64 * Ops::KV_BYTES_PER_TOKEN, ML::StorageMode::Shared)
      begin
        @prefixes.map_with_index do |prefix, slot|
          command { |op| op.diagnostic_unpack_p8_pages(prefix, View.new(stage)) }
          actual = Slice.new(stage.contents.as(UInt8*), stage.size.to_i32)
          packed = Slice.new(prefix.packed.buffer.contents.as(UInt8*) + prefix.packed.offset, prefix.packed.size.to_i32)
          expected = PagedP8Codec.decode(packed, cold_rows).to_unsafe_bytes
          unless actual == expected
            offset = actual.each_index.find { |i| actual[i] != expected[i] }
            raise "Metal page decode mismatch in slot #{slot} at byte #{offset}"
          end
          File.write(File.join(folder, "slot#{slot}.kv"), actual)
          Digest::SHA256.hexdigest(actual)
        end
      ensure
        stage.release
      end
    end
  end
end

private def raw_ns : Int64
  unless LibC.clock_gettime(LibC::CLOCK_MONOTONIC_RAW, out stamp) == 0
    raise RuntimeError.from_errno("clock_gettime")
  end
  stamp.tv_sec.to_i64 * 1_000_000_000_i64 + stamp.tv_nsec.to_i64
end

private def idle!
  if guard = ENV["DORY2_G32_GUARD"]?
    unless Process.run("python3", ["-B", guard], output: STDOUT, error: STDERR).success?
      raise "No idle GPU window"
    end
  end
end

private def read_ids(path : String, length : Int32) : Array(Int32)
  ids = File.read(path).strip.split(',').map(&.to_i).first(length)
  raise "Expected #{length} valid IDs" unless ids.size == length && ids.all?(&.in?(0...131072))
  ids
end

private def successors(session : Dory::CheckpointSession, token : Int32, steps : Int32) : Array(Int32)
  return session.greedy_steps(steps) if session.is_a?(Dory::QueuedCheckpointDecode)
  Array(Int32).new(steps) { token = session.append([token]) }
end

private def logit_digest(session : Dory::CheckpointSession) : String
  logits = session.logits
  raise "Invalid output row" unless logits.size == 131072 && logits.all?(&.finite?)
  Digest::SHA256.hexdigest(Slice.new(logits.to_unsafe, logits.size).to_unsafe_bytes)
end

decoder = "scalar"
length = 4096
warmup = false
while (arg = ARGV.first?) && arg.starts_with?("--")
  case arg
  when /\A--decode=(scalar|sparse|queued|queued-dense)\z/ then decoder = $1
  when /\A--length=(\d+)\z/                               then length = $1.to_i
  when "--warmup"                                         then warmup = true
  else                                                         raise "Invalid option #{arg}"
  end
  ARGV.shift
end
raise "Usage: bench_p8_pages [--decode=scalar|sparse|queued|queued-dense] [--length=N] [--warmup] fp16|p8|p8-tail|k6|k46|k46-q|k46-out|k46-tie|k46-joint|k46-split|k46-early|k46-logit|k46-signed|k46-first|k46-spread|k46-first-spread|k46-control|k6-guard|pagesN|uniformN|projectedN|massN|hybridNxR|spreadNxR|queryNxR IDS_FILE NEW_DIR [REPS] [STEPS] [ALTERNATE_IDS ...]" unless ARGV.size >= 3
mode, path, folder = ARGV.first(3)
page_mode = Dory::K6PagePlan::POLICIES.includes?(mode)
raise "Expected a page-aligned evaluation length" unless length.in?(4096..Dory::Session::MAX_CONTEXT) && length % 32 == 0
queued = decoder.in?("queued", "queued-dense")
prefix = length - SUFFIX
cold = prefix - HOT
reps = ARGV[3]?.try(&.to_i) || 0
steps = ARGV[4]?.try(&.to_i) || 128
reconstruction = 0
query_weighted = mode.starts_with?("query")
tie_policy = Dory::K6PagePlan.tie_policy?(mode)
split_policy = Dory::K6PagePlan.split_policy?(mode)
paired_seed_policy = Dory::K6PagePlan.paired_seed_policy?(mode)
logit_policy = mode == "k46-logit"
key_ranking = if mode.starts_with?("mass")
                Dory::PagedP8KeyRanking::SquaredProbability
              elsif mode.starts_with?("projected")
                Dory::PagedP8KeyRanking::Raw
              end
percent = if match = /\A(?:pages|uniform|projected|mass)(\d{1,3})\z/.match(mode)
            match[1].to_i
          elsif match = /\A(?:hybrid|spread|query)(\d{1,3})x(\d{1,3})\z/.match(mode)
            reconstruction = match[2].to_i
            raise "Invalid reconstruction share" unless reconstruction.in?(1..100)
            match[1].to_i
          elsif page_mode || mode.in?("fp16", "p8", "p8-tail", "k6")
            0
          else
            raise "Invalid mode"
          end
raise "Invalid page budget or run length" unless percent.in?(0..100) && reps >= 0 && steps.in?(1..(Dory::Session::MAX_CONTEXT - prefix))
ids = read_ids(path, length)
if paired_seed_policy && cold <= 0
  raise "#{mode} requires actual cold rows"
end
ids_hash = Digest::SHA256.hexdigest(ids.join(","))
suffixes = {ids_hash => ids.last(SUFFIX)}
ARGV.skip(5).each do |alternate|
  other = read_ids(alternate, length)
  raise "Alternate prompt differs before the checkpoint" unless ids.first(prefix) == other.first(prefix)
  key = Digest::SHA256.hexdigest(other.join(","))
  raise "Duplicate evaluation suffix" if suffixes.has_key?(key)
  suffixes[key] = other.last(SUFFIX)
end
context = prefix + Math.max(steps, SUFFIX)
Dir.mkdir(folder)
STDOUT.sync = true
lease = ML::Metal::ProcessLease.acquire
begin
  weights = Dory::Weights.new(ENV["DORY2_Q4_GGUF"])
  begin
    raise "Expected Dory2 Q4_K_M" unless weights.inspector.quantized?
    weights.prepare_sparse_down if decoder == "sparse"
    session = if queued && (page_mode || mode == "k6")
                Dory::QueuedK6Session.new(weights, 2, context, prepare_sparse: decoder == "queued")
              elsif queued && mode.in?("p8", "p8-tail")
                Dory::QueuedP8Session.new(weights, 2, context, prepare_sparse: decoder == "queued")
              elsif queued
                Dory::QueuedPagedP8Session.new(weights, 2, context, prepare_sparse: decoder == "queued")
              elsif mode == "fp16"
                Dory::CheckpointSession.new(weights, 2, context)
              elsif page_mode || mode == "k6"
                Dory::K6Session.new(weights, 2, context)
              elsif mode.in?("p8", "p8-tail")
                Dory::P8Session.new(weights, 2, context)
              else
                Dory::PagedP8Session.new(weights, 2, context)
              end
    begin
      sparse_layers = session.layout.layers.map(&.physical).uniq.select { |i| weights.sparse_down?("blk.#{i}.ffn_down.weight") }
      idle!
      started = Time.instant
      prompt = ids.first(prefix)
      freeze_seconds = 0.0
      selection_seconds = 0.0
      plans = [] of Array(Int32)
      first = if session.is_a?(Dory::PagedP8Session) && mode != "fp16"
                token = session.append_and_freeze_p8_pages!(prompt, HOT,
                  wide_percent: percent, uniform: mode.starts_with?("uniform"),
                  reconstruction_percent: reconstruction, stratified: mode.starts_with?("spread"),
                  query_weighted: query_weighted, key_ranking: key_ranking)
                freeze_seconds = session.freeze_seconds
                selection_seconds = session.selection_seconds
                plans = session.wide_pages
                token
              else
                if (split_policy || paired_seed_policy) && session.is_a?(Dory::K6Session)
                  session.capture_split_queries!(prefix, HOT)
                elsif tie_policy && session.is_a?(Dory::K6Session)
                  session.capture_tie_queries!(prefix, HOT)
                elsif Dory::K6PagePlan.query_policy?(mode) && session.is_a?(Dory::K6Session)
                  query_span = Dory::K6PagePlan.spread_policy?(mode) ? prefix - cold : 8
                  session.capture_page_queries!(prefix, query_span)
                end
                token = session.append(prompt)
                if session.is_a?(Dory::P8Session)
                  freeze = Time.instant
                  session.freeze_p8!(HOT, refine: mode == "p8")
                  freeze_seconds = (Time.instant - freeze).total_seconds
                elsif session.is_a?(Dory::K6Session)
                  freeze = Time.instant
                  if mode == "k46-signed"
                    # Only the dense prediction enters calibration. Evaluation
                    # suffixes are never passed to the page selector.
                    session.freeze_k6_signed!(HOT, token)
                  elsif logit_policy
                    session.freeze_k6_logit!(HOT, token)
                    choice = session.logit_choice || raise "Missing Dory2 logit choice after k46-logit freeze"
                    raise "Dory2 logit choice token differs from dense-prefix first token" unless choice.token == token
                  else
                    page_mode ? session.freeze_k6_pages!(HOT, mode) : session.freeze_k6!(HOT)
                  end
                  freeze_seconds = (Time.instant - freeze).total_seconds
                end
                token
              end
      total_seconds = (Time.instant - started).total_seconds
      # Exclude diagnostic unpack buffers and teacher-forced readback from
      # the high-water mark of the actual prefill and freeze path.
      prefill_peak_bytes = ML::MetalBuffer.stats[:peak_bytes]
      raise "Unexpected prefill length" unless session.position == prefix
      bytes = case session
              when Dory::P8Session, Dory::PagedP8Session, Dory::K6Session then session.kv_bytes
              else                                                             context.to_i64 * 9 * Dory::Ops::KV_BYTES_PER_TOKEN
              end
      puts "mode=#{mode} bytes=#{bytes} wide=#{plans.sum(&.size)} freeze_s=#{freeze_seconds} prefill_plus_freeze_s=#{total_seconds}"
      prefill_sha = logit_digest(session)
      cold_sha = session.is_a?(Dory::PagedP8Session) && session.cold_rows > 0 ? session.audit_pages(folder) : [] of String
      packed_sha = session.is_a?(Dory::PagedP8Session) ? session.packed_digests : [] of String
      # Reuse the same packed bytes and recurrent state across suffixes.
      hashes = {} of String => String
      suffixes.each do |key, suffix|
        session.save_checkpoint
        output = File.join(folder, key == ids_hash ? "logits.f32" : "#{key}.f32")
        File.open(output, "w") do |io|
          suffix.each do |id|
            session.append([id])
            logits = session.logits
            raise "Nonfinite logits" unless logits.all?(&.finite?)
            io.write(Slice.new(logits.to_unsafe, logits.size).to_unsafe_bytes)
          end
        end
        session.restore_checkpoint
        hashes[key] = Digest::SHA256.hexdigest(File.read(output))
      end
      timings = [] of NamedTuple(start_ns: Int64, end_ns: Int64, tps: Float64, gpu_seconds: Float64)
      greedy = [] of Int32
      final_sha = nil.as(String?)
      warm = [] of Int32
      if warmup
        session.save_checkpoint
        warm = successors(session, first, Math.min(steps, 32))
        session.restore_checkpoint
      end
      live_bytes = ML::MetalBuffer.stats[:live_bytes]
      reps.times do |rep|
        raise "Checkpoint output changed" unless session.position == prefix && logit_digest(session) == prefill_sha
        session.save_checkpoint
        idle!
        gpu_start = session.gpu_seconds
        start = raw_ns
        generated = successors(session, first, steps)
        finish = raw_ns
        gpu_seconds = session.gpu_seconds - gpu_start
        raise "Unexpected decode frontier" unless generated.size == steps && session.position == prefix + steps
        digest = logit_digest(session)
        raise "Warmup disagrees with decode" unless generated.first(warm.size) == warm
        raise "Non-reproducible greedy continuation" unless rep == 0 || (generated == greedy && digest == final_sha)
        greedy = generated
        final_sha = digest
        session.restore_checkpoint
        tps = steps * 1e9 / (finish - start)
        timings << {start_ns: start, end_ns: finish, tps: tps, gpu_seconds: gpu_seconds}
        puts "rep=#{rep} steps=#{steps} start=#{start} end=#{finish} tps=#{tps}"
      end
      query_rows = Dory::K6PagePlan.query_policy?(mode) || (percent > 0 && (reconstruction < 100 || query_weighted)) ? 8 : 0
      query_span = Dory::K6PagePlan.query_policy?(mode) ? (Dory::K6PagePlan.spread_policy?(mode) ? prefix - cold : 8) : 0
      page_modes = session.is_a?(Dory::K6Session) ? session.page_modes : [] of Array(UInt8)
      result = {page_modes: page_modes, mode: mode, context: context, prefix: prefix, cold: cold, query_rows: query_rows, query_span: query_span, steps: steps,
                decoder: decoder, sparse_layers: sparse_layers, live_bytes: live_bytes, prefill_peak_bytes: prefill_peak_bytes,
                warmup_steps: warm.size, final_logits_sha256: final_sha,
                reconstruction_percent: reconstruction, stratified: mode.starts_with?("spread"), query_weighted: query_weighted,
                key_ranking: key_ranking.try(&.to_s),
                ids_sha256: ids_hash, prefill_sha256: prefill_sha,
                logits_sha256: hashes.delete(ids_hash).not_nil!, alternate_logits: hashes,
                decoded_sha256: cold_sha, packed_sha256: packed_sha, kv_bytes: bytes, wide_pages: plans, first: first, greedy: greedy,
                selection_seconds: selection_seconds, freeze_seconds: freeze_seconds,
                prefill_plus_freeze_seconds: total_seconds, timings: timings}
      output = if split_policy || tie_policy || paired_seed_policy
                 augmented = result.merge(early_query_rows: 8, early_query_span: (split_policy || paired_seed_policy) ? 8 : HOT - 8)
                 if mode == "k46-signed"
                   signed = session.as?(Dory::K6Session).try(&.signed_choice) ||
                            raise "Missing Dory2 signed calibration"
                   raise "Signed calibration input differs from result.first" unless signed.inputs.first == first
                   augmented.merge(signed_choice: signed)
                 elsif logit_policy
                   choice = session.as?(Dory::K6Session).try(&.logit_choice) ||
                            raise "Missing Dory2 logit choice for k46-logit result"
                   raise "Dory2 logit choice token differs from result.first" unless choice.token == first
                   augmented.merge(logit_choice: choice)
                 else
                   augmented
                 end
               else
                 result
               end
      File.write(File.join(folder, "result.json"), output.to_json)
    ensure
      session.close
    end
  ensure
    weights.close
  end
ensure
  lease.close
end
