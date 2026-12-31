# Replay all nine paged attention calls from the first decode after a real
# two-pass prefill. Each replay writes the same K/V at the same position.
# The measured GPU time includes KV append, attention, fold and merge.
# It excludes model projections, capture, hashing, and the rest of decode.
# Set DORY2_Q4_GGUF and optionally DORY2_G32_GUARD (a Python idle check).
require "digest/sha256"
require "json"
require "../../src/ml/models/dory2/metal/p8_pages_session"
require "../../src/ml/metal/process_lease"

module ML::Dory2::Metal
  class PageReplay < PagedP8Session
    @data = [] of Tuple(Rows, Rows, Rows, Rows)

    private def attend(op : Ops, slot : Int32, q : Rows, k : Rows, v : Rows, pos : Int32, output : Rows) : Nil
      super
      return if @prefixes.empty?
      raise "Unexpected slot" unless @data.size == slot
      input = Rows.new(allocate(11264), 1, 11264, 11264)
      actual = Rows.new(allocate(3072, shared: true), 1, 3072, 3072)
      a, b, c = input.slice(0, 3072), input.slice(3072, 1024), input.slice(4096, 1024)
      op.map("dory2_copy", a[0], q[0])
      op.map("dory2_copy", b[0], k[0])
      op.map("dory2_copy", c[0], v[0])
      op.map("dory2_copy", actual[0], output[0])
      @data << {a, b, c, actual}
    end

    def output_digests : Array(String)
      raise "Missing slots" unless @data.size == 9
      @data.map do |item|
        a = item[3].storage.buffer.read(3072)
        raise "Invalid attention output" unless a.all?(&.finite?)
        Digest::SHA256.hexdigest(Slice.new(a.to_unsafe, a.size).to_unsafe_bytes)
      end
    end

    # Catch stale outputs even when captured and replayed results agree.
    def invalidate_outputs! : Nil
      @data.each do |item|
        item[3].storage.buffer.contents.as(Float32*).to_slice(3072).fill(Float32::NAN)
      end
    end

    def sample(cycles : Int32, batch : Int32) : Float64
      before = @gpu_seconds
      cycles.times do
        previous = @gpu_seconds
        command do |op|
          batch.times do
            @data.each_with_index do |item, slot|
              q, k, v, outrow = item
              op.attention_p8_pages(q, k, v, @kv[slot], @prefixes[slot], @position - 1, outrow, @scratch[:workspace])
            end
          end
        end
        raise "Missing Metal command timestamp" unless @gpu_seconds > previous
      end
      @gpu_seconds - before
    end
  end
end

private def raw_ns : Int64
  raise "clock unavailable" unless LibC.clock_gettime(LibC::CLOCK_MONOTONIC_RAW, out stamp) == 0
  stamp.tv_sec.to_i64 * 1_000_000_000_i64 + stamp.tv_nsec.to_i64
end

private def idle!
  if guard = ENV["DORY2_G32_GUARD"]?
    raise "GPU busy" unless Process.run("python3", ["-B", guard], output: STDOUT, error: STDERR).success?
  end
end

private alias Dory = ML::Dory2::Metal
raise "Usage: profile_p8_pages LENGTH WIDE_PERCENT REPS IDS OUTPUT_DIR" unless ARGV.size == 5
length, percent, reps = ARGV.first(3).map(&.to_i)
# Length includes 16 held-out IDs, 1,008 hot rows and at least one cold page.
unless length.in?(1056..(Dory::Session::MAX_CONTEXT - 112)) && percent.in?(0..100) && reps.in?(1..100)
  raise ArgumentError.new("Invalid context length, page budget or repetitions")
end
folder = ARGV[4]
ids = File.read(ARGV[3]).strip.split(',').map(&.to_i).first(length)
raise "Invalid IDs" unless ids.size == length && ids.all?(&.in?(0...131072))
STDOUT.sync = true
Dir.mkdir(folder)
lease = ML::Metal::ProcessLease.acquire
begin
  weights = Dory::Weights.new(ENV["DORY2_Q4_GGUF"])
  begin
    raise "Expected Dory2 Q4_K_M" unless weights.inspector.quantized?
    session = Dory::PageReplay.new(weights, 2, length + 112)
    begin
      idle!
      id = session.append_and_freeze_p8_pages!(ids.first(length - 16), 1008, wide_percent: percent)
      session.append([id])
      digest = session.output_digests
      puts "Captured #{length} #{percent} #{id} #{session.wide_pages.sum(&.size)}"
      File.touch(File.join(folder, "captured"))
      batch = 8
      session.invalidate_outputs!
      session.sample(2, batch)
      delta = session.sample(5, batch)
      raise "Invalid calibration" unless delta.finite? && delta > 0
      cycles = (5 * 1.6 / delta).ceil.to_i.clamp(2, 1800)
      raise "Calibration mismatch" unless digest == session.output_digests
      puts "Cycles #{cycles} batch #{batch}"
      timings = Array.new(reps) do
        session.invalidate_outputs!
        idle!
        a = raw_ns
        seconds = session.sample(cycles, batch)
        b = raw_ns
        raise "Invalid timing" unless b > a && seconds.finite? && seconds > 0
        raise "Replay mismatch" unless digest == session.output_digests
        {start_ns: a, end_ns: b, microseconds: 1e6 * seconds / (cycles * batch), gpu_seconds: seconds}
      end
      report = {digest: digest, first: id, length: length, percent: percent,
                ids_sha256: Digest::SHA256.hexdigest(ids.join(",")), batch: batch, cycles: cycles,
                plans: session.wide_pages, timings: timings}
      File.write(File.join(folder, "replay.json"), report.to_json)
    ensure
      session.close
    end
  ensure
    weights.close
  end
ensure
  lease.close
end
