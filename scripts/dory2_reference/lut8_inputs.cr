require "json"
require "digest/sha256"
require "../../src/ml/models/dory2/metal/session"
require "../../src/ml/metal/process_lease"

private alias Metal = ML::Dory2::Metal

# Keep the prompt prefix in the context but fit only the requested suffix.
# The binary payload is [position, logical FFN, input channel] in Float32.
abort "Usage: lut8_inputs BF16.gguf NEW_DIR ROWS PROMPT.ids ..." unless ARGV.size >= 4
model, dir = ARGV[0], ARGV[1]
rows = ARGV[2].to_i
abort "Invalid capture length" unless rows.in?(1..1024)
paths = ARGV[3..]
abort "Duplicate input name" if paths.map { |p| File.basename(p) }.uniq.size != paths.size
sequences = paths.map do |path|
  ids = File.read(path).strip.split(/[\s,]+/).map(&.to_i)
  unless ids.size.in?(rows..Metal::Session::MAX_CONTEXT) && ids.all?(&.in?(0...131072))
    abort "Invalid input or too few tokens in #{path}"
  end
  ids
end
Dir.mkdir(dir, 0o700)
lease = ML::Metal::ProcessLease.acquire
begin
  weights = Metal::Weights.new(model)
  begin
    abort "Expected BF16 weights" if weights.inspector.quantized?
    digest = File.open(model) { |f| Digest::SHA256.hexdigest(f) }
    session = Metal::Session.new(weights, 2, sequences.max_of(&.size), trace_projection_inputs: true)
    begin
      layers = session.layout.layers.select(&.kind.mlp?)
      visits = layers.map { |l| {l.physical, l.logical} }
      sequences.each_with_index do |ids, i|
        session.reset
        start = ids.size - rows
        session.append(ids.first(start)) if start > 0
        path = File.join(dir, File.basename(paths[i]) + ".ffn")
        header = {version: 1, model: digest, ids: ids, rows: rows, visits: visits}
        File.open(path, "wb", perm: 0o600) do |io|
          io.puts header.to_json
          ids.last(rows).each do |token|
            session.append([token], trace: true)
            values = session.trace_values
            layers.each do |layer|
              x = values["projection-#{layer.logical}"]
              raise "Invalid FFN input" unless x.size == 3072 && x.all?(&.finite?)
              io.write(Slice.new(x.to_unsafe, x.size).to_unsafe_bytes)
            end
          end
        end
        STDERR.puts "#{File.basename(path)} rows=#{rows} visits=#{visits.size}"
      end
    ensure
      session.close
    end
  ensure
    weights.close
  end
ensure
  lease.close
end
