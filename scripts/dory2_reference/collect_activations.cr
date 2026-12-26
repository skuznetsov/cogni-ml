require "../../src/ml/models/dory2/metal/session"
require "../../src/ml/metal/process_lease"
require "./activation_quant"

private alias AQ = Dory2Reference::ActivationQuant
private alias Metal = ML::Dory2::Metal

abort "Usage: collect_activations BF16.gguf PROMPT.ids [PROMPT.ids ...]" if ARGV.size < 2
paths = ARGV[1..]
prompts = paths.map do |path|
  ids = File.read(path).strip.split(/[\s,]+/).map(&.to_i)
  unless ids.size.in?(1..Metal::Session::MAX_CONTEXT) && ids.all?(&.in?(0...131072))
    abort "Invalid calibration sequence"
  end
  ids
end
stats = {} of String => AQ::Moments
lease = ML::Metal::ProcessLease.acquire
begin
  weights = Metal::Weights.new(ARGV[0])
  begin
    abort "Expected a BF16 teacher" if weights.inspector.quantized?
    session = Metal::Session.new(weights, 2, prompts.max_of(&.size), trace_projection_inputs: true)
    begin
      prompts.each do |ids|
        session.reset
        ids.each do |token|
          session.append([token], trace: true)
          trace = session.trace_values
          session.layout.layers.each do |layer|
            next if layer.kind.attention?
            second = layer.kind.gdp? ? "ssm_out" : "ffn_down"
            {"projection", second}.each do |key|
              values = trace["#{key}-#{layer.logical}"]
              width = key == "ffn_down" ? 12288 : 3072
              (stats["blk.#{layer.physical}.#{key}"] ||= AQ::Moments.new(width)).add(values)
            end
          end
          (stats["output"] ||= AQ::Moments.new(3072)).add(trace["result_norm"])
        end
        STDERR.puts "Collected #{ids.size} teacher-forced rows"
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
stats.to_json(STDOUT)
