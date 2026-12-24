require "option_parser"
require "../src/ml/models/dory2/inspector"

path = ""
loops = nil.as(Int32?)
mode = ML::Dory2::CacheMode::PerLoop
show_tensors = false

parser = OptionParser.new do |options|
  options.banner = "Usage: crystal run examples/dory2_inspect.cr -- --model FILE [options]"
  options.on("--model FILE", "Dory 2.0 BF16 or Q4_K_M GGUF") { |value| path = value }
  options.on("--loops N", "Show one loop budget (default: all budgets)") { |value| loops = value.to_i32 }
  options.on("--cache MODE", "per_loop or last_loop (default: per_loop)") { |value| mode = ML::Dory2::CacheMode.parse(value) }
  options.on("--tensors", "Print the physical tensor inventory") { show_tensors = true }
  options.on("-h", "--help", "Show this help") { puts options; exit }
end

begin
  parser.parse
  raise ArgumentError.new("--model is required") if path.empty?
  inspector = ML::Dory2::Inspector.new(path)
  begin
    config = inspector.config
    config.validate_4b!
    profile = inspector.quantized? ? "Q4_K_M" : "BF16"
    puts "Dory 2.0 4B | weights=#{profile} | physical=#{config.pattern.size} | vocab=#{config.vocab_size} | tensors=#{inspector.tensors.size} | data_offset=#{inspector.gguf.data_offset}"
    puts "pattern=#{config.pattern} | cache=#{mode} | rms_epsilon=#{config.rms_epsilon}"
    budgets = loops ? [loops.not_nil!] : (1..config.max_loops).to_a
    budgets.each do |budget|
      layout = config.layout(budget, mode)
      puts "\nloops=#{budget} logical=#{layout.layers.size} kv_slots=#{layout.kv_slots} gdp_slots=#{layout.state_slots}"
      puts "logical physical kind section loop condition kv_slot gdp_slot"
      layout.layers.each do |layer|
        puts [layer.logical, layer.physical, layer.kind, layer.section, layer.loop_index || "-",
              layer.condition_index || "-", layer.kv_slot || "-", layer.state_slot || "-"].join(" ")
      end
    end
    if show_tensors
      puts "\ntensor dtype dimensions offset"
      inspector.tensors.each_value do |info|
        puts "#{info.name} #{info.type.name} #{info.dims} #{info.offset}"
      end
    end
  ensure
    inspector.close
  end
rescue ex
  STDERR.puts "dory2_inspect: #{ex.message}"
  STDERR.puts parser
  exit 1
end
