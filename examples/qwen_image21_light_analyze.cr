require "../src/ml/models/qwen_image21/studio/light_analyzer"

if ARGV.size < 3
  STDERR.puts "Usage: analyze MODEL_DIR CODEC LATENT.f32..."
  exit 2
end

begin
  model = ML::QwenImage21::Studio::LightAnalyzer::Model.new(ARGV[0], ARGV[1])
  count = 1024 * ML::QwenImage21::Studio::LightAnalyzer.channels(ARGV[1])
  ARGV[2..].each do |file|
    latent = ML::QwenImage21::Studio::LightAnalyzer.read_f32(file, count)
    puts ML::QwenImage21::Studio::LightAnalyzer.result(file, model.predict(latent)).to_json
  end
rescue ex
  STDERR.puts "analyze: #{ex.message}"
  exit 1
end
