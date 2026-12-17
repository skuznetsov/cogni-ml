require "file_utils"
require "../../src/ml/models/qwen_image21/studio/server"

include ML::QwenImage21::Studio

# Preserve native evidence before Studio removes the temporary job directory.
class CaptureBackend < NativeBackend
  def run(input : JobInput, output_dir : String, &progress : String, Int32? -> Nil) : JobOutput
    evidence = File.join(ENV["COGNI_STUDIO_BENCH_EVIDENCE"], input.token.job_id)
    FileUtils.mkdir_p(evidence)
    log_path = File.join(File.dirname(output_dir), "#{input.token.job_id}.log")
    File.touch(log_path)
    File.link(log_path, File.join(evidence, "native.log"))
    result = super(input, output_dir) { |stage, step| progress.call(stage, step) }
    artifacts = {
      "latents/qwen_image21_latents.bin"            => "latents.bin",
      "latents/qwen_image21_latents.json"           => "latents.json",
      "latents/latent.f32"                          => "latents.bin",
      "conditioning/qwen_image21_conditioning.bin"  => "conditioning.bin",
      "conditioning/qwen_image21_conditioning.json" => "conditioning.json",
      "conditioning/input.safetensors"              => "conditioning.safetensors",
      "image.png"                                   => "native.png",
    }
    artifacts.each do |source, destination|
      path = File.join(output_dir, source)
      File.link(path, File.join(evidence, destination)) if File.file?(path)
    end
    result
  end
end

abort "usage: capture MODEL_DIR GGUF DATA_DIR PORT" unless ARGV.size == 4
model_dir, gguf, data_dir = ARGV[0], ARGV[1], ARGV[2]
port = ARGV[3].to_i
abort "invalid model paths" unless File.directory?(model_dir) && File.file?(gguf)
abort "invalid port" unless port.in?(1024..65_535)
FileUtils.mkdir_p(data_dir)
File.open(File.join(data_dir, ".studio.lock"), "a+") do |lock|
  lock.flock_exclusive(blocking: false)
  app = App.new(Store.new(data_dir), CaptureBackend.new(model_dir, gguf), port)
  server = HTTP::Server.new { |context| app.call(context) }
  server.bind_tcp("127.0.0.1", port)
  {Signal::INT, Signal::TERM}.each do |signal|
    signal.trap do
      app.close
      server.close
    end
  end
  puts "bench_studio_pid=#{Process.pid}"
  STDOUT.flush
  begin
    server.listen
  ensure
    app.close
  end
end
