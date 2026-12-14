require "file_utils"
require "../src/ml/models/qwen_image21/studio/server"

include ML::QwenImage21::Studio

def usage : NoReturn
  STDERR.puts "usage: qwen_image21_studio MODEL_DIR GGUF DATA_DIR [PORT]"
  STDERR.puts "Build with: make qwen_image21_studio"
  STDERR.puts "Run with: build/qwen_image21_studio MODEL_DIR GGUF DATA_DIR [PORT]"
  exit 2
end

usage unless ARGV.size.in?(3..4)

model_dir = File.expand_path(ARGV[0])
gguf = File.expand_path(ARGV[1])
data_dir = File.expand_path(ARGV[2])
port = ARGV[3]?.try(&.to_i?) || 8789

abort "MODEL_DIR must be an existing local directory" unless File.directory?(model_dir)
abort "GGUF must be an existing local file" unless File.file?(gguf)
abort "port must be in 1024..65535" unless port.in?(1024..65_535)

FileUtils.mkdir_p(data_dir)
File.open(File.join(data_dir, ".studio.lock"), "a+") do |lock|
  begin
    lock.flock_exclusive(blocking: false)
  rescue IO::Error
    abort "another Qwen Image Studio is already using this data directory"
  end

  store = Store.new(data_dir)
  backend = NativeBackend.new(model_dir, gguf)
  app = App.new(store, backend, port)
  server = HTTP::Server.new { |context| app.call(context) }
  server.bind_tcp("127.0.0.1", port)
  {Signal::INT, Signal::TERM}.each do |signal|
    signal.trap do
      app.close
      server.close
    end
  end

  puts "Qwen Image Studio: http://127.0.0.1:#{port}"
  puts "Local library: #{data_dir}"
  puts "Qwen model: #{File.basename(model_dir)}"
  ideogram = backend.status["models"].as_a[1]
  puts "Ideogram 4.6: #{ideogram["available"].as_bool ? "available" : "unavailable"}"
  server.listen
ensure
  app.try(&.close)
end
