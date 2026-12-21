# Native single-image forward and optional packed block capture for Scene Lab.
require "json"
require "option_parser"
require "../benchmarks/image_studio/qwen4_vision_click"
require "../src/ml/models/qwen4/metal/vision"
require "../src/ml/core/png_decode"
require "../src/ml/metal/autorelease_pool"
require "../src/ml/metal/process_lease"

struct VisionInput
  include JSON::Serializable
  getter id : String
  getter pose : String
  getter palms : Array(Array(Float64 | Int32)) = [] of Array(Float64 | Int32)
end

def save_features(path : String, values : Array(Float32))
  raise "nonfinite features at #{path}" unless values.all?(&.finite?)
  File.write(path, Bytes.new(values.to_unsafe.as(UInt8*), values.size * 4))
end

capture = false
readout = nil.as(Qwen4VisionClick?)
parser = OptionParser.new do |opts|
  opts.banner = "usage: qwen4_vision MODEL_DIR REQUESTS_JSON OUTPUT_DIR [--capture] [--readout FILE]"
  opts.on("--capture", "Save all packed hidden states") { capture = true }
  opts.on("--readout FILE", "Predict joints from palm clicks on 256x256 inputs") { |file| readout = Qwen4VisionClick.new(file) }
end
parser.parse
abort parser.to_s unless ARGV.size == 3
model, requests, dest = ARGV
inputs = Array(VisionInput).from_json(File.read(requests))
raise "invalid input IDs" unless inputs.size > 0 && inputs.map(&.id).uniq.size == inputs.size &&
                                 inputs.all? { |i| i.id.matches?(/\A[A-Za-z0-9_-]+\z/) }
if inputs.any? { |i| !i.palms.empty? } && !readout
  abort "palm clicks require --readout"
end
Dir.mkdir_p(dest)
lease = ML::Metal::ProcessLease.acquire
begin
  start = Time.instant
  tower = ML::GGUF::Qwen4::Metal::Vision.new(model)
  begin
    puts({load_ms: (Time.instant - start).total_milliseconds, device: ML::Metal::Device.instance.name,
          allocated_bytes: ML::Metal::Device.instance.current_allocated_size, capture: capture}.to_json)
    inputs.each do |frame|
      ML::Metal::AutoreleasePool.with_pool do
        start = Time.instant
        image = ML::PNG.read_rgba(frame.pose)
        if readout && (image[:width] != 256 || image[:height] != 256)
          raise ArgumentError.new("Scene Lab readout requires a 256x256 source")
        end
        decoded = Time.instant
        result = tower.encode(image[:pixels], image[:width], image[:height], capture: capture, tap_layer: readout.try(&.block))
        end_time = Time.instant
        predictions = if probe = readout
                        z = probe.project(result.taps[probe.block])
                        frame.palms.map do |palm|
                          joints = probe.localize(z, palm.map(&.to_f64))
                          {palm: palm, elbow: joints[:elbow], shoulder: joints[:shoulder]}
                        end
                      end
        localized = Time.instant
        path = File.join(dest, frame.id)
        save_features("#{path}.merged.f32", result.merged_features)
        result.taps.each do |block, values|
          next unless capture
          suffix = block == -1 ? "input" : "layer#{block}"
          save_features("#{path}.#{suffix}.f32", values)
        end
        puts({id: frame.id, grid: [result.grid_height, result.grid_width], gpu_ms: result.gpu_ms,
              encode_ms: (end_time - decoded).total_milliseconds, png_ms: (decoded - start).total_milliseconds,
              readout_ms: (localized - end_time).total_milliseconds, predictions: predictions,
              write_ms: (Time.instant - localized).total_milliseconds}.to_json)
        STDOUT.flush
      end
    end
  ensure
    tower.close
  end
ensure
  lease.close
end
