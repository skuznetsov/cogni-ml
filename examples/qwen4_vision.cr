# Native single-image forward and optional packed block capture for Scene Lab.
require "json"
require "option_parser"
require "../benchmarks/image_studio/qwen4_vision_click"
require "../src/ml/models/qwen4/metal/vision"
require "../src/ml/core/png_decode"
require "../src/ml/metal/autorelease_pool"
require "../src/ml/metal/process_lease"

alias VisionTower = ML::GGUF::Qwen4::Metal::Vision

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
stop_at = nil.as(Int32?)
readout_file = nil.as(String?)
parser = OptionParser.new do |opts|
  opts.banner = "usage: qwen4_vision MODEL_DIR REQUESTS_JSON OUTPUT_DIR [--capture | --stop-at BLOCK] [--readout FILE]"
  opts.on("--capture", "Save all packed hidden states") { capture = true }
  opts.on("--stop-at BLOCK", "Run through this zero-based block and save only its hidden state") do |value|
    stop_at = value.to_i32? || abort "--stop-at requires an integer block"
  end
  opts.on("--readout FILE", "Predict joints from palm clicks on 256x256 inputs") { |file| readout_file = file }
end
parser.parse
abort parser.to_s unless ARGV.size == 3
if requested = stop_at
  abort "--stop-at requires a block in 0...#{ML::GGUF::Qwen4VisionWeights::NUM_LAYERS}" unless requested.in?(0...ML::GGUF::Qwen4VisionWeights::NUM_LAYERS)
  abort "--stop-at cannot be combined with --capture" if capture
end
readout = readout_file.try { |file| Qwen4VisionClick.new(file) }
abort "--readout block must match --stop-at" if stop_at && readout && readout.block != stop_at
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
  tower = VisionTower.new(model)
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
        result = if block = stop_at
                   tower.encode_until(image[:pixels], image[:width], image[:height], block)
                 else
                   tower.encode(image[:pixels], image[:width], image[:height], capture: capture, tap_layer: readout.try(&.block))
                 end
        end_time = Time.instant
        predictions = if probe = readout
                        features = result.is_a?(VisionTower::PrefixResult) ? result.hidden : result.taps[probe.block]
                        z = probe.project(features)
                        frame.palms.map do |palm|
                          joints = probe.localize(z, palm.map(&.to_f64))
                          {palm: palm, elbow: joints[:elbow], shoulder: joints[:shoulder]}
                        end
                      end
        localized = Time.instant
        path = File.join(dest, frame.id)
        if result.is_a?(VisionTower::PrefixResult)
          save_features("#{path}.layer#{stop_at}.f32", result.hidden)
        else
          save_features("#{path}.merged.f32", result.merged_features)
          if capture
            result.taps.each do |block, values|
              suffix = block == -1 ? "input" : "layer#{block}"
              save_features("#{path}.#{suffix}.f32", values)
            end
          end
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
