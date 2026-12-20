# Native offline FFN delta exporter. Input is a JSON array of {id,pose,zero}.
require "json"
require "../src/ml/gguf/qwen_image21_conditioning_bundle"
require "../src/ml/gguf/qwen_image21_metal"
require "../src/ml/gguf/qwen_image21_weights"
require "../src/ml/models/qwen_image21/metal/vae_encode"
require "../src/ml/core/png"
require "../src/ml/core/png_decode"
require "../src/ml/metal/autorelease_pool"
require "../src/ml/metal/process_lease"
require "../benchmarks/image_studio/scene_draft_ffn"

alias Q = ML::GGUF
alias VAE = ML::QwenImage21::Metal::VaeEncode

struct DraftInput
  include JSON::Serializable
  getter id : String
  getter pose : String
  getter zero : String
end

def bytes(values : Array(Float32))
  Bytes.new(values.to_unsafe.as(UInt8*), values.size * 4)
end

def encode(vae, path)
  image = ML::PNG.read_rgba(path, max_side: 256)
  raise "expected 256x256 PNG" unless image[:width] == 256 && image[:height] == 256
  vae.encode_rgba8(image[:pixels].to_a, 256, 256).values
end

def forward(z, c, model, stack)
  Q::QwenImage21TransformerCPU.forward(
    z, c.encoder_hidden_states, 0.35_f32, [StaticArray[1, 16, 16]],
    c.encoder_img_mask + Array.new(64, true),
    model.transformer_weights, model.transformer_config,
    encoder_hidden_states_mask: c.encoder_hidden_states_mask,
    backend: Q::QwenImage21MetalProjectionBackend.new(strict: true),
    layer_stack_backend: stack).output
end

def noisy(latent, noise)
  raise "latent shape mismatch" unless latent.size == 256 * 64 && noise.size == latent.size
  Array(Float32).new(latent.size) { |i| 0.65_f32 * latent[i] + 0.35_f32 * noise[i] }
end

abort "usage: scene_draft_ffn NEUTRAL_BUNDLE_DIR INPUT_JSON OUT_DIR" unless ARGV.size == 3
c = Q::QwenImage21ConditioningBundle.load(File.join(ARGV[0], "qwen_image21_conditioning.json"))
raise "expected text-only 256px bundle" unless c.img_shapes == [StaticArray[1, 16, 16]] && c.encoder_img_mask.none? && c.initial_target_latents.size == 256 * 64
inputs = Array(DraftInput).from_json(File.read(ARGV[1]))
raise "invalid IDs" unless inputs.map(&.id).uniq.size == inputs.size && inputs.all? { |v| v.id.matches?(/\A[a-zA-Z0-9_-]+\z/) }
output_dir = ARGV[2]
Dir.mkdir_p(output_dir)
lease = ML::Metal::ProcessLease.acquire
begin
  raise "Metal unavailable" unless ML::Metal::Device.init!
  vae = VAE::Encoder.new(ENV["QWEN_IMAGE21_MODEL_DIR"])
  model = Q::QwenImage21Weights.from_gguf(ENV["QWEN_IMAGE21_GGUF"])
  stack = Q::QwenImage21MetalLayerStackBackend.new
  begin
    inputs.each do |input|
      ML::Metal::AutoreleasePool.with_pool do
        zero_z = noisy(encode(vae, input.zero), c.initial_target_latents)
        pose_z = input.pose == input.zero ? zero_z : noisy(encode(vae, input.pose), c.initial_target_latents)
        forward(zero_z, c, model, stack) if stack.prefix_cache_builds == 0
        zero = DraftFFN.new
        pose = DraftFFN.new
        begin
          a = zero.capture { forward(zero_z, c, model, stack) }
          b = pose.capture { forward(pose_z, c, model, stack) }
          duplicate = bytes(zero_z) == bytes(pose_z)
          raise "duplicate forward changed" if duplicate && bytes(a) != bytes(b)
          stats = [] of NamedTuple(layer: Int32, rms: Float64, max_abs: Float64)
          DraftFFN::LAYERS.each do |layer|
            delta = pose.delta(zero, layer)
            raise "duplicate delta nonzero" if duplicate && delta.any? { |v| v != 0 }
            rms = Math.sqrt(delta.sum { |v| v.to_f64 ** 2 } / delta.size)
            File.write(File.join(output_dir, "#{input.id}.layer#{layer}.f32"), bytes(delta))
            stats << {layer: layer, rms: rms, max_abs: delta.max_of(&.abs).to_f64}
          end
          raise "edited input produced zero delta" if !duplicate && stats.all? { |s| s[:rms] == 0 }
          File.write(File.join(output_dir, "#{input.id}.json"), {
            shape: [16, 16, 64], dtype: "float32-le", layout: "HWC",
            projection: "mean of contiguous groups of 64 of 4096 FFN channels",
            delta: "pose gated projection minus zero gated projection",
            sigma: 0.35, conditioning: "shared text-only bundle", duplicate: duplicate, layers: stats,
          }.to_json)
          puts "#{input.id} #{stats.to_json}"
        ensure
          zero.close
          pose.close
        end
      end
    end
  ensure
    stack.close
    model.close
  end
ensure
  lease.close
end
