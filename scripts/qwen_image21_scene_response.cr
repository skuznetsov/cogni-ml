# Offline directional probes. No edit mask, conditional image, or reference flow.
require "../src/ml/gguf/qwen_image21_conditioning_bundle"
require "../src/ml/gguf/qwen_image21_metal"
require "../src/ml/gguf/qwen_image21_weights"
require "../src/ml/gguf/qwen_image21_flow_match"
require "../src/ml/models/qwen_image21/metal/flow_match"
require "../src/ml/models/qwen_image21/metal/vae_encode"
require "../src/ml/core/png_decode"
require "../src/ml/metal/autorelease_pool"
require "../src/ml/metal/process_lease"

{% if flag?(:scene_pivot_trace) %}
  require "./scene_pivot_tap"
{% end %}

module QwenResponse
  extend self
  alias Q = ML::GGUF
  alias VAE = ML::QwenImage21::Metal::VaeEncode

  def bytes(values : Array(Float32))
    Bytes.new(values.to_unsafe.as(UInt8*), values.size * 4)
  end

  def encode(rows, root)
    encoder = VAE::Encoder.new(ENV["QWEN_IMAGE21_MODEL_DIR"])
    rows.each do |row|
      ML::Metal::AutoreleasePool.with_pool do
        pixels, width, height = ML::PNG.read_rgba(row["image"].as_s).values
        raise "expected 512px image" unless width == 512 && height == 512
        z = encoder.encode_rgba8(pixels.to_a, height, width).values
        raise "invalid VAE output" unless z.size == 32 * 32 * 64 && z.all?(&.finite?)
        File.write(File.join(root, row["id"].as_s + ".f32"), bytes(z))
      end
      GC.collect
    end
  end

  def run(rows, root)
    c = Q::QwenImage21ConditioningBundle.load(File.join(root, "cond", "qwen_image21_conditioning.json"))
    raise "expected one target" unless c.img_shapes == [StaticArray[1, 32, 32]] && c.reference_latents.empty?
    mask = c.encoder_img_mask + Array.new(32 * 32 // Q::QwenImage21TransformerCPU::IMG_TOKENS_PER_SLOT, true)
    model = Q::QwenImage21Weights.from_gguf(ENV["QWEN_IMAGE21_GGUF"])
    stack = Q::QwenImage21MetalLayerStackBackend.new
    backend = Q::QwenImage21MetalProjectionBackend.new(strict: true)
    extra_warmup = false
    begin
      rows.each_with_index do |row, index|
        ML::Metal::AutoreleasePool.with_pool do
          stem = row["id"].as_s
          path = File.join(root, stem + ".sample")
          x = Array.new(32 * 32 * 64, 0_f32)
          raise "invalid input size" unless File.size(path) == bytes(x).size
          File.open(path) { |f| f.read_fully(bytes(x)) }
          t = row["sigma"].as_f.to_f32
          raise "invalid inputs" unless x.all?(&.finite?) && 0 < t < 1
          start = Time.instant
          forward = -> do
            Q::QwenImage21TransformerCPU.forward(
              x, c.encoder_hidden_states, t, c.img_shapes, mask,
              model.transformer_weights, model.transformer_config,
              encoder_hidden_states_mask: c.encoder_hidden_states_mask, backend: backend, layer_stack_backend: stack)
          end
          result = begin
            {% if flag?(:scene_pivot_trace) %}
              requested = ScenePivotTap.requested?(row)
              if index == 0 && requested
                forward.call
                extra_warmup = true
              end
              requested ? ScenePivotTap.run(row, 4096, model.layers.size) { forward.call } : forward.call
            {% else %}
              raise "scene tap requires -Dscene_pivot_trace" if {"trace", "patch", "rows", "layer", "branch", "qk_only", "branches_only", "branch_stream"}.any? { |key| row[key]? }
              forward.call
            {% end %}
          end
          raise "unexpected prefix path" unless stack.prefix_cache_builds == 1 && stack.prefix_cache_hits == index + (extra_warmup ? 1 : 0)
          # The full projection includes text rows. The flow scheduler consumes
          # only the contiguous target suffix, including on prefix cache hits.
          layout = result.layout
          raise "unexpected target layout" unless layout.target_token_mask.count(true) == 1024 && layout.target_token_mask.last(1024).all?
          raise "unexpected projection size" unless result.output.size == layout.token_count * model.transformer_config.output_dim
          v = result.output.last(x.size)
          raise "non-finite target velocity" unless v.all?(&.finite?)
          clean = Array.new(x.size) { |i| x[i] - t * v[i] }
          File.write(File.join(root, stem + ".clean"), bytes(clean))
          puts ({id: stem, ms: (Time.instant - start).total_milliseconds, gpu_ms: stack.last_stats.not_nil!.gpu_command_ms}).to_json
        end
        GC.collect
      end
    ensure
      stack.close
      model.close
    end
  end
end

STDOUT.sync = true
abort "expected encode|run MANIFEST ROOT" unless ARGV.size == 3 && ARGV[0].in?({"encode", "run"})
rows = JSON.parse(File.read(ARGV[1])).as_a
raise "unsafe identifiers" unless rows.all? { |r| r["id"].as_s.matches?(/\A[A-Za-z0-9_-]+\z/) }
lease = ML::Metal::ProcessLease.acquire
begin
  raise "Metal unavailable" unless ML::Metal::Device.init!
  ARGV[0] == "encode" ? QwenResponse.encode(rows, ARGV[2]) : QwenResponse.run(rows, ARGV[2])
ensure
  lease.close
end
