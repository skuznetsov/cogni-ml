# Export cached native attention taps for a seven-block benchmark.
require "json"
require "../src/ml/gguf/qwen_image21_conditioning_bundle"
require "../src/ml/gguf/qwen_image21_metal"
require "../src/ml/gguf/qwen_image21_weights"
require "../src/ml/metal/autorelease_pool"
require "../src/ml/metal/process_lease"
require "../benchmarks/image_studio/scene_heads"

alias Q = ML::GGUF

struct HeadsInput
  include JSON::Serializable
  getter id : String
  getter noise_number : Int32
end

def noisy(path, noise, n)
  bytes = File.read(path)
  raise "invalid latent size" unless bytes.bytesize == 256*64*4 && noise.size == 256*64
  latent = bytes.to_unsafe.as(Float32*)
  dx, dy = (n*5) % 16, (n // 16 + n*7) % 16
  Array(Float32).new(256*64) do |i|
    pos, ch = i.divmod(64)
    y, x = pos.divmod(16)
    j = (((y + dy) % 16)*16 + (x + dx) % 16)*64 + ch
    0.95_f32*latent[i] + 0.05_f32*noise[j]
  end
end

def forward(z, c, stack, model, weights)
  Q::QwenImage21TransformerCPU.forward(
    z, c.encoder_hidden_states, 0.05_f32, [StaticArray[1, 16, 16]],
    c.encoder_img_mask + Array.new(64, true), weights, model.transformer_config,
    encoder_hidden_states_mask: c.encoder_hidden_states_mask,
    backend: Q::QwenImage21MetalProjectionBackend.new(strict: true),
    layer_stack_backend: stack).output
end

abort "usage: heads BUNDLE LATENT_DIR REQUESTS_JSON OUT_DIR" unless ARGV.size == 4
c = Q::QwenImage21ConditioningBundle.load(File.join(ARGV[0], "qwen_image21_conditioning.json"))
raise "invalid conditioning" unless c.img_shapes == [StaticArray[1, 16, 16]] && c.encoder_img_mask.none? && c.initial_target_latents.size == 256*64
inputs = Array(HeadsInput).from_json(File.read(ARGV[2]))
raise "invalid IDs" unless !inputs.empty? && inputs.map(&.id).uniq.size == inputs.size && inputs.all? { |v| v.id.matches?(/\A[a-zA-Z0-9_-]+\z/) && (0..255).includes?(v.noise_number) }
Dir.mkdir_p(ARGV[3])
lease = ML::Metal::ProcessLease.acquire
begin
  raise "Metal unavailable" unless ML::Metal::Device.init!
  model = Q::QwenImage21Weights.from_gguf(ENV["QWEN_IMAGE21_GGUF"])
  full = model.transformer_weights
  raise "invalid depth" unless full.layers.size >= 7
  weights = Q::QwenImage21TransformerWeights.new(
    full.img_in, full.modulation, full.norm_out_linear, full.proj_out,
    full.timestep_linear_1, full.timestep_linear_2, full.text_in_layer,
    full.text_out_layer, full.text_norm, full.layers[0, 7])
  stack = Q::QwenImage21MetalLayerStackBackend.new
  begin
    inputs.each_with_index do |input, index|
      ML::Metal::AutoreleasePool.with_pool do
        z = noisy(File.join(ARGV[1], "#{input.id}.latent.f32"), c.initial_target_latents, input.noise_number)
        forward(z, c, stack, model, weights) if index == 0
        trace = SceneHeads.new
        begin
          hits = stack.prefix_cache_hits
          start = Time.instant
          trace.capture { forward(z, c, stack, model, weights) }
          ms = (Time.instant - start).total_milliseconds
          raise "cache miss" unless stack.prefix_cache_hits == hits + 1
          cache = stack.prefix_cache.not_nil!
          # Text-only conditioning has no image slots; valid rows follow the text mask.
          mask = c.encoder_hidden_states_mask
          raise "prefix shape mismatch" unless mask.size == cache.prefix_tokens
          SceneHeads::LAYERS.each do |layer|
            {"q", "k", "qr", "kr", "av"}.each do |name|
              File.write(File.join(ARGV[3], "#{input.id}.layer#{layer}.#{name}.f32"), trace.data(layer, name))
            end
            ptr = cache.k_buffers[layer].contents.as(Float32*)
            rows = mask.size.times.select { |i| mask[i] }.to_a
            raise "invalid prefix rows" unless !rows.empty? && rows.size == mask.count(true)
            File.open(File.join(ARGV[3], "#{input.id}.layer#{layer}.prefix.f32"), "w") do |file|
              rows.each do |row|
                values = ptr + row*4096
                4096.times { |j| raise "nonfinite prefix" unless values[j].finite? }
                file.write(Bytes.new(values.as(UInt8*), 4096*4))
              end
            end
            path = File.join(ARGV[3], "#{input.id}.layer#{layer}.prefix.f32")
            raise "prefix byte count mismatch" unless File.size(path) == rows.size.to_i64 * 4096 * 4
          end
          if index == 0
            dup = SceneHeads.new
            begin
              dup.capture { forward(z, c, stack, model, weights) }
              SceneHeads::LAYERS.each do |layer|
                {"q", "k", "qr", "kr", "av"}.each do |name|
                  raise "duplicate mismatch #{layer} #{name}" unless trace.data(layer, name) == dup.data(layer, name)
                end
              end
            ensure
              dup.close
            end
          end
          puts({id: input.id, noise_number: input.noise_number, ms: ms, prefix_cache_hit: true, prefix_rows: mask.count(true), duplicate_checked: index == 0}.to_json)
        ensure
          trace.close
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
