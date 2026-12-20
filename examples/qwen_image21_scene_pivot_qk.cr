# Offline target Q/K exporter. Input is a JSON array of {id, pose}.
require "json"
require "../src/ml/gguf/qwen_image21_conditioning_bundle"
require "../src/ml/gguf/qwen_image21_metal"
require "../src/ml/gguf/qwen_image21_weights"
require "../src/ml/models/qwen_image21/metal/vae_encode"
require "../src/ml/core/png"
require "../src/ml/core/png_decode"
require "../src/ml/metal/autorelease_pool"
require "../src/ml/metal/process_lease"
require "../benchmarks/image_studio/scene_pivot_qk"
require "../benchmarks/image_studio/scene_search_readout"
require "../benchmarks/image_studio/scene_search_student"

alias Q = ML::GGUF
alias VAE = ML::QwenImage21::Metal::VaeEncode

struct PivotInput
  include JSON::Serializable
  getter id : String
  getter pose : String
  getter mirror : Bool = false
  getter noise_number : Int32?
end

def encode(vae, input)
  image = ML::PNG.read_rgba(input.pose, max_side: 256)
  raise "expected 256x256 PNG" unless image[:width] == 256 && image[:height] == 256
  pixels = image[:pixels].to_a
  if input.mirror
    # Canonicalize the source direction before VAE encoding, retaining RGBA order.
    pixels = Array(UInt8).new(pixels.size) { |i| pixels[i ^ (255*4)] }
  end
  vae.encode_rgba8(pixels, 256, 256).values
end

def forward(z, c, model, stack, weights = model.transformer_weights)
  Q::QwenImage21TransformerCPU.forward(
    z, c.encoder_hidden_states, 0.05_f32, [StaticArray[1, 16, 16]],
    c.encoder_img_mask + Array.new(64, true),
    weights, model.transformer_config,
    encoder_hidden_states_mask: c.encoder_hidden_states_mask,
    backend: Q::QwenImage21MetalProjectionBackend.new(strict: true),
    layer_stack_backend: stack).output
end

# Share immutable weight storage while limiting the offline block schedule.
def prefix_weights(w : Q::QwenImage21TransformerWeights, count : Int32, start : Int32 = 0)
  raise "invalid prefix" unless start >= 0 && count > 0 && start + count <= w.layers.size
  Q::QwenImage21TransformerWeights.new(
    w.img_in, w.modulation, w.norm_out_linear, w.proj_out,
    w.timestep_linear_1, w.timestep_linear_2, w.text_in_layer,
    w.text_out_layer, w.text_norm, w.layers[start, count],
  )
end

def prefix_benchmark(inputs, vae, c, model)
  full = model.transformer_weights
  counts = [4, 11, 19, full.layers.size]
  raise "unexpected full depth" unless full.layers.size > 28 && counts.uniq == counts
  weights = counts.map { |n| n == full.layers.size ? full : prefix_weights(full, n) }
  stacks = counts.map { Q::QwenImage21MetalLayerStackBackend.new }
  begin
    inputs.each_with_index do |input, index|
      ML::Metal::AutoreleasePool.with_pool do
        number = input.noise_number || index // 2
        z = noisy(encode(vae, input), c.initial_target_latents, number)
        # Each route needs its own certified prefix cache before timing.
        if index == 0
          counts.each_index { |j| forward(z, c, model, stacks[j], weights[j]) }
        end
        captures = {} of Int32 => PivotQK
        begin
          order = index.even? ? [3, 0, 1, 2] : [2, 1, 0, 3]
          order.each do |j|
            n = counts[j]
            layers = PivotQK::LAYERS.select { |layer| layer < n }
            capture = PivotQK.new(layers, n == full.layers.size ? nil : n)
            captures[n] = capture
            hits = stacks[j].prefix_cache_hits
            start = Time.instant
            capture.capture { forward(z, c, model, stacks[j], weights[j]) }
            ms = (Time.instant - start).total_milliseconds
            raise "prefix cache not used for #{n}" unless stacks[j].prefix_cache_hits == hits + 1
            puts({id: input.id, blocks: n, ms: ms, noise_number: number}.to_json)
          end
          reference = captures[full.layers.size]
          counts[0...-1].each do |n|
            PivotQK::LAYERS.select { |layer| layer < n }.each do |layer|
              {"q", "k", "qr", "kr"}.each do |name|
                raise "prefix mismatch #{input.id} #{n} #{layer} #{name}" unless captures[n].data(layer, name) == reference.data(layer, name)
              end
            end
          end
          if dir = ENV["QWEN_PIVOT_REFERENCE_TAPS"]?
            PivotQK::LAYERS.each do |layer|
              {"q", "k", "qr", "kr"}.each do |name|
                path = File.join(dir, "#{input.id}.layer#{layer}.#{name}.f32")
                raise "stored tap mismatch #{path}" unless reference.data(layer, name) == File.read(path).to_slice
              end
            end
          end
          puts({id: input.id, byte_parity: true}.to_json)
        ensure
          captures.each_value(&.close)
        end
      end
    end
  ensure
    stacks.each(&.close)
  end
end

def noisy(latent, noise, number)
  raise "latent shape mismatch" unless latent.size == 256 * 64 && noise.size == latent.size
  # Shift whole spatial positions, preserving the 64 channels at each position.
  dx = (number * 5) % 16
  dy = (number // 16 + number * 7) % 16
  Array(Float32).new(latent.size) do |i|
    pos, channel = i.divmod(64)
    y, x = pos.divmod(16)
    j = (((y + dy) % 16) * 16 + (x + dx) % 16) * 64 + channel
    0.95_f32 * latent[i] + 0.05_f32 * noise[j]
  end
end

# Query-only inference. All images share one neutral text prefix and readout.
def search_frames(inputs, vae, c, model, stack, readout_path, out_dir)
  isolated = ENV["QWEN_PIVOT_ISOLATED_LAYER"]?.try(&.to_i32)
  if isolated
    raise "invalid isolated layer" unless [0, 3, 10].includes?(isolated)
    raise "ambiguous stop" if ENV["QWEN_PIVOT_STOP_BLOCKS"]?
    # Run the selected block directly on the image embedding. This is a
    # different feature distribution and needs its own fitted projection.
    blocks = 1
    layer = isolated
    weights = prefix_weights(model.transformer_weights, 1, isolated)
  else
    blocks = ENV["QWEN_PIVOT_STOP_BLOCKS"].to_i32
    raise "invalid search depth" unless [4, 11, 19].includes?(blocks)
    layer = blocks - 1
    weights = prefix_weights(model.transformer_weights, blocks)
  end
  readout = readout_path.try { |path| SceneSearchReadout.new(path) }
  reference = ENV["QWEN_PIVOT_REFERENCE_TAPS"]?
  raise "cannot verify while exporting queries" if reference && !readout
  inputs.each_with_index do |input, index|
    ML::Metal::AutoreleasePool.with_pool do
      start = Time.instant
      latent = encode(vae, input)
      number = input.noise_number || index // 2
      z = noisy(latent, c.initial_target_latents, number)
      encoded = Time.instant
      forward(z, c, model, stack, weights) if index == 0
      capture = PivotQK.new([blocks - 1], blocks, query_only: true)
      begin
        hits = stack.prefix_cache_hits
        t = Time.instant
        capture.capture { forward(z, c, model, stack, weights) }
        ready = Time.instant
        raise "unexpected cache rebuild" unless stack.prefix_cache_hits == hits + 1
        data = capture.data(blocks - 1, "q")
        points = readout.try(&.predict(data))
        finish = Time.instant
        name = "#{input.id}.#{isolated ? "isolated" : "layer"}#{layer}.q.f32"
        File.write(File.join(out_dir, name), data) unless readout
        if dir = reference
          path = File.join(dir, name)
          raise "query parity failed #{input.id}" unless data == File.read(path).to_slice
        end
        if ENV["QWEN_PIVOT_DUMP_LATENTS"]? == "1"
          File.write(File.join(out_dir, "#{input.id}.latent.f32"), Bytes.new(latent.to_unsafe.as(UInt8*), latent.size*4))
        end
        puts({id: input.id, layer: layer, noise_number: number, isolated: !!isolated, points: points, parity_checked: !!reference,
              encode_ms: (encoded - start).total_milliseconds, prefix_ms: (ready - t).total_milliseconds,
              readout_ms: (finish - ready).total_milliseconds, total_ms: (finish - start).total_milliseconds}.to_json)
      ensure
        capture.close
      end
    end
  end
end

# PNG timing for the distilled probe, without loading transformer weights.
if ARGV.first?.in?({"--student", "--latents"})
  student = if ARGV.first == "--student"
              abort "usage: qk_export --student WEIGHTS INPUT_JSON LATENT_REFERENCE_DIR" unless ARGV.size == 4
              SceneSearchStudent.new(ARGV[1])
            else
              abort "usage: qk_export --latents INPUT_JSON NEW_DIR" unless ARGV.size == 3
              nil
            end
  inputs = Array(PivotInput).from_json(File.read(ARGV[-2]))
  raise "invalid IDs" unless !inputs.empty? && inputs.map(&.id).uniq.size == inputs.size && inputs.all? { |v| v.id.matches?(/\A[a-zA-Z0-9_-]+\z/) }
  Dir.mkdir(ARGV[-1]) unless student
  lease = ML::Metal::ProcessLease.acquire
  begin
    raise "Metal unavailable" unless ML::Metal::Device.init!
    vae = VAE::Encoder.new(ENV["QWEN_IMAGE21_MODEL_DIR"])
    inputs.each do |input|
      ML::Metal::AutoreleasePool.with_pool do
        start = Time.instant
        latent = encode(vae, input)
        encoded = Time.instant
        data = Bytes.new(latent.to_unsafe.as(UInt8*), latent.size * 4)
        unless student
          File.write(File.join(ARGV[-1], "#{input.id}.latent.f32"), data)
          puts({id: input.id, encode_ms: (encoded - start).total_milliseconds}.to_json)
          next
        end
        points = SceneSearchStudent.points(student.predict(data))
        finish = Time.instant
        path = File.join(ARGV[3], "#{input.id}.latent.f32")
        raise "latent mismatch #{input.id}" unless data == File.read(path).to_slice
        puts({id: input.id, points: points, parity_checked: true, encode_ms: (encoded - start).total_milliseconds,
              student_ms: (finish - encoded).total_milliseconds, total_ms: (finish - start).total_milliseconds}.to_json)
      end
    end
  ensure
    lease.close
  end
  exit
end

abort "usage: qk_export NEUTRAL_BUNDLE_DIR INPUT_JSON OUT_DIR" unless ARGV.size == 3
c = Q::QwenImage21ConditioningBundle.load(File.join(ARGV[0], "qwen_image21_conditioning.json"))
raise "expected text-only 256px bundle" unless c.img_shapes == [StaticArray[1, 16, 16]] && c.encoder_img_mask.none? && c.initial_target_latents.size == 256 * 64
inputs = Array(PivotInput).from_json(File.read(ARGV[1]))
raise "invalid IDs" unless !inputs.empty? && inputs.map(&.id).uniq.size == inputs.size && inputs.all? { |v| v.id.matches?(/\A[a-zA-Z0-9_-]+\z/) }
Dir.mkdir_p(ARGV[2])
lease = ML::Metal::ProcessLease.acquire
begin
  raise "Metal unavailable" unless ML::Metal::Device.init!
  vae = VAE::Encoder.new(ENV["QWEN_IMAGE21_MODEL_DIR"])
  model = Q::QwenImage21Weights.from_gguf(ENV["QWEN_IMAGE21_GGUF"])
  stack = Q::QwenImage21MetalLayerStackBackend.new
  begin
    if ENV["QWEN_PIVOT_READOUT"]? || ENV["QWEN_PIVOT_ISOLATED_LAYER"]? || ENV["QWEN_PIVOT_EXPORT_QUERY"]? == "1"
      search_frames(inputs, vae, c, model, stack, ENV["QWEN_PIVOT_READOUT"]?, ARGV[2])
    elsif ENV["QWEN_PIVOT_PREFIX_BENCH"]? == "1"
      raise "need at least four frames" unless inputs.size >= 4
      prefix_benchmark(inputs.first(4), vae, c, model)
    else
      stop = ENV["QWEN_PIVOT_STOP_BLOCKS"]?.try(&.to_i32)
      full = model.transformer_weights
      if stop
        raise "invalid stop blocks" unless [4, 11, 19].includes?(stop)
      end
      weights = stop ? prefix_weights(full, stop) : full
      layers = stop ? PivotQK::LAYERS.select { |i| i < stop } : PivotQK::LAYERS
      inputs.each_with_index do |input, index|
        ML::Metal::AutoreleasePool.with_pool do
          number = input.noise_number || index // 2
          z = noisy(encode(vae, input), c.initial_target_latents, number)
          forward(z, c, model, stack, weights) if stack.prefix_cache_builds == 0
          capture = PivotQK.new(layers, stop)
          begin
            hits = stack.prefix_cache_hits
            start = Time.instant
            capture.capture { forward(z, c, model, stack, weights) }
            ms = (Time.instant - start).total_milliseconds
            raise "target prefix cache not used" unless stack.prefix_cache_hits == hits + 1
            layers.each do |layer|
              {"q", "k", "qr", "kr"}.each do |name|
                File.write(File.join(ARGV[2], "#{input.id}.layer#{layer}.#{name}.f32"), capture.data(layer, name))
              end
            end
            if index == 0
              duplicate = PivotQK.new(layers, stop)
              begin
                duplicate.capture { forward(z, c, model, stack, weights) }
                layers.each do |layer|
                  {"q", "k", "qr", "kr"}.each do |name|
                    raise "duplicate changed #{layer} #{name}" unless capture.data(layer, name) == duplicate.data(layer, name)
                  end
                end
              ensure
                duplicate.close
              end
            end
            puts({id: input.id, ms: ms, noise_number: number, duplicate_checked: index == 0}.to_json)
          ensure
            capture.close
          end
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
