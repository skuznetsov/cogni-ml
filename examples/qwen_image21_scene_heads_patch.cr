# Finite interventions on the native cached-target path. See docs/latent_scene_memory.md.
require "json"
require "../src/ml/gguf/qwen_image21_conditioning_bundle"
require "../src/ml/gguf/qwen_image21_metal"
require "../src/ml/gguf/qwen_image21_weights"
require "../src/ml/metal/autorelease_pool"
require "../src/ml/metal/process_lease"
require "../benchmarks/image_studio/scene_influence"
require "../benchmarks/image_studio/scene_heads_patch"

alias Q = ML::GGUF
alias Trace = SceneInfluence

struct InfluenceCase
  include JSON::Serializable
  getter id : String
  getter noise_number : Int32
  getter sources : Array(Int32)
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
    c.encoder_img_mask + Array.new(64, true),
    weights, model.transformer_config,
    encoder_hidden_states_mask: c.encoder_hidden_states_mask,
    backend: Q::QwenImage21MetalProjectionBackend.new(strict: true),
    layer_stack_backend: stack).output
end

def observe(trace, z, c, stack, model, weights)
  hits = stack.prefix_cache_hits
  result = trace.capture { forward(z, c, stack, model, weights) }
  raise "uncached prefix" unless stack.prefix_cache_hits == hits + 1
  result
end

def raw(a)
  Bytes.new(a.to_unsafe.as(UInt8*), a.size*4)
end

def pair(base, source, direction, epsilon, z, c, stack, model, weights, patch)
  start = Time.instant
  offset = source*Trace::DIM
  row = base["H3"][offset, Trace::DIM]
  norm = Math.sqrt(row.sum(0.0) { |x| x.to_f64**2 } / Trace::DIM)
  delta = norm*epsilon
  raise "zero input norm" unless delta.finite? && delta > 0
  branches = {-1, 1}.map do |sign|
    replacement = Array(Float32).new(Trace::DIM) { |i| (row[i] + sign*delta*direction[i]).to_f32 }
    trace = patch.run(:restore) { observe(Trace.new(source, replacement), z, c, stack, model, weights) }
    want = base["H3"].dup
    (want.to_unsafe + offset).copy_from(replacement.to_unsafe, Trace::DIM)
    raise "intervention escaped the source row" unless raw(trace["H3"]) == raw(want)
    trace
  end
  minus, plus = branches
  maps = {} of String => Array(Float64)
  Trace::TAPS.each do |tap|
    a, b = minus[tap].to_unsafe, plus[tap].to_unsafe
    maps[tap] = Array(Float64).new(Trace::TOKENS) do |token|
      sum = 0.0
      Trace::DIM.times do |i|
        j = token*Trace::DIM + i
        d = b[j].to_f64 - a[j]
        sum += d*d
      end
      Math.sqrt(sum / Trace::DIM)/(2*delta)
    end
  end
  raise "invalid input sensitivity" unless (maps["H3"][source] - 1.0).abs < 1e-5 && maps["H3"].count(&.positive?) == 1
  {source: source, rms: norm, maps: maps, ms: (Time.instant - start).total_milliseconds}
end

abort "usage: heads_patch BUNDLE LATENT_DIR REQUESTS_JSON SEED RELATIVE_EPSILON HEADS_JSON" unless ARGV.size == 6
heads = Array(Tuple(Int32, Int32)).from_json(File.read(ARGV[5]))
cases = Array(InfluenceCase).from_json(File.read(ARGV[2]))
seed, epsilon = ARGV[3].to_u64, ARGV[4].to_f64
raise "invalid epsilon" unless 0.0 < epsilon <= 0.5
raise "invalid inputs" unless !cases.empty? && cases.map(&.id).uniq.size == cases.size && cases.all? do |r|
                                r.id.matches?(/\A[a-zA-Z0-9_-]+\z/) && (0..255).includes?(r.noise_number) &&
                                !r.sources.empty? && r.sources.uniq == r.sources && r.sources.all? { |s| 0 <= s < Trace::TOKENS }
                              end
c = Q::QwenImage21ConditioningBundle.load(File.join(ARGV[0], "qwen_image21_conditioning.json"))
raise "expected text-only 256px bundle" unless c.img_shapes == [StaticArray[1, 16, 16]] && c.encoder_img_mask.none?
rng = Random.new(seed)
direction = Array(Int32).new(Trace::DIM) { rng.rand(2)*2 - 1 }
lease = ML::Metal::ProcessLease.acquire
begin
  raise "Metal unavailable" unless ML::Metal::Device.init!
  model = Q::QwenImage21Weights.from_gguf(ENV["QWEN_IMAGE21_GGUF"])
  stack = Q::QwenImage21MetalLayerStackBackend.new
  begin
    w = model.transformer_weights
    weights = Q::QwenImage21TransformerWeights.new(
      w.img_in, w.modulation, w.norm_out_linear, w.proj_out,
      w.timestep_linear_1, w.timestep_linear_2, w.text_in_layer,
      w.text_out_layer, w.text_norm, w.layers[0, 11])
    cases.each_with_index do |r, i|
      ML::Metal::AutoreleasePool.with_pool do
        z = noisy(File.join(ARGV[1], "#{r.id}.latent.f32"), c.initial_target_latents, r.noise_number)
        raise "invalid latent" unless z.all?(&.finite?)
        forward(z, c, stack, model, weights) if i == 0
        patch = SceneHeadsPatch.new(heads)
        begin
          base = patch.run(:capture) { observe(Trace.new, z, c, stack, model, weights) }
          if i == 0
            s = r.sources.first
            same = patch.run(:restore) do
              observe(Trace.new(s, base["H3"][s*Trace::DIM, Trace::DIM]), z, c, stack, model, weights)
            end
            raise "zero intervention changed a tap" unless Trace::TAPS.all? { |k| raw(same[k]) == raw(base[k]) }
            offset = s*Trace::DIM
            altered = base["H3"][offset, Trace::DIM].map_with_index { |v, j| v + 0.01_f32*direction[j] }
            patch.run(:verify) { observe(Trace.new(s, altered), z, c, stack, model, weights) }
            empty = SceneHeadsPatch.new([] of Tuple(Int32, Int32))
            begin
              empty.baselines.merge!(patch.baselines)
              noop = empty.run(:restore) do
                observe(Trace.new(s, base["H3"][s*Trace::DIM, Trace::DIM]), z, c, stack, model, weights)
              end
              raise "empty patch changed a tap" unless Trace::TAPS.all? { |k| raw(noop[k]) == raw(base[k]) }
            ensure
              empty.baselines.clear # Borrowed from patch.
              empty.close
            end
          end
          r.sources.each do |s|
            ML::Metal::AutoreleasePool.with_pool do
              result = pair(base, s, direction, epsilon, z, c, stack, model, weights, patch)
              puts result.merge({id: r.id, noise_number: r.noise_number, seed: seed, epsilon: epsilon,
                                 zero_checked: i == 0, heads: heads}).to_json
              STDOUT.flush
            end
          end
        ensure
          patch.close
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
