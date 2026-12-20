# Native offline benchmark. Keep a distinct conditional K/V cache per geometry.
require "../src/ml/gguf/qwen_image21_conditioning_bundle"
require "../src/ml/gguf/qwen_image21_metal"
require "../src/ml/gguf/qwen_image21_weights"
require "../src/ml/gguf/qwen_image21_flow_match"
require "../src/ml/models/qwen_image21/metal/flow_match"
require "../src/ml/models/qwen_image21/edit_mask"
require "../src/ml/models/qwen_image21/metal/vae_decode"
require "../src/ml/core/png"
require "../src/ml/metal/autorelease_pool"
require "../src/ml/metal/process_lease"
require "../benchmarks/image_studio/scene_wrist_flow"

module WristBench
  extend self
  alias Q = ML::GGUF
  alias VAE = ML::QwenImage21::Metal::VaeDecode

  def bytes(values : Array(Float32))
    Bytes.new(values.to_unsafe.as(UInt8*), values.size * 4)
  end

  def decode(decoder, z)
    bundle = VAE::LatentBundle.new(16, 16, z)
    VAE::Pixels.rgba8(decoder.decode_rgba_f32(bundle), 256, 256)
  end

  def save(dir, name, pixels)
    ML::PNG.write(File.join(dir, name), pixels, 256, 256, alpha: true)
  end

  def verify_support(z, source, active)
    256.times do |i|
      next if active[i]
      raise "latent leak at #{i}" unless bytes(z)[256*i, 256] == bytes(source)[256*i, 256]
    end
  end

  def trajectory(c, model, stack, active, mode, strength, steps, side = (mode == "crop" ? 8 : 16), ref = c.reference_latents)
    shapes = [StaticArray[1, 16, 16], StaticArray[1, side, side]]
    mask = c.encoder_img_mask + Array.new(side * side // 4, true)
    old_builds, old_hits = stack.prefix_cache_builds, stack.prefix_cache_hits
    backend = Q::QwenImage21MetalProjectionBackend.new(strict: true)
    gpu = [] of Float64?
    rows = [] of Int32
    start = Time.instant
    z = WristFlow.run(c.reference_latents, c.initial_target_latents, active, side, mode != "free", strength, steps) do |x, t|
      result = Q::QwenImage21TransformerCPU.forward(
        ref + x, c.encoder_hidden_states, t, shapes, mask,
        model.transformer_weights, model.transformer_config,
        encoder_hidden_states_mask: c.encoder_hidden_states_mask, backend: backend, layer_stack_backend: stack)
      stats = stack.last_stats.not_nil!
      rows << stats.active_tokens
      gpu << stats.gpu_command_ms
      result.output.last(x.size)
    end
    ms = (Time.instant - start).total_milliseconds
    verify_support(z, c.reference_latents, active) unless mode == "free"
    builds, hits = stack.prefix_cache_builds - old_builds, stack.prefix_cache_hits - old_hits
    raise "unexpected prefix route" unless builds + hits == steps && rows.skip(builds).all? { |v| v == side * side }
    {z, {denoise_ms: ms, active_tokens: active.count(true), evaluated_tokens: side * side,
         cache_builds: builds, cache_hits: hits, gpu_ms: gpu, transformer_rows: rows}}
  end

  def run_angle(dest, angle, model, decoder, log)
    dir = File.join(dest, angle.to_s)
    cond = File.join(dir, "conditioning")
    c = Q::QwenImage21ConditioningBundle.load(File.join(cond, "qwen_image21_conditioning.json"))
    raise "expected a single matching reference" unless c.img_shapes == [StaticArray[1, 16, 16], StaticArray[1, 16, 16]]
    edit = ML::QwenImage21::EditMask.load(cond)
    mask = ML::PNG.read_gray8(File.join(dir, "mask.png"))[:pixels]
    active = WristFlow.support(mask)
    WristFlow.indices(8, active)
    raise "mask changed" unless mask == ML::PNG.read_gray8(File.join(cond, "edit-mask.png"))[:pixels]
    raise "source changed" unless ML::PNG.read_rgba(File.join(dir, "source.png")) == edit.source_for_conditioning
    File.write(File.join(dir, "reference.f32"), bytes(c.reference_latents))
    File.write(File.join(dir, "noise.f32"), bytes(c.initial_target_latents))
    save(dir, "roundtrip.png", decode(decoder, c.reference_latents))
    dense = Q::QwenImage21MetalLayerStackBackend.new
    compact = Q::QwenImage21MetalLayerStackBackend.new
    begin
      # Measure first use separately and challenge warm replay with the same initial values.
      warm = {} of String => Array(Float32)
      ["clamp", "crop"].each do |mode|
        stack = mode == "crop" ? compact : dense
        z, timing = trajectory(c, model, stack, active, mode, 0.25_f32, 1)
        raise "missing prefix build" unless timing[:cache_builds] == 1
        warm[mode] = z
        File.write(File.join(dir, "build-#{mode}.f32"), bytes(z))
        puts ({angle: angle, prime: mode}.merge(timing)).to_json
      end
      [25, 55].each_with_index do |level, group|
        strength = level / 100.0_f32
        (1..4).each do |steps|
          modes = ["clamp", "free", "crop"].rotate((steps + group + angle // 45) % 3)
          modes.each do |mode|
            ML::Metal::AutoreleasePool.with_pool do
              stack = mode == "crop" ? compact : dense
              base = "s#{level}-#{mode}-#{steps}"
              z, timing = trajectory(c, model, stack, active, mode, strength, steps)
              raise "condition rebuilt" unless timing[:cache_builds] == 0
              replay = if level == 25 && steps == 1 && mode != "free"
                         bytes(z) == bytes(warm[mode])
                       end
              start = Time.instant
              pixels = decode(decoder, z)
              decoded = (Time.instant - start).total_milliseconds
              File.write(File.join(dir, base + ".f32"), bytes(z))
              save(dir, base + "-raw.png", pixels)
              save(dir, base + ".png", edit.compose(pixels))
              row = {angle: angle, steps: steps, mode: mode, sigma: strength, decode_ms: decoded,
                     source: "#{angle}/source.png", roundtrip: "#{angle}/roundtrip.png",
                     mask: "#{angle}/mask.png", raw: "#{angle}/#{base}-raw.png",
                     final: "#{angle}/#{base}.png", latent: "#{angle}/#{base}.f32",
                     first_matches_cached: replay}.merge(timing)
              log.puts row.to_json
              log.flush
              puts "#{angle} #{base} #{timing[:denoise_ms].round(1)} ms decode=#{decoded.round(1)} ms replay=#{replay}"
            end
            GC.collect
          end
        end
      end
    ensure
      dense.close
      compact.close
    end
  end

  def read_latent(path)
    z = Array.new(256 * 64, 0.0_f32)
    raise "invalid latent size" unless File.size(path) == bytes(z).size
    File.open(path) { |f| f.read_fully(bytes(z)) }
    raise "non-finite latent" unless z.all?(&.finite?)
    z
  end

  def students(dest)
    decoder = VAE::Decoder.new(ENV["QWEN_IMAGE21_MODEL_DIR"])
    [45, 90, 120].each do |angle|
      dir = File.join(dest, angle.to_s)
      folder = File.join(dest, "student", angle.to_s)
      edit = ML::QwenImage21::EditMask.load(File.join(dir, "conditioning"))
      active = WristFlow.support(ML::PNG.read_gray8(File.join(dir, "mask.png"))[:pixels])
      ref = read_latent(File.join(dir, "reference.f32"))
      [25, 55].each do |level|
        ML::Metal::AutoreleasePool.with_pool do
          z = read_latent(File.join(folder, "s#{level}.f32"))
          verify_support(z, ref, active)
          pixels = decode(decoder, z)
          save(folder, "s#{level}-raw.png", pixels)
          save(folder, "s#{level}.png", edit.compose(pixels))
        end
      end
    end
  end

  # Stress the copy bias at full noise and measure the smallest covering square.
  # Clearing the reference leaves the vision encoder and target trajectory intact.
  def probe(dest)
    dir = File.join(dest, "90")
    folder = File.join(dest, "probe")
    Dir.mkdir(folder)
    cond = File.join(dir, "conditioning")
    c = Q::QwenImage21ConditioningBundle.load(File.join(cond, "qwen_image21_conditioning.json"))
    edit = ML::QwenImage21::EditMask.load(cond)
    active = WristFlow.support(ML::PNG.read_gray8(File.join(dir, "mask.png"))[:pixels])
    decoder = VAE::Decoder.new(ENV["QWEN_IMAGE21_MODEL_DIR"])
    model = Q::QwenImage21Weights.from_gguf(ENV["QWEN_IMAGE21_GGUF"])
    begin
      File.open(File.join(folder, "runs.jsonl"), "w") do |log|
        [16, 8, 6].each do |side|
          [false, true].each do |clear|
            next if clear && side == 6
            ref = c.reference_latents.dup
            ref.map_with_index! { |v, i| active[i // 64] ? 0.0_f32 : v } if clear
            stack = Q::QwenImage21MetalLayerStackBackend.new
            begin
              mode = side == 16 ? "clamp" : "crop"
              _, prime = trajectory(c, model, stack, active, mode, 0.55_f32, 1, side, ref)
              raise "probe missed prefix build" unless prime[:cache_builds] == 1
              runs = clear ? [] of Tuple(Int32, Int32) : [{55, 1}, {55, 1}, {55, 1}]
              runs.concat([{100, 1}, {100, 4}])
              runs.each_with_index do |(level, steps), i|
                ML::Metal::AutoreleasePool.with_pool do
                  z, timing = trajectory(c, model, stack, active, mode, level / 100.0_f32, steps, side, ref)
                  raise "unexpected cache rebuild" unless timing[:cache_builds] == 0
                  name = "#{side}-#{clear ? "blank" : "intact"}-s#{level}-#{steps}-#{i}"
                  pixels = decode(decoder, z)
                  File.write(File.join(folder, name + ".f32"), bytes(z))
                  save(folder, name + "-raw.png", pixels)
                  save(folder, name + ".png", edit.compose(pixels))
                  row = {name: name, side: side, cleared: clear, sigma: level / 100.0, steps: steps}.merge(timing)
                  log.puts row.to_json
                  log.flush
                  puts row.to_json
                end
              end
            ensure
              stack.close
            end
          end
        end
      end
    ensure
      model.close
    end
  end

  def run(dest)
    raise "existing run log" if File.exists?(File.join(dest, "runs.jsonl"))
    decoder = VAE::Decoder.new(ENV["QWEN_IMAGE21_MODEL_DIR"])
    model = Q::QwenImage21Weights.from_gguf(ENV["QWEN_IMAGE21_GGUF"])
    begin
      File.open(File.join(dest, "runs.jsonl"), "w") do |log|
        [90, 45, 120].each { |a| run_angle(dest, a, model, decoder, log) }
      end
    ensure
      model.close
    end
  end
end

require "../benchmarks/image_studio/scene_wrist_trace"

STDOUT.sync = true
abort "usage: wrist OUT [--students|--probe|--trace]" unless ARGV.size == 1 || (ARGV.size == 2 && ARGV.last.in?({"--students", "--probe", "--trace"}))
lease = ML::Metal::ProcessLease.acquire
begin
  case ARGV[1]?
  when "--trace"    then WristBench.trace(ARGV.first)
  when "--students" then WristBench.students(ARGV.first)
  when "--probe"    then WristBench.probe(ARGV.first)
  else                   WristBench.run(ARGV.first)
  end
ensure
  lease.close
end
