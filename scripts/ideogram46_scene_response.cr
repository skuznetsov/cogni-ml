# Offline frozen DiT probe. Inputs and outputs are raw little-endian Float32.
require "../src/ml/models/ideogram46/metal/denoiser"
require "../src/ml/models/ideogram46/metal/vae_encode"
require "../src/ml/core/png_decode"
require "../src/ml/metal/process_lease"

{% if flag?(:scene_pivot_trace) %}
  require "./scene_pivot_tap"
{% end %}

alias ID = ML::Ideogram46::Metal

module ML::Ideogram46::Metal
  class Denoiser
    # Reuse the native transformer blocks and boundary without an Euler update.
    def scene_velocity(text : Array(Float32), text_tokens : Int32, sample : Array(Float32), timestep : Float32) : Array(Float32)
      image_tokens = 1024
      raise "invalid text" unless text.size == text_tokens * TEXT_CHANNELS && text.all?(&.finite?)
      raise "invalid sample" unless sample.size == image_tokens * LATENT_CHANNELS && sample.all?(&.finite?)
      buffers = [] of ML::MetalBuffer
      block_work = nil.as(TextToImageBlock::Workspace?)
      boundary_work = nil.as(DenoiserBoundary::Workspace?)
      begin
        text_buffer = allocate(text.size.to_i64, buffers)
        text_buffer.write_bytes(text.to_unsafe.as(UInt8*), text.size * sizeof(Float32))
        latent = allocate(sample.size.to_i64, buffers)
        latent.write_bytes(sample.to_unsafe.as(UInt8*), sample.size * sizeof(Float32))
        velocity = allocate(sample.size.to_i64, buffers)
        layout = DenoiserBoundary::TokenLayout.new(text_tokens, 0, image_tokens)
        positions = upload_positions(layout, 32, buffers)
        tokens = layout.total_tokens
        adaln = allocate(TextToImageBlock::ADALN_DIM.to_i64, buffers)
        a = allocate(tokens.to_i64 * TextToImageBlock::HIDDEN, buffers)
        b = allocate(tokens.to_i64 * TextToImageBlock::HIDDEN, buffers)
        block_work = TextToImageBlock::Workspace.new(tokens, long_text_to_image: false)
        boundary_work = DenoiserBoundary::Workspace.new(text_tokens, image_tokens)
        first = 0
        # Bound GPU occupancy per submission during long interactive trace sweeps.
        group_size = {% if flag?(:scene_pivot_trace) %} 2 {% else %} 8 {% end %}
        while first < @layers.size
          limit = Math.min(first + group_size, @layers.size)
          command_batch(false) do |encoder|
            if first == 0
              @boundary.encode_input(encoder, View.new(text_buffer), View.new(latent), timestep,
                View.new(a), View.new(adaln), boundary_work.not_nil!)
            end
            (first...limit).each do |index|
              {% if flag?(:scene_pivot_trace) %}
                @layers[index].encode(encoder, a, adaln, positions, b, block_work.not_nil!, tiled_attention: false, scene_layer: index)
              {% else %}
                @layers[index].encode(encoder, a, adaln, positions, b, block_work.not_nil!, tiled_attention: false)
              {% end %}
              a, b = b, a
            end
            if limit == @layers.size
              @boundary.encode_output(encoder, View.new(a), View.new(adaln), View.new(velocity), boundary_work.not_nil!)
            end
          end
          first = limit
        end
        result = velocity.read(sample.size)
        raise "nonfinite velocity" unless result.all?(&.finite?)
        result
      ensure
        block_work.try(&.release)
        boundary_work.try(&.release)
        buffers.each(&.release)
      end
    end
  end
end

private def read_f32(path : String) : Array(Float32)
  size = File.size(path)
  raise "invalid float file" unless size % 4 == 0 && size <= Int32::MAX
  data = Array(Float32).new((size // 4).to_i32, 0_f32)
  File.open(path, "rb") { |f| f.read_fully(Bytes.new(data.to_unsafe.as(UInt8*), size.to_i32)) }
  raise "nonfinite file" unless data.all?(&.finite?)
  data
end

private def write_f32(path : String, data : Array(Float32))
  File.write(path, Bytes.new(data.to_unsafe.as(UInt8*), data.size * 4))
end

abort "usage: encode MODEL PNG OUTPUT | encode-batch MODEL JOBS_JSON | forward|forward-noise-fraction MODEL TEXT.f32 TEXT_TOKENS T INPUT_LIST_JSON" unless ARGV.size >= 1
lease = ML::Metal::ProcessLease.acquire
begin
  case ARGV[0]
  when "encode"
    abort "encode MODEL PNG OUTPUT" unless ARGV.size == 4
    image = ML::PNG.read_rgba(ARGV[2], max_side: 512)
    raise "expected 512x512" unless image[:width] == 512 && image[:height] == 512
    encoder = ID::VaeDecode::Encoder.new(ARGV[1])
    write_f32(ARGV[3], encoder.encode_for_decode(image[:pixels], 512, 512))
  when "encode-batch"
    abort "encode-batch MODEL JOBS_JSON" unless ARGV.size == 3
    jobs = JSON.parse(File.read(ARGV[2])).as_a
    encoder = ID::VaeDecode::Encoder.new(ARGV[1])
    jobs.each do |job|
      image = ML::PNG.read_rgba(job["image"].as_s, max_side: 512)
      raise "expected 512x512" unless image[:width] == 512 && image[:height] == 512
      write_f32(job["output"].as_s, encoder.encode_for_decode(image[:pixels], 512, 512))
      puts "encoded=#{job["output"].as_s}"
      STDOUT.flush
    end
  when "forward", "forward-noise-fraction"
    abort "#{ARGV[0]} MODEL TEXT.f32 TEXT_TOKENS T INPUT_LIST_JSON" unless ARGV.size == 6
    text = read_f32(ARGV[2])
    tokens = ARGV[3].to_i
    t = ARGV[4].to_f32
    raise "invalid timestep" unless t.finite? && t > 0 && t < 1
    # The production flow runs from t=0 (noise) to t=1 (image).
    # Preserve the original "forward" convention for historical replay.
    noise_fraction = ARGV[0] == "forward-noise-fraction"
    delta = noise_fraction ? t : -t
    t = 1.0_f32 - t if noise_fraction
    jobs = JSON.parse(File.read(ARGV[5])).as_a
    started = Time.instant
    model = ID::Denoiser.load(ARGV[1])
    begin
      puts "load_seconds=#{(Time.instant - started).total_seconds}"
      jobs.each do |job|
        input = job["input"].as_s
        output = job["output"].as_s
        sample = read_f32(input)
        start = Time.instant
        velocity = begin
          {% if flag?(:scene_pivot_trace) %}
            ScenePivotTap.requested?(job) ? ScenePivotTap.run(job, 4608, 34) {
              model.scene_velocity(text, tokens, sample, t)
            } : model.scene_velocity(text, tokens, sample, t)
          {% else %}
            raise "scene tap requires -Dscene_pivot_trace" if {"trace", "patch", "rows", "layer", "branch", "qk_only", "branches_only", "branch_stream"}.any? { |key| job[key]? }
            model.scene_velocity(text, tokens, sample, t)
          {% end %}
        end
        clean = Array(Float32).new(sample.size) { |i| sample[i] + delta * velocity[i] }
        write_f32(output, clean)
        puts "output=#{output} seconds=#{(Time.instant - start).total_seconds}"
        STDOUT.flush
      end
    ensure
      model.release
    end
  else
    abort "unknown operation"
  end
ensure
  lease.close
end
