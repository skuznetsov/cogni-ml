#!/usr/bin/env crystal

require "../src/ml/core/png"
require "../src/ml/metal/process_lease"
require "../src/ml/models/qwen_image21/edit_mask"
require "../src/ml/models/qwen_image21/metal/vae_decode"
require "../src/ml/models/qwen_image21/vae_worker_protocol"

alias QwenVae = ML::QwenImage21::Metal::VaeDecode
alias VaeProtocol = ML::QwenImage21::VaeWorkerProtocol

{% if flag?(:darwin) && !flag?(:cpu_only) %}
  lib VaeWorkerMetalFFI
    fun with_autorelease_pool = gs_metal_with_autorelease_pool(callback : Void* ->, context : Void*) : Void
  end
{% end %}

# The callback stays on this worker's thread and returns before the pool drains.
# Capture Crystal exceptions inside it and re-raise them on the Crystal side.
def with_worker_autorelease_pool(operation : Proc(Nil)) : Nil
  {% if flag?(:darwin) && !flag?(:cpu_only) %}
    failure = nil.as(Exception?)
    callback = -> do
      begin
        operation.call
      rescue ex
        failure = ex
      end
      nil
    end
    VaeWorkerMetalFFI.with_autorelease_pool(->(context : Void*) { Box(Proc(Nil)).unbox(context).call }, Box.box(callback))
    failure.try { |error| raise error }
  {% else %}
    operation.call
  {% end %}
end

class NativeVaeSession
  @decoder : QwenVae::Decoder?

  def initialize(@model_dir : String)
  end

  def loaded? : Bool
    !@decoder.nil?
  end

  # The caller owns the Metal lease for the complete request.
  def decode(request : VaeProtocol::Request, raw_path : String? = nil, announce : Bool = false) : VaeProtocol::Timing
    png_path = File.expand_path(request.output)
    if raw_path && File.expand_path(raw_path) == png_path
      raise ArgumentError.new("raw float and PNG outputs must use different paths")
    end

    edit_mask = request.conditioning_dir.try { |dir| ML::QwenImage21::EditMask.load(dir) }
    raise "Apple Silicon Metal is unavailable" unless ML::Metal::Device.init!
    bundle = QwenVae::LatentBundle.load(request.manifest)
    output_height = bundle.latent_height * QwenVae::SPATIAL_SCALE
    output_width = bundle.latent_width * QwenVae::SPATIAL_SCALE
    edit_mask.try(&.check_output_geometry!(output_width, output_height))

    load_ms = 0.0
    unless decoder = @decoder
      load_started = Time.instant
      decoder = @decoder = QwenVae::Decoder.new(@model_dir)
      load_ms = (Time.instant - load_started).total_milliseconds
    end

    decode_started = Time.instant
    rgba_f32 = decoder.decode_rgba_f32(bundle)
    decode_ms = (Time.instant - decode_started).total_milliseconds
    if raw_path
      QwenVae::Pixels.write_rgba_f32(raw_path, rgba_f32, output_height, output_width)
    end

    png_started = Time.instant
    rgba8 = QwenVae::Pixels.rgba8(rgba_f32, output_height, output_width)
    if edit_mask
      rgba8 = edit_mask.compose(rgba8)
      output_width, output_height = edit_mask.width, edit_mask.height
    end
    ML::PNG.write(png_path, rgba8, output_width, output_height, alpha: true)
    png_ms = (Time.instant - png_started).total_milliseconds
    puts "saved #{output_width}x#{output_height} RGBA image to #{request.output}" if announce
    VaeProtocol::Timing.new(load_ms, decode_ms, png_ms)
  end
end

def run_worker(model_dir : String) : Nil
  session = NativeVaeSession.new(model_dir)
  while line = STDIN.gets
    request = VaeProtocol::Request.from_json(line)
    cache_hit = session.loaded?
    lease = ML::Metal::ProcessLease.acquire
    begin
      timing = VaeProtocol::Timing.new(0.0, 0.0, 0.0)
      cleanup_started = Time.instant
      with_worker_autorelease_pool(-> do
        timing = session.decode(request)
        cleanup_started = Time.instant
      end)
      # Release unreachable activation buffers before the next model takes the lease.
      GC.collect
      cleanup_ms = (Time.instant - cleanup_started).total_milliseconds
      metal_bytes = ML::Metal::Device.instance.current_allocated_size
      peak_bytes = ML::MetalBuffer.stats[:peak_bytes]
      reply = VaeProtocol::Reply.new(cache_hit, timing.load_ms, timing.decode_ms, timing.png_ms,
        cleanup_ms, metal_bytes, peak_bytes)
    ensure
      lease.close
    end
    STDOUT.puts reply.to_json
    STDOUT.flush
  end
end

begin
  if ARGV.size == 2 && ARGV[0] == "--worker"
    run_worker(ARGV[1])
  else
    masked = ARGV.size == 5 && ARGV[3] == "--edit-mask"
    unless masked || (ARGV.size.in?(3..4) && ARGV[3]? != "--edit-mask")
      STDERR.puts "usage: qwen_image21_decode_latent MODEL_DIR LATENTS.json OUTPUT.png [OUTPUT.rgba.f32 | --edit-mask CONDITIONING_DIR]"
      exit 2
    end

    session = NativeVaeSession.new(ARGV[0])
    request = VaeProtocol::Request.new(ARGV[1], ARGV[2], masked ? ARGV[4] : nil)
    lease = ML::Metal::ProcessLease.acquire
    begin
      timing = session.decode(request, masked ? nil : ARGV[3]?, announce: true)
      puts "timing vae_load_ms=#{timing.load_ms.round(3)} vae_decode_ms=#{timing.decode_ms.round(3)} png_write_ms=#{timing.png_ms.round(3)}"
    ensure
      lease.close
    end
  end
rescue ex
  STDERR.puts "qwen_image21_decode_latent: error: #{ex.message}"
  exit 2
end
