# Single-user loopback experiment. See docs/latent_light_preview.md.
require "http/server"
require "../src/ml/metal/process_lease"
require "../src/ml/models/ideogram46/metal/vae_decode"
require "../src/ml/models/qwen_image21/metal/vae_decode"
require "../src/ml/models/qwen_image21/studio/light_feature_cache"
require "../src/ml/models/qwen_image21/studio/light_preview_session"

module StudioLightLab
  extend self
  alias QD = ML::QwenImage21::Metal::VaeDecode
  alias ID = ML::Ideogram46::Metal::VaeDecode
  alias Studio = ML::QwenImage21::Studio
  PAGE = {{ read_file("#{__DIR__}/qwen_image21_light_preview.html") }}

  private def pixels_for(decoder : QD::Decoder, raw : Array(Float32)) : Bytes
    pixels = QD::Pixels.rgba8(raw, 512, 512)
    Bytes.new(pixels.to_unsafe, pixels.size)
  end

  private def pixels_for(decoder : ID::Decoder, raw : Array(Float32)) : Bytes
    rgb = ID::Pixels.rgb8(raw, 512, 512)
    Bytes.new(512 * 512 * 4) { |i| i % 4 == 3 ? 255_u8 : rgb[(i // 4) * 3 + i % 4] }
  end

  private def decode(decoder : QD::Decoder, z : Array(Float32)) : Bytes
    pixels_for(decoder, decoder.decode_rgba_f32(QD::LatentBundle.new(32, 32, z)))
  end

  private def decode(decoder : ID::Decoder, z : Array(Float32)) : Bytes
    pixels_for(decoder, decoder.decode_rgb_f32(z))
  end

  private def with_gpu(&)
    lease = ML::Metal::ProcessLease.acquire
    begin
      yield
    ensure
      lease.close
    end
  end

  private def prepare(codec, head, source, weights, residual_dir : String?)
    channels = codec == "qwen" ? 64 : 128
    raise ArgumentError.new("expected 32x32 HWC float32 source") unless File.size(source) == 1024 * channels * 4
    z = Array.new(1024 * channels, 0_f32)
    File.open(source, "rb") { |f| f.read_fully(Bytes.new(z.to_unsafe.as(UInt8*), z.size * 4)) }
    scene = Studio::SceneLightResponse.load(head, codec).analyze(z)
    with_gpu do
      decoder = codec == "qwen" ? QD::Decoder.new(weights) : ID::Decoder.new(weights)
      references = [] of Tuple(Array(Float32), Bytes)
      anchors = [scene.light, 0_f32, -scene.light].map do |target|
        values = scene.render(target)
        features, raw = decoder.preview_anchor(values)
        references << {values, pixels_for(decoder, raw)}
        GC.collect
        features
      end
      cache = Studio::LightFeatureCache.new(anchors, codec == "qwen" ? 144 : 128, decoder.preview_parameters, residual_dir)
      cache.preview(0_f32) # Compile the draft kernels before accepting input.
      draft = ->(t : Float32) { with_gpu { cache.preview(t) } }
      exact = ->(values : Array(Float32)) do
        # Reuse only a complete latent byte match, including the sign of zero.
        bytes = Bytes.new(values.to_unsafe.as(UInt8*), values.size * 4)
        hit = references.find { |z, _| Bytes.new(z.to_unsafe.as(UInt8*), z.size * 4) == bytes }
        hit ? hit[1] : with_gpu { decode(decoder, values) }
      end
      Studio::LightPreviewSession.new(scene, draft, exact)
    end
  end

  private def respond(ctx, session, codec, host)
    req, res = ctx.request, ctx.response
    res.headers["Cache-Control"] = "no-store"
    res.headers["X-Content-Type-Options"] = "nosniff"
    res.headers["Cross-Origin-Resource-Policy"] = "same-origin"
    res.headers["Content-Security-Policy"] = "default-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; frame-ancestors 'none'"
    if req.headers["Host"]? != host || (req.headers["Origin"]? && req.headers["Origin"]? != "http://#{host}") ||
       (req.method == "POST" && req.headers["X-Studio-Preview"]? != "1")
      return res.respond_with_status(403)
    end
    started = Time.instant
    bytes = case {req.method, req.path}
            when {"GET", "/"}
              res.content_type = "text/html; charset=utf-8"
              return res.print(PAGE)
            when {"GET", "/state"}
              res.content_type = "application/json"
              return res.print({codec: codec, position: session.position, can_undo: session.can_undo?, can_redo: session.can_redo?}.to_json)
            when {"GET", "/original"} then session.original
            when {"GET", "/frame"}    then session.frame
            when {"GET", "/latents"}
              return res.respond_with_status(403) unless req.headers["X-Studio-Preview"]? == "1"
              z = session.latents
              Bytes.new(z.to_unsafe.as(UInt8*), z.size * 4)
            when {"POST", "/preview"}, {"POST", "/commit"}
              t = req.query_params["t"]?.try(&.to_f32?)
              return res.respond_with_status(400) unless t
              req.path == "/preview" ? session.preview(t) : session.commit(t)
            when {"POST", "/undo"} then session.undo
            when {"POST", "/redo"} then session.redo
            else
              return res.respond_with_status(404)
            end
    res.headers["X-Compute-Ms"] = (Time.instant - started).total_milliseconds.round(3).to_s
    res.content_type = "application/octet-stream"
    res.content_length = bytes.size
    res.write(bytes)
  rescue ArgumentError
    ctx.response.respond_with_status(400)
  rescue ML::Metal::ProcessLease::Unavailable
    ctx.response.respond_with_status(503)
  end

  def run(args)
    abort "Usage: light_preview qwen|ideogram HEAD_DIR SOURCE.f32 VAE_DIR PORT [RESIDUAL_DIR]" unless (5..6).includes?(args.size) && args[0].in?("qwen", "ideogram")
    codec, head, source, weights, port_string = args
    port = port_string.to_i
    abort "Invalid port" unless (1024..65535).includes?(port)
    host = "127.0.0.1:#{port}"
    started = Time.instant
    session = prepare(codec, head, source, weights, args[5]?)
    lock = Mutex.new
    server = HTTP::Server.new { |ctx| lock.synchronize { respond(ctx, session, codec, host) } }
    server.bind_tcp("127.0.0.1", port)
    puts "Listening on http://#{host}/ (#{codec}, #{(Time.instant - started).total_seconds.round(2)} s setup)"
    STDOUT.flush
    server.listen
  end
end

StudioLightLab.run(ARGV)
