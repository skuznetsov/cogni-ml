require "json"

module ML::QwenImage21
  # Private protocol for the native worker that owns both denoise and decode.
  # Each request is a line of JSON. Progress lines precede one framed reply.
  module GenerationWorkerProtocol
    REPLY_PREFIX = "generation_worker_reply="

    record Request, conditioning_path : String, output_dir : String, image_path : String, steps : Int32 do
      include JSON::Serializable
    end

    record Reply, vae_cache_hit : Bool, metal_bytes : UInt64, buffer_peak_bytes : UInt64 do
      include JSON::Serializable
    end
  end
end
