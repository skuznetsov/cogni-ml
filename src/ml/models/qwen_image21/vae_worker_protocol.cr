require "json"

module ML::QwenImage21
  # Private JSON lines exchanged on the native worker's inherited pipes.
  module VaeWorkerProtocol
    record Request, manifest : String, output : String, conditioning_dir : String? = nil do
      include JSON::Serializable
    end

    record Timing, load_ms : Float64, decode_ms : Float64, png_ms : Float64

    record Reply, cache_hit : Bool, load_ms : Float64, decode_ms : Float64, png_ms : Float64,
      cleanup_ms : Float64, metal_bytes : Int64, buffer_peak_bytes : Int64 do
      include JSON::Serializable
    end
  end
end
