require "json"

module ML::QwenImage21
  # Private protocol for the native worker that owns both denoise and decode.
  # Each request is a line of JSON. Progress lines precede one framed reply.
  module GenerationWorkerProtocol
    REPLY_PREFIX       = "generation_worker_reply="
    BATCH_REPLY_PREFIX = "generation_worker_batch_reply="

    record Request, conditioning_path : String, output_dir : String, image_path : String, steps : Int32 do
      include JSON::Serializable
    end

    record Reply, vae_cache_hit : Bool, metal_bytes : UInt64, buffer_peak_bytes : UInt64 do
      include JSON::Serializable
    end

    # The batch protocol is deliberately a fixed pair. This keeps one worker
    # request aligned with the resident two-image denoiser and avoids silently
    # widening its memory budget.
    record BatchRequest, batch : Array(Request) do
      include JSON::Serializable

      def validate! : Nil
        raise ArgumentError.new("generation worker batch must contain exactly two jobs") unless batch.size == 2
      end
    end

    # Results are ordered exactly like BatchRequest#batch. The batch frame is
    # emitted only after both PNGs have been written and checked.
    record BatchReply, results : Array(Reply) do
      include JSON::Serializable

      def validate! : Nil
        raise ArgumentError.new("generation worker batch reply must contain exactly two results") unless results.size == 2
      end
    end

    def self.parse_request(json : String) : Request | BatchRequest
      value = JSON.parse(json)
      object = value.as_h?
      raise ArgumentError.new("generation worker request must be a JSON object") unless object

      if object.has_key?("batch")
        unless object.size == 1
          raise ArgumentError.new("generation worker batch request must contain only the batch field")
        end
        request = BatchRequest.from_json(json)
        request.validate!
        request
      else
        Request.from_json(json)
      end
    end
  end
end
