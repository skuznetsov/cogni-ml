require "./queued_checkpoint"
require "./p8_pages_session"

module ML::Dory2::Metal
  # Paged P8 prefix storage with the same queued, strict single-token decoder
  # used by QueuedSession. Dense FP16 prefill remains available before freeze.
  class QueuedPagedP8Session < PagedP8Session
    include QueuedCheckpointDecode
  end
end
