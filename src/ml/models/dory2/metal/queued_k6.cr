require "./queued_checkpoint"
require "./k6_session"
require "./p8_session"

module ML::Dory2::Metal
  class QueuedK6Session < K6Session
    include QueuedCheckpointDecode
  end

  # Same queued schedule for the uniform Gaussian P8-Tail control.
  class QueuedP8Session < P8Session
    include QueuedCheckpointDecode
  end
end
