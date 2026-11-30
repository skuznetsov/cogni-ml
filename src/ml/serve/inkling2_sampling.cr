require "../models/inkling2/engine"

module ML::Serve
  private module Inkling2Sampling
    private NUCLEUS_CANDIDATE_WEIGHT = 0.001
    private NUCLEUS_CANDIDATE_LIMIT  = 1_024

    def self.sample(logits : Array(Float32), random : Random, temperature : Float64, top_p : Float64) : Int32
      best = GGUF::Inkling2Engine.greedy_token_id(logits)
      pivot = logits[best].to_f64
      weights = logits.map do |logit|
        logit.finite? ? Math.exp((logit.to_f64 - pivot) / temperature) : 0.0
      end
      mass = weights.sum
      if top_p < 1.0
        order, mass, count = nucleus(weights, mass * top_p)
        cursor = random.rand * mass
        count.times do |i|
          id = order[i]
          cursor -= weights[id]
          return id if cursor < 0
        end
      else
        cursor = random.rand * mass
        weights.each_with_index do |weight, id|
          cursor -= weight
          return id if cursor < 0
        end
      end
      best
    end

    private def self.nucleus(weights : Array(Float64), cutoff : Float64) : {Array(Int32), Float64, Int32}
      order = [] of Int32
      weights.each_with_index do |weight, id|
        next if weight < NUCLEUS_CANDIDATE_WEIGHT
        order << id
        break if order.size > NUCLEUS_CANDIDATE_LIMIT
      end

      # The weight threshold keeps an exact prefix of the full sorted order.
      # Use it only when its mass reaches the full-vocabulary cutoff.
      if order.size <= NUCLEUS_CANDIDATE_LIMIT
        mass, count = sort_nucleus!(order, weights, cutoff)
        return {order, mass, count} if mass >= cutoff || order.size == weights.size
      end

      order = (0...weights.size).to_a
      mass, count = sort_nucleus!(order, weights, cutoff)
      {order, mass, count}
    end

    private def self.sort_nucleus!(order : Array(Int32), weights : Array(Float64), cutoff : Float64) : {Float64, Int32}
      order.sort! do |a, b|
        by_weight = (weights[b] <=> weights[a]).not_nil!
        by_weight.zero? ? a <=> b : by_weight
      end
      mass = 0.0
      count = 0
      while count < order.size && mass < cutoff
        mass += weights[order[count]]
        count += 1
      end
      {mass, count}
    end
  end
end
