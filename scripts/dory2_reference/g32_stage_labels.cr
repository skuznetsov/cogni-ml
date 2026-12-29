# Standalone Metal attribution hooks. The production runtime never imports this file.
require "./g32_trial"

module Dory2Reference::G32::StageLabels
  alias Pass = NamedTuple(stage: String, layer: Int32, pipeline: String, calls: Int32, ticks: UInt64)

  @@stage = "other"
  @@layer = -1

  def self.stage : String
    @@stage
  end

  def self.layer : Int32
    @@layer
  end

  # Restore nested attribution on both normal return and exception. The
  # profiler is intentionally single-threaded, like the command capture hook.
  def self.scope(stage : String, layer : Int32 = @@layer, &block)
    previous_stage = @@stage
    previous_layer = @@layer
    @@stage = stage
    @@layer = layer
    begin
      yield
    ensure
      @@stage = previous_stage
      @@layer = previous_layer
    end
  end

  # Validate one queued greedy command's complete logical-layer visit sequence.
  def self.validate!(passes : Array(Pass), layout : ML::Dory2::Layout, grouped : Bool,
                     selected : Set(Int32)? = nil, *, decoder : String = "stripe") : Nil
    raise ArgumentError.new("Invalid G32 decoder") unless decoder.in?("stripe", "six", "transition")
    raise ArgumentError.new("Empty Dory2 stage capture") if passes.empty?
    layers = layout.layers
    logical = -1
    previous = nil.as(Tuple(Int32, String)?)
    routes = Array(Array(Tuple(String, String))).new(layers.size) { [] of Tuple(String, String) }

    passes.each do |pass|
      stage, layer, pipeline, calls = pass[:stage], pass[:layer], pass[:pipeline], pass[:calls]
      if pipeline.empty? || calls < 1 || pass[:ticks] == 0 || (!grouped && calls != 1)
        raise ArgumentError.new("Invalid Dory2 stage pass")
      end
      key = {layer, stage}
      raise ArgumentError.new("Unmerged adjacent passes") if grouped && previous == key
      previous = key
      if layer == -1
        raise ArgumentError.new("Target outside layer") unless stage == "other"
        next
      end
      unless 0 <= layer < layers.size && (layer == logical || layer == logical + 1)
        raise ArgumentError.new("Unexpected Dory2 logical layer #{layer} after #{logical}")
      end
      if layer != logical
        raise ArgumentError.new("Missing layer prologue") unless stage == "other"
        logical = layer
      end
      next if stage == "other"
      # Each target selects each of its kernels once. A sparse mask and
      # compute belong to a single logical down projection in either mode.
      names = pipeline.split('|')
      raise ArgumentError.new("Inconsistent dispatch count") unless names.size == calls
      names.each { |name| routes[layer] << {stage, name} }
    end
    raise ArgumentError.new("Incomplete logical layer sequence") unless logical == layers.size - 1
    layers.each do |layer|
      route = routes[layer.logical]
      valid = case layer.kind
              in .attention? then route.empty?
              in .mlp?       then ffn_route?(route, layer, selected, decoder)
              in .gdp?       then gdp_route?(route, layer)
              end
      raise ArgumentError.new("Incorrect stage sequence at layer #{layer.logical}: #{route}") unless valid
    end
  end

  private def self.ffn_route?(route, layer, selected, decoder) : Bool
    up = if selected.try(&.includes?(layer.physical))
           "dory2_g32_#{decoder}_up"
         else
           "dory2_mv_q4_k_relu2"
         end
    return false unless route.first? == {"ffn_up", up}
    down = route[1..]
    return false unless down.all? { |stage, _| stage == "ffn_down" }
    names = down.map(&.[1])
    # A capped sparse cache legitimately falls back to a dense projection.
    if ML::Dory2::Inspector::Q6_K_FFN_DOWN.includes?(layer.physical)
      if layer.section.input?
        down = ML::Dory2::Metal::DecodeUnpack::PRODUCER_SPARSE ? "dory2_sparse_down_add" : "dory2_sparse_down"
        names == [ML::Dory2::Metal::DecodeUnpack::Q6_MV] || names == ["dory2_sparse_down_mask", down]
      else
        names == ["dory2_q6_k_down_residual"] || names == ["dory2_sparse_down_mask", "dory2_sparse_down_residual"]
      end
    else
      names == [q4_output(layer)] || names == ["dory2_sparse_q4_down_mask", "dory2_sparse_q4_down_residual"]
    end
  end

  private def self.q4_output(layer) : String
    return "dory2_mv_q4_k_decode" unless ML::Dory2::Metal::DecodeUnpack::PRODUCER_RESIDUAL
    layer.section.input? ? "dory2_mv_q4_k_residual_add" : "dory2_mv_q4_k_residual_gate"
  end

  private def self.gdp_route?(route, layer) : Bool
    return false unless route.size.in?(5..6)
    return false unless route.first[0] == "gdp_in"
    input = route.first[1]
    return false unless input.in?("dory2_gdp_q4_k_decode", "dory2_gdp_q6_k_decode") ||
                        ({{ flag?(:dory2_gdp_slim) }} && input == "dory2_gdp_q6_k_decode_slim") ||
                        ({{ flag?(:dory2_gdp_plane) }} && input == "dory2_gdp_q6_k_decode_plane")
    return false unless route.last == {"gdp_out", q4_output(layer)}
    core = route[1...-1]
    return false unless core.all? { |stage, _| stage == "gdp_core" }
    core[0][1] == "dory2_gdp_conv" &&
      (core.size == 3 || core[1][1] == "dory2_gdp_norm_qk") &&
      core[-2][1].in?("dory2_gdp_delta_previous_64x8x32x96", "dory2_gdp_delta_simd") &&
      core[-1][1].in?("dory2_gdp_post_384_parallel", "dory2_gdp_post_384")
  end
end

module ML::Dory2::Metal
  class Session
    private def layer_step(op : Ops, layer : Layer, pos : Int32, n : Int32, trace : Bool, ffn_rows : Int32,
                           previous_gate : View? = nil, defer_residual : Bool = false) : View?
      Dory2Reference::G32::StageLabels.scope("other", layer.logical) { previous_def }
    end

    private def gdp_core(op : Ops, prefix : String, layer : Layer, mixed : Rows, z : Rows, alpha : Rows, beta : Rows) : Rows
      Dory2Reference::G32::StageLabels.scope("gdp_core", layer.logical) { previous_def }
    end
  end

  struct Ops
    def ffn_up(name : String, input : Rows, output : Rows) : Nil
      Dory2Reference::G32::StageLabels.scope("ffn_up") { previous_def }
    end

    {% if flag?(:dory2_producer_residual) %}
      def producer_residual?(name : String, input : Rows, hidden : Rows, gate : View? = nil) : Bool
        stage = case
                when name.ends_with?(".ssm_out.weight")  then "gdp_out"
                when name.ends_with?(".ffn_down.weight") then "ffn_down"
                else                                          "other"
                end
        Dory2Reference::G32::StageLabels.scope(stage) { previous_def }
      end
    {% end %}

    {% if flag?(:dory2_producer_sparse) %}
      def sparse_down_add?(name : String, input : Rows, hidden : Rows) : Bool
        Dory2Reference::G32::StageLabels.scope("ffn_down") { previous_def }
      end
    {% end %}

    def ffn_down_residual?(name : String, input : Rows, hidden : Rows, gate : View) : Bool
      Dory2Reference::G32::StageLabels.scope("ffn_down") { previous_def }
    end

    def project(name : String, input : Rows, output : Rows) : Nil
      if name.ends_with?("ffn_down.weight")
        Dory2Reference::G32::StageLabels.scope("ffn_down") { previous_def }
      elsif name.ends_with?("ssm_out.weight")
        Dory2Reference::G32::StageLabels.scope("gdp_out") { previous_def }
      else
        previous_def
      end
    end

    def gdp_projections(prefix : String, input : Rows, mixed : Rows, z : Rows, alpha : Rows, beta : Rows) : Nil
      Dory2Reference::G32::StageLabels.scope("gdp_in") { previous_def }
    end
  end
end
