# CPU reference slice for one Qwen3-VL text decoder block.
#
# Every tensor value is a BF16 value decoded into Float32. Row-major weight
# arrays use PyTorch [out, in] layout; hidden states are flattened [1, tokens,
# hidden]. This deliberately covers the text-only path only: positions are the
# raw sequence arange, RoPE axes are identical, and no visual embeddings or KV
# cache are admitted here. Attention defaults to eager CPU equations, with an
# optional F32-intermediate SDPA-like mode for matching the PyTorch CPU math
# backend's BF16 attention arithmetic. This remains a single-block reference,
# not a full-model checkpoint parity claim.

{% if flag?(:darwin) && flag?(:aarch64) %}
  require "fiber/execution_context/isolated"
{% end %}

module ML::GGUF
  struct Qwen3VLTextBlockConfig
    enum AttentionArithmetic
      # Preserve the explicit BF16 materialization boundaries of the eager
      # reference path.
      Eager

      # Use the F32 intermediates of the PyTorch SDPA math backend for scores,
      # softmax, and the weighted value sum; the attention output remains BF16.
      SdpaF32
    end

    enum ProjectionBackend
      # Keep the reference implementation and its reduction order by default.
      Scalar

      # Opt in to Apple's row-major CBLAS SGEMM for diagnostic text sweeps.
      Accelerate

      # Use only with projection arrays decoded directly from BF16 checkpoint
      # bytes. Passing arbitrary Float32 weights here changes the arithmetic.
      AccelerateDecodedBf16

      def self.for_bf16_checkpoint : self
        ENV["COGNI_IMAGE_TEXT_DIRECT_BF16"]? == "1" ? AccelerateDecodedBf16 : Accelerate
      end
    end

    enum QKVProjectionBackend
      # Emulate the no-BFDOT PyTorch 2.6 arm64 CPU BF16 GEMM reduction using
      # F32 fused multiply-adds and its fixed 8x4 reduction tree. This also
      # selects the captured PyTorch 2.6 arm64 FP32 mean reduction for 128-wide
      # Q/K RMSNorm rows.
      Torch26Arm64Bf16
    end

    enum HiddenNormBackend
      # Source-shaped 4096-wide RMSNorm reduction profile matching the
      # measured PyTorch 2.6 arm64 width-4 cascade for the pinned fixture.
      # This is an explicit arithmetic emulation, not a claim about the
      # active vector width selected by an installed PyTorch runtime.
      Torch26Arm64W4
    end

    getter hidden_dim : Int32
    getter heads : Int32
    getter kv_heads : Int32
    getter head_dim : Int32
    getter intermediate_dim : Int32
    getter eps : Float32
    getter rope_theta : Float32
    getter attention_arithmetic : AttentionArithmetic
    getter projection_backend : ProjectionBackend
    getter qkv_projection_backend : QKVProjectionBackend?
    getter hidden_norm_backend : HiddenNormBackend?

    def initialize(@hidden_dim : Int32, @heads : Int32, @kv_heads : Int32,
                   @head_dim : Int32, @intermediate_dim : Int32,
                   @eps : Float32 = 1e-6_f32, @rope_theta : Float32 = 5_000_000.0_f32,
                   @attention_arithmetic : AttentionArithmetic = AttentionArithmetic::Eager,
                   @projection_backend : ProjectionBackend = ProjectionBackend::Scalar,
                   @qkv_projection_backend : QKVProjectionBackend? = nil,
                   @hidden_norm_backend : HiddenNormBackend? = nil)
      raise ArgumentError.new("hidden_dim must be positive") unless @hidden_dim > 0
      raise ArgumentError.new("heads and head_dim must be positive") unless @heads > 0 && @head_dim > 0
      raise ArgumentError.new("heads * head_dim must equal hidden_dim") unless @heads * @head_dim == @hidden_dim
      raise ArgumentError.new("kv_heads must be positive and divide heads") unless @kv_heads > 0 && @heads.divisible_by?(@kv_heads)
      raise ArgumentError.new("head_dim must be positive and even for text RoPE") unless @head_dim.even?
      raise ArgumentError.new("intermediate_dim must be positive") unless @intermediate_dim > 0
      raise ArgumentError.new("eps must be positive") unless @eps > 0.0_f32
      raise ArgumentError.new("rope_theta must be greater than one") unless @rope_theta > 1.0_f32
    end
  end

  # Explicit single-block weights, with projection matrices row-major [out,in].
  # The arrays are owned by the caller and are expected to contain values
  # decoded from BF16. Backends round synthetic Float32 weights to BF16
  # unless the caller explicitly selects the decoded checkpoint path.
  class Qwen3VLTextBlockWeights
    getter input_layernorm : Array(Float32)
    getter q_proj : Array(Float32)
    getter k_proj : Array(Float32)
    getter v_proj : Array(Float32)
    getter q_norm : Array(Float32)
    getter k_norm : Array(Float32)
    getter o_proj : Array(Float32)
    getter post_attention_layernorm : Array(Float32)
    getter gate_proj : Array(Float32)
    getter up_proj : Array(Float32)
    getter down_proj : Array(Float32)

    def initialize(*, @input_layernorm : Array(Float32), @q_proj : Array(Float32),
                   @k_proj : Array(Float32), @v_proj : Array(Float32),
                   @q_norm : Array(Float32), @k_norm : Array(Float32),
                   @o_proj : Array(Float32),
                   @post_attention_layernorm : Array(Float32),
                   @gate_proj : Array(Float32), @up_proj : Array(Float32),
                   @down_proj : Array(Float32))
    end
  end

  module Qwen3VLTextBlock
    alias QkvOutput = NamedTuple(q: Array(Float32), k: Array(Float32), v: Array(Float32))
    alias AttentionProjections = NamedTuple(qkv: Proc(Array(Float32), Int32, QkvOutput),
      output: Proc(Array(Float32), Int32, Array(Float32)))
    alias GateUpProjection = Proc(Array(Float32), Int32, NamedTuple(gate: Array(Float32), up: Array(Float32)))
    alias GqaAttention = Proc(Array(Float32), Array(Float32), Array(Float32), Array(Bool), Array(Float32))

    {% if flag?(:darwin) && flag?(:aarch64) %}
      private PARALLEL_GQA_MIN_TOKENS = 1024
      private PARALLEL_GQA_WORKERS    =    8
      private GQA_QUERY_HEADS_PER_KV  =    4
      private GQA_HEAD_DIM            =  128
      private GQA_GROUP_DIM           =  512
    {% end %}

    {% if flag?(:darwin) %}
      @[Link(framework: "Accelerate")]
      lib LibQwen3VLAccelerate
        fun cblas_sgemm(layout : Int32, trans_a : Int32, trans_b : Int32,
                        m : Int32, n : Int32, k : Int32,
                        alpha : Float32, a : Float32*, lda : Int32,
                        b : Float32*, ldb : Int32,
                        beta : Float32, c : Float32*, ldc : Int32) : Void
      end
    {% end %}

    # TextModel.forward constructs arange(seq_len) and repeats it over all four
    # axes when position_ids is absent. In this no-vision route that wins over
    # the attention mask; masked left-pad tokens still occupy sequence slots.
    def self.text_only_position_ids(sequence_length : Int32) : Array(Int32)
      raise ArgumentError.new("sequence_length must not be negative") if sequence_length < 0
      Array(Int32).new(sequence_length) { |index| index }
    end

    # One text-only decoder block for one batch. `attention_mask` is a key mask
    # (true means visible); causality additionally restricts key <= query.
    # Position ids are never compacted according to this mask.
    def self.forward(
      hidden_states : Array(Float32),
      attention_mask : Array(Bool),
      weights : Qwen3VLTextBlockWeights,
      config : Qwen3VLTextBlockConfig,
      *,
      trace : Hash(String, Array(Float32))? = nil,
      position_ids : Array(Tuple(Int32, Int32, Int32))? = nil,
      visual_token_mask : Array(Bool)? = nil,
      deepstack_visual_embeds : Array(Float32)? = nil,
      streamed_gqa_attention : GqaAttention? = nil,
      streamed_attention_projections : AttentionProjections? = nil,
      streamed_gate_up_projection : GateUpProjection? = nil,
      streamed_down_projection : Proc(Array(Float32), Int32, Array(Float32))? = nil,
    ) : Array(Float32)
      hidden_dim = config.hidden_dim
      unless hidden_states.size > 0 && hidden_states.size.divisible_by?(hidden_dim)
        raise ArgumentError.new("hidden_states size mismatch")
      end
      token_count = hidden_states.size // hidden_dim
      unless attention_mask.size == token_count
        raise ArgumentError.new("attention_mask size mismatch")
      end
      if streamed_attention_projections && config.qkv_projection_backend
        raise ArgumentError.new("streamed attention projections require the standard Q/K/V backend")
      end
      if streamed_gqa_attention && (!config.attention_arithmetic.sdpa_f32? ||
         position_ids || visual_token_mask || deepstack_visual_embeds)
        raise ArgumentError.new("streamed GQA requires text-only SDPA")
      end
      validate_weights!(weights, config,
        validate_attention_projections: streamed_attention_projections.nil?,
        validate_gate_up_projection: streamed_gate_up_projection.nil?,
        validate_down_projection: streamed_down_projection.nil?)

      # The text encoder's hidden states, linear outputs, RMSNorm outputs, and
      # residuals are BF16 module values. Decode-to-F32 inputs are rounded here.
      residual = quantize_bf16(hidden_states)
      trace_boundary(trace, "layer0_input", residual)
      normalized = normalize_hidden_rows(
        residual, token_count, weights.input_layernorm, config
      )
      trace_boundary(trace, "layers.0.input_layernorm", normalized)

      qkv = if projections = streamed_attention_projections
              projected = projections[:qkv].call(normalized, token_count)
              kv_size = token_count * config.kv_heads * config.head_dim
              unless projected[:q].size == token_count * hidden_dim &&
                     projected[:k].size == kv_size && projected[:v].size == kv_size
                raise ArgumentError.new("streamed Q/K/V projection output shape mismatch")
              end
              projected
            else
              project_qkv(normalized, token_count, weights, config)
            end
      q = qkv[:q]
      trace_boundary(trace, "layers.0.self_attn.q_proj", q)
      k = qkv[:k]
      trace_boundary(trace, "layers.0.self_attn.k_proj", k)
      v = qkv[:v]
      trace_boundary(trace, "layers.0.self_attn.v_proj", v)
      normalized_qk = normalize_qk(q, k, token_count, weights.q_norm, weights.k_norm, config)
      q = normalized_qk[:q]
      trace_boundary(trace, "layers.0.self_attn.q_norm", q)
      k = normalized_qk[:k]
      trace_boundary(trace, "layers.0.self_attn.k_norm", k)

      if multimodal_positions = position_ids
        unless multimodal_positions.size == token_count
          raise ArgumentError.new("position_ids size mismatch")
        end
        q = apply_multimodal_rope(q, token_count, config.heads, config.head_dim, multimodal_positions, config.rope_theta)
        trace_boundary(trace, "post_rope_q", q)
        k = apply_multimodal_rope(k, token_count, config.kv_heads, config.head_dim, multimodal_positions, config.rope_theta)
        trace_boundary(trace, "post_rope_k", k)
      else
        # Keep the original scalar path and allocation pattern unchanged.
        positions = text_only_position_ids(token_count)
        q = apply_text_rope(q, token_count, config.heads, config.head_dim, positions, config.rope_theta)
        trace_boundary(trace, "post_rope_q", q)
        k = apply_text_rope(k, token_count, config.kv_heads, config.head_dim, positions, config.rope_theta)
        trace_boundary(trace, "post_rope_k", k)
      end
      attended = if attention = streamed_gqa_attention
                   result = attention.call(q, k, v, attention_mask)
                   unless result.size == hidden_states.size
                     raise ArgumentError.new("streamed GQA output shape mismatch")
                   end
                   result
                 else
                   causal_gqa_attention(q, k, v, attention_mask, token_count, config)
                 end
      trace_boundary(trace, "attended", attended)
      attention_branch = if projections = streamed_attention_projections
                           projected = projections[:output].call(attended, token_count)
                           unless projected.size == token_count * hidden_dim
                             raise ArgumentError.new("streamed o_proj output shape mismatch")
                           end
                           projected
                         else
                           linear(attended, token_count, hidden_dim, hidden_dim,
                             weights.o_proj, config.projection_backend)
                         end
      trace_boundary(trace, "layers.0.self_attn.o_proj", attention_branch)
      after_attention = residual_add(residual, attention_branch)

      residual = after_attention
      normalized = normalize_hidden_rows(
        residual, token_count, weights.post_attention_layernorm, config
      )
      trace_boundary(trace, "layers.0.post_attention_layernorm", normalized)
      if projection = streamed_gate_up_projection
        projected = projection.call(normalized, token_count)
        gate = projected[:gate]
        up = projected[:up]
        expected_size = token_count * config.intermediate_dim
        unless gate.size == expected_size && up.size == expected_size
          raise ArgumentError.new("gate/up projection output shape mismatch")
        end
      else
        gate = linear(
          normalized, token_count, hidden_dim, config.intermediate_dim, weights.gate_proj,
          config.projection_backend,
        )
        up = linear(
          normalized, token_count, hidden_dim, config.intermediate_dim, weights.up_proj,
          config.projection_backend,
        )
      end
      trace_boundary(trace, "layers.0.mlp.gate_proj", gate)
      trace_boundary(trace, "layers.0.mlp.up_proj", up)
      activated = Array(Float32).new(gate.size, 0.0_f32)
      gate.size.times do |index|
        silu = silu_bf16(gate[index])
        activated[index] = bf16(silu * up[index])
      end
      mlp_branch = if down_projection = streamed_down_projection
                     down_projection.call(activated, token_count)
                   else
                     linear(
                       activated, token_count, config.intermediate_dim, hidden_dim, weights.down_proj,
                       config.projection_backend,
                     )
                   end
      unless mlp_branch.size == token_count * hidden_dim
        raise ArgumentError.new("down_proj output shape mismatch")
      end
      trace_boundary(trace, "layers.0.mlp.down_proj", mlp_branch)
      output = residual_add(residual, mlp_branch)
      if visual_features = deepstack_visual_embeds
        mask = visual_token_mask || raise ArgumentError.new("deepstack_visual_embeds requires visual_token_mask")
        output = add_deepstack_visual_features(output, mask, visual_features, token_count, hidden_dim)
      end
      trace_boundary(trace, "layers.0", output)
      output
    end

    # Project already-normalized BF16-decoded hidden rows to Q/K/V. This is a
    # public arithmetic diagnostic as well as the path called by `forward`, so
    # a sidecar probe exercises the same QKV-only selector as production.
    def self.project_qkv(normalized : Array(Float32), token_count : Int32,
                         weights : Qwen3VLTextBlockWeights,
                         config : Qwen3VLTextBlockConfig) : QkvOutput
      hidden_dim = config.hidden_dim
      raise ArgumentError.new("token_count must be positive") unless token_count > 0
      raise ArgumentError.new("normalized input shape mismatch") unless normalized.size == token_count * hidden_dim

      query_dim = config.heads * config.head_dim
      kv_dim = config.kv_heads * config.head_dim
      validate_matrix!(weights.q_proj, query_dim, hidden_dim, "q_proj")
      validate_matrix!(weights.k_proj, kv_dim, hidden_dim, "k_proj")
      validate_matrix!(weights.v_proj, kv_dim, hidden_dim, "v_proj")

      if config.qkv_projection_backend == Qwen3VLTextBlockConfig::QKVProjectionBackend::Torch26Arm64Bf16
        {
          q: linear_torch26_arm64_bf16(normalized, token_count, hidden_dim, query_dim, weights.q_proj),
          k: linear_torch26_arm64_bf16(normalized, token_count, hidden_dim, kv_dim, weights.k_proj),
          v: linear_torch26_arm64_bf16(normalized, token_count, hidden_dim, kv_dim, weights.v_proj),
        }
      else
        {
          q: linear(normalized, token_count, hidden_dim, query_dim, weights.q_proj, config.projection_backend),
          k: linear(normalized, token_count, hidden_dim, kv_dim, weights.k_proj, config.projection_backend),
          v: linear(normalized, token_count, hidden_dim, kv_dim, weights.v_proj, config.projection_backend),
        }
      end
    end

    # Apply the production Q/K RMSNorm stage to already projected rows. This
    # diagnostic surface lets fixture tests isolate norm arithmetic from the
    # much more expensive projection GEMM; `forward` calls the same method.
    def self.normalize_qk(q : Array(Float32), k : Array(Float32), token_count : Int32,
                          q_norm : Array(Float32), k_norm : Array(Float32),
                          config : Qwen3VLTextBlockConfig) : NamedTuple(q: Array(Float32), k: Array(Float32))
      raise ArgumentError.new("token_count must be positive") unless token_count > 0
      expected_q = token_count * config.heads * config.head_dim
      expected_k = token_count * config.kv_heads * config.head_dim
      raise ArgumentError.new("Q projection shape mismatch") unless q.size == expected_q
      raise ArgumentError.new("K projection shape mismatch") unless k.size == expected_k
      raise ArgumentError.new("Q norm weight shape mismatch") unless q_norm.size == config.head_dim
      raise ArgumentError.new("K norm weight shape mismatch") unless k_norm.size == config.head_dim

      torch26_arm64_profile = config.qkv_projection_backend ==
                              Qwen3VLTextBlockConfig::QKVProjectionBackend::Torch26Arm64Bf16
      {
        q: rms_norm_heads(q, token_count, config.heads, config.head_dim, q_norm, config.eps,
          torch26_arm64_profile),
        k: rms_norm_heads(k, token_count, config.kv_heads, config.head_dim, k_norm, config.eps,
          torch26_arm64_profile),
      }
    end

    # Apply the hidden-state RMSNorm profile to BF16-decoded rows. This is
    # deliberately independent of the QKV projection selector; both hidden
    # RMSNorm call sites in `forward` use this same checked entry point.
    def self.normalize_hidden_rows(input : Array(Float32), token_count : Int32,
                                   weight : Array(Float32),
                                   config : Qwen3VLTextBlockConfig) : Array(Float32)
      raise ArgumentError.new("token_count must be positive") unless token_count > 0
      expected = token_count.to_i64 * config.hidden_dim.to_i64
      raise ArgumentError.new("hidden norm input shape mismatch") unless input.size.to_i64 == expected
      raise ArgumentError.new("hidden norm weight shape mismatch") unless weight.size == config.hidden_dim

      rms_norm_rows(
        input, token_count, config.hidden_dim, weight, config.eps,
        hidden_norm_backend: config.hidden_norm_backend,
      )
    end

    # Diagnostic consumers receive snapshots, never aliases to arrays used by
    # the forward path. The nil default performs no array copy.
    private def self.trace_boundary(trace : Hash(String, Array(Float32))?,
                                    name : String, values : Array(Float32)) : Nil
      if sink = trace
        sink[name] = values.dup
      end
      nil
    end

    private def self.validate_weights!(weights : Qwen3VLTextBlockWeights,
                                       config : Qwen3VLTextBlockConfig,
                                       *, validate_attention_projections : Bool,
                                       validate_gate_up_projection : Bool,
                                       validate_down_projection : Bool) : Nil
      hidden_dim = config.hidden_dim
      query_dim = config.heads * config.head_dim
      kv_dim = config.kv_heads * config.head_dim
      intermediate_dim = config.intermediate_dim
      validate_vector!(weights.input_layernorm, hidden_dim, "input_layernorm")
      if validate_attention_projections
        validate_matrix!(weights.q_proj, query_dim, hidden_dim, "q_proj")
        validate_matrix!(weights.k_proj, kv_dim, hidden_dim, "k_proj")
        validate_matrix!(weights.v_proj, kv_dim, hidden_dim, "v_proj")
        validate_matrix!(weights.o_proj, hidden_dim, query_dim, "o_proj")
      end
      validate_vector!(weights.q_norm, config.head_dim, "q_norm")
      validate_vector!(weights.k_norm, config.head_dim, "k_norm")
      validate_vector!(weights.post_attention_layernorm, hidden_dim, "post_attention_layernorm")
      if validate_gate_up_projection
        validate_matrix!(weights.gate_proj, intermediate_dim, hidden_dim, "gate_proj")
        validate_matrix!(weights.up_proj, intermediate_dim, hidden_dim, "up_proj")
      end
      if validate_down_projection
        validate_matrix!(weights.down_proj, hidden_dim, intermediate_dim, "down_proj")
      end
    end

    private def self.validate_vector!(weight : Array(Float32), length : Int32, name : String) : Nil
      raise ArgumentError.new("#{name} weight shape mismatch") unless weight.size == length
    end

    private def self.validate_matrix!(weight : Array(Float32), rows : Int32,
                                      columns : Int32, name : String) : Nil
      raise ArgumentError.new("#{name} weight shape mismatch") unless weight.size == rows * columns
    end

    private def self.quantize_bf16(values : Array(Float32)) : Array(Float32)
      values.map { |value| bf16(value) }
    end

    # Shared IEEE-754 round-to-nearest, ties-to-even boundary used by the
    # streamed Metal projection after its FP32 accumulation.
    def self.round_bf16(value : Float32) : Float32
      bf16(value)
    end

    # IEEE-754 round-to-nearest, ties-to-even conversion, returned as Float32
    # for the host-side reference arithmetic.
    private def self.bf16(value : Float32) : Float32
      bits = value.unsafe_as(UInt32)
      exponent = bits & 0x7f800000_u32
      return (bits & 0xffff0000_u32).unsafe_as(Float32) if exponent == 0x7f800000_u32
      rounded = bits + 0x7fff_u32 + ((bits >> 16) & 1_u32)
      (rounded & 0xffff0000_u32).unsafe_as(Float32)
    end

    private def self.linear(input : Array(Float32), rows : Int32, input_dim : Int32,
                            output_dim : Int32, weight : Array(Float32),
                            backend : Qwen3VLTextBlockConfig::ProjectionBackend) : Array(Float32)
      case backend
      when .scalar?
        linear_scalar(input, rows, input_dim, output_dim, weight)
      when .accelerate?, .accelerate_decoded_bf16?
        {% if flag?(:darwin) %}
          linear_accelerate(input, rows, input_dim, output_dim, weight, backend.accelerate_decoded_bf16?)
        {% else %}
          raise ArgumentError.new("Accelerate projection backend requires macOS")
        {% end %}
      else
        raise ArgumentError.new("unsupported Qwen3VL projection backend")
      end
    end

    # Keep this loop unchanged: it is the scalar reference arithmetic and the
    # default path, including its exact Float32 accumulation order.
    private def self.linear_scalar(input : Array(Float32), rows : Int32, input_dim : Int32,
                                   output_dim : Int32, weight : Array(Float32)) : Array(Float32)
      output = Array(Float32).new(rows * output_dim, 0.0_f32)
      rows.times do |row|
        output_dim.times do |out_index|
          weight_offset = out_index * input_dim
          input_offset = row * input_dim
          sum = 0.0_f32
          input_dim.times do |in_index|
            sum += bf16(weight[weight_offset + in_index]) * input[input_offset + in_index]
          end
          output[row * output_dim + out_index] = bf16(sum)
        end
      end
      output
    end

    private def self.linear_accelerate(input : Array(Float32), rows : Int32, input_dim : Int32,
                                       output_dim : Int32, weight : Array(Float32),
                                       decoded_bf16 : Bool) : Array(Float32)
      bf16_weight = decoded_bf16 ? weight : Array(Float32).new(weight.size) { |index| bf16(weight[index]) }
      output = Array(Float32).new(rows * output_dim, 0.0_f32)

      # Row-major A=[rows,input_dim], B=[output_dim,input_dim], so B is
      # transposed by CBLAS to produce C=[rows,output_dim].
      # CBLAS enums are RowMajor=101, NoTrans=111, and Trans=112.
      LibQwen3VLAccelerate.cblas_sgemm(
        101_i32, 111_i32, 112_i32,
        rows, output_dim, input_dim,
        1.0_f32, input.to_unsafe, input_dim,
        bf16_weight.to_unsafe, input_dim,
        0.0_f32, output.to_unsafe, output_dim,
      )
      output.size.times { |index| output[index] = bf16(output[index]) }
      output
    end

    # Portable scalar emulation of the measured PyTorch 2.6 arm64 CPU BF16
    # no-BFDOT path. Each scalar accumulator represents one lane of its eight
    # F32x4 accumulators; Math.fma preserves the NEON fused operation exactly.
    # The route deliberately rejects non-32-aligned K rather than guessing at
    # a tail reduction that the pinned Qwen3-VL projection shape does not use.
    private def self.linear_torch26_arm64_bf16(input : Array(Float32), rows : Int32,
                                               input_dim : Int32, output_dim : Int32,
                                               weight : Array(Float32)) : Array(Float32)
      unless input_dim > 0 && input_dim.divisible_by?(32)
        raise ArgumentError.new("Torch 2.6 arm64 BF16 projection requires K divisible by 32")
      end

      output = Array(Float32).new(rows * output_dim, 0.0_f32)
      rows.times do |row|
        input_offset = row * input_dim
        output_dim.times do |out_index|
          weight_offset = out_index * input_dim
          sums = StaticArray(Float32, 32).new(0.0_f32)
          block = 0_i32
          while block < input_dim
            lane = 0_i32
            while lane < 32
              index = block + lane
              x = bf16(input[input_offset + index])
              w = bf16(weight[weight_offset + index])
              sums[lane] = Math.fma(x, w, sums[lane])
              lane += 1
            end
            block += 32
          end

          # Match vaddq_f32 over register groups at offsets 4, 2, then 1.
          16.times do |index|
            sums[index] = sums[index] + sums[index + 16]
          end
          8.times do |index|
            sums[index] = sums[index] + sums[index + 8]
          end
          4.times do |index|
            sums[index] = sums[index] + sums[index + 4]
          end

          # AArch64 vaddvq_f32 lowers to adjacent pair adds, then adds the pair sums.
          horizontal = (sums[0] + sums[1]) + (sums[2] + sums[3])
          output[row * output_dim + out_index] = bf16(horizontal)
        end
      end
      output
    end

    # Matches the captured PyTorch v2.6.0 CPU `float32.pow(2).mean(-1)` path
    # for one contiguous, 128-element row on non-SVE AArch64. SumKernel.cpp's
    # vectorized_inner_sum uses row_sum with ILP=4; vec_base.h's 16-byte
    # Vectorized<float> gives four lanes, and the resulting eight 16-value
    # groups are accumulated and combined in this order. Every intermediate
    # remains Float32. The caller additionally requires the explicit
    # Torch26Arm64Bf16 numerical profile and head_dim=128; no other row norm
    # opts into this backend.
    private def self.torch260_arm64_mean_square_128(input : Array(Float32), offset : Int32) : Float32
      partials = StaticArray(Float32, 16).new(0.0_f32)
      8.times do |group|
        4.times do |ilp|
          4.times do |lane|
            column = group * 16 + ilp * 4 + lane
            value = input[offset + column]
            square = (value * value).to_f32
            partial_index = ilp * 4 + lane
            partials[partial_index] = (partials[partial_index] + square).to_f32
          end
        end
      end

      vector_sum = StaticArray(Float32, 4).new(0.0_f32)
      4.times do |lane|
        sum = partials[lane]
        sum = (sum + partials[4 + lane]).to_f32
        sum = (sum + partials[8 + lane]).to_f32
        vector_sum[lane] = (sum + partials[12 + lane]).to_f32
      end

      sum = 0.0_f32
      4.times do |lane|
        sum = (sum + vector_sum[lane]).to_f32
      end
      (sum / 128.0_f32).to_f32
    end

    # Source-shaped PyTorch 2.6 contiguous-inner W=4 reduction for one
    # 4096-element Float32 row of squared BF16-decoded hidden values. The
    # ordered 16-value chunk accumulation, 16-chunk level-1 accumulation,
    # level-2 carry, four ILP streams, and ascending horizontal lane fold are
    # kept explicit; no active PyTorch dispatch-width claim is implied.
    private def self.torch260_arm64_mean_square_4096_w4(input : Array(Float32), offset : Int32) : Float32
      level1 = StaticArray(Float32, 16).new(0.0_f32)

      16.times do |chunk|
        chunk_sum = StaticArray(Float32, 16).new(0.0_f32)
        16.times do |step|
          4.times do |ilp|
            4.times do |lane|
              column = chunk * 256 + step * 16 + ilp * 4 + lane
              value = input[offset + column]
              square = (value * value).to_f32
              index = ilp * 4 + lane
              chunk_sum[index] = (chunk_sum[index] + square).to_f32
            end
          end
        end

        16.times do |index|
          level1[index] = (level1[index] + chunk_sum[index]).to_f32
        end
      end

      # multi_row_sum finishes with acc[0] += acc[1], then acc[2], then
      # acc[3]. W=4 and size=256 leaves only level 2 nonzero.
      level2 = StaticArray(Float32, 16).new(0.0_f32)
      16.times do |index|
        sum = 0.0_f32
        sum = (sum + 0.0_f32).to_f32
        sum = (sum + level1[index]).to_f32
        level2[index] = (sum + 0.0_f32).to_f32
      end

      vector_sum = StaticArray(Float32, 4).new(0.0_f32)
      4.times do |lane|
        sum = (level2[lane] + level2[4 + lane]).to_f32
        sum = (sum + level2[8 + lane]).to_f32
        vector_sum[lane] = (sum + level2[12 + lane]).to_f32
      end

      sum = 0.0_f32
      4.times do |lane|
        sum = (sum + vector_sum[lane]).to_f32
      end
      # cascade_sum zero-fills then accumulates this single callback result.
      sum = (0.0_f32 + sum).to_f32
      (sum / 4096.0_f32).to_f32
    end

    private def self.rms_norm_rows(input : Array(Float32), rows : Int32, dim : Int32,
                                   weight : Array(Float32), eps : Float32,
                                   torch26_arm64_head128 : Bool = false,
                                   hidden_norm_backend : Qwen3VLTextBlockConfig::HiddenNormBackend? = nil) : Array(Float32)
      output = Array(Float32).new(input.size, 0.0_f32)
      rows.times do |row|
        offset = row * dim
        if torch26_arm64_head128 && dim == 128
          variance = torch260_arm64_mean_square_128(input, offset)
        elsif hidden_norm_backend == Qwen3VLTextBlockConfig::HiddenNormBackend::Torch26Arm64W4 && dim == 4096
          variance = torch260_arm64_mean_square_4096_w4(input, offset)
        else
          # Preserve the established generic reduction for input/post norms,
          # non-128 heads, and profiles without a pinned reduction topology.
          mean_square = 0.0_f64
          dim.times do |column|
            value = input[offset + column].to_f64
            mean_square += value * value
          end
          variance = (mean_square / dim.to_f64).to_f32
        end
        inverse_rms = (1.0_f32 / Math.sqrt(variance + eps)).to_f32
        dim.times do |column|
          normalized = bf16(input[offset + column] * inverse_rms)
          output[offset + column] = bf16(normalized * bf16(weight[column]))
        end
      end
      output
    end

    private def self.rms_norm_heads(input : Array(Float32), tokens : Int32, heads : Int32,
                                    head_dim : Int32, weight : Array(Float32),
                                    eps : Float32,
                                    torch26_arm64_profile : Bool = false) : Array(Float32)
      rows = tokens * heads
      rms_norm_rows(input, rows, head_dim, weight, eps,
        torch26_arm64_head128: torch26_arm64_profile)
    end

    private def self.apply_text_rope(input : Array(Float32), tokens : Int32, heads : Int32,
                                     head_dim : Int32, positions : Array(Int32),
                                     theta : Float32) : Array(Float32)
      half_dim = head_dim // 2
      output = Array(Float32).new(input.size, 0.0_f32)
      tokens.times do |token|
        heads.times do |head|
          base = (token * heads + head) * head_dim
          half_dim.times do |pair|
            exponent = (2 * pair).to_f32 / head_dim.to_f32
            inverse_frequency = 1.0_f32 / (theta ** exponent)
            angle = (positions[token].to_f32 * inverse_frequency).to_f32
            cos = bf16(Math.cos(angle.to_f64).to_f32)
            sin = bf16(Math.sin(angle.to_f64).to_f32)
            first = bf16(input[base + pair])
            second = bf16(input[base + pair + half_dim])
            output[base + pair] = bf16(
              bf16(first * cos) + bf16(-second * sin)
            )
            output[base + pair + half_dim] = bf16(
              bf16(second * cos) + bf16(first * sin)
            )
          end
        end
      end
      output
    end

    # Qwen3-VL M-RoPE positions are [time, height, width] per token. The pinned
    # model uses sections [24, 20, 20]; after frequency recomposition, H selects
    # pair slots 1,4,...,58, W selects 2,5,...,59, and all other pairs use T.
    # The same frequency is applied to both halves, matching the duplicated
    # cosine/sine vectors consumed by Qwen3VLTextRotaryEmbedding.
    private def self.apply_multimodal_rope(input : Array(Float32), tokens : Int32, heads : Int32,
                                           head_dim : Int32,
                                           positions : Array(Tuple(Int32, Int32, Int32)),
                                           theta : Float32) : Array(Float32)
      half_dim = head_dim // 2
      output = Array(Float32).new(input.size, 0.0_f32)
      tokens.times do |token|
        time_position, height_position, width_position = positions[token]
        heads.times do |head|
          base = (token * heads + head) * head_dim
          half_dim.times do |pair|
            position = if pair < 60 && pair % 3 == 1
                         height_position
                       elsif pair < 60 && pair % 3 == 2
                         width_position
                       else
                         time_position
                       end
            exponent = (2 * pair).to_f32 / head_dim.to_f32
            inverse_frequency = 1.0_f32 / (theta ** exponent)
            angle = (position.to_f32 * inverse_frequency).to_f32
            cos = bf16(Math.cos(angle.to_f64).to_f32)
            sin = bf16(Math.sin(angle.to_f64).to_f32)
            first = bf16(input[base + pair])
            second = bf16(input[base + pair + half_dim])
            output[base + pair] = bf16(
              bf16(first * cos) + bf16(-second * sin)
            )
            output[base + pair + half_dim] = bf16(
              bf16(second * cos) + bf16(first * sin)
            )
          end
        end
      end
      output
    end

    # Add one flattened [visual_tokens, hidden_dim] DeepStack feature array at
    # the true mask slots. The input/output arithmetic remains a BF16 module
    # boundary; no per-token intermediates are allocated.
    private def self.add_deepstack_visual_features(hidden : Array(Float32),
                                                   visual_token_mask : Array(Bool),
                                                   features : Array(Float32),
                                                   token_count : Int32,
                                                   hidden_dim : Int32) : Array(Float32)
      unless visual_token_mask.size == token_count
        raise ArgumentError.new("visual_token_mask size mismatch")
      end
      visual_count = 0
      visual_token_mask.each { |visible| visual_count += 1 if visible }
      expected_feature_values = visual_count.to_i64 * hidden_dim
      unless features.size.to_i64 == expected_feature_values
        raise ArgumentError.new("deepstack_visual_embeds size mismatch")
      end

      feature_row = 0
      token_count.times do |token|
        next unless visual_token_mask[token]
        hidden_offset = token * hidden_dim
        feature_offset = feature_row * hidden_dim
        hidden_dim.times do |column|
          hidden_index = hidden_offset + column
          hidden[hidden_index] = bf16(hidden[hidden_index] + bf16(features[feature_offset + column]))
        end
        feature_row += 1
      end
      hidden
    end

    private def self.causal_gqa_attention(q : Array(Float32), k : Array(Float32),
                                          v : Array(Float32), attention_mask : Array(Bool),
                                          tokens : Int32,
                                          config : Qwen3VLTextBlockConfig) : Array(Float32)
      case config.attention_arithmetic
      when .eager?
        eager_causal_gqa_attention(q, k, v, attention_mask, tokens, config)
      when .sdpa_f32?
        sdpa_f32_causal_gqa_attention(q, k, v, attention_mask, tokens, config)
      else
        raise ArgumentError.new("unsupported Qwen3VL attention arithmetic")
      end
    end

    private def self.eager_causal_gqa_attention(q : Array(Float32), k : Array(Float32),
                                                v : Array(Float32), attention_mask : Array(Bool),
                                                tokens : Int32,
                                                config : Qwen3VLTextBlockConfig) : Array(Float32)
      hidden_dim = config.hidden_dim
      heads = config.heads
      kv_heads = config.kv_heads
      head_dim = config.head_dim
      groups = heads // kv_heads
      output = Array(Float32).new(tokens * hidden_dim, 0.0_f32)
      scale = 1.0_f32 / Math.sqrt(head_dim.to_f64).to_f32

      tokens.times do |query_index|
        heads.times do |head|
          kv_head = head // groups
          query_offset = (query_index * heads + head) * head_dim
          visible_keys = [] of Int32
          scores = [] of Float32
          (query_index + 1).times do |key_index|
            next unless attention_mask[key_index]
            key_offset = (key_index * kv_heads + kv_head) * head_dim
            dot = 0.0_f32
            head_dim.times do |column|
              dot += q[query_offset + column] * k[key_offset + column]
            end
            # eager_attention_forward materializes BF16 scores, applies the
            # scalar scale in that dtype, then casts softmax output to BF16.
            scores << bf16(bf16(dot) * scale)
            visible_keys << key_index
          end

          next if visible_keys.empty?
          maximum = scores.max
          exponentials = scores.map { |score| Math.exp((score - maximum).to_f64).to_f32 }
          denominator = 0.0_f32
          exponentials.each { |value| denominator += value }
          attended = Array(Float32).new(head_dim, 0.0_f32)
          visible_keys.each_with_index do |key_index, score_index|
            probability = bf16(exponentials[score_index] / denominator)
            value_offset = (key_index * kv_heads + kv_head) * head_dim
            head_dim.times do |column|
              attended[column] += probability * v[value_offset + column]
            end
          end
          head_dim.times do |column|
            output[query_index * hidden_dim + head * head_dim + column] = bf16(attended[column])
          end
        end
      end
      output
    end

    # Mirrors the CPU SDPA math path for BF16 Q/K/V: Q/K dot products, scaled
    # scores, softmax, and the weighted V sum stay Float32. Inputs and the
    # materialized attention result remain BF16 module values.
    private def self.sdpa_f32_causal_gqa_attention(q : Array(Float32), k : Array(Float32),
                                                   v : Array(Float32), attention_mask : Array(Bool),
                                                   tokens : Int32,
                                                   config : Qwen3VLTextBlockConfig) : Array(Float32)
      output = Array(Float32).new(tokens * config.hidden_dim, 0.0_f32)
      scale = 1.0_f32 / Math.sqrt(config.head_dim.to_f64).to_f32
      {% if flag?(:darwin) && flag?(:aarch64) %}
        if tokens >= PARALLEL_GQA_MIN_TOKENS && config.heads >= PARALLEL_GQA_WORKERS
          sdpa_f32_causal_gqa_parallel(q, k, v, attention_mask, output, tokens, config, scale)
          return output
        end
      {% end %}
      sdpa_f32_causal_gqa_heads(q, k, v, attention_mask, output, tokens, config, scale, 0...config.heads)
      output
    end

    private def self.sdpa_f32_causal_gqa_heads(q : Array(Float32), k : Array(Float32),
                                               v : Array(Float32), attention_mask : Array(Bool),
                                               output : Array(Float32), tokens : Int32,
                                               config : Qwen3VLTextBlockConfig, scale : Float32,
                                               heads : Range(Int32, Int32)) : Nil
      tokens.times do |query|
        heads.each do |head|
          sdpa_f32_causal_gqa_row(q, k, v, attention_mask, output, query, head,
            config.heads, config.kv_heads, config.head_dim, scale)
        end
      end
    end

    {% if flag?(:darwin) && flag?(:aarch64) %}
      private def self.sdpa_f32_causal_gqa_parallel(q : Array(Float32), k : Array(Float32),
                                                    v : Array(Float32), attention_mask : Array(Bool),
                                                    output : Array(Float32), tokens : Int32,
                                                    config : Qwen3VLTextBlockConfig, scale : Float32,
                                                    repair : Slice(UInt8)? = nil) : Nil
        workers = Array(Fiber::ExecutionContext::Isolated).new(PARALLEL_GQA_WORKERS - 1)
        wait_error = nil.as(Exception?)
        begin
          # Workers share Q/K/V and each writes disjoint heads in every row.
          (1...PARALLEL_GQA_WORKERS).each do |index|
            workers << Fiber::ExecutionContext::Isolated.new("qwen3vl-gqa") do
              sdpa_f32_causal_gqa_worker(q, k, v, attention_mask, output, tokens, config, scale, index, repair)
            end
          end
          sdpa_f32_causal_gqa_worker(q, k, v, attention_mask, output, tokens, config, scale, 0, repair)
        ensure
          workers.each do |worker|
            begin
              worker.wait
            rescue ex : Exception
              wait_error ||= ex
            end
          end
        end
        raise wait_error if wait_error
      end

      private def self.sdpa_f32_causal_gqa_worker(q : Array(Float32), k : Array(Float32),
                                                  v : Array(Float32), attention_mask : Array(Bool),
                                                  output : Array(Float32), tokens : Int32,
                                                  config : Qwen3VLTextBlockConfig, scale : Float32,
                                                  worker : Int32, repair : Slice(UInt8)?) : Nil
        if config.kv_heads == PARALLEL_GQA_WORKERS &&
           config.heads == config.kv_heads * GQA_QUERY_HEADS_PER_KV && config.head_dim == GQA_HEAD_DIM
          sdpa_f32_causal_gqa_group(q, k, v, attention_mask, output, config, scale, worker, repair)
        else
          first = config.heads * worker // PARALLEL_GQA_WORKERS
          last = config.heads * (worker + 1) // PARALLEL_GQA_WORKERS
          sdpa_f32_causal_gqa_heads(q, k, v, attention_mask, output, tokens, config, scale, first...last)
        end
      end

      # Four query heads share one K/V head. Load each K channel once and
      # keep four independent dot products, each in ascending channel order.
      # Forward validates the input shapes before this fixed-width path.
      private def self.sdpa_f32_causal_gqa_group(q : Array(Float32), k : Array(Float32),
                                                 v : Array(Float32), attention_mask : Array(Bool),
                                                 output : Array(Float32), config : Qwen3VLTextBlockConfig,
                                                 scale : Float32, kv_head : Int32, repair : Slice(UInt8)?) : Nil
        tokens = attention_mask.size
        kv_stride = config.kv_heads * GQA_HEAD_DIM
        query_head_offset = kv_head * GQA_GROUP_DIM
        key_offsets = Array(Int32).new(tokens)
        scores = Array(Float32).new(tokens * GQA_QUERY_HEADS_PER_KV, 0.0_f32)
        scores0 = scores.to_unsafe
        scores1 = scores0 + tokens
        scores2 = scores1 + tokens
        scores3 = scores2 + tokens

        tokens.times do |query|
          if attention_mask.unsafe_fetch(query)
            key_offsets << query * kv_stride + kv_head * GQA_HEAD_DIM
          end
          next if key_offsets.empty?
          repair_offset = query * config.heads + kv_head * GQA_QUERY_HEADS_PER_KV
          if repair && (repair.to_unsafe + repair_offset).as(UInt32*)[0] == 0
            next
          end

          row_offset = query * config.hidden_dim + query_head_offset
          row = q.to_unsafe + row_offset
          # Interleave the independent query heads for SIMD multiplies.
          packed = uninitialized StaticArray(Float32, GQA_GROUP_DIM)
          GQA_HEAD_DIM.times do |column|
            offset = column * GQA_QUERY_HEADS_PER_KV
            packed.unsafe_put(offset, row[column])
            packed.unsafe_put(offset + 1, row[GQA_HEAD_DIM + column])
            packed.unsafe_put(offset + 2, row[2 * GQA_HEAD_DIM + column])
            packed.unsafe_put(offset + 3, row[3 * GQA_HEAD_DIM + column])
          end
          query_columns = packed.to_unsafe
          key_offsets.each_with_index do |key_offset, index|
            key = k.to_unsafe + key_offset
            dot0 = dot1 = dot2 = dot3 = 0.0_f32
            GQA_HEAD_DIM.times do |column|
              value = key[column]
              offset = column * GQA_QUERY_HEADS_PER_KV
              dot0 += query_columns[offset] * value
              dot1 += query_columns[offset + 1] * value
              dot2 += query_columns[offset + 2] * value
              dot3 += query_columns[offset + 3] * value
            end
            scores0[index] = dot0 * scale
            scores1[index] = dot1 * scale
            scores2[index] = dot2 * scale
            scores3[index] = dot3 * scale
          end

          GQA_QUERY_HEADS_PER_KV.times do |head|
            next if repair && repair.unsafe_fetch(repair_offset + head) == 0
            # Reuse the score storage for exp. Both reductions still visit
            # the visible keys in order, including when the mask has holes.
            weights = Slice.new(scores0 + head * tokens, key_offsets.size)
            maximum = weights.max
            denominator = 0.0_f32
            weights.map! do |score|
              exponential = Math.exp((score - maximum).to_f64).to_f32
              denominator += exponential
              exponential
            end

            sum = StaticArray(Float32, GQA_HEAD_DIM).new(0.0_f32)
            accumulators = sum.to_unsafe
            key_offsets.each_with_index do |key_offset, index|
              probability = weights.unsafe_fetch(index) / denominator
              value = v.to_unsafe + key_offset
              GQA_HEAD_DIM.times do |column|
                accumulators[column] += probability * value[column]
              end
            end
            out_row = output.to_unsafe + row_offset + head * GQA_HEAD_DIM
            GQA_HEAD_DIM.times do |column|
              out_row[column] = bf16(accumulators[column])
            end
          end
        end
      end

      # :nodoc:
      # The long Metal route uses the same fixed shape as the grouped CPU
      # path. A flag selects a query head for replay without overwriting the
      # other results. A missing mask replays all heads for inadmissible input.
      def self.sdpa_f32_causal_gqa_long_fallback(q : Array(Float32), k : Array(Float32),
                                                 v : Array(Float32), attention_mask : Array(Bool),
                                                 output : Array(Float32), repair : Slice(UInt8)? = nil) : Nil
        config = Qwen3VLTextBlockConfig.new(hidden_dim: 4096, heads: 32, kv_heads: 8,
          head_dim: GQA_HEAD_DIM, intermediate_dim: 12288, attention_arithmetic: :sdpa_f32)
        scale = 1.0_f32 / Math.sqrt(config.head_dim.to_f64).to_f32
        sdpa_f32_causal_gqa_parallel(q, k, v, attention_mask, output, attention_mask.size, config, scale, repair)
      end
    {% end %}

    # :nodoc:
    # Reuse the CPU arithmetic for rows the Metal exp cannot round safely.
    # The caller provides a zero-initialized output row within output.
    def self.sdpa_f32_causal_gqa_row(q : Array(Float32), k : Array(Float32),
                                     v : Array(Float32), attention_mask : Array(Bool),
                                     output : Array(Float32), query : Int32, head : Int32,
                                     heads : Int32, kv_heads : Int32, head_dim : Int32, scale : Float32) : Nil
      kv_head = head // (heads // kv_heads)
      query_offset = (query * heads + head) * head_dim
      visible_keys = [] of Int32
      scores = [] of Float32
      (query + 1).times do |key|
        next unless attention_mask[key]
        key_offset = (key * kv_heads + kv_head) * head_dim
        dot = 0.0_f32
        head_dim.times do |column|
          dot += q[query_offset + column] * k[key_offset + column]
        end
        scores << dot * scale
        visible_keys << key
      end

      return if visible_keys.empty?
      maximum = scores.max
      exponentials = scores.map { |score| Math.exp((score - maximum).to_f64).to_f32 }
      denominator = 0.0_f32
      exponentials.each { |value| denominator += value }
      attended = Array(Float32).new(head_dim, 0.0_f32)
      visible_keys.each_with_index do |key, score_index|
        probability = exponentials[score_index] / denominator
        value_offset = (key * kv_heads + kv_head) * head_dim
        head_dim.times do |column|
          attended[column] += probability * v[value_offset + column]
        end
      end
      head_dim.times do |column|
        output[query_offset + column] = bf16(attended[column])
      end
    end

    private def self.silu_bf16(value : Float32) : Float32
      sigmoid = if value >= 0.0_f32
                  1.0_f32 / (1.0_f32 + Math.exp(-value.to_f64).to_f32)
                else
                  exponential = Math.exp(value.to_f64).to_f32
                  exponential / (1.0_f32 + exponential)
                end
      bf16(value * sigmoid)
    end

    private def self.residual_add(residual : Array(Float32), branch : Array(Float32)) : Array(Float32)
      residual.zip(branch).map { |left, right| bf16(left + right) }
    end
  end
end
