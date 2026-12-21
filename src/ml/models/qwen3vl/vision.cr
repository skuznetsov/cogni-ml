require "./vision_weights"

module ML::GGUF
  struct Qwen3VLVisionPixels
    getter width : Int32
    getter height : Int32
    getter grid_height : Int32
    getter grid_width : Int32
    getter patches : Array(Float32)
    getter spatial_positions : Array(Tuple(Int32, Int32))

    def initialize(@width, @height, @grid_height, @grid_width, @patches, @spatial_positions)
    end
  end

  struct Qwen3VLVisionOutput
    getter merged_features : Array(Float32)
    getter deepstack_features : Array(Array(Float32))
    getter grid_height : Int32
    getter grid_width : Int32

    def initialize(@merged_features, @deepstack_features, @grid_height, @grid_width)
    end
  end

  # CPU implementation of the pinned Qwen3-VL image path for inputs whose
  # geometry already satisfies the processor's resize constraints.
  module Qwen3VLVision
    {% if flag?(:darwin) %}
      @[Link(framework: "Accelerate")]
      lib LibQwen3VLVisionAccelerate
        fun cblas_sgemm(layout : Int32, trans_a : Int32, trans_b : Int32,
                        m : Int32, n : Int32, k : Int32,
                        alpha : Float32, a : Float32*, lda : Int32,
                        b : Float32*, ldb : Int32,
                        beta : Float32, c : Float32*, ldc : Int32) : Void
      end
    {% end %}

    PATCH_SIZE        =             16
    MERGE_SIZE        =              2
    TEMPORAL_SIZE     =              2
    MIN_PIXELS        =     65_536_i64
    MAX_PIXELS        = 16_777_216_i64
    MAX_IMAGE_SLOTS   =      1_023_i64
    HIDDEN_SIZE       = Qwen3VLVisionWeights::HIDDEN_SIZE
    INTERMEDIATE_SIZE = Qwen3VLVisionWeights::INTERMEDIATE_SIZE
    NUM_HEADS         = Qwen3VLVisionWeights::NUM_HEADS
    HEAD_DIM          = Qwen3VLVisionWeights::HEAD_DIM
    MERGED_SIZE       = Qwen3VLVisionWeights::MERGED_SIZE
    OUTPUT_SIZE       = Qwen3VLVisionWeights::OUTPUT_SIZE
    ROPE_THETA        = 10_000.0_f32
    LAYER_NORM_EPS    =     1e-6_f32

    # Validate the pinned processor geometry without constructing the large
    # normalized patch and spatial-position arrays used by actual inference.
    def self.grid_for_geometry(width : Int32, height : Int32, *, max_image_slots : Int64 = MAX_IMAGE_SLOTS) : Tuple(Int32, Int32, Int32)
      raise ArgumentError.new("image dimensions must be positive") unless width > 0 && height > 0
      pixel_count = width.to_i64 * height.to_i64
      unless width.divisible_by?(32) && height.divisible_by?(32) &&
             MIN_PIXELS <= pixel_count <= MAX_PIXELS
        raise ArgumentError.new("Qwen3-VL edit input must be 32-aligned and between #{MIN_PIXELS} and #{MAX_PIXELS} pixels")
      end
      grid_height = height // PATCH_SIZE
      grid_width = width // PATCH_SIZE
      image_slots = grid_height.to_i64 * grid_width // (MERGE_SIZE * MERGE_SIZE)
      if image_slots > max_image_slots
        raise ArgumentError.new("image exceeds the native encoder row limit")
      end
      {grid_height, grid_width, image_slots.to_i32}
    end

    def self.prepare_rgba(rgba : Bytes, width : Int32, height : Int32, *, max_image_slots : Int64 = MAX_IMAGE_SLOTS) : Qwen3VLVisionPixels
      expected_bytes = width.to_i64 * height.to_i64 * 4_i64
      unless expected_bytes == rgba.size.to_i64
        raise ArgumentError.new("RGBA byte length does not match image dimensions")
      end
      grid_height, grid_width, image_slots = grid_for_geometry(width, height, max_image_slots: max_image_slots)
      rgb = composite_over_white(rgba, width, height)
      patch_count = grid_height.to_i64 * grid_width.to_i64

      patches = Array(Float32).new((patch_count * Qwen3VLVisionWeights::PATCH_INPUT_SIZE).to_i, 0.0_f32)
      positions = Array(Tuple(Int32, Int32)).new(patch_count.to_i)
      patch_index = 0
      (0...grid_height).step(MERGE_SIZE) do |block_y|
        (0...grid_width).step(MERGE_SIZE) do |block_x|
          MERGE_SIZE.times do |inner_y|
            MERGE_SIZE.times do |inner_x|
              patch_y = block_y + inner_y
              patch_x = block_x + inner_x
              positions << {patch_y.to_i32, patch_x.to_i32}
              channel_index = 0
              3.times do |channel|
                TEMPORAL_SIZE.times do
                  PATCH_SIZE.times do |local_y|
                    source_y = patch_y * PATCH_SIZE + local_y
                    PATCH_SIZE.times do |local_x|
                      source_x = patch_x * PATCH_SIZE + local_x
                      byte_index = (source_y * width + source_x) * 3 + channel
                      pixel = rgb[byte_index].to_f32
                      patches[patch_index * Qwen3VLVisionWeights::PATCH_INPUT_SIZE + channel_index] =
                        (pixel - 127.5_f32) / 127.5_f32
                      channel_index += 1
                    end
                  end
                end
              end
              patch_index += 1
            end
          end
        end
      end

      unless patch_index == patch_count
        raise "Qwen3-VL patch order produced #{patch_index} patches, expected #{patch_count}"
      end
      Qwen3VLVisionPixels.new(width, height, grid_height, grid_width, patches, positions)
    end

    def self.encode(rgba : Bytes, width : Int32, height : Int32,
                    weights : Qwen3VLVisionWeights,
                    *, progress : Bool = false) : Qwen3VLVisionOutput
      encode(prepare_rgba(rgba, width, height), weights, progress: progress)
    end

    def self.encode(pixels : Qwen3VLVisionPixels,
                    weights : Qwen3VLVisionWeights,
                    *, progress : Bool = false) : Qwen3VLVisionOutput
      tokens = pixels.grid_height * pixels.grid_width
      hidden = patch_embed(pixels, weights)
      learned_positions = weights.position_embeddings
      position_embeddings = interpolate_position_embeddings(
        learned_positions, pixels.spatial_positions, pixels.grid_height, pixels.grid_width,
      )
      hidden.size.times do |index|
        hidden[index] = bf16(hidden[index] + position_embeddings[index])
      end
      rope = vision_rope_embeddings(pixels.spatial_positions)
      deepstack = [] of Array(Float32)

      Qwen3VLVisionWeights::NUM_LAYERS.times do |layer|
        layer_started = Time.instant
        block = weights.block_weights(layer.to_i32)
        hidden = forward_vision_block(hidden, tokens, block, rope)
        if layer.in?(Qwen3VLVisionWeights::DEEPSTACK_LAYERS)
          merger_index = (Qwen3VLVisionWeights::DEEPSTACK_LAYERS.index(layer) || raise "missing DeepStack layer") + 1
          deepstack << merge_visual_features(hidden, tokens, weights.merger_weights(merger_index.to_i32), postshuffle_norm: true)
        end
        if progress
          elapsed_ms = (Time.instant - layer_started).total_milliseconds.round(3)
          puts "vision_layer index=#{layer} elapsed_ms=#{elapsed_ms} patches=#{tokens}"
        end
        GC.collect if layer % 3 == 2
      end

      merged = merge_visual_features(hidden, tokens, weights.merger_weights(0), postshuffle_norm: false)
      unless merged.size == tokens // (MERGE_SIZE * MERGE_SIZE) * OUTPUT_SIZE &&
             deepstack.size == Qwen3VLVisionWeights::DEEPSTACK_LAYERS.size
        raise "Qwen3-VL vision output shape mismatch"
      end
      raise "Qwen3-VL vision produced non-finite features" unless merged.all?(&.finite?) && deepstack.all? { |features| features.all?(&.finite?) }
      Qwen3VLVisionOutput.new(merged, deepstack, pixels.grid_height, pixels.grid_width)
    end

    private def self.composite_over_white(rgba : Bytes, width : Int32, height : Int32) : Bytes
      output = Bytes.new(width * height * 3)
      (width * height).times do |pixel|
        source_offset = pixel * 4
        output_offset = pixel * 3
        alpha = rgba[source_offset + 3].to_i32
        inverse = 255 - alpha
        3.times do |channel|
          source = rgba[source_offset + channel].to_i32
          output[output_offset + channel] = ((source * alpha + 255 * inverse + 127) // 255).to_u8
        end
      end
      output
    end

    private def self.patch_embed(pixels : Qwen3VLVisionPixels,
                                 weights : Qwen3VLVisionWeights) : Array(Float32)
      patch = weights.patch_embed_weights
      bf16_patches = Array(Float32).new(pixels.patches.size) { |index| bf16(pixels.patches[index]) }
      linear(bf16_patches, pixels.grid_height * pixels.grid_width,
        Qwen3VLVisionWeights::PATCH_INPUT_SIZE, HIDDEN_SIZE,
        patch[:weight], patch[:bias])
    end

    def self.interpolate_position_embeddings(table : Array(Float32),
                                             positions : Array(Tuple(Int32, Int32)),
                                             grid_height : Int32, grid_width : Int32, *, round_bf16 : Bool = true) : Array(Float32)
      raise ArgumentError.new("expected a 48x48 vision position table") unless table.size == 48 * 48 * HIDDEN_SIZE
      output = Array(Float32).new(positions.size * HIDDEN_SIZE, 0.0_f32)
      positions.each_with_index do |(row, column), token|
        # The processor emits patch rows in block-major order. The coordinates
        # themselves still interpolate on the full raster grid.
        y = grid_height == 1 ? 0.0_f64 : row.to_f64 * 47.0_f64 / (grid_height - 1).to_f64
        x = grid_width == 1 ? 0.0_f64 : column.to_f64 * 47.0_f64 / (grid_width - 1).to_f64
        y0 = y.floor.to_i32
        x0 = x.floor.to_i32
        y1 = Math.min(y0 + 1, 47)
        x1 = Math.min(x0 + 1, 47)
        y_weight = (y - y0).to_f32
        x_weight = (x - x0).to_f32
        weights = {
          (1.0_f32 - y_weight) * (1.0_f32 - x_weight),
          (1.0_f32 - y_weight) * x_weight,
          y_weight * (1.0_f32 - x_weight),
          y_weight * x_weight,
        }
        index00 = (y0 * 48 + x0) * HIDDEN_SIZE
        index01 = (y0 * 48 + x1) * HIDDEN_SIZE
        index10 = (y1 * 48 + x0) * HIDDEN_SIZE
        index11 = (y1 * 48 + x1) * HIDDEN_SIZE
        offset = token * HIDDEN_SIZE
        HIDDEN_SIZE.times do |channel|
          value = table[index00 + channel] * weights[0]
          value += table[index01 + channel] * weights[1]
          value += table[index10 + channel] * weights[2]
          value += table[index11 + channel] * weights[3]
          output[offset + channel] = round_bf16 ? bf16(value) : value
        end
      end
      output
    end

    def self.vision_rope_embeddings(positions : Array(Tuple(Int32, Int32))) : Tuple(Array(Float32), Array(Float32))
      cos = Array(Float32).new(positions.size * HEAD_DIM, 0.0_f32)
      sin = Array(Float32).new(positions.size * HEAD_DIM, 0.0_f32)
      positions.each_with_index do |(height, width), token|
        36.times do |pair|
          axis_position, frequency_index = pair < 18 ? {height, pair} : {width, pair - 18}
          exponent = (2 * frequency_index).to_f32 / 36.0_f32
          inverse_frequency = 1.0_f32 / (ROPE_THETA ** exponent)
          angle = (axis_position.to_f32 * inverse_frequency).to_f32
          cosine = Math.cos(angle.to_f64).to_f32
          sine = Math.sin(angle.to_f64).to_f32
          index = token * HEAD_DIM + pair
          cos[index] = cosine
          cos[index + 36] = cosine
          sin[index] = sine
          sin[index + 36] = sine
        end
      end
      {cos, sin}
    end

    private def self.forward_vision_block(hidden : Array(Float32), tokens : Int32,
                                          weights : Qwen3VLVisionBlockWeights,
                                          rope : Tuple(Array(Float32), Array(Float32))) : Array(Float32)
      normalized = layer_norm(hidden, tokens, HIDDEN_SIZE,
        weights.norm1_weight, weights.norm1_bias)
      qkv = linear(normalized, tokens, HIDDEN_SIZE, 3 * HIDDEN_SIZE,
        weights.qkv_weight, weights.qkv_bias)
      attended = vision_attention(qkv, tokens, rope)
      attended = linear(attended, tokens, HIDDEN_SIZE, HIDDEN_SIZE,
        weights.proj_weight, weights.proj_bias)
      hidden.size.times { |index| hidden[index] = bf16(hidden[index] + attended[index]) }

      normalized = layer_norm(hidden, tokens, HIDDEN_SIZE,
        weights.norm2_weight, weights.norm2_bias)
      activated = linear(normalized, tokens, HIDDEN_SIZE, INTERMEDIATE_SIZE,
        weights.fc1_weight, weights.fc1_bias)
      activated.size.times do |index|
        value = activated[index]
        cubic = (value * value * value).to_f32
        inner = (0.7978845608028654_f32 * (value + 0.044715_f32 * cubic)).to_f32
        activated[index] = bf16(0.5_f32 * value * (1.0_f32 + Math.tanh(inner.to_f64).to_f32))
      end
      mlp = linear(activated, tokens, INTERMEDIATE_SIZE, HIDDEN_SIZE,
        weights.fc2_weight, weights.fc2_bias)
      hidden.size.times { |index| hidden[index] = bf16(hidden[index] + mlp[index]) }
      hidden
    end

    private def self.vision_attention(qkv : Array(Float32), tokens : Int32,
                                      rope : Tuple(Array(Float32), Array(Float32))) : Array(Float32)
      cos, sin = rope
      q = Array(Float32).new(tokens * HIDDEN_SIZE, 0.0_f32)
      k = Array(Float32).new(tokens * HIDDEN_SIZE, 0.0_f32)
      v = Array(Float32).new(tokens * HIDDEN_SIZE, 0.0_f32)
      # QKV is laid out [token, q/k/v, head, channel].
      tokens.times do |token|
        NUM_HEADS.times do |head|
          source_base = token * (3 * HIDDEN_SIZE) + head * HEAD_DIM
          target_base = token * HIDDEN_SIZE + head * HEAD_DIM
          HEAD_DIM.times do |channel|
            q[target_base + channel] = qkv[source_base + channel]
            k[target_base + channel] = qkv[source_base + HIDDEN_SIZE + channel]
            v[target_base + channel] = qkv[source_base + 2 * HIDDEN_SIZE + channel]
          end
        end
      end

      tokens.times do |token|
        NUM_HEADS.times do |head|
          base = token * HIDDEN_SIZE + head * HEAD_DIM
          rope_base = token * HEAD_DIM
          36.times do |pair|
            first_q = q[base + pair]
            second_q = q[base + pair + 36]
            first_k = k[base + pair]
            second_k = k[base + pair + 36]
            cosine = cos[rope_base + pair]
            sine = sin[rope_base + pair]
            q[base + pair] = bf16(first_q * cosine - second_q * sine)
            q[base + pair + 36] = bf16(second_q * cosine + first_q * sine)
            k[base + pair] = bf16(first_k * cosine - second_k * sine)
            k[base + pair + 36] = bf16(second_k * cosine + first_k * sine)
          end
        end
      end
      output = Array(Float32).new(tokens * HIDDEN_SIZE, 0.0_f32)
      scale = 1.0_f32 / Math.sqrt(HEAD_DIM.to_f64).to_f32
      NUM_HEADS.times do |head|
        head_offset = head * HEAD_DIM
        q_head = Array(Float32).new(tokens * HEAD_DIM) { |index| q[(index // HEAD_DIM) * HIDDEN_SIZE + head_offset + (index % HEAD_DIM)] }
        k_head = Array(Float32).new(tokens * HEAD_DIM) { |index| k[(index // HEAD_DIM) * HIDDEN_SIZE + head_offset + (index % HEAD_DIM)] }
        v_head = Array(Float32).new(tokens * HEAD_DIM) { |index| v[(index // HEAD_DIM) * HIDDEN_SIZE + head_offset + (index % HEAD_DIM)] }
        scores = matrix_multiply_attention(q_head, k_head, tokens, scale)
        softmax_rows!(scores, tokens)
        attended = matrix_multiply_values(scores, v_head, tokens)
        tokens.times do |token|
          HEAD_DIM.times do |channel|
            output[token * HIDDEN_SIZE + head_offset + channel] = bf16(attended[token * HEAD_DIM + channel])
          end
        end
      end
      output
    end

    private def self.matrix_multiply_attention(q : Array(Float32), k : Array(Float32), tokens : Int32,
                                               scale : Float32) : Array(Float32)
      scores = Array(Float32).new(tokens * tokens, 0.0_f32)
      {% if flag?(:darwin) %}
        LibQwen3VLVisionAccelerate.cblas_sgemm(
          101_i32, 111_i32, 112_i32,
          tokens, tokens, HEAD_DIM,
          scale, q.to_unsafe, HEAD_DIM,
          k.to_unsafe, HEAD_DIM,
          0.0_f32, scores.to_unsafe, tokens,
        )
      {% else %}
        raise ArgumentError.new("Qwen3-VL vision requires macOS Accelerate")
      {% end %}
      scores
    end

    private def self.matrix_multiply_values(probabilities : Array(Float32), values : Array(Float32),
                                            tokens : Int32) : Array(Float32)
      output = Array(Float32).new(tokens * HEAD_DIM, 0.0_f32)
      {% if flag?(:darwin) %}
        LibQwen3VLVisionAccelerate.cblas_sgemm(
          101_i32, 111_i32, 111_i32,
          tokens, HEAD_DIM, tokens,
          1.0_f32, probabilities.to_unsafe, tokens,
          values.to_unsafe, HEAD_DIM,
          0.0_f32, output.to_unsafe, HEAD_DIM,
        )
      {% else %}
        raise ArgumentError.new("Qwen3-VL vision requires macOS Accelerate")
      {% end %}
      output
    end

    private def self.softmax_rows!(scores : Array(Float32), rows : Int32) : Nil
      rows.times do |row|
        offset = row * rows
        maximum = -Float32::INFINITY
        rows.times { |column| maximum = scores[offset + column] if scores[offset + column] > maximum }
        denominator = 0.0_f32
        rows.times do |column|
          value = Math.exp((scores[offset + column] - maximum).to_f64).to_f32
          scores[offset + column] = value
          denominator += value
        end
        inverse = 1.0_f32 / denominator
        rows.times { |column| scores[offset + column] *= inverse }
      end
      nil
    end

    private def self.merge_visual_features(hidden : Array(Float32), tokens : Int32,
                                           weights : Qwen3VLVisionMergerWeights,
                                           *, postshuffle_norm : Bool) : Array(Float32)
      output_tokens = tokens // (MERGE_SIZE * MERGE_SIZE)
      if postshuffle_norm
        merged = merge_spatial_tokens(hidden, output_tokens)
        normalized = layer_norm(merged, output_tokens, MERGED_SIZE, weights.norm_weight, weights.norm_bias)
        fc1 = linear(normalized, output_tokens, MERGED_SIZE, MERGED_SIZE, weights.fc1_weight, weights.fc1_bias)
        fc1.size.times { |index| fc1[index] = bf16(0.5_f32 * fc1[index] * (1.0_f32 + Math.erf(fc1[index].to_f64 / Math.sqrt(2.0_f64)).to_f32)) }
        linear(fc1, output_tokens, MERGED_SIZE, OUTPUT_SIZE, weights.fc2_weight, weights.fc2_bias)
      else
        normalized = layer_norm(hidden, tokens, HIDDEN_SIZE, weights.norm_weight, weights.norm_bias)
        merged = merge_spatial_tokens(normalized, output_tokens)
        fc1 = linear(merged, output_tokens, MERGED_SIZE, MERGED_SIZE, weights.fc1_weight, weights.fc1_bias)
        fc1.size.times { |index| fc1[index] = bf16(0.5_f32 * fc1[index] * (1.0_f32 + Math.erf(fc1[index].to_f64 / Math.sqrt(2.0_f64)).to_f32)) }
        linear(fc1, output_tokens, MERGED_SIZE, OUTPUT_SIZE, weights.fc2_weight, weights.fc2_bias)
      end
    end

    private def self.merge_spatial_tokens(hidden : Array(Float32), output_tokens : Int32) : Array(Float32)
      output = Array(Float32).new(output_tokens * MERGED_SIZE, 0.0_f32)
      output_tokens.times do |merged_token|
        token_offset = merged_token * MERGED_SIZE
        4.times do |local_token|
          source_offset = (merged_token * 4 + local_token) * HIDDEN_SIZE
          destination_offset = token_offset + local_token * HIDDEN_SIZE
          HIDDEN_SIZE.times do |channel|
            output[destination_offset + channel] = hidden[source_offset + channel]
          end
        end
      end
      output
    end

    private def self.layer_norm(input : Array(Float32), rows : Int32, dim : Int32,
                                weight : Array(Float32), bias : Array(Float32)) : Array(Float32)
      unless input.size == rows * dim && weight.size == dim && bias.size == dim
        raise ArgumentError.new("Qwen3-VL LayerNorm input or affine shape mismatch")
      end
      output = Array(Float32).new(input.size, 0.0_f32)
      rows.times do |row|
        offset = row * dim
        mean = 0.0_f64
        dim.times { |column| mean += input[offset + column].to_f64 }
        mean /= dim.to_f64
        variance = 0.0_f64
        dim.times do |column|
          centered = input[offset + column].to_f64 - mean
          variance += centered * centered
        end
        inverse = 1.0_f64 / Math.sqrt(variance / dim.to_f64 + LAYER_NORM_EPS.to_f64)
        dim.times do |column|
          normalized = ((input[offset + column].to_f64 - mean) * inverse).to_f32
          value = (normalized * bf16(weight[column]) + bf16(bias[column])).to_f32
          output[offset + column] = bf16(value)
        end
      end
      output
    end

    private def self.linear(input : Array(Float32), rows : Int32, input_dim : Int32,
                            output_dim : Int32, weight : Array(Float32), bias : Array(Float32)) : Array(Float32)
      unless input.size == rows * input_dim && weight.size == output_dim * input_dim && bias.size == output_dim
        raise ArgumentError.new("Qwen3-VL linear input or weight shape mismatch")
      end
      {% if flag?(:darwin) %}
        output = Array(Float32).new(rows * output_dim, 0.0_f32)
        LibQwen3VLVisionAccelerate.cblas_sgemm(
          101_i32, 111_i32, 112_i32,
          rows, output_dim, input_dim,
          1.0_f32, input.to_unsafe, input_dim,
          weight.to_unsafe, input_dim,
          0.0_f32, output.to_unsafe, output_dim,
        )
        output.size.times do |index|
          output[index] = bf16(output[index] + bf16(bias[index % output_dim]))
        end
        output
      {% else %}
        raise ArgumentError.new("Qwen3-VL vision requires macOS Accelerate")
      {% end %}
    end

    private def self.bf16(value : Float32) : Float32
      bits = value.unsafe_as(UInt32)
      exponent = bits & 0x7f800000_u32
      return (bits & 0xffff0000_u32).unsafe_as(Float32) if exponent == 0x7f800000_u32
      rounded = bits + 0x7fff_u32 + ((bits >> 16) & 1_u32)
      (rounded & 0xffff0000_u32).unsafe_as(Float32)
    end
  end
end
