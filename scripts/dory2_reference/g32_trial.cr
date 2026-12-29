# Standalone FFN-up diagnostic. The runtime never imports these hooks.
require "../../src/ml/models/dory2/metal/queued"
require "../../src/ml/metal/process_lease"
require "./activation_quant"
require "./g32_split"
require "./g32_compact"
require "./g32_direct"
require "./g32_dense"
require "./g32_prime"
require "./g32_stripe"
require "./g32_six_mask"
require "./g32_six_lag"
require "./g32_six_direct"
require "./g32_transition"
require "./g32_palette"
require "./g32_sources"
require "digest/sha256"
require "json"
require "set"

{% if flag?(:dory2_adaptive_head) && !flag?(:dory2_head_q4_trial) %}
  {% raise "Adaptive head requires -Ddory2_head_q4_trial" %}
{% end %}
{% if flag?(:dory2_adaptive_head) && !flag?(:dory2_packed_q6) %}
  {% raise "Adaptive head requires -Ddory2_packed_q6" %}
{% end %}

module Dory2Reference::G32
  MATRIX_BYTES       = 12288 * Split::SOURCE_ROW
  SPLIT_BYTES        = 12288 * Split::ROW_BYTES
  COMPACT_BYTES      = 12288 * Compact::ROW_BYTES
  SIX_SLIM_BYTES     = COMPACT_BYTES
  SIX_SLIM_ENABLED   = {{ flag?(:dory2_six_slim) }}
  SIX_MASK_ENABLED   = {{ flag?(:dory2_six_mask) }}
  SIX_FOLD_ENABLED   = {{ flag?(:dory2_six_fold) }}
  SIX_LAG_ENABLED    = {{ flag?(:dory2_six_lag) }}
  SIX_DIRECT_ENABLED = {{ flag?(:dory2_six_direct) }}
  DIRECT_BYTES       = 12288 * Direct::ROW_BYTES
  STRIPE_BYTES       = 12288 * Stripe::ROW_BYTES
  TRANSITION_BYTES   = 12288 * Transition::ROW_BYTES
  SIX_BYTES          = if SIX_LAG_ENABLED
                         12288 * SixLag::ROW_BYTES
                       elsif SIX_DIRECT_ENABLED
                         12288 * SixDirect::ROW_BYTES
                       elsif SIX_MASK_ENABLED
                         12288 * SixMask::ROW_BYTES
                       elsif SIX_FOLD_ENABLED
                         TRANSITION_BYTES
                       elsif SIX_SLIM_ENABLED
                         SIX_SLIM_BYTES
                       else
                         STRIPE_BYTES
                       end
  PALETTE_BYTES = Palette::TABLE_BYTES + 12288 * Palette::ROW_BYTES
  PRIME_BYTES   = 12288 * Prime::STORAGE_PER_ROW
  TRIAL_MODES   = %w(linear mixed split compact five table u16 paired wide direct stream shift mantissa dense routes fold prime stripe six transition palette linear_all mixed_all split_all compact_all five_all table_all u16_all paired_all wide_all direct_all stream_all shift_all mantissa_all dense_all routes_all fold_all prime_all stripe_all six_all transition_all palette_all)

  # Diagnostic sessions append one quantized prompt with the default
  # chunk size, then issue single-row steps. Session#append can skip an
  # intermediate terminal MLP or keep only the last aligned output tile.
  def self.skipped_terminal_rows(n : Int32, prompt_rows : Int32) : Int32
    unless 1 <= prompt_rows <= n <= 512 && ML::Dory2::Metal::Session::MAX_CHUNK >= 512
      raise ArgumentError.new("Invalid G32 visit inputs")
    end
    return prompt_rows - 64 if prompt_rows >= 128 && prompt_rows % 64 == 0
    chunk = ML::Dory2::Metal::Session::REFERENCE_CHUNK
    prompt_rows > chunk ? prompt_rows - prompt_rows % chunk : 0
  end

  # A tagged block carries eight independently indexed groups. Untagged
  # blocks retain the original Q4_K representation.
  module Header
    def self.scale_min(raw : Bytes, start : Int32, g : Int32)
      if g < 4
        {raw[start + 4 + g] & 63, raw[start + 8 + g] & 63}
      else
        {(raw[start + 8 + g] & 15) | ((raw[start + g] >> 6) << 4),
         (raw[start + 8 + g] >> 4) | ((raw[start + 4 + g] >> 6) << 4)}
      end
    end

    def self.validate!(raw : Bytes) : Nil
      raise "Incomplete G32 block" unless raw.size % 144 == 0
      (raw.size // 144).times do |i|
        start = i * 144
        d = raw[start].to_u16 | (raw[start + 1].to_u16 << 8)
        dm = raw[start + 2].to_u16 | (raw[start + 3].to_u16 << 8)
        raise "Nonfinite G32 header" if (d & 0x7c00) == 0x7c00 || (dm & 0x7c00) == 0x7c00
        next if (d & 0x8000) == 0
        raise "Zero tagged G32 scale" if (d & 0x7fff) == 0
        gaussian = false
        8.times do |g|
          sc, mn = scale_min(raw, start, g)
          if sc < 8
            raise "Zero G32 dictionary index" if sc == 0 && mn == 0
            gaussian = true
          end
        end
        raise "Tagged G32 block without Gaussian group" unless gaussian
      end
    end
  end

  class Manifest
    getter base : String
    getter model : String
    getter selection_digest : String
    getter visits = [] of Tuple(Int32, Int32)
    getter digests = {} of Int32 => String
    getter selected = Set(Int32).new

    def self.hash!(value : JSON::Any) : String
      text = value.as_s
      raise "Invalid G32 SHA-256" unless /\A[0-9a-f]{64}\z/.matches?(text)
      text
    end

    def initialize(path : String)
      raw = File.read(File.join(path, "selection.json"))
      @selection_digest = Digest::SHA256.hexdigest(raw)
      data = JSON.parse(raw)
      layout = data["layout"]
      @base = self.class.hash!(layout["base"])
      @model = self.class.hash!(layout["model"])
      layout["visits"].as_a.each do |visit|
        pair = visit.as_a
        raise "Invalid G32 visit" unless pair.size == 2
        @visits << {pair[0].as_i.to_i32, pair[1].as_i.to_i32}
      end
      flags = Set(Int32).new
      data["layers"].as_a.each do |layer|
        id = layer["physical"].as_i.to_i32
        raise "Duplicate G32 layer #{id}" if @digests.has_key?(id)
        @digests[id] = self.class.hash!(layer["digest"])
        flags << id if layer["selected"].as_bool
      end
      data["selected"].as_a.each do |value|
        id = value.as_i.to_i32
        raise "Duplicate G32 selection #{id}" unless @selected.add?(id)
      end
      raise "Inconsistent G32 selection" unless @selected == flags && @selected.all? { |id| @digests.has_key?(id) }
      raise "Incomplete G32 manifest" unless @digests.size == 23
    end
  end
end

module ML::Dory2::Metal
  class Weights
    @g32_views = {} of String => View
    @g32_counts = {} of String => Int64
    @g32_installed = false
    @g32_attempted = false
    getter? g32_five = false
    getter? g32_table = false
    getter? g32_u16 = false
    getter? g32_paired = false
    getter? g32_wide = false
    getter? g32_direct = false
    getter? g32_stream = false
    getter? g32_shift = false
    getter? g32_mantissa = false
    getter? g32_dense = false
    getter? g32_routes = false
    getter? g32_fold = false
    getter? g32_prime = false
    getter? g32_stripe = false
    getter? g32_six = false
    getter? g32_transition = false
    getter? g32_palette = false

    def install_trial(dir : String, mode : String) : Nil
      raise "Invalid G32 mode" unless Dory2Reference::G32::TRIAL_MODES.includes?(mode)
      raise "G32 requires an unused Q4 owner" unless @inspector.quantized? && @sessions == 0 &&
                                                     !@base.null? && !@g32_attempted
      @g32_attempted = true
      manifest = Dory2Reference::G32::Manifest.new(dir)
      layers = @inspector.config.layout(2, CacheMode::PerLoop).layers.select(&.kind.mlp?)
      visits = layers.map { |layer| {layer.physical, layer.logical} }
      ids = layers.map(&.physical).uniq.sort
      raise "G32 layout mismatch" unless visits == manifest.visits && ids == manifest.digests.keys.sort && ids.size == 23
      hash = Digest::SHA256.new
      size = @inspector.gguf.file_info.size
      offset = 0_i64
      while offset < size
        length = Math.min(size - offset, 1_i64 << 26).to_i32
        hash.update(Bytes.new(@base + offset, length))
        offset += length
      end
      raise "G32 GGUF mismatch" unless hash.final.hexstring == manifest.base
      all = mode.ends_with?("_all")
      raise "No selected G32 matrices" unless all || !manifest.selected.empty?
      mixed = mode.starts_with?("mixed")
      routes = mode.starts_with?("routes")
      fold = mode.starts_with?("fold")
      prime = mode.starts_with?("prime")
      six = mode.starts_with?("six")
      six_slim = six && Dory2Reference::G32::SIX_SLIM_ENABLED
      six_mask = six && Dory2Reference::G32::SIX_MASK_ENABLED
      six_fold = six && Dory2Reference::G32::SIX_FOLD_ENABLED
      six_lag = six && Dory2Reference::G32::SIX_LAG_ENABLED
      six_direct = six && Dory2Reference::G32::SIX_DIRECT_ENABLED
      transition = mode.starts_with?("transition")
      stripe = six || mode.starts_with?("stripe")
      palette = mode.starts_with?("palette")
      dense = routes || fold || mode.starts_with?("dense")
      direct = mode.starts_with?("direct")
      wide = mode.starts_with?("wide")
      stream = mode.starts_with?("stream")
      shift = mode.starts_with?("shift")
      mantissa = mode.starts_with?("mantissa")
      split = mantissa || shift || stream || wide || mode.starts_with?("split")
      five = mode.starts_with?("five")
      table = mode.starts_with?("table")
      u16 = mode.starts_with?("u16")
      paired = mode.starts_with?("paired")
      compact = paired || u16 || table || five || mode.starts_with?("compact")
      size = Dory2Reference::G32::MATRIX_BYTES
      scratch = Bytes.new(size)
      views = {} of String => View
      counts = {} of String => Int64
      ids.each do |id|
        name = "blk.#{id}.ffn_up.weight"
        tensor = @inspector.tensor(name)
        view = self[name]
        raise "Invalid G32 target #{name}" unless tensor.type.q4_k? && tensor.dims == [3072_i64, 12288_i64] &&
                                                  view.size == size && view.offset % 16 == 0
        use = all || manifest.selected.includes?(id)
        payload = scratch
        replacement = nil.as(View?)
        if use && mixed
          buffer = ML::MetalBuffer.new(size.to_i64)
          @windows << buffer
          payload = Bytes.new(buffer.contents.as(UInt8*), size)
          replacement = View.new(buffer)
        end
        File.open(File.join(dir, "#{id}.g32"), "rb") do |file|
          raise "Invalid G32 payload size #{id}" unless file.size == size
          file.read_fully(payload)
        end
        raise "G32 payload digest mismatch #{id}" unless Digest::SHA256.hexdigest(payload) == manifest.digests[id]
        Dory2Reference::G32::Header.validate!(payload)
        # Native blocks and the native groups inside tagged blocks must
        # come from this exact GGUF tensor. Both half scales remain native.
        original = Bytes.new(@base + @inspector.gguf.data_offset + tensor.offset.to_i64, size)
        (size // 144).times do |block|
          pos = block * 144
          if (payload[pos + 1] & 0x80) == 0
            raise "G32 native block mismatch #{id}:#{block}" unless payload[pos, 144] == original[pos, 144]
          else
            unless payload[pos] == original[pos] && (payload[pos + 1] & 0x7f) == original[pos + 1] &&
                   payload[pos + 2, 2] == original[pos + 2, 2]
              raise "G32 block scale mismatch #{id}:#{block}"
            end
            raise "Zero tagged source scale #{id}:#{block}" if (original[pos] == 0 && (original[pos + 1] & 0x7f) == 0)
            8.times do |group|
              native_sc, _ = Dory2Reference::G32::Header.scale_min(original, pos, group)
              raise "Ambiguous tagged source scale #{id}:#{block}:#{group}" if native_sc < 8
              sc, _ = Dory2Reference::G32::Header.scale_min(payload, pos, group)
              next if sc < 8
              unless Dory2Reference::G32::Header.scale_min(payload, pos, group) ==
                       Dory2Reference::G32::Header.scale_min(original, pos, group)
                raise "G32 native group scale mismatch #{id}:#{block}:#{group}"
              end
              mask = group.even? ? 0x0f : 0xf0
              32.times do |lane|
                j = pos + 16 + (group // 2) * 32 + lane
                raise "G32 native group code mismatch #{id}:#{block}:#{group}" unless (payload[j] & mask) == (original[j] & mask)
              end
            end
          end
        end
        if use && (split || compact || direct || dense || prime || stripe || transition || palette)
          # Repack only validated bytes. Reuse the input scratch for the next
          # matrix and keep just the repacked view in the Metal weight owner.
          packed_size = if six
                          Dory2Reference::G32::SIX_BYTES
                        elsif palette
                          Dory2Reference::G32::PALETTE_BYTES
                        elsif transition
                          Dory2Reference::G32::TRANSITION_BYTES
                        elsif stripe
                          Dory2Reference::G32::STRIPE_BYTES
                        elsif prime
                          Dory2Reference::G32::PRIME_BYTES
                        elsif dense
                          size
                        elsif direct
                          Dory2Reference::G32::DIRECT_BYTES
                        elsif compact
                          Dory2Reference::G32::COMPACT_BYTES
                        else
                          Dory2Reference::G32::SPLIT_BYTES
                        end
          buffer = ML::MetalBuffer.new(packed_size.to_i64)
          @windows << buffer
          packed = Bytes.new(buffer.contents.as(UInt8*), packed_size)
          if six_direct
            Dory2Reference::G32::SixDirect.pack!(payload, packed)
          elsif six_lag
            Dory2Reference::G32::SixLag.pack!(payload, packed)
          elsif six_mask
            Dory2Reference::G32::SixMask.pack!(payload, packed)
          elsif six_slim
            Dory2Reference::G32::Compact.pack!(payload, packed)
          elsif palette
            unless Dory2Reference::G32::Palette.pack?(payload, packed)
              # Discard this matrix's partial dictionary before falling back.
              STDERR.puts "G32 Palette dictionary overflow on #{name}, using Stripe"
              @windows.pop.release
              packed_size = Dory2Reference::G32::STRIPE_BYTES
              buffer = ML::MetalBuffer.new(packed_size.to_i64)
              @windows << buffer
              Dory2Reference::G32::Stripe.pack!(payload, Bytes.new(buffer.contents.as(UInt8*), packed_size))
            end
          elsif transition || six_fold
            Dory2Reference::G32::Transition.pack!(payload, packed)
          elsif stripe
            Dory2Reference::G32::Stripe.pack!(payload, packed)
          elsif prime
            Dory2Reference::G32::Prime.pack!(payload, packed)
          elsif dense
            Dory2Reference::G32::Dense.pack!(payload, packed)
          elsif direct
            Dory2Reference::G32::Direct.pack!(payload, packed)
          elsif compact
            Dory2Reference::G32::Compact.pack!(payload, packed)
          else
            Dory2Reference::G32::Split.pack!(payload, packed)
          end
          replacement = View.new(buffer)
        end
        if use
          views[name] = replacement || view
          counts[name] = 0_i64
        end
      end
      {% if flag?(:dory2_head_q4_trial) %}
        raise "Head trial requires Six" unless mode == "six"
        {% if flag?(:dory2_adaptive_head) %}
          install_head_adaptive!(manifest, ENV["DORY2_HEAD_ORDER"], ENV["DORY2_HEAD_Q4"], ENV["DORY2_HEAD_Q6_ROWS"].to_i)
        {% else %}
          install_head_q4!(manifest, ENV["DORY2_HEAD_Q4"], ENV["DORY2_HEAD_Q6_ROWS"].to_i)
        {% end %}
      {% end %}
      @g32_views = views
      @g32_counts = counts
      @g32_five = five
      @g32_table = table
      @g32_u16 = u16
      @g32_paired = paired
      @g32_wide = wide
      @g32_stream = stream
      @g32_shift = shift
      @g32_mantissa = mantissa
      @g32_dense = dense
      @g32_routes = routes
      @g32_fold = fold
      @g32_prime = prime
      @g32_stripe = stripe
      @g32_six = six
      @g32_transition = transition
      @g32_palette = palette
      @g32_direct = direct
      @g32_installed = true
    end

    def check_visits!(n : Int32, prompt_rows : Int32) : Nil
      return unless @g32_installed
      skipped = Dory2Reference::G32.skipped_terminal_rows(n, prompt_rows)
      layout = @inspector.config.layout(2, CacheMode::PerLoop)
      terminal = layout.layers.last
      terminal_name = if terminal.kind.mlp? && terminal.section.output?
                        "blk.#{terminal.physical}.ffn_up.weight"
                      end
      visits = layout.layers.select(&.kind.mlp?)
      @g32_counts.each do |name, count|
        expected = visits.count { |layer| "blk.#{layer.physical}.ffn_up.weight" == name } * n
        expected -= skipped if name == terminal_name
        raise "G32 visit count #{name}: #{count} vs #{expected}" unless count == expected
        @g32_counts[name] = 0_i64
      end
    end

    def g32?(name : String) : View?
      return unless @g32_installed
      @g32_views[name]?
    end

    def count_g32(name : String, rows : Int32) : Nil
      @g32_counts[name] += rows
    end

    # Count shared tensors once for storage and once per visit for a step.
    # View extents do not measure cache hits or DRAM transactions.
    def decode_payload(layout : ML::Dory2::Layout)
      wave_count = 0
      wave_bytes = 0_i64
      {% if flag?(:dory2_wave_up) || flag?(:dory2_wave_gdp) %}
        wave_count = @q4_wave.size
        wave_bytes = @q4_wave.values.sum(0_i64, &.size)
      {% end %}
      up = {} of String => Int64
      gdp = {} of String => Int64
      sparse_q6 = {} of String => Int64
      q6_visits = 0
      plane_visits = 0
      up_bytes = gdp_bytes = g32_bytes = 0_i64
      layout.layers.each do |layer|
        prefix = "blk.#{layer.physical}."
        if layer.kind.mlp?
          name = prefix + "ffn_up.weight"
          packed = g32?(name)
          # A cold report must not populate the decode cache.
          resident = packed
          {% if flag?(:dory2_direct_up) %}
            resident ||= @q4_direct[name]?
          {% end %}
          {% if flag?(:dory2_short_up) %}
            resident ||= @q4_short[name]?
          {% end %}
          bytes = (resident || self[name]).size
          up[name] = bytes
          up_bytes += bytes
          g32_bytes += bytes if packed
          down = prefix + "ffn_down.weight"
          if @inspector.tensor(down).type.q6_k? && (cache = sparse_down?(down))
            sparse_q6[down] = cache.size
            q6_visits += 1
          end
        elsif layer.kind.gdp?
          GDP_INPUTS.each do |key|
            name = prefix + key + ".weight"
            bytes = gdp_decode_weight(name, prepare: false).size
            {% if flag?(:dory2_gdp_plane) %}
              plane_visits += 1 if @packed_gdp_v.has_key?(name)
            {% end %}
            gdp[name] = bytes
            gdp_bytes += bytes
          end
        end
      end
      payload = {ffn_up: up.values.sum, ffn_up_per_step: up_bytes, g32: @g32_views.values.sum(&.size),
                 g32_per_step: g32_bytes, gdp_input: gdp.values.sum, gdp_input_per_step: gdp_bytes,
                 wave_matrices: wave_count, wave_storage: wave_bytes,
                 sparse_q6: sparse_q6.values.sum, sparse_q6_matrices: sparse_q6.size, sparse_q6_visits: q6_visits}
      {% if flag?(:dory2_direct_up) || flag?(:dory2_direct_gdp) %}
        payload = payload.merge(direct_matrices: @q4_direct.size, direct_storage: @q4_direct.values.sum(0_i64, &.size))
      {% end %}
      {% if flag?(:dory2_short_up) || flag?(:dory2_short_gdp) %}
        payload = payload.merge(short_matrices: @q4_short.size, short_storage: @q4_short.values.sum(0_i64, &.size))
      {% end %}
      {% if flag?(:dory2_zip_up) || flag?(:dory2_zip_gdp) %}
        payload = payload.merge(zip_matrices: @q4_zip.size, zip_storage: @q4_zip.values.sum(0_i64, &.size))
      {% end %}
      {% if flag?(:dory2_head_q4_trial) %}
        {% if flag?(:dory2_adaptive_head) %}
          if trial = @head_adaptive
            payload = payload.merge(head_q6_rows: trial.prefix, head_q4_rows: trial.suffix,
              head_q4_sha256: trial.q4_digest, head_order_sha256: trial.order_digest,
              head_selection_sha256: trial.selection_digest, head_bytes_per_step: trial.bytes)
          end
        {% else %}
          if trial = @head_q4
            payload = payload.merge(head_q6_rows: trial.prefix, head_q4_sha256: trial.digest, head_bytes_per_step: trial.bytes)
          end
        {% end %}
      {% end %}
      {% if flag?(:dory2_gdp_plane) %}
        payload.merge(gdp_plane_matrices: @packed_gdp_v.size, gdp_plane_storage: @packed_gdp_v.values.sum(&.size),
          gdp_plane_visits: plane_visits)
      {% else %}
        payload
      {% end %}
    end
  end

  struct Ops
    private alias G32Sources = Dory2Reference::G32::Sources

    def ffn_up(name : String, input : Rows, output : Rows) : Nil
      weight = @weights.g32?(name)
      return previous_def unless weight
      unless input.count == output.count && input.width == 3072 && input.stride == 3072 &&
             output.width == 12288 && output.stride == 12288 &&
             input.storage.buffer != output.storage.buffer &&
             weight.buffer != input.storage.buffer && weight.buffer != output.storage.buffer
        raise "Invalid G32 FFN rows"
      end
      raise "G32 Prime layout mismatch" unless @weights.g32_prime? == (weight.size == Dory2Reference::G32::PRIME_BYTES)
      transition = @weights.g32_transition? ||
                   (@weights.g32_six? && (Dory2Reference::G32::SIX_FOLD_ENABLED ||
                                          Dory2Reference::G32::SIX_LAG_ENABLED))
      raise "G32 Transition layout mismatch" unless transition == (weight.size == Dory2Reference::G32::TRANSITION_BYTES)
      if @weights.g32_palette?
        raise "G32 Palette layout mismatch" unless weight.size.in?(Dory2Reference::G32::PALETTE_BYTES, Dory2Reference::G32::STRIPE_BYTES)
      else
        raise "Unexpected G32 Palette weights" if weight.size == Dory2Reference::G32::PALETTE_BYTES
        if @weights.g32_six?
          raise "G32 Six layout mismatch" unless weight.size == Dory2Reference::G32::SIX_BYTES
        else
          raise "G32 Stripe layout mismatch" unless @weights.g32_stripe? == (weight.size == Dory2Reference::G32::STRIPE_BYTES)
        end
      end
      @weights.count_g32(name, input.count)
      # Every G32 SIMD group owns one row. Only Six Stripe can change
      # the number of independent groups sharing a threadgroup.
      threads = @weights.g32_six? ? G32Sources::SIX_THREADS : 64
      case weight.size
      when Dory2Reference::G32::PRIME_BYTES
        raise "Misaligned G32 prime input" unless input.storage.offset % 16 == 0
        set_simd_pipeline("dory2_g32_prime_up", G32Sources::PRIME, 64)
      when Dory2Reference::G32::PALETTE_BYTES
        raise "Misaligned G32 palette input" unless input.storage.offset % 16 == 0
        set_simd_pipeline("dory2_g32_palette_up", G32Sources::PALETTE, 64)
      when Dory2Reference::G32::TRANSITION_BYTES
        raise "Misaligned G32 transition input" unless input.storage.offset % 16 == 0
        if @weights.g32_six?
          set_simd_pipeline("dory2_g32_six_up", G32Sources::SIX, threads)
        else
          set_simd_pipeline("dory2_g32_transition_up", G32Sources::TRANSITION, 64)
        end
      when Dory2Reference::G32::STRIPE_BYTES
        raise "Misaligned G32 stripe input" unless input.storage.offset % 16 == 0
        if @weights.g32_six?
          set_simd_pipeline("dory2_g32_six_up", G32Sources::SIX, threads)
        else
          set_simd_pipeline("dory2_g32_stripe_up", G32Sources::STRIPE, 64)
        end
      when Dory2Reference::G32::MATRIX_BYTES
        # Dense and native have the same byte length but incompatible rows.
        if @weights.g32_dense?
          raise "Misaligned G32 dense input" unless input.storage.offset % 16 == 0
          if @weights.g32_routes?
            set_simd_pipeline("dory2_g32_routes_up", G32Sources::ROUTES, 64)
          elsif @weights.g32_fold?
            set_simd_pipeline("dory2_g32_fold_up", G32Sources::FOLD, 64)
          else
            set_simd_pipeline("dory2_g32_dense_up", G32Sources::DENSE, 64)
          end
        else
          set_simd_pipeline("dory2_g32_up", G32Sources::BASE, 64)
        end
      when Dory2Reference::G32::SPLIT_BYTES
        raise "Misaligned G32 split input" unless input.storage.offset % 16 == 0
        if @weights.g32_mantissa?
          set_simd_pipeline("dory2_g32_mantissa_up", G32Sources::MANTISSA, 64)
        elsif @weights.g32_shift?
          set_simd_pipeline("dory2_g32_shift_up", G32Sources::SHIFT, 64)
        elsif @weights.g32_stream?
          set_simd_pipeline("dory2_g32_stream_up", G32Sources::STREAM, 64)
        elsif @weights.g32_wide?
          set_simd_pipeline("dory2_g32_wide_up", G32Sources::WIDE, 64)
        else
          set_simd_pipeline("dory2_g32_split_up", G32Sources::SPLIT, 64)
        end
      when Dory2Reference::G32::DIRECT_BYTES
        raise "Misaligned G32 direct input" unless input.storage.offset % 16 == 0
        # Direct and Six Mask have the same stride but incompatible records.
        if @weights.g32_six? && Dory2Reference::G32::SIX_MASK_ENABLED
          set_simd_pipeline("dory2_g32_six_up", G32Sources::SIX, threads)
        elsif @weights.g32_direct?
          set_simd_pipeline("dory2_g32_direct_up", G32Sources::DIRECT, 64)
        else
          raise "G32 Direct layout mismatch"
        end
      when Dory2Reference::G32::COMPACT_BYTES
        raise "Misaligned G32 compact input" unless input.storage.offset % 16 == 0
        if @weights.g32_six?
          set_simd_pipeline("dory2_g32_six_up", G32Sources::SIX, threads)
        elsif @weights.g32_paired?
          set_simd_pipeline("dory2_g32_paired_up", G32Sources::PAIRED, 64)
        elsif @weights.g32_u16?
          set_simd_pipeline("dory2_g32_u16_up", G32Sources::U16, 64)
        elsif @weights.g32_table?
          set_simd_pipeline("dory2_g32_table_up", G32Sources::TABLE, 64)
        elsif @weights.g32_five?
          set_simd_pipeline("dory2_g32_five_up", G32Sources::FIVE, 64)
        else
          set_simd_pipeline("dory2_g32_compact_up", G32Sources::COMPACT, 64)
        end
      else
        raise "Unexpected G32 weight size"
      end
      weight.bind(@encoder, 0)
      input.storage.bind(@encoder, 1)
      output.storage.bind(@encoder, 2, ML::Metal::BufferAccess::Write)
      @encoder.dispatch_threadgroups({input.count, 12288 // (threads // 32), 1}, {threads, 1, 1})
    end
  end
end

{% if flag?(:dory2_head_q4_trial) %}
  require "./head_q4_trial"
{% end %}

{% if flag?(:dory2_adaptive_head) %}
  require "./head_adaptive"
{% end %}
