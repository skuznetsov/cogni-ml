require "./conditioning_bundle"
require "../../metal/device"

module ML::QwenImage21::ContextCapacity
  extend self

  private alias Bundle = ML::GGUF::QwenImage21ConditioningBundle
  PREVIOUS_ROWS = 1024
  ERROR_PREFIX  = "qwen_image21_context_capacity="

  class Error < ArgumentError
  end

  # The pinned Qwen3-VL checkpoint declares this many raw positions.
  MAX_RAW_POSITIONS = 262_144
  private GIB               = 1_i64 << 30

  {% if flag?(:darwin) && !flag?(:cpu_only) %}
    lib HostMemory
      # The existing bridge exposes this host-wide snapshot without GPU work.
      fun snapshot = gs_drama3_memory_snapshot(physical : UInt64*, reclaimable : UInt64*, footprint : UInt64*, peak : UInt64*) : Int32
    end
  {% end %}

  def validate_encoder_rows!(raw_rows : Int32, retained_rows : Int32) : Nil
    if raw_rows > MAX_RAW_POSITIONS
      raise Error.new("Qwen-Image 2.1 text encoder exceeds its #{MAX_RAW_POSITIONS} raw positions")
    end
    unless retained_rows.in?(1..Bundle::MAX_ENCODER_ROWS)
      raise Error.new("Qwen-Image 2.1 conditioning exceeds the native bundle size")
    end
    if retained_rows > PREVIOUS_ROWS && raw_rows.to_i64 * 12_288 * sizeof(Float32) > Int32::MAX
      raise Error.new("Qwen-Image 2.1 text context exceeds native activation indexing")
    end
  end

  def prefix_rows(retained_rows : Int32, reference_slots : Int32) : Int64
    # Each image slot replaces one encoder row with four DiT image rows.
    retained_rows.to_i64 + 3_i64 * reference_slots
  end

  def encoder_bytes(raw_rows : Int32, reference_slots : Int32) : Int64
    # CPU text blocks decode weights as F32 one layer at a time. Include
    # transient layer arrays, text activations, and four vision outputs per
    # image (merged features and three deepstack layers).
    4_i64 * GIB + raw_rows.to_i64 * (512 * 1024) +
      reference_slots.to_i64 * 4 * Bundle::CONTEXT_DIM * sizeof(Float32)
  end

  def denoiser_bytes(retained_rows : Int32, reference_slots : Int32, target_rows : Int32,
                     hidden : Int32, intermediate : Int32, layers : Int32, weight_bytes : Int64) : Int64
    prefix = prefix_rows(retained_rows, reference_slots)
    joint = prefix + target_rows
    # Shared F32 K and V per layer. Scratch includes resident and fallback
    # input preparation, fused MLP, and the final projection.
    cache = prefix * 2 * layers * hidden * sizeof(Float32)
    scratch = joint * (32_i64 * hidden + 4_i64 * intermediate) * sizeof(Float32)
    weight_bytes + cache + scratch + GIB
  end

  def check_encoder!(raw_rows : Int32, retained_rows : Int32, reference_slots : Int32 = 0) : Nil
    validate_encoder_rows!(raw_rows, retained_rows)
    return if retained_rows <= PREVIOUS_ROWS
    check_budget!("text encoder", retained_rows, reference_slots, encoder_bytes(raw_rows, reference_slots))
  end

  def check_denoiser!(retained_rows : Int32, reference_slots : Int32, target_rows : Int32,
                      hidden : Int32, intermediate : Int32, layers : Int32, weight_bytes : Int64) : Nil
    return if retained_rows <= PREVIOUS_ROWS
    joint = prefix_rows(retained_rows, reference_slots) + target_rows
    if joint * 2 * intermediate * sizeof(Float32) > Int32::MAX
      raise Error.new("Qwen-Image 2.1 denoiser context exceeds native activation indexing")
    end
    device = ML::Metal::Device.instance
    metal_headroom = device.recommended_working_set_size - device.current_allocated_size
    bytes = denoiser_bytes(retained_rows, reference_slots, target_rows, hidden, intermediate, layers, weight_bytes)
    check_budget!("Metal denoiser", retained_rows, reference_slots, bytes, metal_headroom)
  end

  def check_denoiser_batch2!(retained_rows : Tuple(Int32, Int32), target_rows : Int32,
                             hidden : Int32, intermediate : Int32, layers : Int32, weight_bytes : Int64) : Nil
    total_rows = retained_rows[0] + retained_rows[1]
    joint = total_rows.to_i64 + 2_i64 * target_rows
    if joint * 2 * intermediate * sizeof(Float32) > Int32::MAX
      raise Error.new("Qwen-Image 2.1 paired denoiser exceeds native activation indexing")
    end
    # The two requests retain independent prefix caches and share one weight
    # upload. Use the sum of both full scratch estimates for admission.
    bytes = weight_bytes + retained_rows.sum do |rows|
      denoiser_bytes(rows, 0, target_rows, hidden, intermediate, layers, 0_i64)
    end
    device = ML::Metal::Device.instance
    metal_headroom = device.recommended_working_set_size - device.current_allocated_size
    check_budget!("paired Metal denoiser", total_rows, 0, bytes, metal_headroom)
  end

  def available_bytes(physical : Int64, reclaimable : Int64, metal_headroom : Int64? = nil) : Int64
    return 0_i64 unless physical > 0 && reclaimable.in?(0_i64..physical)
    reserve = Math.max(2_i64 * GIB, physical // 10)
    available = reclaimable - reserve
    available = Math.min(available, metal_headroom) if metal_headroom
    Math.max(0_i64, available)
  end

  # Return a point-in-time host budget using the same reserve as the long
  # encoder gate. Nil means the platform cannot provide a reliable snapshot.
  def current_host_available_bytes : Int64?
    {% if flag?(:darwin) && !flag?(:cpu_only) %}
      physical = reclaimable = footprint = peak = 0_u64
      return nil unless HostMemory.snapshot(pointerof(physical), pointerof(reclaimable), pointerof(footprint), pointerof(peak)) == 1
      return nil unless physical > 0 && reclaimable <= physical
      available_bytes(physical.to_i64, reclaimable.to_i64)
    {% else %}
      nil
    {% end %}
  end

  private def check_budget!(stage : String, rows : Int32, slots : Int32,
                            bytes : Int64, metal_headroom : Int64? = nil) : Nil
    available = {% if flag?(:darwin) && !flag?(:cpu_only) %}
                  physical = reclaimable = footprint = peak = 0_u64
                  if HostMemory.snapshot(pointerof(physical), pointerof(reclaimable), pointerof(footprint), pointerof(peak)) == 1
                    available_bytes(physical.to_i64, reclaimable.to_i64, metal_headroom)
                  else
                    0_i64
                  end
                {% else %}
                  0_i64
                {% end %}
    unless bytes <= available
      raise Error.new(
        "Qwen-Image 2.1 #{stage}: #{rows} conditioning rows (#{slots} image slots) need an estimated " \
        "#{(bytes / GIB).round(2)} GiB; current budget is #{(available / GIB).round(2)} GiB")
    end
  end
end
