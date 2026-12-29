require "./harmonic_window"

# Diagnostic readback only. The integrator never dispatches this kernel.
module ML::Physics::PhiloxProbe
  extend self

  private SOURCE = {{ read_file("#{__DIR__}/../metal/kernels/physics/harmonic_window.metal") }} + <<-MSL

    kernel void physics_philox_probe(device uint *out [[buffer(0)]],
        constant uint &k0 [[buffer(1)]], constant uint &k1 [[buffer(2)]],
        constant uint &s0 [[buffer(3)]], constant uint &s1 [[buffer(4)]],
        constant uint &a [[buffer(5)]], constant uint &b [[buffer(6)]],
        constant uint &raw [[buffer(7)]], uint i [[thread_position_in_grid]]) {
        if (raw) {
            ((device uint4 *)out)[0] = physics_philox(uint4(s0, s1, a, b), uint2(k0, k1));
        } else {
            ((device packed_float3 *)out)[i] = physics_innovation(uint4(k0,k1,s0,s1), i / b, i % b, a);
        }
    }
    MSL

  def words(key : UInt64, step : UInt64, atom : UInt32, lane : UInt32)
    dispatch(key, step, atom, lane, 1, true) do |buffer|
      Slice.new(buffer.contents.as(UInt32*), 4).to_a
    end
  end

  # Flat step, replica, atom, xyz order, as consumed by physics_baoa.
  def sample(key : UInt64, step : UInt64, steps : Int32, replicas : Int32, atoms : Int32)
    unless steps > 0 && replicas > 0 && atoms > 0 && atoms <= Int32::MAX // 3 // replicas // steps &&
           step <= UInt64::MAX - (steps - 1).to_u64
      raise ArgumentError.new("invalid Philox sample dimensions")
    end
    count = steps * replicas * atoms
    dispatch(key, step, atoms.to_u32, (replicas * atoms).to_u32, count, false) do |buffer|
      buffer.read(3 * count)
    end
  end

  private def dispatch(key, step, a, b, count, raw, &)
    {% if flag?(:cpu_only) %}
      raise "Metal disabled (cpu_only)"
    {% else %}
      raise "Metal unavailable" unless Metal::Device.init!
      buffer = MetalBuffer.new(raw ? 16_i64 : 12_i64 * count)
      begin
        graph = Metal::ComputeGraph.new
        graph.add_op(Metal::PipelineCache.get_or_compile("physics_philox_probe", SOURCE)) do |op|
          op.buffer(buffer, 0, Metal::BufferAccess::Write)
          {key.to_u32!, (key >> 32).to_u32, step.to_u32!, (step >> 32).to_u32,
           a, b, raw ? 1_u32 : 0_u32}.each_with_index { |v, i| op.value(v, i + 1) }
          op.dispatch_1d(count, 64)
        end
        graph.compile!
        cmd = Metal::CommandBuffer.new
        begin
          graph.encode(cmd)
          cmd.commit_and_wait
        ensure
          cmd.discard unless cmd.committed?
        end
        yield buffer
      ensure
        buffer.release
      end
    {% end %}
  end
end
