module ML::Physics
  class TreeCoulomb
    record Frame, positions : Array(Float32), velocities : Array(Float32), forces : Array(Float32),
      energy : Float64, rebuilt : Bool, replayed_cells : Int64, rewalked_cells : Int64
    record Window, frames : Array(Frame), command_buffers : Int32, gpu_seconds : Float64?

    private WINDOW_SOURCE = {{ read_file("#{__DIR__}/../metal/kernels/physics/tree_dynamics.metal") }}
    # Bound both command stream and trace. Choose a window short enough for
    # the device's execution time limit as well.
    private MAX_STEPS       = 256
    private MAX_TRACE_WORDS = 64_i64 * 1024 * 1024
    private MIN_NORMAL      = 1.17549435e-38_f32

    # Full-step velocity Verlet, x in nm, v in nm/ps, masses in Da.
    def run_resident(x : Array(Float32), v : Array(Float32), masses : Array(Float32),
                     steps : Int32, dt_ps : Float64, *, profile_gpu : Bool = false) : Window
      {% if flag?(:cpu_only) %}
        raise "Metal disabled (cpu_only)"
      {% else %}
        @lock.synchronize do
          raise "Coulomb evaluator closed" if @closed
          @cache_valid = false
          raise ArgumentError.new("resident dynamics requires reciprocal tree reuse") unless @reuse_skin_nm > 0
          dt = dt_ps.to_f32
          unless 1 <= steps <= MAX_STEPS && dt.finite? && dt * 0.5_f32 >= MIN_NORMAL &&
                 x.size == 3*@n && v.size == x.size && masses.size == @n &&
                 x.all? { |a| a.abs <= 1e6_f32 } && v.all?(&.finite?) &&
                 masses.all? { |m| m.finite? && m >= MIN_NORMAL && MIN_NORMAL <= (0.5_f32*dt/m) <= Float32::MAX }
            raise ArgumentError.new("invalid resident steps, timestep, state or masses")
          end
          words = 10_i64*@n*(steps + 1)
          raise ArgumentError.new("resident trace exceeds 256 MiB") if words > MAX_TRACE_WORDS
          scratch_window(:history, words)
          scratch_window(:frame_log, 4*(steps + 1))
          scratch_window(:velocity, 3*@n).write(v)
          scratch_window(:mass, @n).write(masses)
          @buffers[:x].write(x)
          cmd = Metal::CommandBuffer.new
          begin
            (0..steps).each do |frame|
              encode_bounds(cmd, frame)
              @graphs.each { |graph| graph.encode(cmd) }
              encode_advance(cmd, frame, steps, dt)
            end
            elapsed = profile_gpu ? cmd.commit_and_wait_gpu_elapsed_seconds : cmd.commit_and_wait
            Window.new(read_frames(steps), 1, elapsed)
          ensure
            cmd.discard unless cmd.committed?
          end
        end
      {% end %}
    end

    {% unless flag?(:cpu_only) %}
      private def scratch_window(key, words)
        if old = @buffers[key]?
          return old if old.size >= words*4_i64
          @buffers.delete(key)
          old.release
        end
        reserve(key, words)
      end

      private def encode_bounds(cmd, frame)
        b = @buffers
        graph = Metal::ComputeGraph.new
        kernel = Metal::PipelineCache.get_or_compile("tc_window_bounds", WINDOW_SOURCE)
        graph.add_op(kernel) do |op|
          op.buffer(b[:x], 0).buffer(b[:candidate_box], 1, Access::Write)
          op.buffer(b[:status], 2, Access::Write).buffer(b[:frame_log], 3, Access::ReadWrite)
          op.value(@n.to_u32, 4).value(frame.to_u32, 5)
          op.dispatch_threadgroups({1, 1, 1}, {kernel.thread_execution_width, 1, 1})
        end
        graph.encode(cmd)
      end

      private def encode_advance(cmd, frame, steps, dt)
        b = @buffers
        graph = Metal::ComputeGraph.new
        graph.add_op(Metal::PipelineCache.get_or_compile("tc_window_advance", WINDOW_SOURCE)) do |op|
          op.buffer(b[:x], 0, Access::ReadWrite).buffer(b[:velocity], 1, Access::ReadWrite)
          op.buffer(b[:mass], 2).buffer(b[:out], 3).buffer(b[:counts], 4).buffer(b[:status], 5)
          op.buffer(b[:frame_log], 6, Access::ReadWrite).buffer(b[:history], 7, Access::Write)
          op.value(@n.to_u32, 8).value(frame.to_u32, 9).value(steps.to_u32, 10).value(dt, 11)
          op.dispatch_1d(@n)
        end
        graph.encode(cmd)
      end

      private def read_frames(steps)
        log = @buffers[:frame_log].contents.as(UInt32*)
        (0..steps).each do |frame|
          error = log[4*frame]
          next if error.zero?
          if error.bit(0) == 1
            raise HarmonicWindow::SingularPair.new("coincident Coulomb endpoints at frame #{frame}")
          end
          raise "incomplete Coulomb traversal at frame #{frame}" if error.bit(1) == 1
          raise "invalid resident state at frame #{frame}"
        end
        history = @buffers[:history].contents.as(Float32*)
        Array.new(steps + 1) do |frame|
          row = history + frame*10*@n
          energy = (row + 9*@n).to_slice(@n).sum(&.to_f64)*0.5
          Frame.new(row.to_slice(3*@n).to_a, (row + 3*@n).to_slice(3*@n).to_a,
            (row + 6*@n).to_slice(3*@n).to_a, energy, log[4*frame + 1] != 0,
            log[4*frame + 3].to_i64, log[4*frame + 2].to_i64)
        end
      end
    {% end %}
  end
end
