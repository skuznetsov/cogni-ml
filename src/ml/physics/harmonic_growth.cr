require "./harmonic_window"

module ML::Physics
  class HarmonicWindow
    # Indices are lane-local. The caller supplies topologies in persistent
    # atom order: a retained prefix followed by a disposable terminal suffix.
    record Join, keep : Int32, ca : Int32, carbon : Int32, oxygen : Int32
    # The first template is in world coordinates. Subsequent templates
    # contain only newborn atoms in the previous terminal CA-C-O frame.
    record GrowthStage, window : HarmonicWindow, template : Array(Float64),
      births : Array(Array(Float64)), noise : Array(Array(Float64)),
      tether : Tether? = nil, join : Join? = nil
    record GrowthResult, start : Array(State), finish : Array(State)

    private GROWTH_SOURCE = {{ read_file("#{__DIR__}/../metal/kernels/physics/harmonic_growth.metal") }}

    # One command buffer, no CPU state feedback between prefixes. Each window
    # owns its own topology, tape and output until the single final wait.
    def self.grow(stages : Array(GrowthStage)) : Array(GrowthResult)
      {% if flag?(:cpu_only) %}
        raise "Metal disabled (cpu_only)"
      {% else %}
        raise ArgumentError.new("expected a growth schedule") if stages.empty?
        windows = stages.map(&.window)
        # Strict growth also provides a global lock order for shared windows.
        windows.each_cons_pair do |prev, curr|
          unless prev.lane_atoms < curr.lane_atoms && prev.replicas == curr.replicas &&
                 prev.integrator == curr.integrator
            raise ArgumentError.new("incompatible growth windows")
          end
        end
        locked = 0
        begin
          windows.each do |window|
            window.lock.lock
            locked += 1
          end
          steps = stages.map_with_index do |stage, i|
            stage.window.prepare_growth(stage, i.zero? ? nil : windows[i - 1])
          end
          unless steps.first > 0 && steps.all? { |n| n == steps.first }
            raise ArgumentError.new("inconsistent stabilization steps")
          end
          cmd = Metal::CommandBuffer.new
          begin
            stages.each_with_index do |stage, i|
              stage.window.encode_growth(cmd, steps[i], stage.join, i.zero? ? nil : windows[i - 1])
            end
            cmd.commit_and_wait
          ensure
            cmd.discard unless cmd.committed?
          end
          windows.map { |w| w.read_growth(steps.first) }
        ensure
          locked.times { |i| windows[locked - 1 - i].lock.unlock }
        end
      {% end %}
    end

    {% unless flag?(:cpu_only) %}
      protected getter lane_atoms, replicas, integrator, masses, lock, buffers

      protected def prepare_growth(stage, prev)
        keep = 0
        if prev
          j = stage.join || raise ArgumentError.new("missing growth frame")
          keep = j.keep
          unless 3 <= keep <= prev.lane_atoms && 0 <= j.ca < keep &&
                 0 <= j.carbon < keep && 0 <= j.oxygen < keep &&
                 j.ca != j.carbon && j.ca != j.oxygen && j.carbon != j.oxygen &&
                 @masses.first(keep) == prev.masses.first(keep)
            raise ArgumentError.new("invalid growth frame or survivor masses")
          end
        elsif stage.join
          raise ArgumentError.new("unexpected initial join")
        end
        n = 3 * (@lane_atoms - keep)
        unless stage.template.size == n && stage.births.size == @replicas && stage.births.all? { |b| b.size == n }
          raise ArgumentError.new("invalid birth dimensions")
        end
        padding = Array.new(3 * keep, 0.0)
        xs = Array.new(@replicas, padding + stage.template)
        vs = stage.births.map { |b| padding + b }
        steps = prepare_batch(xs, vs, stage.noise, stage.tether)
        reserve(:growth_x, 3 * @atoms) unless @buffers.has_key?(:growth_x)
        reserve(:growth_v, 3 * @atoms) unless @buffers.has_key?(:growth_v)
        reserve(:growth_f, 4_i64 * @atoms) unless @buffers.has_key?(:growth_f)
        reserve(:growth_bad, 1) unless @buffers.has_key?(:growth_bad)
        @buffers[:growth_bad].contents.as(Int32*).value = 0
        steps
      end

      protected def encode_growth(cmd, steps, join, prev)
        if prev && join
          insert = Metal::ComputeGraph.new
          insert.add_op(Metal::PipelineCache.get_or_compile("physics_grow_prefix", GROWTH_SOURCE)) do |op|
            op.buffer(prev.buffers[:x], 0).buffer(prev.buffers[:v], 1)
            op.buffer(@buffers[:x], 2, Access::ReadWrite).buffer(@buffers[:v], 3, Access::ReadWrite)
            op.buffer(@buffers[:growth_bad], 4, Access::ReadWrite)
            op.value(prev.lane_atoms.to_u32, 5).value(@lane_atoms.to_u32, 6).value(join.keep.to_u32, 7)
            op.value(join.ca.to_u32, 8).value(join.carbon.to_u32, 9).value(join.oxygen.to_u32, 10)
            op.dispatch_1d(@atoms, 64)
          end
          insert.encode(cmd)
        end
        # Never reuse forces or Born radii across a topology change.
        @initial.encode(cmd)
        snapshot = Metal::ComputeGraph.new
        snapshot.add_op(Metal::PipelineCache.get_or_compile("physics_growth_snapshot", GROWTH_SOURCE)) do |op|
          op.buffer(@buffers[:x], 0).buffer(@buffers[:v], 1).buffer(@buffers[:forces], 2)
          op.buffer(@buffers[:growth_x], 3, Access::Write).buffer(@buffers[:growth_v], 4, Access::Write)
          op.buffer(@buffers[:growth_f], 5, Access::Write)
          op.dispatch_1d(@atoms, 64)
        end
        snapshot.encode(cmd)
        steps.times { @step.encode(cmd) }
      end

      protected def read_growth(steps)
        unless @buffers[:growth_bad].contents.as(Int32*).value == 0
          raise ArgumentError.new("degenerate growth frame")
        end
        finish = read_final(steps)
        GrowthResult.new(unpack_state(:growth_x, :growth_v, :growth_f, 0), finish)
      end
    {% end %}
  end
end
