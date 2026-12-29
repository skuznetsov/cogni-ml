require "../core/buffer"
require "../metal/device"
{% unless flag?(:cpu_only) %}
  require "../metal/compute_graph"
{% end %}

module ML::Physics
  # A fixed-topology, synchronous BAOAB window. One owner, one Metal submission
  # per run. Coordinates (nm), velocities (nm/ps), and the externally supplied
  # unit-normal tape are flat xyz triples in atom order, then time order.
  # Replicas share topology and step settings, never neighbors or Born sums.
  # Within one submission each dispatch spans all replicas.
  class HarmonicWindow
    # First absolute step (zero-based) is explicit, including on restart.
    record PhiloxBlock, steps : Int32, first_step : UInt64
    record Bond, a : Int32, b : Int32, rest_nm : Float64, k : Float64
    # Vertex b; radians and kJ/mol/rad².
    record Angle, a : Int32, b : Int32, c : Int32, rest_rad : Float64, k : Float64
    # One ordered Fourier term, including repeated quartets and impropers.
    record Torsion, a : Int32, b : Int32, c : Int32, d : Int32,
      periodicity : Int32, phase_rad : Float64, k : Float64
    # Nonperiodic NoCutoff parameters: e, nm and kJ/mol. A pair exception
    # replaces the mixed parameters; its first coefficient is already in e².
    record Particle, charge : Float64, sigma_nm : Float64, epsilon : Float64
    record PairException, a : Int32, b : Int32, charge_product : Float64, sigma_nm : Float64, epsilon : Float64
    # Finalized CustomGBForce values: e, radius minus 0.009 nm, and that
    # offset radius multiplied by the atomic screening factor.
    record OBC2Particle, charge : Float64, offset_radius_nm : Float64, scaled_radius_nm : Float64
    private COULOMB = 138.93545764438198 # OpenMM ONE_4PI_EPS0, kJ nm/(mol e²)
    record Tether, atom : Int32, target_nm : Tuple(Float64, Float64, Float64), k : Float64
    record State, positions : Array(Float32), velocities : Array(Float32),
      forces : Array(Float32), energy : Float64, steps : Int32

    class SingularBond < Exception
    end

    class SingularAngle < Exception
    end

    class SingularTorsion < Exception
    end

    class SingularPair < Exception
    end

    class SingularOBC2 < Exception
    end

    private SOURCE = {{ read_file("#{__DIR__}/../metal/kernels/physics/harmonic_window.metal") }}
    @buffers = {} of Symbol => MetalBuffer
    {% unless flag?(:cpu_only) %}
      private alias Access = Metal::BufferAccess
      @initial = Metal::ComputeGraph.new
      @step = Metal::ComputeGraph.new
    {% end %}
    @lock = Mutex.new
    @closed = false
    @atoms : Int32
    @lane_atoms : Int32
    @replicas : Int32
    @masses : Array(Float64)
    @integrator : Tuple(Float64, Float64, Float64)

    def initialize(masses : Array(Float64), bonds : Array(Bond), @max_steps : Int32,
                   dt_ps : Float64, gamma_per_ps : Float64, kt : Float64,
                   *, angles : Array(Angle) = [] of Angle, torsions : Array(Torsion) = [] of Torsion,
                   nonbonded : Array(Particle) = [] of Particle, exceptions : Array(PairException) = [] of PairException,
                   obc2 : Array(OBC2Particle) = [] of OBC2Particle, replicas : Int32 = 1,
                   @philox_seed : UInt64? = nil)
      @lane_atoms = masses.size
      @masses = masses.dup
      @integrator = {dt_ps, gamma_per_ps, kt}
      @replicas = replicas
      unless @lane_atoms > 0 && replicas > 0 && @lane_atoms.to_i64 * replicas <= Int32::MAX // 3 &&
             @max_steps > 0 && @lane_atoms.to_i64 * replicas <= Int32::MAX // 3 // @max_steps
        raise ArgumentError.new("invalid harmonic window dimensions")
      end
      @atoms = @lane_atoms * replicas
      unless bonds.all? { |b| lane_atom?(b.a) && lane_atom?(b.b) } &&
             angles.all? { |a| lane_atom?(a.a) && lane_atom?(a.b) && lane_atom?(a.c) } &&
             torsions.all? { |t| lane_atom?(t.a) && lane_atom?(t.b) && lane_atom?(t.c) && lane_atom?(t.d) }
        raise ArgumentError.new("invalid topology endpoint")
      end
      unless obc2.empty? || obc2.size == @lane_atoms
        raise ArgumentError.new("invalid OBC2 particle roster")
      end
      unless (nonbonded.empty? && exceptions.empty?) || (nonbonded.size == @lane_atoms && @lane_atoms >= 2)
        raise ArgumentError.new("invalid nonbonded particle roster")
      end
      lane_pairs = nonbonded.size.to_i64 * (nonbonded.size - 1) // 2
      # Bound every producer and incidence before allocating replicated arrays.
      limit = Int32::MAX.to_i64 // replicas
      unless lane_pairs <= limit // 4 &&
             bonds.size.to_i64 + 3_i64 * angles.size + 4_i64 * torsions.size + lane_pairs + obc2.size + 45 <= limit &&
             2_i64 * (bonds.size + lane_pairs) + 3_i64 * angles.size + 4_i64 * torsions.size + obc2.size <= limit
        raise ArgumentError.new("invalid harmonic window topology dimensions")
      end
      pairs = lane_pairs * replicas
      if replicas > 1
        bonds = Array.new(replicas) do |lane|
          shift = lane * @lane_atoms
          bonds.map { |b| Bond.new(b.a + shift, b.b + shift, b.rest_nm, b.k) }
        end.flatten
        angles = Array.new(replicas) do |lane|
          shift = lane * @lane_atoms
          angles.map { |a| Angle.new(a.a + shift, a.b + shift, a.c + shift, a.rest_rad, a.k) }
        end.flatten
        torsions = Array.new(replicas) do |lane|
          shift = lane * @lane_atoms
          torsions.map { |t| Torsion.new(t.a + shift, t.b + shift, t.c + shift, t.d + shift, t.periodicity, t.phase_rad, t.k) }
        end.flatten
        obc2 = obc2 * replicas
      end
      # One signed slot per pair, one slot per site for angles and torsions.
      # Align the start of each nonempty float4 producer view to 256 bytes.
      angle_start = angles.empty? ? bonds.size.to_i64 : (bonds.size.to_i64 + 15) & ~15_i64
      angle_end = angle_start + 3_i64 * angles.size
      torsion_start = torsions.empty? ? angle_end : (angle_end + 15) & ~15_i64
      torsion_end = torsion_start + 4_i64 * torsions.size
      pair_start = pairs == 0 ? torsion_end : (torsion_end + 15) & ~15_i64
      pair_end = pair_start + pairs
      solvent_start = obc2.empty? ? pair_end : (pair_end + 15) & ~15_i64
      slots = solvent_start + obc2.size
      incidence_count = 2_i64 * (bonds.size + pairs) + 3_i64 * angles.size + 4_i64 * torsions.size + obc2.size
      unless @atoms > 0 && @max_steps > 0 && 3_i64 * @atoms * @max_steps <= Int32::MAX &&
             4_i64 * pairs <= Int32::MAX &&
             0 < slots <= Int32::MAX && incidence_count <= Int32::MAX
        raise ArgumentError.new("invalid harmonic window dimensions")
      end
      half_dt = scalar(dt_ps * 0.5)
      unless half_dt > 0 && gamma_per_ps.finite? && gamma_per_ps >= 0 && kt.finite? && kt >= 0
        raise ArgumentError.new("invalid time step, friction or thermal energy")
      end
      decay = Math.exp(-gamma_per_ps * dt_ps)
      coeff = masses.flat_map do |mass|
        raise ArgumentError.new("invalid mass") unless mass.finite? && mass > 0
        [scalar(dt_ps * 0.5 / mass), scalar(Math.sqrt((1.0 - decay**2) * kt / mass))]
      end
      coeff = coeff * replicas if replicas > 1
      ends = [] of Int32
      params = [] of Float32
      incidence = Array.new(@atoms) { [] of Int32 }
      bonds.each_with_index do |bond, i|
        unless valid_atom?(bond.a) && valid_atom?(bond.b) && bond.a != bond.b &&
               scalar(bond.rest_nm) > 0 && scalar(bond.k) > 0
          raise ArgumentError.new("invalid harmonic bond")
        end
        ends << bond.a << bond.b
        params << bond.rest_nm.to_f32 << bond.k.to_f32
        incidence[bond.a] << i + 1
        incidence[bond.b] << -(i + 1)
      end
      triplets = [] of Int32
      angle_params = [] of Float32
      angles.each_with_index do |angle, i|
        a, b, c = angle.a, angle.b, angle.c
        unless valid_atom?(a) && valid_atom?(b) && valid_atom?(c) && a != b && b != c && a != c &&
               0.0 <= angle.rest_rad <= Math::PI && scalar(angle.k) > 0
          raise ArgumentError.new("invalid harmonic angle")
        end
        triplets << a << b << c
        angle_params << angle.rest_rad.to_f32 << angle.k.to_f32
        base = angle_start.to_i + 3 * i
        incidence[a] << base + 1
        incidence[b] << base + 2
        incidence[c] << base + 3
      end
      quartets = [] of Int32
      torsion_params = [] of Float32
      torsions.each_with_index do |term, i|
        atoms = {term.a, term.b, term.c, term.d}
        unless atoms.all? { |a| valid_atom?(a) } && atoms.to_a.uniq.size == 4 &&
               1 <= term.periodicity <= (1 << 24)
          raise ArgumentError.new("invalid periodic torsion")
        end
        torsion_params << term.periodicity.to_f32 << scalar(term.phase_rad) << scalar(term.k)
        base = torsion_start.to_i + 4 * i
        atoms.each_with_index do |atom, j|
          quartets << atom
          incidence[atom] << base + j + 1
        end
      end
      pair_ends, pair_params = pack_pairs(nonbonded, exceptions, incidence, pair_start.to_i)
      solvent_params = [] of Float32
      obc2.each_with_index do |site, i|
        radius = scalar(site.offset_radius_nm)
        scaled = scalar(site.scaled_radius_nm)
        unless radius > 0 && scaled > 0
          raise ArgumentError.new("invalid OBC2 radii")
        end
        solvent_params << scalar(site.charge) << radius << scaled
        incidence[i] << solvent_start.to_i + i + 1
      end
      offsets = [0]
      incidence.each { |row| offsets << offsets.last + row.size }

      {% if flag?(:cpu_only) %}
        raise "Metal disabled (cpu_only)"
      {% else %}
        raise "Metal unavailable" unless Metal::Device.init!
        begin
          unless bonds.empty?
            upload(:ends, ends)
            upload(:params, params)
            reserve(:singular, 1)
          end
          unless angles.empty?
            upload(:triplets, triplets)
            upload(:angle_params, angle_params)
            reserve(:singular_angle, 1)
          end
          unless torsions.empty?
            upload(:quartets, quartets)
            upload(:torsion_params, torsion_params)
            reserve(:singular_torsion, 1)
          end
          if pairs > 0
            upload(:pair_ends, pair_ends)
            upload(:pair_params, pair_params)
            reserve(:singular_pair, 1)
          end
          unless obc2.empty?
            upload(:obc2, solvent_params)
            reserve(:singular_obc2, 1)
          end
          upload(:offsets, offsets)
          upload(:ids, incidence.flatten)
          upload(:coeff, coeff)
          reserve(:x, 3_i64 * @atoms)
          reserve(:v, 3_i64 * @atoms)
          reserve(:forces, 4_i64 * @atoms)
          reserve(:noise, @philox_seed ? 4_i64 : 3_i64 * @atoms * @max_steps)
          reserve(:target, 4)
          reserve(:atom, 1)
          reserve(:cursor, 1)
          # CogniGraph tracks byte ranges of one private scratch page.
          external_offset = (16_i64 * slots + 255) & ~255_i64
          scratch_bytes = external_offset + 16_i64 * @atoms
          born_offset = (scratch_bytes + 255) & ~255_i64
          chain_offset = (born_offset + 8_i64 * @atoms + 255) & ~255_i64
          scratch_bytes = chain_offset + 4_i64 * @atoms unless obc2.empty?
          reserve(:scratch, scratch_bytes // 4, StorageMode::Private)
          layout = {edges: bonds.size, angles: angles.size, angle_start: angle_start,
                    torsions: torsions.size, torsion_start: torsion_start, pairs: pairs.to_i,
                    pair_start: pair_start, slots: slots, offset: external_offset,
                    solvent: 16_i64 * solvent_start, born: born_offset, chain: chain_offset}
          add_forces(@initial, layout)
          @initial.compile!
          add_drift(half_dt, decay.to_f32)
          add_forces(@step, layout)
          add_finish
          @step.compile!
        rescue ex
          close
          raise ex
        end
      {% end %}
    end

    def force_stats
      {% if flag?(:cpu_only) %}
        raise "Metal disabled (cpu_only)"
      {% else %}
        @initial.stats
      {% end %}
    end

    def close : Nil
      @lock.synchronize do
        @closed = true
        @buffers.each_value(&.release)
        @buffers.clear
      end
    end

    def run(positions : Array(Float64), velocities : Array(Float64), noise : Array(Float64),
            tether : Tether? = nil) : State
      raise ArgumentError.new("use run_batch for multiple replicas") unless @replicas == 1
      run_batch([positions], [velocities], [noise], tether)[0]
    end

    def run_batch(positions : Array(Array(Float64)), velocities : Array(Array(Float64)),
                  noise : Array(Array(Float64)) | PhiloxBlock, tether : Tether? = nil) : Array(State)
      {% if flag?(:cpu_only) %}
        raise "Metal disabled (cpu_only)"
      {% else %}
        @lock.synchronize do
          steps = prepare_batch(positions, velocities, noise, tether)
          submit(steps)
          read_final(steps)
        end
      {% end %}
    end

    # Checkpoint-major, then replica-major. No initial state is included.
    # All snapshots stay on the device until the single final wait.
    def run_batch_checkpoints(positions : Array(Array(Float64)), velocities : Array(Array(Float64)),
                              noise : Array(Array(Float64)) | PhiloxBlock, every : Int32,
                              tether : Tether? = nil) : Array(Array(State))
      {% if flag?(:cpu_only) %}
        raise "Metal disabled (cpu_only)"
      {% else %}
        @lock.synchronize do
          steps = prepare_batch(positions, velocities, noise, tether)
          unless every > 0 && steps > 0 && steps % every == 0
            raise ArgumentError.new("invalid checkpoint cadence")
          end
          count = steps // every
          words = 4_i64 * @atoms * count
          raise ArgumentError.new("checkpoint dimensions too large") if words > Int32::MAX
          # Local ownership makes allocation and command failure cleanup independent
          # of the reusable window buffers.
          outputs = [] of MetalBuffer
          begin
            outputs << MetalBuffer.new(3_i64 * @atoms * count * 4)
            outputs << MetalBuffer.new(3_i64 * @atoms * count * 4)
            outputs << MetalBuffer.new(words * 4)
            snapshot = Metal::ComputeGraph.new
            snapshot.add_op(pipeline("physics_window_checkpoint")) do |op|
              op.buffer(@buffers[:x], 0).buffer(@buffers[:v], 1).buffer(@buffers[:forces], 2)
              op.buffer(outputs[0], 3, Access::Write).buffer(outputs[1], 4, Access::Write)
              op.buffer(outputs[2], 5, Access::Write).buffer(@buffers[:cursor], 6)
              op.value(every.to_u32, 7)
              op.dispatch_1d(@atoms, 64)
            end
            snapshot.compile!
            cmd = Metal::CommandBuffer.new
            begin
              @initial.encode(cmd)
              count.times do
                every.times { @step.encode(cmd) }
                snapshot.encode(cmd)
              end
              cmd.commit_and_wait
            ensure
              cmd.discard unless cmd.committed?
            end
            check_completed(steps)
            xs = outputs[0].read((3_i64 * @atoms * count).to_i)
            vs = outputs[1].read((3_i64 * @atoms * count).to_i)
            fs = outputs[2].read(words.to_i)
            unless xs.all?(&.finite?) && vs.all?(&.finite?) && fs.all?(&.finite?)
              raise "non-finite harmonic checkpoint"
            end
            Array.new(count) do |i|
              unpack_arrays(xs, vs, fs, (i + 1) * every, i * 3 * @atoms, i * 4 * @atoms)
            end
          ensure
            outputs.each(&.release)
          end
        end
      {% end %}
    end

    # Shared by fixed windows and resident topology transitions. The caller
    # holds this window's lock from upload until the last readback.
    private def prepare_batch(positions, velocities, noise, tether)
      raise "harmonic window closed" if @closed
      width = 3 * @lane_atoms
      unless positions.size == @replicas && velocities.size == @replicas
        raise ArgumentError.new("invalid replica count")
      end
      unless positions.all? { |p| p.size == width } && velocities.all? { |v| v.size == width }
        raise ArgumentError.new("invalid state dimensions")
      end
      steps = prepare_noise(noise, width)
      load = tether || Tether.new(0, {0.0, 0.0, 0.0}, 0.0)
      raise ArgumentError.new("invalid tether") unless lane_atom?(load.atom) && load.k >= 0
      @buffers[:atom].contents.as(Int32*).value = load.atom
      @buffers[:target].write(load.target_nm.to_a.map { |v| scalar(v) } << scalar(load.k))
      @buffers[:x].write(positions.flatten.map { |v| scalar(v) })
      @buffers[:v].write(velocities.flatten.map { |v| scalar(v) })
      @buffers[:cursor].contents.as(Int32*).value = 0
      {:singular, :singular_angle, :singular_torsion, :singular_pair, :singular_obc2}.each do |key|
        if flag = @buffers[key]?
          flag.contents.as(Int32*).value = 0
        end
      end
      steps
    end

    private def prepare_noise(block : PhiloxBlock, width)
      seed = @philox_seed || raise ArgumentError.new("Philox requires a seeded window")
      unless 0 < block.steps <= @max_steps && block.first_step <= UInt64::MAX - (block.steps - 1).to_u64
        raise ArgumentError.new("invalid Philox step range")
      end
      words = @buffers[:noise].contents.as(UInt32*)
      words[0] = seed.to_u32!
      words[1] = (seed >> 32).to_u32
      words[2] = block.first_step.to_u32!
      words[3] = (block.first_step >> 32).to_u32
      block.steps
    end

    private def prepare_noise(noise : Array(Array(Float64)), width)
      raise ArgumentError.new("seeded window requires a Philox block") if @philox_seed
      raise ArgumentError.new("invalid replica count") unless noise.size == @replicas
      steps, tail = noise[0].size.divmod(width)
      unless noise.all? { |n| n.size == noise[0].size } && tail == 0 && steps <= @max_steps
        raise ArgumentError.new("invalid noise dimensions")
      end
      unless steps == 0
        # Interleave directly into the preallocated shared Metal buffer:
        # step, replica, atom, component. No extra full-size host copy.
        buffer = @buffers[:noise]
        tape = Slice.new(buffer.contents.as(Float32*), buffer.element_count)
        steps.times do |step|
          @replicas.times do |lane|
            base = (step * @replicas + lane) * width
            src = noise[lane]
            width.times { |i| tape[base + i] = scalar(src[step * width + i]) }
          end
        end
      end
      steps
    end

    private def read_final(steps)
      check_completed(steps)
      unpack_state(:x, :v, :forces, steps)
    end

    private def check_completed(steps)
      bond_error = @buffers[:singular]?
      angle_error = @buffers[:singular_angle]?
      torsion_error = @buffers[:singular_torsion]?
      pair_error = @buffers[:singular_pair]?
      solvent_error = @buffers[:singular_obc2]?
      raise SingularBond.new("coincident bond endpoints") if bond_error && bond_error.contents.as(Int32*).value != 0
      raise SingularAngle.new("degenerate angle plane") if angle_error && angle_error.contents.as(Int32*).value != 0
      raise SingularTorsion.new("degenerate torsion plane") if torsion_error && torsion_error.contents.as(Int32*).value != 0
      raise SingularPair.new("coincident nonbonded endpoints") if pair_error && pair_error.contents.as(Int32*).value != 0
      raise SingularOBC2.new("invalid OBC2 separation or Born radius") if solvent_error && solvent_error.contents.as(Int32*).value != 0
      observed = @buffers[:cursor].contents.as(Int32*).value
      raise "incomplete harmonic window" unless observed == steps
    end

    private def unpack_state(x_key, v_key, f_key, observed)
      x = @buffers[x_key].read(3 * @atoms)
      v = @buffers[v_key].read(3 * @atoms)
      packed = @buffers[f_key].read(4 * @atoms)
      unless x.all?(&.finite?) && v.all?(&.finite?) && packed.all?(&.finite?)
        raise "non-finite harmonic state"
      end
      unpack_arrays(x, v, packed, observed, 0, 0)
    end

    private def unpack_arrays(x, v, packed, observed, xyz_offset, force_offset)
      width = 3 * @lane_atoms
      Array.new(@replicas) do |lane|
        start = lane * width
        forces = Array.new(width) do |i|
          global = start + i
          packed[force_offset + global + global // 3]
        end
        energy = @lane_atoms.times.sum(0.0) { |i| packed[force_offset + 4 * (lane * @lane_atoms + i) + 3].to_f64 }
        State.new(x[xyz_offset + start, width], v[xyz_offset + start, width], forces, energy, observed)
      end
    end

    # Topology and mixing are constant for the entire window. The device
    # evaluates each radial interaction once and gather mirrors its force.
    private def pack_pairs(particles, exceptions, incidence, slot)
      overrides = {} of Tuple(Int32, Int32) => PairException
      particles.each do |p|
        check_pair_params(p.charge, p.sigma_nm, p.epsilon)
      end
      exceptions.each do |ex|
        a, b = ex.a, ex.b
        a, b = b, a if a > b
        unless lane_atom?(a) && lane_atom?(b) && a != b && !overrides.has_key?({a, b})
          raise ArgumentError.new("invalid or duplicate pair exception")
        end
        check_pair_params(ex.charge_product, ex.sigma_nm, ex.epsilon)
        overrides[{a, b}] = ex
      end
      ends = [] of Int32
      params = [] of Float32
      @replicas.times do |lane|
        shift = lane * @lane_atoms
        particles.each_with_index do |p, a|
          (a + 1...particles.size).each do |b|
            if ex = overrides[{a, b}]?
              product, sigma, epsilon = ex.charge_product, ex.sigma_nm, ex.epsilon
            else
              q = particles[b]
              product = p.charge * q.charge
              sigma = 0.5 * (p.sigma_nm + q.sigma_nm)
              epsilon = Math.sqrt(p.epsilon * q.epsilon)
            end
            ends << a + shift << b + shift
            # Repeating one rounded coefficient across many instances of a
            # charge pair biases the energy even with perfect summation.
            coefficient = COULOMB * product
            hi = scalar(coefficient)
            params << hi << scalar(sigma) << scalar(4.0 * epsilon) << scalar(coefficient - hi.to_f64)
            slot += 1
            incidence[a + shift] << slot
            incidence[b + shift] << -slot
          end
        end
      end
      {ends, params}
    end

    private def check_pair_params(charge, sigma, epsilon)
      unless charge.finite? && sigma.finite? && epsilon.finite? && sigma >= 0 && epsilon >= 0
        raise ArgumentError.new("invalid nonbonded parameters")
      end
    end

    private def submit(steps)
      cmd = Metal::CommandBuffer.new
      begin
        @initial.encode(cmd)
        steps.times { @step.encode(cmd) }
        cmd.commit_and_wait
      ensure
        cmd.discard unless cmd.committed?
      end
    end

    private def valid_atom?(i)
      0 <= i < @atoms
    end

    private def lane_atom?(i)
      0 <= i < @lane_atoms
    end

    private def scalar(v)
      value = v.to_f32
      raise ArgumentError.new("expected a finite Float32") unless value.finite?
      value
    end

    private def reserve(name, words, mode = StorageMode::Shared)
      @buffers[name] = MetalBuffer.new(4_i64 * words, mode)
    end

    private def upload(name, data : Array(Int32) | Array(Float32))
      reserve(name, data.size).write_bytes(data.to_unsafe.as(UInt8*), 4_i64 * data.size)
    end

    private def pipeline(name)
      Metal::PipelineCache.get_or_compile(name, SOURCE)
    end

    private def add_forces(graph, layout)
      edges, angles, torsions = layout[:edges], layout[:angles], layout[:torsions]
      angle_start, slots, offset = layout[:angle_start], layout[:slots], layout[:offset]
      if edges > 0
        graph.add_op(pipeline("physics_bonds")) do |op|
          op.buffer(@buffers[:x], 0).buffer(@buffers[:ends], 1).buffer(@buffers[:params], 2)
          op.buffer(@buffers[:scratch], 3, Access::Write, 0_i64, 16_i64 * edges)
          op.buffer(@buffers[:singular], 4, Access::ReadWrite)
          op.dispatch_1d(edges, 64)
        end
      end
      if angles > 0
        graph.add_op(pipeline("physics_angles")) do |op|
          op.buffer(@buffers[:x], 0).buffer(@buffers[:triplets], 1).buffer(@buffers[:angle_params], 2)
          op.buffer(@buffers[:scratch], 3, Access::Write, 16_i64 * angle_start, 48_i64 * angles)
          op.buffer(@buffers[:singular_angle], 4, Access::ReadWrite)
          op.dispatch_1d(angles, 64)
        end
      end
      if torsions > 0
        graph.add_op(pipeline("physics_torsions")) do |op|
          op.buffer(@buffers[:x], 0).buffer(@buffers[:quartets], 1).buffer(@buffers[:torsion_params], 2)
          op.buffer(@buffers[:scratch], 3, Access::Write, 16_i64 * layout[:torsion_start], 64_i64 * torsions)
          op.buffer(@buffers[:singular_torsion], 4, Access::ReadWrite)
          op.dispatch_1d(torsions, 64)
        end
      end
      if layout[:pairs] > 0
        graph.add_op(pipeline("physics_nonbonded")) do |op|
          op.buffer(@buffers[:x], 0).buffer(@buffers[:pair_ends], 1).buffer(@buffers[:pair_params], 2)
          op.buffer(@buffers[:scratch], 3, Access::Write, 16_i64 * layout[:pair_start], 16_i64 * layout[:pairs])
          op.buffer(@buffers[:singular_pair], 4, Access::ReadWrite)
          op.dispatch_1d(layout[:pairs], 64)
        end
      end
      add_obc2(graph, layout) if @buffers.has_key?(:obc2)
      graph.add_op(pipeline("physics_tether")) do |op|
        op.buffer(@buffers[:x], 0).buffer(@buffers[:target], 1).buffer(@buffers[:atom], 2)
        op.buffer(@buffers[:scratch], 3, Access::Write, offset, 16_i64 * @atoms)
        op.value(@lane_atoms.to_u32, 4)
        op.dispatch_1d(@atoms, 64)
      end
      graph.add_op(pipeline("physics_gather")) do |op|
        op.buffer(@buffers[:scratch], 0, Access::Read, 0_i64, 16_i64 * slots)
        op.buffer(@buffers[:scratch], 1, Access::Read, offset, 16_i64 * @atoms)
        op.buffer(@buffers[:offsets], 2).buffer(@buffers[:ids], 3)
        op.buffer(@buffers[:forces], 4, Access::Write)
        op.dispatch_1d(@atoms, 64)
      end
    end

    # The three dispatches share the same coordinates. Scratch dependencies
    # order the two chain-rule passes before the usual force gather.
    private def add_obc2(graph, layout)
      scratch = @buffers[:scratch]
      graph.add_op(pipeline("physics_obc2_radii")) do |op|
        op.buffer(@buffers[:x], 0).buffer(@buffers[:obc2], 1)
        op.buffer(scratch, 2, Access::Write, layout[:born], 8_i64 * @atoms)
        op.buffer(@buffers[:singular_obc2], 3, Access::ReadWrite)
        op.value(@lane_atoms.to_u32, 4)
        op.dispatch_1d(@atoms, 64)
      end
      graph.add_op(pipeline("physics_obc2_energy")) do |op|
        op.buffer(@buffers[:x], 0).buffer(@buffers[:obc2], 1)
        op.buffer(scratch, 2, Access::Read, layout[:born], 8_i64 * @atoms)
        op.buffer(scratch, 3, Access::Write, layout[:chain], 4_i64 * @atoms)
        op.buffer(scratch, 4, Access::Write, layout[:solvent], 16_i64 * @atoms)
        op.value(@lane_atoms.to_u32, 5)
        op.dispatch_1d(@atoms, 64)
      end
      graph.add_op(pipeline("physics_obc2_chain")) do |op|
        op.buffer(@buffers[:x], 0).buffer(@buffers[:obc2], 1)
        op.buffer(scratch, 2, Access::Read, layout[:chain], 4_i64 * @atoms)
        op.buffer(scratch, 3, Access::ReadWrite, layout[:solvent], 16_i64 * @atoms)
        op.value(@lane_atoms.to_u32, 4)
        op.dispatch_1d(@atoms, 64)
      end
    end

    private def add_drift(half_dt, decay)
      @step.add_op(pipeline(@philox_seed ? "physics_baoa_philox" : "physics_baoa")) do |op|
        op.buffer(@buffers[:x], 0, Access::ReadWrite).buffer(@buffers[:v], 1, Access::ReadWrite)
        op.buffer(@buffers[:forces], 2).buffer(@buffers[:coeff], 3)
        op.buffer(@buffers[:noise], 4).buffer(@buffers[:cursor], 5)
        op.value(half_dt, 6).value(decay, 7)
        op.value(@lane_atoms.to_u32, 8) if @philox_seed
        op.dispatch_1d(@atoms, 64)
      end
    end

    private def add_finish
      @step.add_op(pipeline("physics_finish")) do |op|
        op.buffer(@buffers[:v], 0, Access::ReadWrite).buffer(@buffers[:forces], 1)
        op.buffer(@buffers[:coeff], 2).buffer(@buffers[:cursor], 3, Access::ReadWrite)
        op.dispatch_1d(@atoms, 64)
      end
    end
  end
end
