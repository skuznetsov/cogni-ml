require "spec"
{% if flag?(:cpu_only) %}
  require "../src/ml"
{% end %}
require "../src/ml/physics/tree_coulomb"

private alias QueueTree = ML::Physics::TreeCoulomb
private alias QueuePair = ML::Physics::HarmonicWindow::PairException

{% unless flag?(:cpu_only) %}
  class ML::Physics::TreeCoulomb
    def queued_spec_stats
      @buffers[:queue_stats].contents.as(UInt32*).to_slice(7).to_a
    end

    def queued_spec_tallies
      @buffers[:tallies].contents.as(UInt32*).to_slice(4*@n).to_a
    end

    def queued_spec_adaptive_widths
      @buffers[:adaptive_widths].contents.as(UInt32*).to_slice(@n).to_a
    end
  end
{% end %}

private def queued_compare(actual, expected)
  norm = Math.sqrt(expected.forces.sum { |v| v.to_f64**2 })
  delta = Math.sqrt(expected.forces.each_with_index.sum { |v, i| (v.to_f64 - actual.forces[i])**2 })
  delta.should be <= Math.max(2e-5, norm * 5e-6)
  actual.energy.should be_close(expected.energy, Math.max(2e-5, expected.energy.abs * 5e-6))
end

private def queued_fixture
  sizes = [15, 16, 32, 33]
  x = sizes.each_with_index.flat_map do |size, group|
    (0...size).flat_map { |i| [group.to_f32 + i*0.01_f32, 0_f32, 0_f32] }
  end.to_a
  q = Array.new(96) { |i| i.even? ? 0.1_f32 : -0.15_f32 }
  {x, q}
end

describe "queued mutual Coulomb near pairs" do
  it "accepts queued SIMD only with mutual positive opening" do
    q = [1_f32, -1_f32]
    expect_raises(ArgumentError) { QueueTree.new(q, near_mode: :queued_simd) }
    expect_raises(ArgumentError) { QueueTree.new(q, mutual: true, theta: 0.0, near_mode: :queued_simd) }
    expect_raises(ArgumentError) { QueueTree.new(q, mutual: true, near_mode: :queued_simd, group_targets: 4) }
    {% unless flag?(:cpu_only) %}
      pending!("no Metal device") unless ML::Metal::Device.init!
      solver = QueueTree.new(q, mutual: true, theta: 0.01, depth: 2, near_mode: :queued_simd)
      begin
        solver.evaluate([0_f32, 0_f32, 0_f32, 1_f32, 0_f32, 0_f32]).energy.should be_close(-138.93545764438198, 1e-4)
      ensure
        solver.close
      end
    {% end %}
  end

  it "accepts queued mode with mutual opening only" do
    q = [1_f32, -1_f32]
    expect_raises(ArgumentError) { QueueTree.new(q, near_mode: :queued) }
    expect_raises(ArgumentError) { QueueTree.new(q, mutual: true, theta: 0.0, near_mode: :queued) }
    expect_raises(ArgumentError) { QueueTree.new(q, mutual: true, near_mode: :queued, group_targets: 4) }
    {% unless flag?(:cpu_only) %}
      pending!("no Metal device") unless ML::Metal::Device.init!
      solver = QueueTree.new(q, mutual: true, theta: 0.01, depth: 2, near_mode: :queued)
      begin
        result = solver.evaluate([0_f32, 0_f32, 0_f32, 1_f32, 0_f32, 0_f32])
        result.energy.should be_close(-138.93545764438198, 1e-4)
      ensure
        solver.close
      end
    {% end %}
  end

  {% unless flag?(:cpu_only) %}
    it "selects adaptive widths at dense tile boundaries, including a partial final stripe" do
      pending!("no Metal device") unless ML::Metal::Device.init!
      [17, 32, 33, 65, 481].each do |leaves|
        # Opposite corners fix the root box; the remaining cells are distinct.
        cells = [0, 511] + (1...512).map { |i| (73*i) % 512 }.reject { |c| c == 511 }.first(leaves - 2)
        x = cells.flat_map do |cell|
          (0...16).flat_map do |i|
            [(cell % 8).to_f32 + i*0.0005_f32, ((cell // 8) % 8).to_f32, (cell // 64).to_f32]
          end
        end
        q = Array.new(16*leaves) { |i| i.even? ? 0.1_f32 : -0.15_f32 }
        queued = QueueTree.new(q, mutual: true, theta: 0.00001, depth: 3, near_mode: :queued_adaptive)
        direct = QueueTree.new(q, theta: 0.0)
        begin
          result = queued.evaluate(x)
          queued_compare(result, direct.evaluate(x))
          stats = queued.queued_spec_stats
          stats[5].should eq(0)
          stats[6].should eq(leaves)
          widths = queued.queued_spec_adaptive_widths
          active = (leaves + 31) // 32
          # Every leaf has 16 targets, so its first rank is a multiple of 16.
          (0...leaves).each do |leaf|
            (0...16).each do |part|
              widths[16*leaf + part].should eq(part < active ? 1_u32 : 0_u32)
            end
          end
        ensure
          queued.close
          direct.close
        end
      end
    end

    [:queued, :queued_simd, :queued_simd2, :queued_simd4, :queued_simd8, :queued_simd16, :queued_adaptive].each do |mode|
      it "routes only leaves with 16 through 32 sites in #{mode}" do
        pending!("no Metal device") unless ML::Metal::Device.init!
        [15, 16, 32, 33].each do |size|
          # An uncharged outlier fixes the box so all tested sites share one leaf.
          x = (0...size).flat_map { |i| [i*0.01_f32, 0_f32, 0_f32] }
          x.concat([10_f32, 0_f32, 0_f32])
          q = Array.new(size) { |i| i.even? ? 0.1_f32 : -0.15_f32 } + [0_f32]
          queued = QueueTree.new(q, mutual: true, theta: 0.01, depth: 2, near_mode: mode)
          direct = QueueTree.new(q, theta: 0.0)
          begin
            result = queued.evaluate(x)
            result.direct_interactions.should eq(size * (size + 1))
            queued_compare(result, direct.evaluate(x))
            stats = queued.queued_spec_stats
            stats[5].should eq(0)
            stats[6].should eq(size.in?(16, 32) ? 1 : 0)
            if size.in?(16, 32)
              stats[2].should be > 0
              stats[3].should be > 0
              stats[4].should eq(1)
            end
          ensure
            queued.close
            direct.close
          end
        end
      end

      it "reuses only the partition, rebuilding after occupancy changes or explicit force in #{mode}" do
        pending!("no Metal device") unless ML::Metal::Device.init!
        x, q = queued_fixture
        pairs = [QueuePair.new(1, 0, 0.25, 0.0, 0.0),
                 QueuePair.new(15, 16, 0.0, 0.0, 0.0),
                 QueuePair.new(15, 17, 0.125, 0.0, 0.0),
                 QueuePair.new(15, 18, -0.25, 0.0, 0.0),
                 QueuePair.new(15, 19, 0.0, 0.0, 0.0),
                 QueuePair.new(15, 20, 0.375, 0.0, 0.0),
                 QueuePair.new(15, 21, 0.0, 0.0, 0.0),
                 QueuePair.new(31, 15, -0.125, 0.0, 0.0),
                 QueuePair.new(95, 0, 0.375, 0.0, 0.0)]
        queued = QueueTree.new(q, mutual: true, theta: 0.01, depth: 2, near_mode: mode,
          exceptions: pairs, index_exceptions: true, reuse_skin_nm: 0.001)
        direct = QueueTree.new(q, theta: 0.0, exceptions: pairs)
        begin
          first = queued.evaluate(x)
          first.rebuilt.should be_true
          queued_compare(first, direct.evaluate(x))
          initial = queued.queued_spec_stats
          initial[6].should eq(2)
          initial[4].should eq(mode == :queued ? 3 : 4)
          tally = queued.queued_spec_tallies
          if mode != :queued
            # The two dense leaves have 48 sites; each must visit all other
            # dense sites exactly once, with no reciprocal deposits.
            (0...q.size).each do |i|
              tally[4*i].should eq(i >= 15 && i < 63 ? 47 : 0)
              tally[4*i + 1].should eq(0)
              tally[4*i + 2].should eq(0)
            end
            sparse = (0...q.size).sum { |i| tally[4*i + 3].to_i64 }
            sparse.should be > 0
            first.direct_interactions.should eq(2256 + sparse)
          else
            (0...q.size).sum { |i| tally[4*i].to_i64 }.should eq(1128)
            (0...q.size).sum { |i| tally[4*i + 1].to_i64 }.should eq(1128)
          end
          x[3] += 0.0002_f32
          hit = queued.evaluate(x)
          hit.rebuilt.should be_false
          queued_compare(hit, direct.evaluate(x))
          (hit.energy - first.energy).abs.should be > 0.001
          stats = queued.queued_spec_stats
          stats[0].should eq(initial[0])
          stats[1].should eq(initial[1] + 1)
          forced = queued.evaluate(x, force_rebuild: true)
          forced.rebuilt.should be_true
          queued_compare(forced, direct.evaluate(x))
          queued.queued_spec_stats[0].should eq(initial[0] + 1)
          # Move one site from the 16-site leaf to the 33-site leaf.
          x[45] = 3.34_f32
          moved = queued.evaluate(x)
          moved.rebuilt.should be_true
          queued_compare(moved, direct.evaluate(x))
          queued.queued_spec_stats[6].should eq(1)
        ensure
          queued.close
          direct.close
        end
      end

      it "starts each resident window fresh and updates forces on skin hits in #{mode}" do
        pending!("no Metal device") unless ML::Metal::Device.init!
        x, q = queued_fixture
        queued = QueueTree.new(q, mutual: true, theta: 0.01, depth: 2, near_mode: mode, reuse_skin_nm: 0.001)
        reference = QueueTree.new(q, mutual: true, theta: 0.01, depth: 2, near_mode: :hybrid, reuse_skin_nm: 0.001)
        begin
          v = Array.new(x.size, 0_f32)
          v[0] = 0.2_f32
          masses = Array.new(q.size, 1e8_f32)
          2.times do
            actual = queued.run_resident(x, v, masses, 8, 0.001)
            expected = reference.run_resident(x, v, masses, 8, 0.001)
            actual.frames.first.rebuilt.should be_true
            actual.frames.any? { |f| !f.rebuilt }.should be_true
            actual.frames.count(&.rebuilt).should be > 1
            actual.frames.each_with_index do |frame, i|
              other = expected.frames[i]
              frame.rebuilt.should eq(other.rebuilt)
              queued_compare(frame, other)
              frame.positions.each_with_index { |value, k| value.should be_close(other.positions[k], 2e-5) }
            end
          end
        ensure
          queued.close
          reference.close
        end
      end

      it "covers unequal dense leaves and sparse exclusions exactly once in #{mode}" do
        pending!("no Metal device") unless ML::Metal::Device.init!
        # Each octant has its own leaf. The dense leaves have different widths
        # and tile counts, including incomplete tiles and empty partitions.
        sizes = [16, 17, 21, 27, 32, 1, 7, 15]
        x = sizes.each_with_index.flat_map do |size, octant|
          (0...size).flat_map do |i|
            [(octant & 1).to_f32 * 2 + i*0.006_f32,
             ((octant >> 1) & 1).to_f32 * 2, ((octant >> 2) & 1).to_f32 * 2]
          end
        end.to_a
        q = Array.new(sizes.sum) { |i| i.even? ? 0.1_f32 : -0.15_f32 }
        pairs = [QueuePair.new(0, 16, 0.0, 0.0, 0.0),
                 QueuePair.new(4, 55, 0.0, 0.0, 0.0),
                 QueuePair.new(33, 113, 0.0, 0.0, 0.0),
                 QueuePair.new(114, 130, 0.0, 0.0, 0.0),
                 QueuePair.new(8, 120, 0.125, 0.0, 0.0)]
        queued = QueueTree.new(q, mutual: true, theta: 0.01, depth: 2, near_mode: mode,
          exceptions: pairs, index_exceptions: true)
        direct = QueueTree.new(q, theta: 0.0, exceptions: pairs)
        begin
          result = queued.evaluate(x)
          queued_compare(result, direct.evaluate(x))
          stats = queued.queued_spec_stats
          stats[5].should eq(0)
          stats[6].should eq(5)
          if mode != :queued
            tally = queued.queued_spec_tallies
            dense = sizes.select { |size| 16 <= size <= 32 }.sum
            (0...q.size).count { |i| tally[4*i] == dense - 1 }.should eq(dense)
            (0...q.size).each do |i|
              tally[4*i].in?(0, dense - 1).should be_true
              tally[4*i + 1].should eq(0)
              tally[4*i + 2].should eq(0)
            end
            sparse = (0...q.size).sum { |i| tally[4*i + 3].to_i64 }
            sparse.should be > 0
            result.direct_interactions.should eq(dense.to_i64 * (dense - 1) + sparse)
          end
        ensure
          queued.close
          direct.close
        end
      end

      it "keeps all endpoints when queued and fallback tiles cross rank batches in #{mode}" do
        pending!("no Metal device") unless ML::Metal::Device.init!
        # Alternating 16/1 occupancy in Morton order needs 512*512 runs
        # plus at least 512*513/2 tiles, exceeding 32*8704 entries. The near list
        # itself is one continuous span, and the batch ends at rank 8192.
        x = [] of Float32
        1024.times do |cell|
          (cell.even? ? 16 : 1).times do |k|
            x.concat([(cell % 16).to_f32 + k*0.002_f32, ((cell // 16) % 8).to_f32, (cell // 128).to_f32])
          end
        end
        q = Array.new(8704) { |i| i.even? ? 0.1_f32 : -0.15_f32 }
        queued = QueueTree.new(q, mutual: true, theta: 0.01, depth: 4, near_mode: mode, reuse_skin_nm: 0.001)
        direct = QueueTree.new(q, theta: 0.0)
        begin
          2.times do |i|
            result = queued.evaluate(x)
            result.rebuilt.should eq(i.zero?)
            queued_compare(result, direct.evaluate(x))
            stats = queued.queued_spec_stats
            stats[2].should eq(stats[3] + stats[4])
            stats[2].should be <= 32*q.size
            stats[5].should be > 0
            stats[6].should be > 0
            (stats[5] + stats[6]).should eq(512)
            x[0] += 0.0001_f32
          end
        ensure
          queued.close
          direct.close
        end
      end

      it "rewalks overflowing near ranges without losing exception pairs in #{mode}" do
        pending!("no Metal device") unless ML::Metal::Device.init!
        x = (0...16).flat_map { |i| [i*0.001_f32, 0_f32, 0_f32] }
        pairs = [] of QueuePair
        512.times do |i|
          x.concat([i % 8, (i // 8) % 8, i // 64].map { |v| 24.5_f32 + v })
          pairs << QueuePair.new(0, i + 16, 0.25, 0.0, 0.0) if i.even? || i < 32
        end
        x.concat([32_f32, 32_f32, 32_f32])
        q = Array.new(529, 0_f32)
        queued = QueueTree.new(q, mutual: true, near_mode: mode, exceptions: pairs,
          index_exceptions: true, reuse_skin_nm: 0.005)
        direct = QueueTree.new(q, theta: 0.0, exceptions: pairs)
        begin
          expected = direct.evaluate(x)
          2.times do |i|
            result = queued.evaluate(x)
            result.rebuilt.should eq(i.zero?)
            queued_compare(result, expected)
            queued.queued_spec_stats[5].should eq(1)
          end
        ensure
          queued.close
          direct.close
        end
      end
    end
  {% end %}
end
