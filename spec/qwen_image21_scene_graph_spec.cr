require "spec"
require "../src/ml/models/qwen_image21/studio/scene_graph"

alias LabGraph = ML::QwenImage21::Studio::SceneGraph

describe LabGraph do
  it "rejects invalid and unbounded scene parameters" do
    [Float64::NAN, Float64::INFINITY, 17.0, 175.0].each do |x|
      expect_raises(ArgumentError) { LabGraph.new(x: x) }
    end
    expect_raises(ArgumentError) { LabGraph.new(z: 39.0) }
    expect_raises(ArgumentError) { LabGraph.new(elevation: 0.0) }
    expect_raises(ArgumentError) { LabGraph.new(azimuth: 181.0) }
  end

  it "casts separately onto the raised slab and table at equal camera projection" do
    # Shadow to the left. Height 80 and slope 1 put the centers 60 and 80
    # units to the left of the ball. The slab starts at x=85.
    scene = LabGraph.new(x: 151.0, y: 90.0, z: 80.0, azimuth: 180.0, elevation: 45.0)
    scene.sample(93.0, 90.0).slab.should be_true
    scene.sample(93.0, 90.0).shadow.should be > 0.95
    scene.sample(60.0, 90.0).slab.should be_false
    # The slab itself blocks light between x=65 and x=85.
    scene.sample(60.0, 90.0).shadow.should be > 0.95
    scene.sample(77.0, 90.0).clear.should eq(0.0)
    scene.sample(77.0, 90.0).shadow.should eq(0.0)
    scene.sample(34.0, 90.0).shadow.should eq(0.0)
    scene.sample(151.0, 90.0).ball.should eq(1.0)
  end

  it "agrees with independent 3D intersections for diagonal lights and clipped shadows" do
    # Intersect an upward ray with the actual box and sphere instead of
    # projecting either outline onto the receivers as the renderer does.
    [-135.0, -37.0, 48.0, 151.0].each do |azimuth|
      graph = LabGraph.new(x: 99.0, y: 86.0, z: 66.0, azimuth: azimuth, elevation: 45.0)
      angle = azimuth * Math::PI / 180
      (0...192).step(7) do |i|
        (0...192).step(7) do |j|
          u, v = i + 0.5, j + 0.5
          on_slab = u.in?(85.0...166.0) && v.in?(28.0...158.0)
          clear = shadow = 0
          13.times do |k|
            r = k == 0 ? 0.0 : (k <= 6 ? 0.047 : 0.087)
            phi = (k - 1)*Math::PI / 3 + (k > 6 ? Math::PI / 6 : 0.0)
            a = -Math.cos(angle) - r*Math.cos(phi)
            b = -Math.sin(angle) - r*Math.sin(phi)
            unless on_slab
              x0, x1 = [(85 - u)/a, (166 - u)/a].minmax
              y0, y1 = [(28 - v)/b, (158 - v)/b].minmax
              next if [x0, y0, 0.0].max <= [x1, y1, 20.0].min
            end
            clear += 1
            dx, dy, dz = 99 - u, 86 - v, (on_slab ? 46.0 : 66.0)
            t = (dx*a + dy*b + dz) / (a*a + b*b + 1)
            shadow += 1 if t > 0 && (dx - t*a)**2 + (dy - t*b)**2 + (dz - t)**2 < 18**2
          end
          hit = graph.sample(u, v)
          hit.clear.should eq(clear / 13.0)
          hit.shadow.should eq(shadow / 13.0)
        end
      end
    end
  end

  it "changes the shadow independently of the camera silhouette and rejects stale projections" do
    a = LabGraph.new(x: 40.0, y: 94.0, z: 52.0, azimuth: 0.0)
    b = LabGraph.new(x: 40.0, y: 94.0, z: 102.0, azimuth: 0.0)
    a.sample(122.0, 94.0).shadow.should eq(0.0)
    b.sample(122.0, 94.0).shadow.should eq(1.0)
    a.sample(40.0, 94.0).ball.should eq(b.sample(40.0, 94.0).ball)
    a.features.should_not eq(b.features)
    make = -> { LabGraph.new(x: 40.0, y: 94.0, z: 52.0, azimuth: 0.0) }
    make.call.features.should eq(a.features)
    make.call.rgba(192).should eq(a.rgba(192))
    a.features.size.should eq(96 * 96 * 6)
    a.features.all? { |f| f.finite? && f.in?(0.0..1.0) }.should be_true
    a.rgba(512).size.should eq(512 * 512 * 4)
  end
end
