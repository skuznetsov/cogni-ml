require "json"

# Palm-conditioned inference for the exported Qwen4 spatial readout.
class Qwen4VisionClick
  WIDTH = 1152
  ROWS  =  256
  RANK  =    8

  getter block : Int32

  @axes : Array(Array(Float64))
  @mean : Array(Float64)
  @scale : Array(Float64)
  @weights : Array(Array(Float64))
  @cache = {} of String => Array(Array(Float64))

  def initialize(readout_path : String, @taps_dir : String? = nil)
    data = JSON.parse(File.read(readout_path)).as_h
    @block = data["block"].as_i
    raise ArgumentError.new("invalid block") unless 0 <= @block < 27
    @axes = matrix(data["axes"], WIDTH, RANK)
    @mean = vector(data["mean"], 30)
    @scale = vector(data["scale"], 30)
    raise ArgumentError.new("scale must be positive") unless @scale.all? { |x| x > 0 }
    @weights = matrix(data["weights"], 30, 2)
  end

  private def vector(value : JSON::Any, size : Int32) : Array(Float64)
    items = value.as_a
    raise ArgumentError.new("invalid vector length") unless items.size == size
    items.map do |v|
      number = v.as_f? || v.as_i64?.try(&.to_f64) || raise ArgumentError.new("expected number")
      raise ArgumentError.new("nonfinite number") unless number.finite?
      number
    end
  end

  private def matrix(value : JSON::Any, rows : Int32, cols : Int32) : Array(Array(Float64))
    items = value.as_a
    raise ArgumentError.new("invalid matrix length") unless items.size == rows
    items.map { |v| vector(v, cols) }
  end

  # Captured rows are in native 2x2 merge-group order. Center each channel
  # across spatial positions, normalize each row, then project onto the axes.
  def project(captured : Array(Float32)) : Array(Array(Float64))
    raise ArgumentError.new("invalid capture size") unless captured.size == ROWS * WIDTH
    raise ArgumentError.new("nonfinite capture") unless captured.all?(&.finite?)
    mean = Array(Float64).new(WIDTH, 0.0)
    ROWS.times do |row|
      offset = row * WIDTH
      WIDTH.times { |c| mean[c] += captured[offset + c].to_f64 / ROWS }
    end
    Array(Array(Float64)).new(ROWS) do |row|
      y = (row // 16)
      x = row % 16
      native = ((y // 2 * 8 + x // 2) * 4 + y % 2 * 2 + x % 2) * WIDTH
      centered = Array(Float64).new(WIDTH) { |c| captured[native + c].to_f64 - mean[c] }
      norm = Math.max(Math.sqrt(centered.sum { |v| v * v }), 1e-7)
      Array(Float64).new(RANK) do |k|
        total = 0.0
        WIDTH.times { |c| total += centered[c] / norm * @axes[c][k] }
        total
      end
    end
  end

  def click(id : String, palm : Array(Float64)) : NamedTuple(elbow: Array(Float64), shoulder: Array(Float64))
    raise ArgumentError.new("invalid capture id") unless id.matches?(/\A[a-zA-Z0-9_-]+\z/)
    z = @cache[id]? || begin
      dir = @taps_dir || raise ArgumentError.new("missing taps directory")
      path = File.join(dir, "#{id}.layer#{@block}.f32")
      raise ArgumentError.new("invalid tap size") unless File.size(path) == ROWS * WIDTH * 4
      captured = File.open(path, "rb") do |io|
        Array(Float32).new(ROWS * WIDTH) { io.read_bytes(Float32, IO::ByteFormat::LittleEndian) }
      end
      @cache[id] = project(captured)
    end
    localize(z, palm)
  end

  # Use a capture returned by the native vision encoder directly.
  def click(captured : Array(Float32), palm : Array(Float64)) : NamedTuple(elbow: Array(Float64), shoulder: Array(Float64))
    localize(project(captured), palm)
  end

  # Accept projected native captures for reuse without file I/O.
  def localize(z : Array(Array(Float64)), palm : Array(Float64)) : NamedTuple(elbow: Array(Float64), shoulder: Array(Float64))
    raise ArgumentError.new("invalid palm") unless palm.size == 2 && palm.all? { |v| v.finite? && v >= 0 && v <= 191 }
    unless z.size == ROWS && z.all? { |r| r.size == RANK && r.all?(&.finite?) }
      raise ArgumentError.new("invalid projection")
    end
    px, py = palm
    sx = 95.5 - px
    sy = 95.5 - py
    sn = Math.max(Math.sqrt(sx * sx + sy * sy), 1.0)
    sx /= sn
    sy /= sn
    source = 0
    best_distance = Float64::INFINITY
    ROWS.times do |row|
      dx = (row % 16 * 12 + 5.5) - px
      dy = (row // 16 * 12 + 5.5) - py
      d = dx * dx + dy * dy
      if d < best_distance
        best_distance = d
        source = row
      end
    end
    scores = Array(Array(Float64)).new(ROWS) do |row|
      dx = (row % 16 * 12 + 5.5) - px
      dy = (row // 16 * 12 + 5.5) - py
      along = dx * sx + dy * sy
      across = -dx * sy + dy * sx
      radius = Math.sqrt(dx * dx + dy * dy)
      f = [1.0, dx / 96, dy / 96, along / 96, across.abs / 96]
      [24, 48, 72].each do |r|
        [-1, 0, 1].each do |a|
          f << Math.exp(-0.5 * ((radius - r) / 16)**2 - 0.5 * ((along - a * radius) / 22)**2)
        end
      end
      RANK.times { |k| f << z[row][k] }
      RANK.times { |k| f << z[row][k] * z[source][k] }
      score = [0.0, 0.0]
      30.times do |k|
        v = (f[k] - @mean[k]) / @scale[k]
        2.times { |j| score[j] += v * @weights[k][j] }
      end
      raise ArgumentError.new("nonfinite score") unless score.all?(&.finite?)
      score
    end
    points = Array(Array(Float64)).new(2) do |j|
      peak = 0
      ROWS.times { |row| peak = row if scores[row][j] > scores[peak][j] }
      total = 0.0
      xsum = 0.0
      ysum = 0.0
      ROWS.times do |row|
        next if (row % 16 - peak % 16).abs > 1 || (row // 16 - peak // 16).abs > 1
        w = Math.exp(2 * (scores[row][j] - scores[peak][j]))
        total += w
        xsum += w * (row % 16 * 12 + 5.5)
        ysum += w * (row // 16 * 12 + 5.5)
      end
      [xsum / total, ysum / total]
    end
    {elbow: points[0], shoulder: points[1]}
  end
end
