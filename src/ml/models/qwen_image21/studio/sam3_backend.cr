require "../../../core/png_decode"
require "./store"

module ML::QwenImage21::Studio
  class SAM3Backend
    class UnavailableError < Exception
    end

    record Point, x : Int32, y : Int32, label : Int32

    MAX_POINTS   = 16
    DEADLINE     = 90.seconds
    BUNDLE_FILES = %w[model.safetensors vocab.json merges.txt]
    @executable : String?
    @model : String?

    def initialize
      @executable = ENV["SAM3_CLICK_BIN"]?.try { |path| File.expand_path(path) unless path.empty? }
      @model = ENV["SAM3_MODEL_BUNDLE"]?.try { |path| File.expand_path(path) unless path.empty? }
      @mutex = Mutex.new
      @process = nil.as(Process?)
      @closed = false
    end

    def available? : Bool
      executable = @executable
      model = @model
      return false unless executable && model && File.file?(executable) && File::Info.executable?(executable)
      BUNDLE_FILES.all? { |file| File.file?(File.join(model, file)) }
    end

    def preview(source : Store::SelectionSource, points : Array(Point), directory : String) : Bytes
      raise UnavailableError.new("native SAM 3 is unavailable") unless available?

      FileUtils.mkdir_p(directory)
      output = File.join(directory, "mask.png")
      args = ["--model", @model.not_nil!, "--image", source.path]
      points.each do |point|
        sign = point.label == 1 ? '+' : '-'
        args.concat(["--point", "#{sign}#{point.x},#{point.y}"])
      end
      args.concat(["--output", output])

      process = @mutex.synchronize do
        raise UnavailableError.new("native SAM 3 is shutting down") if @closed
        @process = Process.new(@executable.not_nil!, args, output: Process::Redirect::Close, error: STDERR)
      end
      status = wait_for(process)
      raise "SAM 3 click selection failed (exit status #{status.exit_code})" unless status.success?

      unless File.file?(output) && File.size(output) <= Store::MAX_SNAPSHOT_BYTES
        raise "SAM 3 returned a missing or oversized mask"
      end
      mask = ML::PNG.read_gray8(output, max_side: 4096)
      unless mask[:width] == source.width && mask[:height] == source.height
        raise "SAM 3 mask dimensions do not match the current image"
      end
      File.read(output).to_slice
    rescue ex : ArgumentError | IO::Error
      raise Exception.new("SAM 3 could not produce a valid mask", cause: ex)
    ensure
      @mutex.synchronize { @process = nil if @process == process }
      FileUtils.rm_rf(directory) if File.directory?(directory)
    end

    def close : Nil
      @mutex.synchronize do
        @closed = true
        @process.try { |process| process.terminate }
      rescue IO::Error
      end
    end

    private def wait_for(process : Process) : Process::Status
      result = Channel(Process::Status | Exception).new(1)
      spawn do
        begin
          result.send(process.wait)
        rescue ex
          result.send(ex)
        end
      end

      select
      when status = result.receive
        raise status if status.is_a?(Exception)
        status
      when timeout(DEADLINE)
        begin
          process.signal(Signal::KILL)
        rescue IO::Error
        end
        result.receive
        raise "SAM 3 click selection timed out"
      end
    end
  end
end
