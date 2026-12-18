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
    @mutex = Mutex.new
    @closed = false
    @worker : Process?
    @one_shot : Process?
    @idle : Channel(Nil)?
    @signature : Array(File::Info)?
    @supported : Bool?

    def initialize(@deadline : Time::Span = DEADLINE, @idle_timeout : Time::Span = 2.minutes)
      @executable = ENV["SAM3_CLICK_BIN"]?.try { |path| File.expand_path(path) unless path.empty? }
      @model = ENV["SAM3_MODEL_BUNDLE"]?.try { |path| File.expand_path(path) unless path.empty? }
      @mode = ENV["SAM3_RESIDENT"]? || "auto"
    end

    def available? : Bool
      executable = @executable
      model = @model
      return false unless executable && model && File.file?(executable) && File::Info.executable?(executable)
      BUNDLE_FILES.all? { |file| File.file?(File.join(model, file)) }
    end

    # The Store's selection lease serializes requests with all native jobs.
    # Only immutable revision paths are sent to the embedding cache.
    def preview(source : Store::SelectionSource, points : Array(Point), directory : String) : Bytes
      raise UnavailableError.new("native SAM 3 is unavailable") unless available?
      FileUtils.mkdir_p(directory)
      output = File.join(directory, "mask.png")
      clicks = points.map { |point| "#{point.label == 1 ? '+' : '-'}#{point.x},#{point.y}" }
      if resident?
        request_worker(source.path, clicks, output)
      else
        args = ["--model", @model.not_nil!, "--image", source.path]
        clicks.each { |point| args.concat(["--point", point]) }
        args.concat(["--output", output])
        status = run_once(args)
        raise "SAM 3 click selection failed (exit status #{status.exit_code})" unless status.success?
      end

      unless File.file?(output) && File.size(output) <= Store::MAX_SNAPSHOT_BYTES
        raise "SAM 3 returned a missing or oversized mask"
      end
      mask = ML::PNG.read_gray8(output, max_side: 4096)
      unless mask[:width] == source.width && mask[:height] == source.height
        raise "SAM 3 mask dimensions do not match the current image"
      end
      bytes = File.read(output).to_slice
      schedule_release
      bytes
    rescue ex : UnavailableError
      raise ex
    rescue ex
      release
      raise Exception.new("SAM 3 could not produce a valid mask", cause: ex)
    ensure
      FileUtils.rm_rf(directory) if File.directory?(directory)
    end

    def release : Nil
      @mutex.synchronize { stop_worker }
    end

    def close : Nil
      @mutex.synchronize do
        @closed = true
        stop_worker
        # run_once has its own waiter.
        @one_shot.try { |child| kill(child) }
      end
    end

    private def resident? : Bool
      return false if @mode == "0"
      current = [File.info(@executable.not_nil!)] + BUNDLE_FILES.map { |name| File.info(File.join(@model.not_nil!, name)) }
      previous = @signature
      unless previous && current.zip(previous).all? { |a, b| a.same_file?(b) && a.size == b.size && a.modification_time == b.modification_time }
        release
        @signature = current
        @supported = nil
      end
      return true if @mode == "1"
      # Probe an older helper once. Never retry a failed worker request as a
      # legacy call: it would hide corruption or charge a second deadline.
      if @supported.nil?
        help = IO::Memory.new
        @supported = run_once(["--help"], help).success? && help.to_s.includes?("--worker")
      end
      @supported == true
    end

    private def request_worker(image : String, points : Array(String), output : String) : Nil
      process = @mutex.synchronize do
        raise UnavailableError.new("native SAM 3 is shutting down") if @closed
        cancel_idle
        @worker ||= Process.new(@executable.not_nil!, ["--model", @model.not_nil!, "--worker"],
          input: Process::Redirect::Pipe, output: Process::Redirect::Pipe, error: STDERR)
      end
      id = UUID.random.to_s
      result = Channel(String? | Exception).new(1)
      spawn do
        begin
          process.input.puts({id: id, image: image, output: output, points: points}.to_json)
          process.input.flush
          result.send(process.output.gets(4096))
        rescue ex
          result.send(ex)
        end
      end
      select
      when line = result.receive
        raise line if line.is_a?(Exception)
        raise "SAM 3 worker reply missing or truncated" unless line && line.ends_with?('\n')
        reply = JSON.parse(line)
        unless reply["id"].as_s == id && reply["ok"].as_bool
          raise "SAM 3 worker rejected the request or returned a stale reply"
        end
      when timeout(@deadline)
        raise "SAM 3 worker timed out"
      end
    end

    private def schedule_release : Nil
      @mutex.synchronize do
        return unless @worker
        timer = Channel(Nil).new
        @idle = timer
        spawn do
          select
          when timer.receive?
          when timeout(@idle_timeout)
            @mutex.synchronize { stop_worker if @idle == timer }
          end
        end
      end
    end

    private def cancel_idle : Nil
      @idle.try(&.close)
      @idle = nil
    end

    private def stop_worker : Nil
      cancel_idle
      if process = @worker
        @worker = nil
        kill(process)
        process.wait
      end
    end

    private def kill(process : Process) : Nil
      process.terminate(graceful: false) if process.exists?
    rescue ex : IO::Error | RuntimeError
      raise ex if process.exists?
    end

    private def run_once(args : Array(String), help : IO::Memory? = nil) : Process::Status
      process = @mutex.synchronize do
        raise UnavailableError.new("native SAM 3 is shutting down") if @closed
        @one_shot = Process.new(@executable.not_nil!, args,
          output: help || Process::Redirect::Close, error: help ? Process::Redirect::Close : STDERR)
      end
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
      when timeout(@deadline)
        kill(process)
        result.receive
        raise "SAM 3 click selection timed out"
      end
    ensure
      @mutex.synchronize { @one_shot = nil if @one_shot == process }
    end
  end
end
