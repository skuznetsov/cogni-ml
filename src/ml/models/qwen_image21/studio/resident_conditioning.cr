require "../conditioning_worker_protocol"

module ML::QwenImage21::Studio
  # The Store serializes image jobs. Only their active model may own a
  # conditioning worker, including while the Studio is idle between jobs.
  class ResidentConditioning
    @process : Process?
    @model : String?
    @closed = false
    @mutex = Mutex.new

    def initialize(@cwd : String)
    end

    def switch_to(model : String) : Nil
      @mutex.synchronize { switch_unlocked(model) }
    end

    def prepare(model : String, executable : String, model_dir : String,
                request : ConditioningWorkerProtocol::Request, log : IO) : Int64
      process = @mutex.synchronize do
        raise IO::Error.new("Resident conditioning worker is closed") if @closed
        switch_unlocked(model)
        @process ||= Process.new(executable, ["--studio-worker", model_dir], chdir: @cwd,
          input: Process::Redirect::Pipe, output: Process::Redirect::Pipe)
      end

      process.input.puts request.to_json
      process.input.flush
      while line = process.output.gets
        if line.starts_with?(ConditioningWorkerProtocol::REPLY_PREFIX)
          raise IO::Error.new("Invalid resident conditioning reply") unless line == ConditioningWorkerProtocol::SUCCESS
          names = model == "qwen-image21" ? %w[qwen_image21_conditioning.json qwen_image21_conditioning.bin] : %w[input.safetensors]
          unless names.all? { |name| File.file?(File.join(request.output_dir, name)) }
            raise IO::Error.new("Resident conditioning worker replied without a bundle")
          end
          return process.pid.to_i64
        end
        log.puts line
      end
      raise IO::Error.new("Resident conditioning worker exited before replying")
    rescue ex
      @mutex.synchronize { stop if @process == process }
      raise ex
    end

    def close : Nil
      @mutex.synchronize do
        @closed = true
        stop
      end
    end

    private def switch_unlocked(model : String) : Nil
      if @model != model
        stop
        @model = model
      end
    end

    private def stop : Nil
      if process = @process
        @process = nil
        begin
          process.terminate(graceful: false) if process.exists?
        rescue ex : RuntimeError | IO::Error
          raise ex if process.exists?
        end
        process.wait
      end
    end
  end
end
