require "../vae_worker_protocol"

module ML::QwenImage21::Studio
  # One private worker for the Studio's serial job slot. The worker loads on
  # the first request and does not hold the Metal lease while idle.
  class ResidentVae
    alias Checkpoint = Tuple(File::Info, File::Info)

    @process : Process?
    @checkpoint : Checkpoint?
    @closed = false
    @mutex = Mutex.new

    def initialize(@executable : String, @model_dir : String, @cwd : String)
    end

    def decode(request : VaeWorkerProtocol::Request) : {Int64, VaeWorkerProtocol::Reply}
      process = @mutex.synchronize do
        raise IO::Error.new("Qwen VAE worker is closed") if @closed
        checkpoint = checkpoint_info
        unless same_checkpoint?(checkpoint)
          stop
          @checkpoint = checkpoint
        end
        @process ||= Process.new(@executable, ["--worker", @model_dir],
          chdir: @cwd, input: Process::Redirect::Pipe, output: Process::Redirect::Pipe)
      end

      process.input.puts request.to_json
      process.input.flush
      line = process.output.gets || raise IO::Error.new("Qwen VAE worker exited before replying")
      reply = VaeWorkerProtocol::Reply.from_json(line)
      raise IO::Error.new("Qwen VAE worker replied without a PNG") unless File.file?(request.output)
      {process.pid.to_i64, reply}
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

    private def checkpoint_info : Checkpoint
      vae = File.join(@model_dir, "vae")
      {File.info(File.join(vae, "config.json")), File.info(File.join(vae, "diffusion_pytorch_model.safetensors"))}
    end

    private def same_checkpoint?(current : Checkpoint) : Bool
      last = @checkpoint || return false
      current.zip(last).all? do |(now, previous)|
        now.same_file?(previous) && now.size == previous.size && now.modification_time == previous.modification_time
      end
    end

    private def stop : Nil
      if process = @process
        @process = nil
        begin
          process.terminate(graceful: false) if process.exists?
        rescue ex : RuntimeError | IO::Error
          # The child can exit between the existence check and the signal.
          raise ex if process.exists?
        end
        process.wait
      end
    end
  end
end
