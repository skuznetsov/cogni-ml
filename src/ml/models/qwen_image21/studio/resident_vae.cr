require "../vae_worker_protocol"

module ML::QwenImage21::Studio
  # One private worker for the Studio's serial job slot. The worker loads on
  # the first request and does not hold the Metal lease while idle.
  class ResidentVae
    alias Checkpoint = Tuple(File::Info, File::Info)

    # Process drains this sink while the worker runs. Keep enough stderr for
    # the last Metal or decoder error without retaining profiling output.
    private class StderrTail < IO
      @bytes = Bytes.new(4096)
      @size = 0

      def read(slice : Bytes) : NoReturn
        raise IO::Error.new("VAE stderr buffer is write-only")
      end

      def write(slice : Bytes) : Nil
        if slice.size >= @bytes.size
          @bytes.copy_from(slice[-@bytes.size, @bytes.size])
          @size = @bytes.size
        else
          kept = Math.min(@size, @bytes.size - slice.size)
          @bytes[0, kept].move_from(@bytes[@size - kept, kept])
          @bytes[kept, slice.size].copy_from(slice)
          @size = kept + slice.size
        end
      end

      def snapshot : String
        String.new(@bytes[0, @size]).scrub
      end
    end

    @process : Process?
    @stderr : StderrTail?
    @checkpoint : Checkpoint?
    @closed = false
    @mutex = Mutex.new

    def initialize(@executable : String, @model_dir : String, @cwd : String)
    end

    def decode(request : VaeWorkerProtocol::Request, *, failure_log : IO? = nil) : {Int64, VaeWorkerProtocol::Reply}
      stage = :start
      process = @mutex.synchronize do
        raise IO::Error.new("Qwen VAE worker is closed") if @closed
        checkpoint = checkpoint_info
        unless same_checkpoint?(checkpoint)
          stop
          @checkpoint = checkpoint
        end
        @process ||= begin
          stderr = StderrTail.new
          child = Process.new(@executable, ["--worker", @model_dir],
            chdir: @cwd, input: Process::Redirect::Pipe, output: Process::Redirect::Pipe, error: stderr)
          @stderr = stderr
          child
        end
      end

      stage = :send
      process.input.puts request.to_json
      process.input.flush
      stage = :receive
      unless line = process.output.gets
        stage = :eof
        raise IO::Error.new("Qwen VAE worker exited before replying")
      end
      stage = :reply
      reply = VaeWorkerProtocol::Reply.from_json(line)
      stage = :output
      raise IO::Error.new("Qwen VAE worker replied without a PNG") unless File.file?(request.output)
      {process.pid.to_i64, reply}
    rescue ex
      @mutex.synchronize do
        if process && @process == process
          stop(stage: stage, failure_log: failure_log)
        else
          failure_log.try(&.puts("vae_worker_failure=#{stage}"))
        end
      end
      raise ex
    end

    def unload : Nil
      @mutex.synchronize { stop }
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

    private def stop(*, stage : Symbol? = nil, failure_log : IO? = nil) : Nil
      if process = @process
        @process = nil
        stderr, @stderr = @stderr, nil
        if stage == :eof || stage == :send
          # Process exit and pipe closure can be observed in either order.
          # Give a dying child time to report its status before sending KILL.
          deadline = Time.instant + 250.milliseconds
          while process.exists? && Time.instant < deadline
            sleep 5.milliseconds
          end
        end
        kill_sent = false
        begin
          if process.exists?
            process.terminate(graceful: false)
            kill_sent = true
          end
        rescue ex : RuntimeError | IO::Error
          # The child can exit between the existence check and the signal.
          raise ex if process.exists?
        end
        status = process.wait
        if log = failure_log
          if stderr && !(detail = stderr.snapshot).empty?
            log.puts "vae_worker_stderr_tail:"
            log.puts detail
          end
          log.puts "vae_worker_failure=#{stage} vae_worker_pid=#{process.pid} vae_worker_kill_sent=#{kill_sent}"
          if signal = status.exit_signal?
            log.puts "vae_worker_exit_signal=#{signal}"
          else
            log.puts "vae_worker_exit_code=#{status.exit_code}"
          end
        end
      end
    end
  end
end
