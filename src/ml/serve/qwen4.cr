require "./qwen4_chat_prompt"
require "./text_output"
require "../models/qwen4/metal/decoder"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  module ML::Serve
    class Qwen4Backend < OpenAI::Backend
      private alias Decoder = GGUF::Qwen4::Metal::Decoder
      private DEFAULT_COMPLETION_TOKENS = 256

      @tokenizer : GGUF::Qwen35Tokenizer
      @chat_prompt : Qwen4ChatPrompt
      @stop_ids : Set(Int32)
      @started = false

      def initialize(@decoder : Decoder, checkpoint : GGUF::Qwen4::Checkpoint, @context : Int32, @mtp : Bool)
        gguf = checkpoint.backbone
        raise ArgumentError.new("Expected a Qwen4 tokenizer") unless gguf.get_string("tokenizer.ggml.pre") == "qwen4"
        @tokenizer = GGUF::Qwen35Tokenizer.from_gguf(gguf, gguf.path)
        unless @tokenizer.native_encoder_available? && @tokenizer.vocab.size == @decoder.vocab_size
          raise ArgumentError.new("Qwen4 tokenizer is incompatible with the output head")
        end
        @chat_prompt = Qwen4ChatPrompt.new(@tokenizer)
        @stop_ids = Set{@tokenizer.eos_id, @tokenizer.pad_id, checkpoint.ple_index.eos_token_id, @chat_prompt.end_id}
      end

      def prepare(input : OpenAI::Input, options : OpenAI::Options) : OpenAI::Generation
        unless options.temperature.zero?
          raise OpenAI::RequestError.new("Qwen4 requires temperature=0", param: "temperature")
        end
        unless options.top_p == 1.0
          raise OpenAI::RequestError.new("Qwen4 requires top_p=1", param: "top_p")
        end
        if effort = options.reasoning_effort
          unless effort == "off"
            raise OpenAI::RequestError.new("Qwen4 serving supports reasoning_effort=off", param: "reasoning_effort")
          end
        end

        param = input.is_a?(Array(OpenAI::Message)) ? "messages" : "prompt"
        ids = encode(input, param)
        if ids.empty? || ids.any? { |id| !id.in?(0...@tokenizer.vocab.size) }
          raise OpenAI::RequestError.new("The prompt must contain valid model tokens", param: param)
        end
        available = @context - ids.size
        limit = options.max_tokens || Math.min(DEFAULT_COMPLETION_TOKENS, available)
        unless limit.in?(1..available)
          message = "The prompt (#{ids.size} tokens) and requested completion exceed the #{@context}-token context"
          raise OpenAI::RequestError.new(message, param: param, code: "context_length_exceeded")
        end

        @decoder.restart_metal_session if @started
        @started = true
        Qwen4Generation.new(@decoder, @tokenizer, @stop_ids, ids, limit, options.stop, @mtp)
      end

      private def encode(input : OpenAI::Input, param : String) : Array(Int32)
        case input
        when String                 then @tokenizer.encode_ordinary(input)
        when Array(Int32)           then input
        when Array(OpenAI::Message) then @chat_prompt.encode(input)
        else                             raise ArgumentError.new("Unsupported Qwen4 input")
        end
      rescue ex : ArgumentError
        raise OpenAI::RequestError.new(ex.message || "Invalid Qwen4 input", param: param)
      end
    end

    private class Qwen4Generation < OpenAI::Generation
      def initialize(@decoder : GGUF::Qwen4::Metal::Decoder, @tokenizer : GGUF::Qwen35Tokenizer,
                     @stop_ids : Set(Int32), @ids : Array(Int32), @limit : Int32, @stops : Array(String), @mtp : Bool)
      end

      def run(&emit : String -> Nil) : OpenAI::Result
        output = TextOutput.new(@stops, &emit)
        count = 0
        ended = false
        consume = ->(id : Int32) do
          count += 1
          ended = @stop_ids.includes?(id)
          !ended && output.append(@tokenizer.decode_single(id))
        end
        if @mtp
          @decoder.generate_mtp(@ids, @limit, &consume)
        else
          token = @decoder.class.greedy(@decoder.prefill(@ids))
          while consume.call(token) && count < @limit
            token = @decoder.advance_greedy(token)
          end
        end
        output.finish
        reason = ended || output.stopped? ? "stop" : "length"
        OpenAI::Result.new(@ids.size, count, reason)
      end
    end
  end
{% end %}
