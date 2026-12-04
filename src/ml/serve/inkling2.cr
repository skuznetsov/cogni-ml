require "./inkling2_chat_output"
require "./inkling2_sampling"
require "./openai"
require "./text_output"
require "../models/inkling2/greedy_decode"
require "../models/inkling2/tokenizer"

module ML::Serve
  class Inkling2Backend < OpenAI::Backend
    private DEFAULT_CHAT_COMPLETION_TOKENS = 2_048
    private DEFAULT_TEXT_COMPLETION_TOKENS =   256

    @tokenizer : GGUF::Inkling2Tokenizer

    def initialize(@engine : GGUF::Inkling2Engine)
      @tokenizer = GGUF::Inkling2Tokenizer.from_gguf(@engine.weights.gguf)
    end

    def native_tools? : Bool
      true
    end

    def prepare(input : OpenAI::Input, options : OpenAI::Options) : OpenAI::Generation
      chat = input.is_a?(Array(OpenAI::Message))
      ids = case input
            when String
              @tokenizer.encode(input)
            when Array(Int32)
              input
            else
              chat_ids(input, options)
            end
      param = chat ? "messages" : "prompt"
      raise OpenAI::RequestError.new("The prompt must contain at least one token", param: param) if ids.empty?
      unless ids.all? { |id| id.in?(0...@tokenizer.vocab.size) }
        raise OpenAI::RequestError.new("The prompt contains a token outside the model vocabulary", param: param)
      end

      available = @engine.max_seq - ids.size
      default_limit = chat ? DEFAULT_CHAT_COMPLETION_TOKENS : DEFAULT_TEXT_COMPLETION_TOKENS
      limit = options.max_tokens || Math.min(default_limit, available)
      if limit <= 0 || limit > available
        message = "The prompt (#{ids.size} tokens) and requested completion exceed the #{@engine.max_seq}-token context"
        raise OpenAI::RequestError.new(message, param: param, code: "context_length_exceeded")
      end

      Inkling2Generation.new(@engine, @tokenizer, ids, limit, options, chat)
    end

    private def chat_ids(messages : Array(OpenAI::Message), options : OpenAI::Options) : Array(Int32)
      unless @tokenizer.chat_template_supported?
        raise OpenAI::RequestError.new("This checkpoint has no supported Inkling 2 chat template", param: "messages")
      end
      history = messages.map do |message|
        calls = message.tool_calls.try &.map { |call| GGUF::Inkling2Tokenizer::ChatToolCall.new(call.name, JSON.parse(call.arguments)) }
        GGUF::Inkling2Tokenizer::ChatMessage.new(message.role, message.content, calls, message.tool_name)
      end
      tools = options.tool_definitions.try &.map do |tool|
        GGUF::Inkling2Tokenizer::ChatTool.new(tool.name, tool.description, tool.parameters)
      end
      if tools && !tools.empty? && !options.allow_tool_calls
        # Keep request-local tool policy after the reusable catalog and history.
        history << GGUF::Inkling2Tokenizer::ChatMessage.new("system",
          "Tools are unavailable for this response. Answer the user's request in text without calling tools.")
      end
      @tokenizer.encode_chat(history, reasoning_effort: options.reasoning_effort, tools: tools)
    rescue ex : ArgumentError
      raise OpenAI::RequestError.new(ex.message || "Invalid reasoning effort", param: "reasoning_effort")
    end
  end

  private class Inkling2Generation < OpenAI::Generation
    def initialize(@engine : GGUF::Inkling2Engine, @tokenizer : GGUF::Inkling2Tokenizer,
                   @ids : Array(Int32), @limit : Int32, @options : OpenAI::Options, @chat : Bool)
    end

    def run(&emit : String -> Nil) : OpenAI::Result
      dspark = @engine.dspark? && @options.temperature.zero? && @limit >= GGUF::Inkling2GreedyDecode::MIN_DSPARK_COMPLETION
      if @chat
        chat_output = Inkling2ChatOutput.new(@tokenizer, allow_tool_calls: @options.allow_tool_calls,
          allowed_tool_names: @options.tool_definitions.try(&.map(&.name)))
      end
      output = TextOutput.new(@options.stop, &emit)
      consume = ->(id : Int32) do
        output.append(chat_output ? chat_output.piece(id) : @tokenizer.decode_single(id))
      end
      logits, cached_tokens = @engine.prefill_request(@ids, dspark, completion_tokens: @limit)
      eos = @tokenizer.eos_id
      if @options.temperature.zero?
        first_id = GGUF::Inkling2Engine.greedy_token_id(logits)
        result = GGUF::Inkling2GreedyDecode.generate(@engine, @ids, first_id, @limit, eos,
          ngram: @engine.greedy_verifier?, dspark: dspark, &consume)
        count = result.ids.size
        ended = result.ids.last == eos
      else
        count, ended = run_sampling(logits, &consume)
      end
      output.finish
      calls = chat_output.try(&.tool_calls)
      finish_reason = if calls && !calls.empty?
                        "tool_calls"
                      elsif ended || output.stopped?
                        "stop"
                      else
                        "length"
                      end
      OpenAI::Result.new(@ids.size, count, finish_reason, cached_tokens: cached_tokens, tool_calls: calls)
    end

    private def run_sampling(logits : Array(Float32), & : Int32 -> Bool) : {Int32, Bool}
      seed = @options.seed
      random = seed ? Random::PCG32.new(seed.to_u64!) : Random::PCG32.new
      count = 0
      ended = false
      while count < @limit
        id = Inkling2Sampling.sample(logits, random, @options.temperature, @options.top_p)
        count += 1
        ended = id == @tokenizer.eos_id
        break if ended || !yield(id) || count == @limit

        logits = @engine.forward(id).not_nil!
      end
      {count, ended}
    end
  end
end
