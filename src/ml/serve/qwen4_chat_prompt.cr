require "./openai"
require "../models/qwen35/tokenizer"

module ML::Serve
  # Text-only, non-thinking subset of the Qwen4 GGUF chat template.
  class Qwen4ChatPrompt
    getter end_id : Int32
    @start_id : Int32
    @think_id : Int32
    @end_think_id : Int32
    @newline : Array(Int32)

    def initialize(@tokenizer : GGUF::Qwen35Tokenizer)
      @start_id = control("<|im_start|>")
      @end_id = control("<|im_end|>")
      @think_id = control("<think>")
      @end_think_id = control("</think>")
      @newline = @tokenizer.encode_ordinary("\n")
    end

    def encode(messages : Array(OpenAI::Message)) : Array(Int32)
      ids = [@start_id]
      ids.concat(@tokenizer.encode_ordinary("system\nReasoning effort is set to off."))
      end_turn(ids)
      messages.each do |message|
        content = message.content
        text = content.is_a?(String) ? content : content.join
        role = message.role
        ids << @start_id
        case role
        when "assistant"
          ids.concat(@tokenizer.encode_ordinary("assistant\n"))
          ids << @think_id << @end_think_id
          ids.concat(@tokenizer.encode_ordinary(text.strip))
        when "system", "developer", "user"
          role = "system" if role == "developer"
          ids.concat(@tokenizer.encode_ordinary("#{role}\n#{text}"))
        else
          raise ArgumentError.new("Unsupported Qwen4 message role")
        end
        end_turn(ids)
      end
      ids << @start_id
      ids.concat(@tokenizer.encode_ordinary("assistant\n"))
      ids << @think_id << @end_think_id
    end

    private def end_turn(ids : Array(Int32)) : Nil
      ids << @end_id
      ids.concat(@newline)
    end

    private def control(piece : String) : Int32
      @tokenizer.token_to_id[piece]? || raise ArgumentError.new("Missing Qwen4 control token #{piece}")
    end
  end
end
