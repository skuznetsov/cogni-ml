require "./openai"
require "../models/inkling2/tokenizer"

module ML::Serve
  class Inkling2ChatOutput
    private CHAT_BARRIERS = {
      "<|message_model|>", "<|message_system|>", "<|message_user|>", "<|message_tool|>",
      "<|content_thinking|>", "<|content_invoke_tool_json|>", "<|end_message|>",
    }
    private TOOL_NAME = /\A[A-Za-z0-9_-]{1,64}\z/

    getter tool_calls = [] of OpenAI::ToolCall

    @barriers : Array(Int32)
    @model_token : Int32?
    @text_token : Int32?
    @invoke_token : Int32?
    @end_token : Int32?
    @tool_json : IO::Memory?
    @visible = true
    @frame_start = true
    @assistant_header = false

    def initialize(@tokenizer : GGUF::Inkling2Tokenizer, *, @allow_tool_calls : Bool)
      @barriers = CHAT_BARRIERS.to_a.compact_map { |piece| @tokenizer.control_token_id(piece) }
      @model_token = @tokenizer.control_token_id("<|message_model|>")
      @text_token = @tokenizer.control_token_id("<|content_text|>")
      @invoke_token = @tokenizer.control_token_id("<|content_invoke_tool_json|>")
      @end_token = @tokenizer.control_token_id("<|end_message|>")
    end

    def piece(id : Int32) : String
      after_assistant_header = @assistant_header
      @assistant_header = @frame_start && id == @model_token
      @frame_start = id == @end_token
      barrier = @barriers.includes?(id)
      if tool_json = @tool_json
        if id == @end_token
          record_tool_call(tool_json.to_s)
        elsif !barrier && id != @text_token
          fragment = @tokenizer.decode_single(id)
          if fragment.empty?
            @tool_json = nil
          else
            tool_json << fragment
          end
          return ""
        end
        @tool_json = nil
      end

      if id == @text_token
        @visible = true
      elsif barrier
        @visible = false
        if @allow_tool_calls && after_assistant_header && id == @invoke_token
          @tool_json = IO::Memory.new
        end
      end
      @visible ? @tokenizer.decode_single(id) : ""
    end

    private def record_tool_call(frame : String) : Nil
      return unless frame.valid_encoding?

      name = nil
      arguments = nil
      parser = JSON::PullParser.new(frame)
      parser.read_object do |key, _|
        case key
        when "name"
          return if name
          name = parser.read_string
        when "args"
          return if arguments || !parser.kind.begin_object?
          arguments = parser.read_raw
        else
          return
        end
      end
      if name && arguments && TOOL_NAME.matches?(name) && parser.kind.eof?
        @tool_calls << OpenAI::ToolCall.new(name, arguments)
      end
    rescue JSON::ParseException
      nil
    end
  end
end
