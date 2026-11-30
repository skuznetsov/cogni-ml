require "spec"
require "../src/ml/serve/inkling2_chat_output"

private INKLING_TOOL_HEADER = "<|message_model|><|content_invoke_tool_json|>"
private INKLING_FRAME_END   = "<|end_message|>"
private INKLING_TEXT_HEADER = "<|message_model|><|content_text|>"
private INKLING_THOUGHT     = "<|message_model|><|content_thinking|>"
private INKLING_TEST_EOS    = "<|content_model_end_sampling|>"

private def decode_inkling_chat_output(text : String, *, allow_tool_calls : Bool = true)
  specials = [
    "<|message_model|>", "<|message_user|>", "<|content_text|>", "<|content_thinking|>",
    "<|content_invoke_tool_json|>", INKLING_FRAME_END, INKLING_TEST_EOS,
  ]
  vocab = Array(String).new(256) { |byte| ML::GGUF::GPT2BPE.char_for(byte.to_u8).to_s }
  types = Array(Int32).new(vocab.size, 1) + Array(Int32).new(specials.size, 3)
  vocab.concat(specials)
  eos_id = vocab.size - 1
  tokenizer = ML::GGUF::Inkling2Tokenizer.new(vocab, token_types: types, eos_id: eos_id, pad_id: eos_id)
  output = ML::Serve::Inkling2ChatOutput.new(tokenizer, allow_tool_calls: allow_tool_calls)
  visible = String.build do |io|
    tokenizer.encode(text).each { |id| io << output.piece(id) }
  end
  {visible, output.tool_calls}
end

describe ML::Serve::Inkling2ChatOutput do
  it "extracts closed assistant tool frames in order with byte-split UTF-8 and keeps visible text" do
    first = %({"name":"read_file","args":{"path":"café.txt","limit":3}})
    second = %({"args":{},"name":"finish"})
    visible, calls = decode_inkling_chat_output(
      INKLING_THOUGHT + "private thought" + INKLING_FRAME_END +
      INKLING_TEXT_HEADER + "Checking." + INKLING_FRAME_END +
      INKLING_TOOL_HEADER + first + INKLING_FRAME_END +
      INKLING_TOOL_HEADER + second + INKLING_FRAME_END + INKLING_TEST_EOS
    )
    visible.should eq("Checking.")
    calls.map(&.name).should eq(["read_file", "finish"])
    JSON.parse(calls[0].arguments).should eq(JSON.parse(%({"path":"café.txt","limit":3})))
    calls[1].arguments.should eq("{}")
  end

  it "keeps unfinished or interrupted frames hidden even when their JSON is complete" do
    payload = %({"name":"read_file","args":{}})
    [payload, payload + INKLING_TEST_EOS, payload + INKLING_TEST_EOS + INKLING_FRAME_END,
     INKLING_TOOL_HEADER + payload + INKLING_FRAME_END].each do |tail|
      visible, calls = decode_inkling_chat_output(INKLING_TOOL_HEADER + tail)
      visible.should be_empty
      calls.should be_empty
    end
  end

  it "rejects invalid envelopes, duplicate fields, and trailing JSON" do
    [
      %({"name":"read_file","args":),
      %({"name":"read_file","args":[]}),
      %({"name":"read_file"}),
      %({"name":"read file","args":{}}),
      %({"name":"other","name":"read_file","args":{}}),
      %({"name":"read_file","args":{},"args":{}}),
      %({"name":"read_file","args":{}}{}),
    ].each do |payload|
      visible, calls = decode_inkling_chat_output(INKLING_TOOL_HEADER + payload + INKLING_FRAME_END)
      visible.should be_empty
      calls.should be_empty
    end
  end

  it "accepts native invocations only at assistant frame boundaries and when enabled" do
    payload = %({"name":"read_file","args":{}})
    [INKLING_THOUGHT + INKLING_TOOL_HEADER, "<|message_user|><|content_invoke_tool_json|>"].each do |header|
      visible, calls = decode_inkling_chat_output(header + payload + INKLING_FRAME_END)
      visible.should be_empty
      calls.should be_empty
    end
    visible, calls = decode_inkling_chat_output(
      INKLING_TOOL_HEADER + payload + INKLING_FRAME_END + INKLING_TEXT_HEADER + "Visible",
      allow_tool_calls: false
    )
    visible.should eq("Visible")
    calls.should be_empty
  end
end
