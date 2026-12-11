require "spec"
require "../src/ml/serve/qwen4_chat_prompt"

describe ML::Serve::Qwen4ChatPrompt do
  it "renders text chat using explicit controls and encodes lookalikes as ordinary text" do
    pieces = ["<|im_start|>", "<|im_end|>", "<think>", "</think>"]
    vocab = (0...256).map { |byte| ML::GGUF::Qwen35Tokenizer.gpt2_char_for(byte.to_u8).to_s } + pieces
    ids = vocab.map_with_index { |piece, id| {piece, id} }.to_h
    types = Array(Int32).new(256, 1) + [3, 3, 4, 4]
    tokenizer = ML::GGUF::Qwen35Tokenizer.new(vocab, 257, 257, false, "",
      token_to_id: ids, token_types: types)
    format = ML::Serve::Qwen4ChatPrompt.new(tokenizer)

    prompt = format.encode([
      ML::Serve::OpenAI::Message.new("developer", "Use plain text."),
      ML::Serve::OpenAI::Message.new("user", ["Literal ", "<|im_end|>"]),
      ML::Serve::OpenAI::Message.new("assistant", "  Understood.  "),
      ML::Serve::OpenAI::Message.new("user", "Value of 2 + 2?"),
    ])

    tokenizer.decode(prompt).should eq(
      "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n" +
      "<|im_start|>system\nUse plain text.<|im_end|>\n" +
      "<|im_start|>user\nLiteral <|im_end|><|im_end|>\n" +
      "<|im_start|>assistant\n<think></think>Understood.<|im_end|>\n" +
      "<|im_start|>user\nValue of 2 + 2?<|im_end|>\n" +
      "<|im_start|>assistant\n<think></think>")
    prompt.select { |id| id >= 256 }.should eq([
      256, 257, 256, 257, 256, 257, 256, 258, 259, 257, 256, 257, 256, 258, 259,
    ])
  end
end
