require "spec"
require "../src/ml/models/dory2/tokenizer"

private def dory_tokenizer_metadata : Hash(String, ML::GGUF::Value)
  vocab = Array(ML::GGUF::Value).new
  256.times { |byte| vocab << ML::GGUF::GPT2BPE.char_for(byte.to_u8).to_s }
  ["ab", "<x>", "<x>y"].each { |s| vocab << s }
  types = Array(ML::GGUF::Value).new(vocab.size) { 1_i32.as(ML::GGUF::Value) }
  types[257] = 3_i32
  types[258] = 4_i32
  {
    "tokenizer.ggml.model"         => "gpt2",
    "tokenizer.ggml.pre"           => "pixtral",
    "tokenizer.ggml.add_bos_token" => false,
    "tokenizer.ggml.add_eos_token" => false,
    "tokenizer.ggml.tokens"        => vocab,
    "tokenizer.ggml.token_type"    => types,
    "tokenizer.ggml.merges"        => ["a b".as(ML::GGUF::Value)],
  } of String => ML::GGUF::Value
end

describe ML::Dory2::Tokenizer do
  it "round-trips UTF-8 and recognizes the longest added token" do
    tokenizer = ML::Dory2::Tokenizer.new(dory_tokenizer_metadata)
    tokenizer.encode("ab<x>y<x>").should eq([256, 258, 257])
    text = "Привет, café 😊\n中文"
    tokenizer.decode(tokenizer.encode(text)).should eq(text)
    tokenizer.decode([257, 258]).should eq("<x><x>y")
    expect_raises(ArgumentError) { tokenizer.decode([-1]) }
    expect_raises(ArgumentError) { tokenizer.decode([259]) }
  end

  it "rejects incompatible or incomplete tokenizer metadata" do
    metadata = dory_tokenizer_metadata
    metadata["tokenizer.ggml.pre"] = "gpt-2"
    expect_raises(ArgumentError) { ML::Dory2::Tokenizer.new(metadata) }
    metadata = dory_tokenizer_metadata
    metadata.delete("tokenizer.ggml.merges")
    expect_raises(ArgumentError) { ML::Dory2::Tokenizer.new(metadata) }
    metadata = dory_tokenizer_metadata
    metadata["tokenizer.ggml.token_type"] = [1_i32.as(ML::GGUF::Value)]
    expect_raises(ArgumentError) { ML::Dory2::Tokenizer.new(metadata) }
  end

  it "renders text-only chat and rejects unsupported roles" do
    ML::Dory2::Tokenizer.chat([{"user", "Hi"}]).should eq(
      "<|im_start|>system\n<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n"
    )
    expect_raises(ArgumentError) { ML::Dory2::Tokenizer.chat([] of Tuple(String, String)) }
    expect_raises(ArgumentError) { ML::Dory2::Tokenizer.chat([{"tool", "result"}]) }
  end

  it "strips Python whitespace from historical assistant answers" do
    rendered = ML::Dory2::Tokenizer.chat([
      {"user", "Hi"},
      {"assistant", "<think>reason</think>answer\u001c\u0085"},
      {"user", "Next"},
    ])
    rendered.should contain("<|im_start|>assistant\n<think></think>answer<|im_end|>\n")
  end
end

# Expected IDs come from tokenizers.Tokenizer.from_file on the pinned HF
# tokenizer.json. Chat text comes from Transformers apply_chat_template with
# the pinned local chat_template.jinja and add_generation_prompt=true.
if path = ENV["DORY2_GGUF"]?
  describe "Published Dory 2.0 tokenizer" do
    it "matches pinned Hugging Face text and chat fixtures" do
      gguf = ML::GGUF::GGUFFile.new(path, mmap_tensors: false)
      begin
        tokenizer = ML::Dory2::Tokenizer.new(gguf)
        texts = [
          {"Hello, world!", [22177, 1044, 4304, 1033]},
          {"Привет, мир!", [45497, 13745, 1044, 50430, 1033]},
          {"def f(x):\n    return x + 1\n", [3149, 1284, 4790, 3640, 1293, 1850, 2460, 1867, 1032, 1049, 1010]},
          {"Á 😊 café 中文", [1065, 1204, 1129, 119685, 1152, 1138, 35858, 30549, 11449]},
          {"HTTPServer2URL 12345 isn’t I am can't WE'RE\n\n\t  x", [30499, 11473, 1050, 9605, 1032, 1049, 1050, 1051, 1052, 1053, 10045, 2698, 1362, 1855, 1710, 2405, 74074, 1039, 3609, 1267, 17152, 2460]},
          {"<think>x</think>", [12, 1120, 13]},
          {"<|im_start|>user\nHello<|im_end|>\n", [10, 3263, 1010, 22177, 11, 1010]},
          {"  spaces   and\r\n/\n\n\tend  ", [1032, 18971, 1256, 1321, 1013, 1010, 22004, 28152, 1256]},
        ]
        texts.each do |text, ids|
          tokenizer.encode(text).should eq(ids)
          tokenizer.decode(ids).should eq(text)
        end
        chats = [
          {[{"user", "Hi"}], true, "<|im_start|>system\n<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n", [10, 25708, 1010, 11, 1010, 10, 3263, 1010, 37133, 11, 1010, 10, 1503, 19464, 1010, 12, 1010]},
          {[{"system", "You are concise."}, {"user", "Привет!"}], false, "<|im_start|>system\nYou are concise.<|im_end|>\n<|im_start|>user\nПривет!<|im_end|>\n<|im_start|>assistant\n<think></think>", [10, 25708, 1010, 4568, 1584, 104335, 1046, 11, 1010, 10, 3263, 1010, 45497, 13745, 1033, 11, 1010, 10, 1503, 19464, 1010, 12, 13]},
          {[{"user", "First?"}, {"assistant", "<think>private\nreason</think> Answer  "}, {"user", "Next?"}], true, "<|im_start|>system\n<|im_end|>\n<|im_start|>user\nFirst?<|im_end|>\n<|im_start|>assistant\n<think></think> Answer<|im_end|>\n<|im_start|>user\nNext?<|im_end|>\n<|im_start|>assistant\n<think>\n", [10, 25708, 1010, 11, 1010, 10, 3263, 1010, 10107, 1063, 11, 1010, 10, 1503, 19464, 1010, 12, 13, 3450, 11, 1010, 10, 3263, 1010, 12961, 1063, 11, 1010, 10, 1503, 19464, 1010, 12, 1010]},
          {[{"system", "Rules"}, {"user", "Write code."}, {"assistant", "  print(1)\n"}, {"user", "Thanks"}], false, "<|im_start|>system\nRules<|im_end|>\n<|im_start|>user\nWrite code.<|im_end|>\n<|im_start|>assistant\n<think></think>  print(1)<|im_end|>\n<|im_start|>user\nThanks<|im_end|>\n<|im_start|>assistant\n<think></think>", [10, 25708, 1010, 34349, 11, 1010, 10, 3263, 1010, 18746, 3475, 1046, 11, 1010, 10, 1503, 19464, 1010, 12, 13, 1032, 3763, 1040, 1049, 1041, 11, 1010, 10, 3263, 1010, 21310, 11, 1010, 10, 1503, 19464, 1010, 12, 13]},
          {[{"user", "Hi"}, {"assistant", "  <think> reasoning </think> final  "}], true, "<|im_start|>system\n<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think> reasoning </think> final<|im_end|>\n<|im_start|>assistant\n<think>\n", [10, 25708, 1010, 11, 1010, 10, 3263, 1010, 37133, 11, 1010, 10, 1503, 19464, 1010, 12, 38528, 1032, 13, 2778, 11, 1010, 10, 1503, 19464, 1010, 12, 1010]},
          {[{"user", "One"}, {"system", "Two"}, {"assistant", "<think>only thought</think>"}], false, "<|im_start|>system\n<|im_end|>\n<|im_start|>user\nOne<|im_end|>\n<|im_start|>system\nTwo<|im_end|>\n<|im_start|>assistant\n<think>only thought</think><|im_end|>\n<|im_start|>assistant\n<think></think>", [10, 25708, 1010, 11, 1010, 10, 3263, 1010, 7446, 11, 1010, 10, 25708, 1010, 16489, 11, 1010, 10, 1503, 19464, 1010, 12, 11234, 4914, 13, 11, 1010, 10, 1503, 19464, 1010, 12, 13]},
        ]
        chats.each do |messages, thinking, rendered, ids|
          ML::Dory2::Tokenizer.chat(messages, thinking).should eq(rendered)
          tokenizer.encode(rendered).should eq(ids)
          tokenizer.decode(ids).should eq(rendered)
        end
      ensure
        gguf.close
      end
    end
  end
end
