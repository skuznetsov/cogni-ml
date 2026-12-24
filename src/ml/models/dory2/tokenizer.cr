require "../../formats/gguf/reader"
require "../../gguf/gpt2_bpe"

module ML::Dory2
  # Text-only Pixtral byte-level BPE used by the published Dory 2.0 checkpoint.
  class Tokenizer
    # Matches the Split pre-tokenizer in the pinned tokenizer.json. ByteLevel
    # runs afterward with add_prefix_space=false and use_regex=false.
    PRETOKENIZER = /[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n\/]*|\s*[\r\n]+|\s+(?!\S)|\s+/

    # Added tokens have no whitespace or single-word restrictions in the
    # checkpoint. A byte trie keeps matching independent of vocabulary size.
    private class Node
      getter children = {} of UInt8 => Node
      property id : Int32? = nil
    end

    @specials = Node.new
    @vocab : Array(String)
    @types : Array(Int32)
    @token_to_id : Hash(String, Int32)
    @ranks : Hash(Tuple(String, String), Int32)

    def initialize(gguf : GGUF::GGUFFile)
      initialize(gguf.metadata)
    end

    def initialize(metadata : Hash(String, GGUF::Value))
      unless metadata["tokenizer.ggml.model"]?.as?(String) == "gpt2" &&
             metadata["tokenizer.ggml.pre"]?.as?(String) == "pixtral" &&
             metadata["tokenizer.ggml.add_bos_token"]?.as?(Bool) == false &&
             metadata["tokenizer.ggml.add_eos_token"]?.as?(Bool) == false
        raise ArgumentError.new("Expected Dory 2.0 GPT-2/Pixtral tokenizer without automatic BOS or EOS")
      end
      raw_vocab = metadata["tokenizer.ggml.tokens"]?.as?(Array(GGUF::Value)) ||
                  raise ArgumentError.new("Missing tokenizer.ggml.tokens")
      raw_types = metadata["tokenizer.ggml.token_type"]?.as?(Array(GGUF::Value)) ||
                  raise ArgumentError.new("Missing tokenizer.ggml.token_type")
      merges = metadata["tokenizer.ggml.merges"]?.as?(Array(GGUF::Value)) ||
               raise ArgumentError.new("Missing tokenizer.ggml.merges")
      unless !raw_vocab.empty? && raw_vocab.size == raw_types.size && !merges.empty?
        raise ArgumentError.new("Invalid Dory 2.0 tokenizer vocabulary")
      end
      @vocab = raw_vocab.map do |v|
        v.as?(String) || raise ArgumentError.new("Invalid tokenizer token")
      end
      @types = raw_types.map do |v|
        type = v.as?(Int32) || raise ArgumentError.new("Invalid tokenizer token type")
        raise ArgumentError.new("Invalid tokenizer token type #{type}") unless 1 <= type <= 6
        type
      end
      @token_to_id = {} of String => Int32
      @vocab.each_with_index do |piece, id|
        raise ArgumentError.new("Empty or duplicate tokenizer token") if piece.empty? || @token_to_id.has_key?(piece)
        @token_to_id[piece] = id
        if 2 <= @types[id] <= 4
          node = @specials
          piece.to_slice.each { |byte| node = node.children[byte] ||= Node.new }
          node.id = id
        end
      end
      @ranks = {} of Tuple(String, String) => Int32
      merges.each_with_index do |value, rank|
        merge = value.as?(String) || raise ArgumentError.new("Invalid tokenizer merge")
        pair = merge.split(' ', limit: 2)
        raise ArgumentError.new("Invalid tokenizer merge #{merge.inspect}") unless pair.size == 2 && pair.all? { |p| !p.empty? }
        key = {pair[0], pair[1]}
        raise ArgumentError.new("Duplicate tokenizer merge #{merge.inspect}") if @ranks.has_key?(key)
        @ranks[key] = rank
      end
    end

    def encode(text : String) : Array(Int32)
      ids = [] of Int32
      bytes = text.to_slice
      start = 0
      pos = 0
      while pos < bytes.size
        node = @specials.children[bytes[pos]]?
        if node
          cursor = pos + 1
          match_id = node.id
          match_end = cursor
          while cursor < bytes.size
            child = node.children[bytes[cursor]]?
            break unless child
            node = child
            cursor += 1
            if id = node.id
              match_id = id
              match_end = cursor
            end
          end
          if id = match_id
            encode_text(text.byte_slice(start, pos - start).not_nil!, ids) if start < pos
            ids << id
            pos = match_end
            start = pos
            next
          end
        end
        pos += 1
      end
      encode_text(text.byte_slice(start, bytes.size - start).not_nil!, ids) if start < bytes.size
      ids
    end

    def decode(ids : Array(Int32)) : String
      io = IO::Memory.new
      ids.each do |id|
        raise ArgumentError.new("Token ID #{id} outside vocabulary") unless 0 <= id < @vocab.size
        piece = @vocab[id]
        if 2 <= @types[id] <= 4
          io << piece
        else
          piece.each_char do |char|
            byte = GGUF::GPT2BPE.byte_for(char) || raise ArgumentError.new("Invalid byte-level token #{id}")
            io.write_byte(byte)
          end
        end
      end
      String.new(io.to_slice)
    end

    private def encode_text(text : String, ids : Array(Int32)) : Nil
      consumed = 0
      text.scan(PRETOKENIZER) do |match|
        part = match[0]
        consumed += part.bytesize
        encoded = GGUF::GPT2BPE.encode_bytes(part)
        GGUF::GPT2BPE.bpe(encoded, @token_to_id, @ranks).each do |piece|
          ids << (@token_to_id[piece]? || raise ArgumentError.new("Unknown byte-level token #{piece.inspect}"))
        end
      end
      raise ArgumentError.new("Dory pre-tokenizer did not consume the input") unless consumed == text.bytesize
    end

    # Text-only subset of the checkpoint's chat_template.jinja. The template
    # emits a system turn even when the conversation has no system message.
    def self.chat(messages : Array(Tuple(String, String)), thinking : Bool = true) : String
      raise ArgumentError.new("A chat requires at least one message") if messages.empty?
      messages.each do |role, _|
        raise ArgumentError.new("Unsupported Dory chat role #{role.inspect}") unless role.in?("system", "user", "assistant")
      end
      first_is_system = messages[0][0] == "system"
      turns = first_is_system ? messages[1..] : messages
      system = first_is_system ? messages[0][1] : ""
      last_user = turns.rindex { |turn| turn[0] == "user" } || -1
      String.build do |io|
        io << "<|im_start|>system\n" << system << "<|im_end|>\n"
        turns.each_with_index do |(role, content), index|
          if role == "assistant"
            text = content
            unless text.includes?("<think>") || text.includes?("</think>")
              text = "<think></think>" + text
            end
            if index < last_user && text.includes?("<think>") && text.includes?("</think>")
              close = text.rindex("</think>").not_nil!
              text = "<think></think>" + text[(close + "</think>".size)..]
            end
            # Python's str.strip, used by the template, also strips U+001C
            # through U+001F and U+0085.
            text = text.strip { |char| char.whitespace? || (0x1c..0x1f).includes?(char.ord) || char.ord == 0x85 }
            io << "<|im_start|>assistant\n" << text << "<|im_end|>\n"
          else
            io << "<|im_start|>" << role << '\n' << content << "<|im_end|>\n"
          end
        end
        io << "<|im_start|>assistant\n" << (thinking ? "<think>\n" : "<think></think>")
      end
    end

    def chat(messages : Array(Tuple(String, String)), thinking : Bool = true) : String
      self.class.chat(messages, thinking)
    end
  end
end
