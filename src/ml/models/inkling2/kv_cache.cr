module ML::GGUF
  enum Inkling2KVCache
    F32
    F16Global
    F16All
    QbitP4

    def self.from_env : self
      parse_name(ENV["INKLING2_KV_CACHE"]? || "fp32")
    end

    def self.parse_name(name : String) : self
      case name
      when "fp32"        then F32
      when "fp16-global" then F16Global
      when "fp16-all"    then F16All
      when "qbit-p4"     then QbitP4
      else
        raise ArgumentError.new("Inkling 2 KV cache must be fp32, fp16-global, fp16-all, or qbit-p4")
      end
    end
  end
end
