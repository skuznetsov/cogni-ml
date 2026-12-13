require "json"

module ML::QwenImage21::ConditioningWorkerProtocol
  REPLY_PREFIX = "studio_conditioning_reply="
  SUCCESS      = REPLY_PREFIX + %({"ok":true})

  struct Request
    include JSON::Serializable

    getter output_dir : String
    getter width : Int32
    getter height : Int32
    getter seed : Int64
    getter prompt : String

    def initialize(@output_dir, @width, @height, @seed, @prompt)
    end
  end

  # Establish identity before loading the resident encoder. A worker exits
  # on a reconfiguration so one request cannot mix old and new components.
  class CheckpointSnapshot
    @files : Hash(String, File::Info)

    def initialize(paths : Array(String))
      @files = paths.to_h { |path| {path, File.info(path)} }
    end

    def validate! : Nil
      @files.each do |path, saved|
        current = File.info(path)
        unless current.same_file?(saved) && current.size == saved.size &&
               current.modification_time == saved.modification_time
          raise IO::Error.new("Resident conditioning checkpoint changed")
        end
      end
    end
  end

  def self.serve(snapshot : CheckpointSnapshot, &prepare : Request ->) : Nil
    while line = STDIN.gets
      snapshot.validate!
      prepare.call(Request.from_json(line))
      snapshot.validate!
      STDOUT.puts SUCCESS
      STDOUT.flush
    end
  end
end
