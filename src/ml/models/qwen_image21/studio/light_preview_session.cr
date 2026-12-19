require "./scene_light_response"

module ML::QwenImage21::Studio
  # Each entry is a full-precision edit of the same frozen scene. Only native
  # VAE decodes enter history. Drafts have no influence on source or export.
  class LightPreviewSession
    private record Entry, position : Float32, latents : Array(Float32), pixels : Bytes
    private MAX_EDITS = 8
    @history : Array(Entry)
    @cursor = 0

    def initialize(@scene : SceneLightResponse::Scene, @draft : Proc(Float32, Bytes),
                   @decode : Proc(Array(Float32), Bytes))
      z = @scene.original
      @history = [Entry.new(0_f32, z, checked(@decode.call(z.dup)).dup)]
    end

    def frame : Bytes
      @history[@cursor].pixels.dup
    end

    def latents : Array(Float32)
      @history[@cursor].latents.dup
    end

    def position : Float32
      @history[@cursor].position
    end

    def original : Bytes
      @history.first.pixels.dup
    end

    def can_undo? : Bool
      @cursor > 0
    end

    def can_redo? : Bool
      @cursor < @history.size - 1
    end

    def preview(t : Float32) : Bytes
      validate(t)
      checked(@draft.call(t))
    end

    def commit(t : Float32) : Bytes
      validate(t)
      return frame if t == position
      z = @scene.render(@scene.light * (1_f32 - 2_f32 * t))
      pixels = t.zero? ? original : checked(@decode.call(z.dup)).dup
      # Finish all potentially failing decode work before pruning the redo branch.
      @history = @history.first(@cursor + 1)
      @history << Entry.new(t, z, pixels)
      @history.delete_at(1) if @history.size > MAX_EDITS + 1
      @cursor = @history.size - 1
      frame
    end

    def undo : Bytes
      raise ArgumentError.new("no earlier edit") unless can_undo?
      @cursor -= 1
      frame
    end

    def redo : Bytes
      raise ArgumentError.new("no later edit") unless can_redo?
      @cursor += 1
      frame
    end

    private def validate(t)
      raise ArgumentError.new("invalid light position") unless t.finite? && (0_f32..1_f32).includes?(t)
    end

    private def checked(pixels)
      raise ArgumentError.new("invalid RGBA frame") unless pixels.size == 512 * 512 * 4
      pixels
    end
  end
end
