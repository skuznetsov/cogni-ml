require "../../core/png_decode"

module ML::Ideogram46::NativeReferenceInput
  WIDTH                  = 512
  HEIGHT                 = 512
  REFERENCE_GRID         =  16
  REFERENCE_CHANNELS     = 512
  FEATURES_PER_REFERENCE = REFERENCE_GRID * REFERENCE_GRID * REFERENCE_CHANNELS

  # Preserve the official reference order: edit base first, optional donor second.
  # The base-only case returns its original array so its serialized bytes stay
  # unchanged.
  def self.pack_features(base : Array(Float32)?, donor : Array(Float32)?) : Array(Float32)?
    if donor && !base
      raise ArgumentError.new("Ideogram donor features require a base edit reference")
    end
    return nil unless base
    unless base.size == FEATURES_PER_REFERENCE
      raise ArgumentError.new("Ideogram base reference must contain #{FEATURES_PER_REFERENCE} features")
    end
    return base unless donor

    donor = donor.not_nil!
    unless donor.size == FEATURES_PER_REFERENCE
      raise ArgumentError.new("Ideogram donor reference must contain #{FEATURES_PER_REFERENCE} features")
    end
    packed = base.dup
    packed.concat(donor)
    packed
  end

  # Read the prepared donor image without resampling or cropping. The native
  # donor route is deliberately bounded to the 512-square geometry supported
  # by the existing single-reference edit path.
  def self.read_donor_png(path : String) : Bytes
    image = ML::PNG.read_rgba(path, max_side: WIDTH)
    unless image[:width] == WIDTH && image[:height] == HEIGHT
      raise ArgumentError.new("Native Ideogram donor reference must be a 512×512 PNG")
    end
    image[:pixels]
  end
end
