# Keep diagnostic dispatch and the Metal parity tests on the same source.
module Dory2Reference::G32::Sources
  BASE         = {{ read_file("#{__DIR__}/g32_trial.metal") }}
  SPLIT        = BASE + "\n" + {{ read_file("#{__DIR__}/g32_split.metal") }}
  private COMPACT_BODY = {{ read_file("#{__DIR__}/g32_compact.metal") }}
  private FIVE_BODY    = {{ read_file("#{__DIR__}/g32_five.metal") }}
  COMPACT      = BASE + "\n" + COMPACT_BODY
  FIVE         = COMPACT + "\n" + FIVE_BODY
  TABLE        = BASE + "\n" + {{ read_file("#{__DIR__}/g32_table.metal") }} + "\n" + COMPACT_BODY + "\n" + FIVE_BODY
end
