# Keep diagnostic dispatch and the Metal parity tests on the same source.
module Dory2Reference::G32::Sources
  BASE          = {{ read_file("#{__DIR__}/g32_trial.metal") }}
  SPLIT         = BASE + "\n" + {{ read_file("#{__DIR__}/g32_split.metal") }}
  private COMPACT_BODY  = {{ read_file("#{__DIR__}/g32_compact.metal") }}
  private FIVE_BODY     = {{ read_file("#{__DIR__}/g32_five.metal") }}
  private TABLE_BODY    = {{ read_file("#{__DIR__}/g32_table.metal") }}
  private U16_BODY      = {{ read_file("#{__DIR__}/g32_u16.metal") }}
  COMPACT       = BASE + "\n" + COMPACT_BODY
  FIVE          = COMPACT + "\n" + FIVE_BODY
  TABLE         = BASE + "\n" + TABLE_BODY + "\n" + COMPACT_BODY + "\n" + FIVE_BODY
  private LINEAR_PREFIX = BASE + "\n" + TABLE_BODY + "\n" + U16_BODY + "\n"
  private U16_PREFIX    = LINEAR_PREFIX + COMPACT_BODY + "\n"
  U16           = U16_PREFIX + FIVE_BODY
  PAIRED        = U16_PREFIX + "#define DORY2_G32_PAIRED 1\n" + FIVE_BODY
  DIRECT        = LINEAR_PREFIX + {{ read_file("#{__DIR__}/g32_direct.metal") }} + "\n" + COMPACT_BODY + "\n#define DORY2_G32_PAIRED 1\n" + FIVE_BODY
  WIDE          = LINEAR_PREFIX + "#define DORY2_G32_WIDE 1\n" + COMPACT_BODY + "\n#define DORY2_G32_PAIRED 1\n" + FIVE_BODY
  STREAM        = "#define DORY2_G32_STREAM 1\n" + WIDE
  SHIFT         = "#define DORY2_G32_SHIFT 1\n" + STREAM
  MANTISSA      = "#define DORY2_G32_MANTISSA 1\n" + STREAM
  STRIPE        = "#define DORY2_G32_STRIPE 1\n" + MANTISSA
  READ_AHEAD    = {{ flag?(:dory2_g32_read_ahead) }}
  private PACKED_G32    = {{ flag?(:dory2_packed_g32) }}
  {% if flag?(:dory2_packed_g32) && (flag?(:dory2_six_mask) || flag?(:dory2_six_fold) || flag?(:dory2_six_slim) || flag?(:dory2_six_lag) || flag?(:dory2_six_direct)) %}
    {% raise "dory2_packed_g32 requires the default G32 Six Stripe layout" %}
  {% end %}
  private SIX_BASE = (READ_AHEAD ? "#define DORY2_G32_READ_AHEAD 1\n" : "") +
                     "#define DORY2_G32_SIX 1\n" + STRIPE
  {% if flag?(:dory2_six_trio) && (flag?(:dory2_six_mask) || flag?(:dory2_six_fold) || flag?(:dory2_six_slim) || flag?(:dory2_six_lag) || flag?(:dory2_six_direct)) %}
    {% raise "dory2_six_trio requires the default G32 Six Stripe layout" %}
  {% end %}
  SIX_THREADS = {{ flag?(:dory2_six_trio) ? 96 : 64 }}
  private SIX_BODY    = (SIX_THREADS == 96 ? "#define DORY2_G32_SIX_TRIO 1\n" : "") +
                        (PACKED_G32 ? "#define DORY2_PACKED_G32 1\n" : "") + SIX_BASE
  TRANSITION    = "#define DORY2_G32_TRANSITION 1\n" + SIX_BASE
  PALETTE       = "#define DORY2_G32_PALETTE 1\n" + STRIPE
  private DENSE_PREFIX  = "#define DORY2_G32_MANTISSA 1\n#define DORY2_G32_STREAM 1\n" + LINEAR_PREFIX
  private DENSE_SUFFIX  = "\n" + COMPACT_BODY + "\n#define DORY2_G32_PAIRED 1\n" + FIVE_BODY
  private DENSE_BODY    = {{ read_file("#{__DIR__}/g32_dense.metal") }}
  DENSE         = DENSE_PREFIX + DENSE_BODY + DENSE_SUFFIX
  FOLD          = "#define DORY2_G32_FOLD 1\n" + DENSE
  PRIME         = "#define DORY2_G32_PRIME 1\n" + DENSE
  ROUTES        = DENSE_PREFIX + {{ read_file("#{__DIR__}/g32_routes.metal") }} + DENSE_SUFFIX
  private SIX_SLIM_BODY = (READ_AHEAD ? "#define DORY2_G32_READ_AHEAD 1\n" : "") +
                          "#define DORY2_G32_SIX 1\n" + DENSE_PREFIX + DENSE_SUFFIX
  private SIX_PREFIX = {{ flag?(:dory2_g32_final_wave) }} ? "#define DORY2_G32_FINAL_WAVE 1\n" : ""
  {% if flag?(:dory2_six_direct) && (flag?(:dory2_six_lag) || flag?(:dory2_six_mask) || flag?(:dory2_six_fold) || flag?(:dory2_six_slim)) %}
    {% raise "dory2_six_direct is incompatible with dory2_six_lag, dory2_six_mask, dory2_six_fold and dory2_six_slim" %}
  {% end %}
  {% if flag?(:dory2_six_lag) && (flag?(:dory2_six_mask) || flag?(:dory2_six_fold) || flag?(:dory2_six_slim)) %}
    {% raise "dory2_six_lag is incompatible with dory2_six_mask, dory2_six_fold and dory2_six_slim" %}
  {% end %}
  {% if flag?(:dory2_six_fold) && flag?(:dory2_six_slim) %}
    {% raise "dory2_six_fold and dory2_six_slim are incompatible" %}
  {% end %}
  {% if flag?(:dory2_six_mask) && (flag?(:dory2_six_fold) || flag?(:dory2_six_slim)) %}
    {% raise "dory2_six_mask is incompatible with dory2_six_fold and dory2_six_slim" %}
  {% end %}
  SIX_MASK   = "#define DORY2_G32_SIX_MASK 1\n" + SIX_PREFIX + SIX_BASE
  SIX_LAG    = "#define DORY2_G32_SIX_LAG 1\n" + SIX_PREFIX + SIX_BASE
  SIX_DIRECT = "#define DORY2_G32_SIX_DIRECT 1\n" + SIX_PREFIX + SIX_BASE
  SIX_FOLD   = "#define DORY2_G32_SIX_FOLD 1\n#define DORY2_G32_TRANSITION 1\n" + SIX_PREFIX + SIX_BASE
  SIX        = if {{ flag?(:dory2_six_mask) }}
                 SIX_MASK
               elsif {{ flag?(:dory2_six_lag) }}
                 SIX_LAG
               elsif {{ flag?(:dory2_six_direct) }}
                 SIX_DIRECT
               elsif {{ flag?(:dory2_six_fold) }}
                 SIX_FOLD
               elsif {{ flag?(:dory2_six_slim) }}
                 SIX_SLIM_BODY
               else
                 SIX_PREFIX + SIX_BODY
               end
end
