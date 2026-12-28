// Offline activation-aware Q4_K code fitting for Dory2 GDP V matrices.
//
// The payload layout is standard GGML Q4_K. Only its 4-bit codes are changed;
// half scales/minima and packed 6-bit group descriptors remain byte-identical.
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__APPLE__)
#include <Accelerate/Accelerate.h>
#include <unistd.h>
#endif

namespace {
constexpr int kWidth = 3072;
constexpr int kQ4Block = 256;
constexpr int kQ4BlockBytes = 144;
constexpr int kGroups = kWidth / 32;
constexpr int kGroupWidth = 32;
constexpr int kRowBytes = (kWidth / kQ4Block) * kQ4BlockBytes;

struct Options {
  std::string bf16_path;
  std::string q4_path;
  std::string activation_path;
  std::string output_path;
  size_t rows = 0;
  int passes = 1;
  int threads = 4;
  double ridge = 12.0;
  std::string anchor = "bf16";
};

struct GroupParam {
  float step;
  float minimum;
};

bool little_endian() {
  const uint16_t value = 1;
  return *reinterpret_cast<const uint8_t *>(&value) == 1;
}

uint16_t u16le(const uint8_t *p) {
  return uint16_t(p[0]) | (uint16_t(p[1]) << 8);
}

float half_to_float(uint16_t h) {
  const bool negative = (h & 0x8000u) != 0;
  const unsigned exponent = (h >> 10) & 31u;
  const unsigned mantissa = h & 1023u;
  float value;
  if (exponent == 0) {
    value = mantissa == 0 ? 0.0f : std::ldexp(float(mantissa), -24);
  } else if (exponent == 31) {
    value = mantissa == 0 ? std::numeric_limits<float>::infinity()
                          : std::numeric_limits<float>::quiet_NaN();
  } else {
    value = std::ldexp(1.0f + float(mantissa) * (1.0f / 1024.0f),
                       int(exponent) - 15);
  }
  return negative ? -value : value;
}

float bf16_to_float(uint16_t b) {
  const uint32_t bits = uint32_t(b) << 16;
  float value;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

void check_product(size_t a, size_t b, const char *what) {
  if (a != 0 && b > std::numeric_limits<size_t>::max() / a)
    throw std::runtime_error(std::string(what) + " size overflows this host");
}

std::vector<uint8_t> read_file(const std::string &path, size_t expected,
                               const char *kind) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) throw std::runtime_error(std::string("cannot open ") + kind + " file: " + path);
  const std::streamoff end = in.tellg();
  if (end < 0 || uint64_t(end) != uint64_t(expected)) {
    throw std::runtime_error(std::string(kind) + " file has " +
                             (end < 0 ? std::string("an unreadable size")
                                      : std::to_string(uint64_t(end)) + " bytes; expected " +
                                            std::to_string(expected)));
  }
  std::vector<uint8_t> bytes(expected);
  in.seekg(0, std::ios::beg);
  if (expected && !in.read(reinterpret_cast<char *>(bytes.data()),
                           std::streamsize(expected)))
    throw std::runtime_error(std::string("cannot read ") + kind + " file: " + path);
  return bytes;
}

size_t parse_size(const std::string &s, const char *name) {
  size_t used = 0;
  unsigned long long value;
  try {
    value = std::stoull(s, &used, 10);
  } catch (...) {
    throw std::runtime_error(std::string("invalid ") + name + ": " + s);
  }
  if (used != s.size() || value == 0 || value > std::numeric_limits<size_t>::max())
    throw std::runtime_error(std::string("invalid ") + name + ": " + s);
  return size_t(value);
}

int parse_int(const std::string &s, const char *name, int low, int high) {
  size_t used = 0;
  long value;
  try {
    value = std::stol(s, &used, 10);
  } catch (...) {
    throw std::runtime_error(std::string("invalid ") + name + ": " + s);
  }
  if (used != s.size() || value < low || value > high)
    throw std::runtime_error(std::string("invalid ") + name + ": " + s);
  return int(value);
}

double parse_double(const std::string &s, const char *name) {
  size_t used = 0;
  double value;
  try {
    value = std::stod(s, &used);
  } catch (...) {
    throw std::runtime_error(std::string("invalid ") + name + ": " + s);
  }
  if (used != s.size() || !std::isfinite(value) || value < 0.0 || value > 1e6)
    throw std::runtime_error(std::string("invalid ") + name + ": " + s);
  return value;
}

void usage(std::ostream &out) {
  out << "Usage: gdp_v_fit --bf16 FILE --naive-q4 FILE --activations FILE "
         "--output-q4 FILE --rows N [--passes N] [--ridge R] [--threads N]\n"
         "         [--anchor plain|bf16]\n"
         "  BF16: raw little-endian UInt16 [rows,3072]\n"
         "  Q4_K: raw standard GGML blocks [rows,1728]\n"
         "  activations: raw little-endian FP32 [training_rows,3072]\n"
         "  output: exact standard GGML Q4_K [rows,1728]\n";
}

Options parse_args(int argc, char **argv) {
  Options o;
  for (int i = 1; i < argc; ++i) {
    const std::string key = argv[i];
    if (key == "--help" || key == "-h") {
      usage(std::cout);
      std::exit(0);
    }
    if (i + 1 >= argc) throw std::runtime_error("missing value for " + key);
    const std::string value = argv[++i];
    if (key == "--bf16") o.bf16_path = value;
    else if (key == "--naive-q4") o.q4_path = value;
    else if (key == "--activations") o.activation_path = value;
    else if (key == "--output-q4") o.output_path = value;
    else if (key == "--rows") o.rows = parse_size(value, "rows");
    else if (key == "--passes") o.passes = parse_int(value, "passes", 1, 8);
    else if (key == "--threads") o.threads = parse_int(value, "threads", 1, 64);
    else if (key == "--ridge") o.ridge = parse_double(value, "ridge");
    else if (key == "--anchor") {
      if (value != "plain" && value != "bf16")
        throw std::runtime_error("anchor must be plain or bf16");
      o.anchor = value;
    }
    else throw std::runtime_error("unknown option: " + key);
  }
  if (o.bf16_path.empty() || o.q4_path.empty() || o.activation_path.empty() ||
      o.output_path.empty() || o.rows == 0) {
    usage(std::cerr);
    throw std::runtime_error("all four paths and --rows are required");
  }
  return o;
}

bool same_path(const std::string &a, const std::string &b) {
  namespace fs = std::filesystem;
  std::error_code ec;
  if (fs::exists(a, ec) && fs::exists(b, ec)) {
    ec.clear();
    if (fs::equivalent(a, b, ec) && !ec) return true;
  }
  ec.clear();
  auto aa = fs::absolute(a, ec).lexically_normal();
  if (ec) return a == b;
  ec.clear();
  auto bb = fs::absolute(b, ec).lexically_normal();
  return ec ? a == b : aa == bb;
}

void set_blas_threads(int threads) {
#if defined(__APPLE__)
  const std::string value = std::to_string(threads);
  if (setenv("VECLIB_MAXIMUM_THREADS", value.c_str(), 1) != 0)
    throw std::runtime_error("cannot set Accelerate thread limit");
#else
  (void)threads;
#endif
}

void gemm_nt(int m, int n, int k, float alpha, const float *a, int lda,
             const float *b, int ldb, float beta, float *c, int ldc) {
#if defined(__APPLE__)
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, m, n, k, alpha,
              a, lda, b, ldb, beta, c, ldc);
#else
  for (int i = 0; i < m; ++i) {
    for (int j = 0; j < n; ++j) {
      double sum = 0;
      for (int p = 0; p < k; ++p) sum += double(a[i * lda + p]) * b[j * ldb + p];
      c[i * ldc + j] = alpha * float(sum) + beta * c[i * ldc + j];
    }
  }
#endif
}

void gemm_tn(int m, int n, int k, float alpha, const float *a, int lda,
             const float *b, int ldb, float beta, float *c, int ldc) {
#if defined(__APPLE__)
  cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, m, n, k, alpha,
              a, lda, b, ldb, beta, c, ldc);
#else
  for (int i = 0; i < m; ++i) {
    for (int j = 0; j < n; ++j) {
      double sum = 0;
      for (int p = 0; p < k; ++p) sum += double(a[p * lda + i]) * b[p * ldb + j];
      c[i * ldc + j] = alpha * float(sum) + beta * c[i * ldc + j];
    }
  }
#endif
}

size_t code_offset(size_t row, int group, int k) {
  const size_t block = row * kRowBytes + size_t(group / 8) * kQ4BlockBytes;
  const int sub = group % 8;
  return block + 16 + size_t(sub / 2) * 32 + size_t(k);
}

uint8_t get_code(const uint8_t *q4, size_t row, int group, int k) {
  const uint8_t packed = q4[code_offset(row, group, k)];
  return uint8_t((packed >> ((group & 1) * 4)) & 15u);
}

void set_code(uint8_t *q4, size_t row, int group, int k, uint8_t code) {
  uint8_t &packed = q4[code_offset(row, group, k)];
  const unsigned shift = unsigned(group & 1) * 4;
  packed = uint8_t((packed & uint8_t(~(15u << shift))) | ((code & 15u) << shift));
}

GroupParam group_param(const uint8_t *q4, size_t row, int group) {
  const uint8_t *block = q4 + row * kRowBytes + size_t(group / 8) * kQ4BlockBytes;
  const int g = group & 7;
  int sc, mn;
  if (g < 4) {
    sc = block[4 + g] & 63;
    mn = block[8 + g] & 63;
  } else {
    const int k = g - 4;
    sc = ((block[4 + k] >> 6) << 4) | (block[12 + k] & 15);
    mn = ((block[8 + k] >> 6) << 4) | (block[12 + k] >> 4);
  }
  const float d = half_to_float(u16le(block));
  const float dmin = half_to_float(u16le(block + 2));
  return {d * float(sc), dmin * float(mn)};
}

float decode_code(GroupParam p, uint8_t q) {
  return p.step * float(q) - p.minimum;
}

void write_atomic(const std::string &path, const std::vector<uint8_t> &data) {
  std::filesystem::path target(path);
  std::filesystem::path temp = target;
#if defined(__APPLE__)
  temp += ".tmp." + std::to_string(static_cast<long long>(getpid()));
#else
  temp += ".tmp";
#endif
  {
    std::ofstream out(temp, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("cannot create output temporary file: " + temp.string());
    if (!data.empty()) out.write(reinterpret_cast<const char *>(data.data()),
                                 std::streamsize(data.size()));
    out.flush();
    if (!out) {
      std::error_code ec;
      std::filesystem::remove(temp, ec);
      throw std::runtime_error("cannot write output file: " + temp.string());
    }
  }
  std::error_code ec;
  std::filesystem::rename(temp, target, ec);
  if (ec) {
    std::filesystem::remove(temp);
    throw std::runtime_error("cannot publish output file: " + ec.message());
  }
}

} // namespace

int main(int argc, char **argv) {
  try {
    if (!little_endian()) throw std::runtime_error("raw input format requires a little-endian host");
    const Options o = parse_args(argc, argv);
    if (same_path(o.output_path, o.bf16_path) || same_path(o.output_path, o.q4_path) ||
        same_path(o.output_path, o.activation_path))
      throw std::runtime_error("output path must differ from every input path");

    size_t weight_values, bf16_bytes, q4_bytes;
    check_product(o.rows, size_t(kWidth), "BF16 weights");
    weight_values = o.rows * size_t(kWidth);
    check_product(weight_values, size_t(2), "BF16 weights");
    bf16_bytes = weight_values * 2;
    check_product(o.rows, size_t(kRowBytes), "Q4_K weights");
    q4_bytes = o.rows * size_t(kRowBytes);
    auto bf16_raw = read_file(o.bf16_path, bf16_bytes, "BF16");
    auto initial_q4 = read_file(o.q4_path, q4_bytes, "Q4_K");
    std::ifstream act_in(o.activation_path, std::ios::binary | std::ios::ate);
    if (!act_in) throw std::runtime_error("cannot open activation file: " + o.activation_path);
    const std::streamoff act_end = act_in.tellg();
    if (act_end <= 0 || uint64_t(act_end) % (uint64_t(kWidth) * 4) != 0)
      throw std::runtime_error("activation file must contain complete nonempty FP32 rows of width 3072");
    const uint64_t act_rows_64 = uint64_t(act_end) / (uint64_t(kWidth) * 4);
    if (act_rows_64 > uint64_t(std::numeric_limits<int>::max()))
      throw std::runtime_error("too many activation rows for the CPU matrix backend");
    const int act_rows = int(act_rows_64);
    size_t act_values, act_bytes;
    check_product(size_t(act_rows), size_t(kWidth), "activation matrix");
    act_values = size_t(act_rows) * size_t(kWidth);
    check_product(act_values, size_t(4), "activation matrix");
    act_bytes = act_values * 4;
    act_in.seekg(0, std::ios::beg);
    std::vector<float> x(act_values);
    if (!act_in.read(reinterpret_cast<char *>(x.data()), std::streamsize(act_bytes)))
      throw std::runtime_error("cannot read activation file: " + o.activation_path);
    if (!std::all_of(x.begin(), x.end(), [](float v) { return std::isfinite(v); }))
      throw std::runtime_error("activation file contains non-finite FP32 values");

    auto q4 = initial_q4;
    // The projection residual is X * (W_BF16 - W_Q4)^T, stored [activation,row].
    size_t residual_count;
    check_product(size_t(act_rows), o.rows, "projection residual");
    residual_count = size_t(act_rows) * o.rows;
    std::vector<float> diff(weight_values);
    for (size_t r = 0; r < o.rows; ++r) {
      for (int group = 0; group < kGroups; ++group) {
        const GroupParam p = group_param(initial_q4.data(), r, group);
        if (!std::isfinite(p.step) || !std::isfinite(p.minimum))
          throw std::runtime_error("Q4_K contains a non-finite scale or minimum");
        for (int k = 0; k < kGroupWidth; ++k) {
          const size_t j = r * kWidth + size_t(group * kGroupWidth + k);
          const float w = bf16_to_float(u16le(bf16_raw.data() + j * 2));
          if (!std::isfinite(w)) throw std::runtime_error("BF16 file contains non-finite values");
          diff[j] = w - decode_code(p, get_code(initial_q4.data(), r, group, k));
        }
      }
    }
    if (o.anchor == "plain") {
      bf16_raw.clear();
      bf16_raw.shrink_to_fit();
    }

    set_blas_threads(o.threads);
    std::vector<float> residual(residual_count);
    gemm_nt(act_rows, int(o.rows), kWidth, 1.0f, x.data(), kWidth,
            diff.data(), kWidth, 0.0f, residual.data(), int(o.rows));
    diff.clear();
    diff.shrink_to_fit();
    const auto all_finite = [](const std::vector<float> &v) {
      return std::all_of(v.begin(), v.end(), [](float f) { return std::isfinite(f); });
    };
    if (!all_finite(residual)) throw std::runtime_error("activation projection overflowed FP32");
    double loss_before = 0.0;
    for (float v : residual) loss_before += double(v) * v;
    const double denominator = double(residual_count);
    double loss = loss_before;
    std::vector<double> pass_mse{loss_before / denominator};
    size_t accepted_updates = 0;

    std::vector<float> h(kGroupWidth * kGroupWidth);
    std::vector<float> gradient(o.rows * kGroupWidth);
    std::vector<float> delta(o.rows * kGroupWidth);

    for (int pass = 0; pass < o.passes; ++pass) {
      size_t updates_this_pass = 0;
      for (int group = 0; group < kGroups; ++group) {
        const int col = group * kGroupWidth;
        // A full local activation Gram block keeps same-group feature
        // correlations in the coordinate updates.
        gemm_tn(kGroupWidth, kGroupWidth, act_rows, 1.0f,
                x.data() + col, kWidth, x.data() + col, kWidth,
                0.0f, h.data(), kGroupWidth);
        if (!all_finite(h)) throw std::runtime_error("activation Gram block overflowed FP32");
        gemm_tn(int(o.rows), kGroupWidth, act_rows, 1.0f,
                residual.data(), int(o.rows), x.data() + col, kWidth,
                0.0f, gradient.data(), kGroupWidth);
        if (!all_finite(gradient)) throw std::runtime_error("activation gradient overflowed FP32");
        std::fill(delta.begin(), delta.end(), 0.0f);

        for (size_t row = 0; row < o.rows; ++row) {
          const GroupParam p = group_param(q4.data(), row, group);
          const GroupParam p0 = group_param(initial_q4.data(), row, group);
          float *g = gradient.data() + row * kGroupWidth;
          float *dw = delta.data() + row * kGroupWidth;
          for (int k = 0; k < kGroupWidth; ++k) {
            const uint8_t old_code = get_code(q4.data(), row, group, k);
            const uint8_t initial_code = get_code(initial_q4.data(), row, group, k);
            const float old_value = decode_code(p, old_code);
            const float initial_value = decode_code(p0, initial_code);
            const size_t weight_index = row * kWidth + size_t(group * kGroupWidth + k);
            const float anchor_value = o.anchor == "bf16"
                ? bf16_to_float(u16le(bf16_raw.data() + weight_index * 2))
                : initial_value;
            const float base = old_value - anchor_value;
            const double hdiag = std::max(0.0, double(h[k * kGroupWidth + k]));
            const double lambda = o.ridge * hdiag;
            double best_gain = 0.0;
            int best_code = int(old_code);
            float best_delta = 0.0f;
            for (int candidate : {int(old_code) - 1, int(old_code) + 1}) {
              if (candidate < 0 || candidate > 15) continue;
              const float next_value = decode_code(p, uint8_t(candidate));
              const float change = next_value - old_value;
              if (change == 0.0f) continue;
              const double data_gain = 2.0 * double(g[k]) * change - hdiag * change * change;
              const double ridge_change = lambda * (2.0 * double(base) * change +
                                                      double(change) * change);
              const double regularized_gain = data_gain - ridge_change;
              // Require every accepted integer move to improve held training
              // projection loss as well as the damped objective.
              if (data_gain > 0.0 && regularized_gain > best_gain) {
                best_gain = regularized_gain;
                best_code = candidate;
                best_delta = change;
              }
            }
            if (best_code == int(old_code)) continue;

            set_code(q4.data(), row, group, k, uint8_t(best_code));
            dw[k] += best_delta;
            ++updates_this_pass;
            for (int j = 0; j < kGroupWidth; ++j)
              g[j] -= h[j * kGroupWidth + k] * best_delta;
          }
        }

        // Commit this group to the projection residual before considering the
        // next group. This carries cross-group activation effects forward.
        gemm_nt(act_rows, int(o.rows), kGroupWidth, -1.0f,
                x.data() + col, kWidth, delta.data(), kGroupWidth,
                1.0f, residual.data(), int(o.rows));
        if (!all_finite(residual)) throw std::runtime_error("updated projection overflowed FP32");
      }
      accepted_updates += updates_this_pass;
      loss = 0.0;
      for (float v : residual) loss += double(v) * v;
      if (!std::isfinite(loss)) throw std::runtime_error("training projection loss overflowed");
      pass_mse.push_back(loss / denominator);
      if (updates_this_pass == 0) break;
    }

    size_t final_changed_codes = 0;
    for (size_t row = 0; row < o.rows; ++row)
      for (int group = 0; group < kGroups; ++group)
        for (int k = 0; k < kGroupWidth; ++k)
          final_changed_codes += get_code(q4.data(), row, group, k) !=
                                 get_code(initial_q4.data(), row, group, k);

    write_atomic(o.output_path, q4);
    std::cout << std::setprecision(10)
              << "gdp_v_fit rows=" << o.rows
              << " width=" << kWidth
              << " activation_rows=" << act_rows
              << " passes=" << o.passes
              << " ridge=" << o.ridge
              << " anchor=" << o.anchor
              << " threads=" << o.threads
              << " train_mse_before=" << loss_before / denominator
              << " train_mse_after=" << loss / denominator
              << " train_mse_passes=";
    for (size_t i = 0; i < pass_mse.size(); ++i) {
      if (i) std::cout << ',';
      std::cout << pass_mse[i];
    }
    std::cout
              << " final_changed_codes=" << final_changed_codes
              << " accepted_updates=" << accepted_updates
              << " q4_bytes=" << q4.size() << '\n';
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "gdp_v_fit: " << e.what() << '\n';
    return 2;
  }
}
