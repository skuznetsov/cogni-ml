#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using clock_type = std::chrono::steady_clock;

// Share explicit phase boundaries with the external GPU sampler.
static int64_t benchmark_ns() {
    timespec stamp{};
    if (clock_gettime(CLOCK_MONOTONIC_RAW, &stamp) != 0)
        throw std::runtime_error("clock_gettime failed");
    return int64_t(stamp.tv_sec) * 1000000000 + stamp.tv_nsec;
}

struct options {
    std::string model, trace_dir;
    std::vector<llama_token> ids, decode_ids;
    int loops = 2, warmup = 1, repeat = 3, flash = 0, greedy = 0;
    bool bench = false, steps = false, serial = false;
};

static int parse_int(const std::string & s) {
    size_t used = 0;
    int n = std::stoi(s, &used);
    if (used != s.size()) throw std::runtime_error("Invalid integer: " + s);
    return n;
}

static std::vector<llama_token> parse_ids(const std::string & s) {
    std::vector<llama_token> ids;
    std::istringstream in(s);
    std::string part;
    while (std::getline(in, part, ',')) {
        int id = parse_int(part);
        if (id < 0) throw std::runtime_error("Token IDs must be nonnegative");
        ids.push_back(id);
    }
    if (ids.empty() || s.back() == ',') throw std::runtime_error("Empty token ID");
    return ids;
}

static void usage() {
    std::cout << "dory2-reference --model FILE --loops 1..4 --ids ID,ID,... "
                 "(--greedy N | --trace-dir EMPTY_DIR [--steps | --serial] | --bench --decode-ids ID,ID,... "
                 "[--warmup N] [--repeat N]) [--flash 0|1]\n";
}

static options parse(int argc, char ** argv) {
    options o;
    for (int i = 1; i < argc; ++i) {
        std::string key = argv[i];
        auto value = [&]() -> std::string {
            if (++i >= argc) throw std::runtime_error("Missing value for " + key);
            return argv[i];
        };
        if (key == "--model") o.model = value();
        else if (key == "--loops") o.loops = parse_int(value());
        else if (key == "--ids") o.ids = parse_ids(value());
        else if (key == "--decode-ids") o.decode_ids = parse_ids(value());
        else if (key == "--trace-dir") o.trace_dir = value();
        else if (key == "--bench") o.bench = true;
        else if (key == "--greedy") {
            o.greedy = parse_int(value());
            if (o.greedy < 1) throw std::runtime_error("Expected a positive generation limit");
        }
        else if (key == "--steps") o.steps = true;
        else if (key == "--serial") o.serial = true;
        else if (key == "--warmup") o.warmup = parse_int(value());
        else if (key == "--repeat") o.repeat = parse_int(value());
        else if (key == "--flash") o.flash = parse_int(value());
        else throw std::runtime_error("Unknown argument: " + key);
    }
    if (o.model.empty() || o.ids.empty() || o.loops < 1 || o.loops > 4 ||
        o.flash < 0 || o.flash > 1 || o.warmup < 0 || o.repeat < 1 ||
        (o.bench && (!o.trace_dir.empty() || o.steps || o.serial || o.decode_ids.empty())) ||
        (o.greedy && (o.bench || !o.trace_dir.empty() || o.steps || o.serial || !o.decode_ids.empty() ||
                      o.ids.size() + o.greedy - 1 > 4096)) ||
        (o.serial && o.steps) ||
        (!o.bench && !o.greedy && (o.trace_dir.empty() || !o.decode_ids.empty())) ||
        (o.steps && o.ids.size() > 16) || o.ids.size() + o.decode_ids.size() > 4096) {
        throw std::runtime_error("Invalid arguments; see --help");
    }
    return o;
}

static int layer_index(const std::string & name) {
    size_t dash = name.rfind('-');
    if (dash == std::string::npos || dash + 1 == name.size()) return -1;
    const std::string tail = name.substr(dash + 1);
    if (tail.find_first_not_of("0123456789") != std::string::npos) return -1;
    return parse_int(tail);
}

static int physical(int il, int loops) {
    if (il < 0) return -1;
    if (il < 14) return il;
    if (il < 14 + 24*loops) return 14 + (il - 14)%24;
    if (il < 28 + 24*loops) return 38 + il - (14 + 24*loops);
    return -1;
}

struct serial_entry {
    std::ofstream out;
    ggml_type type;
    int64_t width;
    size_t rows = 0;

    serial_entry(const fs::path & path, ggml_type type, int64_t width)
        : out(path, std::ios::binary), type(type), width(width) {
        if (!out) throw std::runtime_error("Cannot create trace tensor " + path.string());
    }
};

struct trace {
    fs::path dir;
    int loops;
    std::ofstream manifest;
    std::set<std::string> names;
    std::string error;
    bool serial = false;
    size_t position = 0;
    std::map<std::string, serial_entry> serial_entries;

    bool wanted(const std::string & name) const {
        if (name == "result_norm") return true;
        int il = layer_index(name);
        int p = physical(il, loops);
        if (name.rfind("l_out-", 0) == 0)
            return p == 0 || p == 1 || p == 5 || p == 13 || p == 14;
        if (serial) {
            return name.rfind("dory_loop_state-", 0) == 0 ||
                   name == "dory_gdp_input-0" || name == "dory_gdp_v_proj-0" ||
                   name == "dory_gdp_k_proj-0" || name == "dory_gdp_q_proj-0" ||
                   name == "dory_gdp_gated_norm-0" || name == "dory_gdp_out-0";
        }
        if (name.rfind("dory_loop_", 0) == 0) return true;
        if (name.rfind("dory_gdp_", 0) == 0)
            return il == 0 || (p == 14 && (name.rfind("dory_gdp_input-", 0) == 0 ||
                                           name.rfind("dory_gdp_out-", 0) == 0));
        if (name.rfind("dory_mlp_", 0) == 0) return p == 1;
        if (name.rfind("dory_attn_", 0) == 0) return p == 5;
        return false;
    }

    void save(ggml_tensor * t, const std::string & name) {
        if (name.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789_-") != std::string::npos)
            throw std::runtime_error("Unsafe tensor name");
        if (!names.insert(name).second) throw std::runtime_error("Duplicate trace tensor " + name);
        if (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_F16 && t->type != GGML_TYPE_BF16)
            throw std::runtime_error("Unsupported trace dtype for " + name);
        std::vector<uint8_t> bytes(ggml_nbytes(t));
        ggml_backend_tensor_get(t, bytes.data(), 0, bytes.size());
        std::vector<float> values;
        values.reserve(ggml_nelements(t));
        for (int64_t i3 = 0; i3 < t->ne[3]; ++i3)
        for (int64_t i2 = 0; i2 < t->ne[2]; ++i2)
        for (int64_t i1 = 0; i1 < t->ne[1]; ++i1)
        for (int64_t i0 = 0; i0 < t->ne[0]; ++i0) {
            size_t offset = i0*t->nb[0] + i1*t->nb[1] + i2*t->nb[2] + i3*t->nb[3];
            float value;
            if (t->type == GGML_TYPE_F32) std::memcpy(&value, bytes.data() + offset, sizeof(value));
            else {
                uint16_t bits;
                std::memcpy(&bits, bytes.data() + offset, sizeof(bits));
                value = t->type == GGML_TYPE_F16 ? ggml_fp16_to_fp32(bits) : ggml_bf16_to_fp32(ggml_bf16_t{bits});
            }
            values.push_back(value);
        }
        if (serial) {
            if (t->ne[0] <= 0 || t->ne[1] != 1 || t->ne[2] != 1 || t->ne[3] != 1)
                throw std::runtime_error("Expected one row for " + name);
            auto it = serial_entries.find(name);
            if (it == serial_entries.end()) {
                if (position != 0) throw std::runtime_error("Unexpected serial tensor " + name);
                it = serial_entries.try_emplace(name, dir / (name + ".f32"), t->type, t->ne[0]).first;
            }
            auto & entry = it->second;
            if (entry.type != t->type || entry.width != t->ne[0] || entry.rows != position)
                throw std::runtime_error("Inconsistent serial tensor " + name);
            entry.out.write(reinterpret_cast<const char *>(values.data()), values.size()*sizeof(float));
            if (!entry.out) throw std::runtime_error("Failed writing " + name);
            ++entry.rows;
            return;
        }
        std::ofstream out(dir / (name + ".f32"), std::ios::binary);
        if (!out) throw std::runtime_error("Cannot create trace tensor " + name);
        out.write(reinterpret_cast<const char *>(values.data()), values.size()*sizeof(float));
        out.close();
        if (!out) throw std::runtime_error("Failed writing " + name);
        manifest << "{\"name\":\"" << name << "\",\"file\":\"" << name
                 << ".f32\",\"source_type\":\"" << ggml_type_name(t->type)
                 << "\",\"dtype\":\"f32le\",\"shape\":["
                 << t->ne[0] << "," << t->ne[1] << "," << t->ne[2] << "," << t->ne[3]
                 << "],\"strides_bytes\":[" << t->nb[0] << "," << t->nb[1] << ","
                 << t->nb[2] << "," << t->nb[3] << "]}\n";
        if (!manifest) throw std::runtime_error("Failed writing manifest");
    }

    void finish_serial_row() {
        if (!error.empty()) throw std::runtime_error(error);
        for (const char * required : {"l_out-0", "l_out-1", "l_out-5", "l_out-13", "result_norm",
                                      "dory_gdp_input-0", "dory_gdp_v_proj-0", "dory_gdp_k_proj-0",
                                      "dory_gdp_q_proj-0", "dory_gdp_gated_norm-0", "dory_gdp_out-0"}) {
            if (!names.count(required)) throw std::runtime_error(std::string("Missing trace: ") + required);
        }
        for (int k = 0; k < loops; ++k) {
            for (const auto & name : {"dory_loop_state-" + std::to_string(k),
                                      "l_out-" + std::to_string(14 + 24*k)}) {
                if (!names.count(name)) throw std::runtime_error("Missing trace: " + name);
            }
        }
        if (names.size() != serial_entries.size()) throw std::runtime_error("Missing serial trace row");
        names.clear();
        ++position;
    }

    void finish_serial(size_t count) {
        if (position != count) throw std::runtime_error("Incorrect serial trace length");
        for (auto & item : serial_entries) {
            const auto & name = item.first;
            auto & entry = item.second;
            if (entry.rows != count) throw std::runtime_error("Incomplete serial tensor " + name);
            entry.out.close();
            if (!entry.out) throw std::runtime_error("Failed writing " + name);
            const int64_t row_bytes = 4 * entry.width;
            const int64_t all_bytes = row_bytes * static_cast<int64_t>(count);
            manifest << "{\"name\":\"" << name << "\",\"file\":\"" << name
                     << ".f32\",\"source_type\":\"" << ggml_type_name(entry.type)
                     << "\",\"dtype\":\"f32le\",\"shape\":[" << entry.width << "," << count
                     << ",1,1],\"strides_bytes\":[4," << row_bytes << "," << all_bytes << "," << all_bytes << "]}\n";
        }
        if (!manifest) throw std::runtime_error("Failed writing manifest");
    }
};

static bool observe(ggml_tensor * t, bool ask, void * user_data) {
    auto & tr = *static_cast<trace *>(user_data);
    const std::string name = ggml_get_name(t);
    if (!tr.wanted(name)) return false;
    if (ask) return true;
    try { tr.save(t, name); }
    catch (const std::exception & e) { tr.error = e.what(); }
    return true;
}

static void run_batch(llama_context * ctx, llama_batch_ext * batch,
                      const std::vector<llama_token> & ids, int start, bool all_logits) {
    llama_batch_ext_clear(batch);
    for (size_t i = 0; i < ids.size(); ++i) {
        int idx = llama_batch_ext_add_token(batch, 0, ids[i]);
        llama_pos pos = start + static_cast<int>(i);
        if (idx < 0 || !llama_batch_ext_set_pos(batch, idx, &pos) ||
            !llama_batch_ext_set_output_logits(batch, idx, all_logits || i + 1 == ids.size()))
            throw std::runtime_error("Cannot build batch");
    }
    int status = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
    if (status != 0) throw std::runtime_error("llama_process returned " + std::to_string(status));
    llama_synchronize(ctx);
}

static double milliseconds(clock_type::time_point a, clock_type::time_point b) {
    return std::chrono::duration<double, std::milli>(b-a).count();
}

static void write_logits(llama_context * ctx, const fs::path & dir, int n_tokens, int vocab) {
    std::ofstream out(dir / "logits.f32", std::ios::binary);
    if (!out) throw std::runtime_error("Cannot create logits.f32");
    for (int i = 0; i < n_tokens; ++i) {
        const float * p = llama_get_logits_ith(ctx, i);
        if (!p) throw std::runtime_error("Missing logits");
        out.write(reinterpret_cast<const char *>(p), sizeof(float)*vocab);
    }
    out.close();
    if (!out) throw std::runtime_error("Failed writing logits.f32");
}

static std::string json_string(const std::string & s) {
    std::ostringstream out;
    out << '"';
    for (unsigned char c : s) {
        if (c == '"' || c == '\\') out << '\\' << c;
        else if (c < 32) out << "\\u" << std::hex << std::setw(4) << std::setfill('0') << int(c);
        else out << c;
    }
    out << '"';
    return out.str();
}

int main(int argc, char ** argv) {
    if (argc == 2 && std::string(argv[1]) == "--help") { usage(); return 0; }
    try {
#if !defined(__APPLE__) || !defined(__aarch64__)
        throw std::runtime_error("This reference build requires arm64 macOS");
#endif
        static_assert(sizeof(float) == 4, "f32 required");
        options o = parse(argc, argv);
        if (o.steps) setenv("DORY2_TRACE_STEPS", "1", 1);
        else unsetenv("DORY2_TRACE_STEPS");
        trace tr{ o.trace_dir, o.loops };
        tr.serial = o.serial;
        const bool tracing = !o.bench && !o.greedy;
        if (tracing) {
            fs::create_directories(tr.dir);
            if (!fs::is_empty(tr.dir)) throw std::runtime_error("Trace directory must be empty");
            tr.manifest.open(tr.dir / "manifest.jsonl");
            if (!tr.manifest) throw std::runtime_error("Cannot create manifest");
        }
        llama_backend_init();
        std::string metal;
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            auto dev = ggml_backend_dev_get(i);
            auto reg = ggml_backend_dev_backend_reg(dev);
            if (std::string(ggml_backend_reg_name(reg)) == "MTL" &&
                ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                metal = std::string(ggml_backend_dev_name(dev)) + " " + ggml_backend_dev_description(dev);
                break;
            }
        }
        if (metal.empty() || !llama_supports_gpu_offload())
            throw std::runtime_error("Metal GPU backend unavailable");
        std::cerr << "Metal device: " << metal << "\n";

        llama_model_kv_override overrides[3] = {};
        overrides[0].tag = LLAMA_KV_OVERRIDE_TYPE_INT;
        std::strcpy(overrides[0].key, "dory2.num_loops");
        overrides[0].val_i64 = o.loops;
        overrides[1].tag = LLAMA_KV_OVERRIDE_TYPE_STR;
        std::strcpy(overrides[1].key, "dory2.recurrent_kv_cache_mode");
        std::strcpy(overrides[1].val_str, "per_loop");

        auto mp = llama_model_default_params();
        mp.n_gpu_layers = -1;
        mp.kv_overrides = overrides;
        auto load_start = clock_type::now();
        llama_model * model = llama_model_load_from_file(o.model.c_str(), mp);
        if (!model) throw std::runtime_error("Model load failed");
        char arch[64] = {};
        if (llama_model_meta_val_str(model, "general.architecture", arch, sizeof(arch)) < 0 ||
            std::string(arch) != "dory2" || llama_model_n_layer(model) != 52) {
            throw std::runtime_error("Expected the 52-layer Dory 2 model");
        }
        int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
        if (vocab != 131072) throw std::runtime_error("Unexpected vocabulary size");
        for (auto & list : {o.ids, o.decode_ids})
            for (auto id : list) if (id >= vocab) throw std::runtime_error("Token ID exceeds vocabulary");
        auto cp = llama_context_default_params();
        cp.n_ctx = 4096;
        cp.n_batch = o.serial ? 1 : static_cast<uint32_t>(o.ids.size());
        cp.n_ubatch = cp.n_batch;
        cp.n_seq_max = 1;
        cp.type_k = GGML_TYPE_F16;
        cp.type_v = GGML_TYPE_F16;
        cp.flash_attn_type = o.flash ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
        cp.offload_kqv = true;
        cp.op_offload = true;
        cp.no_perf = false;
        cp.cb_eval = tracing ? observe : nullptr;
        cp.cb_eval_user_data = tracing ? &tr : nullptr;
        llama_context * ctx = llama_init_from_model(model, cp);
        if (!ctx) throw std::runtime_error("Context creation failed");
        auto load_end = clock_type::now();
        auto batch = llama_batch_ext_init(ctx);
        if (!batch) throw std::runtime_error("Batch allocation failed");
        if (o.bench) {
            std::cout << "load_ms=" << milliseconds(load_start, load_end) << "\n";
            for (int r = -o.warmup; r < o.repeat; ++r) {
                llama_memory_clear(llama_get_memory(ctx), true);
                auto a = benchmark_ns();
                run_batch(ctx, batch, o.ids, 0, false);
                auto b = benchmark_ns();
                for (size_t i = 0; i < o.decode_ids.size(); ++i)
                    run_batch(ctx, batch, {o.decode_ids[i]}, static_cast<int>(o.ids.size() + i), false);
                auto c = benchmark_ns();
                std::cout << (r < 0 ? "warmup" : "sample") << " index=" << r
                          << " prefill_tokens=" << o.ids.size() << " decode_tokens=" << o.decode_ids.size()
                          << std::setprecision(15)
                          << " prefill_ms=" << (b - a) / 1e6 << " decode_ms=" << (c - b) / 1e6
                          << " start_ns=" << a << " split_ns=" << b << " end_ns=" << c << "\n";
            }
        } else if (o.greedy) {
            // Match the serving workload without installing trace callbacks.
            run_batch(ctx, batch, o.ids, 0, false);
            std::ostringstream generated;
            for (int step = 0; step < o.greedy; ++step) {
                const float * row = llama_get_logits_ith(ctx, -1);
                if (!row) throw std::runtime_error("Missing generation logits");
                llama_token best = 0;
                for (int id = 0; id < vocab; ++id) {
                    if (!std::isfinite(row[id])) throw std::runtime_error("Nonfinite generation logits");
                    if (row[id] > row[best]) best = id;
                }
                generated << (step ? "," : "") << best;
                if (llama_vocab_is_eog(llama_model_get_vocab(model), best) || step + 1 == o.greedy) break;
                run_batch(ctx, batch, {best}, static_cast<int>(o.ids.size()) + step, false);
            }
            std::cout << "generated_ids=" << generated.str() << "\n";
        } else if (o.serial) {
            std::ofstream logits(tr.dir / "logits.f32", std::ios::binary);
            if (!logits) throw std::runtime_error("Cannot create logits.f32");
            for (size_t i = 0; i < o.ids.size(); ++i) {
                // Keep the context and its sequence memory alive across calls.
                run_batch(ctx, batch, {o.ids[i]}, static_cast<int>(i), true);
                tr.finish_serial_row();
                const float * p = llama_get_logits_ith(ctx, 0);
                if (!p) throw std::runtime_error("Missing serial logits");
                logits.write(reinterpret_cast<const char *>(p), sizeof(float)*vocab);
                if (!logits) throw std::runtime_error("Failed writing logits.f32");
            }
            logits.close();
            if (!logits) throw std::runtime_error("Failed closing logits.f32");
            tr.finish_serial(o.ids.size());
        } else {
            run_batch(ctx, batch, o.ids, 0, true);
            if (!tr.error.empty()) throw std::runtime_error(tr.error);
            for (const char * required : {"l_out-0", "l_out-1", "l_out-5", "l_out-13",
                                          "dory_gdp_residual_in-0", "dory_gdp_input-0", "dory_gdp_conv_silu-0",
                                          "dory_gdp_state_out-0", "dory_mlp_out-1",
                                          "dory_attn_out-5", "result_norm"}) {
                if (!tr.names.count(required)) throw std::runtime_error(std::string("Missing trace: ") + required);
            }
            if (!tr.names.count("dory_loop_state-" + std::to_string(o.loops-1)))
                throw std::runtime_error("Missing final loop state");
            if (o.steps) {
                for (size_t t = 0; t < o.ids.size(); ++t) {
                    for (int step = 0; step < 3; ++step) {
                        char name[96];
                        std::snprintf(name, sizeof(name), "dory_gdp_step_out_t%03zu_s%d-0", t, step);
                        if (!tr.names.count(name)) throw std::runtime_error(std::string("Missing trace: ") + name);
                        if (t + 1 != o.ids.size() || step != 2) {
                            std::snprintf(name, sizeof(name), "dory_gdp_step_state_t%03zu_s%d-0", t, step);
                            if (!tr.names.count(name)) throw std::runtime_error(std::string("Missing trace: ") + name);
                        }
                    }
                }
            }
            write_logits(ctx, tr.dir, static_cast<int>(o.ids.size()), vocab);
        }
        if (tracing) {
            tr.manifest << "{\"name\":\"logits\",\"file\":\"logits.f32\",\"dtype\":\"f32le\","
                        << "\"shape\":[" << vocab << "," << o.ids.size() << ",1,1]}\n";
            tr.manifest.close();
            if (!tr.manifest) throw std::runtime_error("Failed closing manifest");
            std::ofstream meta(tr.dir / "run.json");
            meta << "{\n  \"schema\": 1,\n  \"llama_commit\": \"c7a2009584dce855eb7dece379010e89f1ceb521\",\n"
                 << "  \"loops\": " << o.loops << ",\n  \"kv_mode\": \"per_loop\",\n"
                 << "  \"kv_dtype\": \"f16\",\n  \"context\": 4096,\n  \"batch\": 1,\n"
                 << "  \"flash\": " << o.flash << ",\n  \"steps\": " << (o.steps ? "true" : "false") << ",\n";
            if (o.serial) meta << "  \"serial\": true,\n";
            meta << "  \"device\": " << json_string(metal) << ",\n  \"ids\": [";
            for (size_t i = 0; i < o.ids.size(); ++i) meta << (i ? "," : "") << o.ids[i];
            meta << "]\n}\n";
            meta.close();
            if (!meta) throw std::runtime_error("Failed writing run metadata");
            std::cout << "Trace saved to " << tr.dir << "\n";
        }
        llama_batch_ext_free(batch);
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 0;
    } catch (const std::exception & e) {
        std::cerr << "dory2-reference: " << e.what() << "\n";
        return 1;
    }
}
