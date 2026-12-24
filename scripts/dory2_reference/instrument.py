#!/usr/bin/env python3
"""Install reproducible, opt-in trace labels in the pinned llama.cpp checkout."""
import argparse
import pathlib
import subprocess

PIN = "c7a2009584dce855eb7dece379010e89f1ceb521"
FILE = "src/models/dory2.cpp"


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], text=True)


def instrument(source):
    def replace(old, new):
        nonlocal source
        if source.count(old) != 1:
            raise ValueError(f"expected exactly one source anchor: {old[:90]!r}")
        source = source.replace(old, new, 1)

    replace("#include <limits>", "#include <cstdio>\n#include <cstdlib>\n#include <limits>")
    replace("    auto * input_h = cur;\n", "    auto * input_h = cur;\n")  # check the pinned anchor
    replace("        auto * loop_input = ggml_add(ctx0, state, input_h);",
            '        auto * loop_input = ggml_add(ctx0, state, input_h);\n'
            '        cb(loop_input, "dory_loop_input", k);')
    replace("        for (uint32_t i = 0; i < model.n_recurrent; ++i) {",
            '        if (k > 0) { cb(cur, "dory_loop_entry", k); }\n'
            "        for (uint32_t i = 0; i < model.n_recurrent; ++i) {")
    replace("        auto * beta = ggml_mul(ctx0, ggml_sigmoid(ctx0, build_linear(model.state_update, loop_input)), alpha);",
            '        cb(cur, "dory_loop_output", k);\n'
            "        auto * beta = ggml_mul(ctx0, ggml_sigmoid(ctx0, build_linear(model.state_update, loop_input)), alpha);")
    replace("        state = ggml_add(ctx0, state, ggml_mul(ctx0, ggml_sub(ctx0, new_state, state), gate));",
            "        state = ggml_add(ctx0, state, ggml_mul(ctx0, ggml_sub(ctx0, new_state, state), gate));\n"
            '        cb(state, "dory_loop_state", k);')
    replace("    auto * residual = cur;\n",
            '    auto * residual = cur;\n    if (il == 0) { cb(residual, "dory_gdp_residual_in", il); }\n')
    replace("        case '-':\n            cur = build_lora_mm(l.ffn_down, ggml_sqr(ctx0, ggml_relu(ctx0, build_lora_mm(l.ffn_up, cur))));\n            break;",
            """        case '-': {
            auto * up = build_lora_mm(l.ffn_up, cur);
            cb(up, "dory_mlp_up", il);
            auto * act = ggml_sqr(ctx0, ggml_relu(ctx0, up));
            cb(act, "dory_mlp_relu2", il);
            cur = build_lora_mm(l.ffn_down, act);
            cb(cur, "dory_mlp_out", il);
        } break;""")
    replace("            cur = build_attn(inp->get_attn(), l.wo, nullptr, q, k, v, nullptr, nullptr, nullptr, 1.0f/sqrtf(hparams.n_embd_head_k()), model.cache_layer[il]);",
            '            cb(q, "dory_attn_q", il); cb(k, "dory_attn_k", il); cb(v, "dory_attn_v", il);\n'
            "            cur = build_attn(inp->get_attn(), l.wo, nullptr, q, k, v, nullptr, nullptr, nullptr, 1.0f/sqrtf(hparams.n_embd_head_k()), model.cache_layer[il]);\n"
            '            cb(cur, "dory_attn_out", il);')
    replace("    auto * q = build_lora_mm(l.wq, cur);\n",
            '    cb(cur, "dory_gdp_input", il);\n    auto * q = build_lora_mm(l.wq, cur);\n')
    replace("    auto * mixed = ggml_concat(ctx0, ggml_concat(ctx0, v, k, 0), q, 0);",
            '    cb(q, "dory_gdp_q_proj", il); cb(k, "dory_gdp_k_proj", il);\n'
            '    cb(v, "dory_gdp_v_proj", il); cb(z, "dory_gdp_gate", il);\n'
            "    auto * mixed = ggml_concat(ctx0, ggml_concat(ctx0, v, k, 0), q, 0);")
    replace("    conv = ggml_silu(ctx0, ggml_ssm_conv(ctx0, conv, l.ssm_conv1d));",
            '    cb(conv, "dory_gdp_conv_input", il);\n'
            "    conv = ggml_ssm_conv(ctx0, conv, l.ssm_conv1d);\n"
            '    cb(conv, "dory_gdp_conv", il);\n'
            "    conv = ggml_silu(ctx0, conv);\n"
            '    cb(conv, "dory_gdp_conv_silu", il);')
    replace("    auto result = build_delta_net(q, k, v, g, b, state);",
            """    cb(q, "dory_gdp_q", il); cb(k, "dory_gdp_k", il); cb(v, "dory_gdp_v", il);
    cb(g, "dory_gdp_decay", il); cb(b, "dory_gdp_beta", il);
    cb(state, "dory_gdp_state_in", il);

    // The normal reference uses one fused delta-net operation. For a short
    // first-layer diagnostic, an opt-in graph executes each update separately.
    // This is a different execution graph and must be checked against fused output.
    std::pair<ggml_tensor *, ggml_tensor *> result;
    if (il == 0 && std::getenv("DORY2_TRACE_STEPS")) {
        if (ns != 1 || nt > 16) {
            throw std::runtime_error("DORY2_TRACE_STEPS requires one sequence and at most 16 tokens per ubatch");
        }
        auto slice = [&](ggml_tensor * t, int64_t pos) {
            return ggml_view_4d(ctx0, t, t->ne[0], t->ne[1], 1, 1,
                                t->nb[1], t->nb[2], t->nb[3], pos*t->nb[2]);
        };
        ggml_tensor * all = nullptr;
        for (int64_t pos = 0; pos < m*nt; ++pos) {
            auto step = build_delta_net(slice(q, pos), slice(k, pos), slice(v, pos),
                                        slice(g, pos), slice(b, pos), state);
            char label[64];
            std::snprintf(label, sizeof(label), "dory_gdp_step_state_t%03d_s%d", int(pos/m), int(pos%m));
            cb(step.second, label, il);
            std::snprintf(label, sizeof(label), "dory_gdp_step_out_t%03d_s%d", int(pos/m), int(pos%m));
            cb(step.first, label, il);
            all = all ? ggml_concat(ctx0, all, step.first, 2) : step.first;
            state = step.second;
        }
        result = {all, state};
    } else {
        result = build_delta_net(q, k, v, g, b, state);
    }
    cb(result.first, "dory_gdp_delta_out", il);
    cb(result.second, "dory_gdp_state_out", il);""")
    replace("    return build_lora_mm(l.ssm_out, out);",
            '    cb(out, "dory_gdp_gated_norm", il);\n'
            "    auto * projected = build_lora_mm(l.ssm_out, out);\n"
            '    cb(projected, "dory_gdp_out", il);\n'
            "    return projected;")
    return source


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkout", type=pathlib.Path)
    args = parser.parse_args()
    root = args.checkout.resolve()
    if git(root, "rev-parse", "HEAD").strip() != PIN:
        raise SystemExit("llama.cpp checkout is not at the pinned revision")
    for entry in git(root, "status", "--porcelain=v1", "--untracked-files=all").splitlines():
        if entry != f" M {FILE}":
            raise SystemExit(f"refusing checkout with unrelated changes: {entry}")
    original = git(root, "show", f"{PIN}:{FILE}")
    updated = instrument(original)
    target = root / FILE
    current = target.read_text()
    if current not in (original, updated):
        raise SystemExit(f"refusing to overwrite unexpected changes to {target}")
    if current != updated:
        target.write_text(updated)
    print(f"Trace instrumentation installed in {target}")


if __name__ == "__main__":
    main()
