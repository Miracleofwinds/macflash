// Regression test for Patch 8 (Layer-First) atomic abort/rollback of DeltaNet recurrent states.
// Reproduces exact P1 report: 11-token prefix + 129-token append (M=3 ubatches @ -ub 64),
// aborting after Layer 0 (DeltaNet) and after Layer 4 (DeltaNet + PLE + QSA), verifying:
//   - rc == 2 (GGML_STATUS_ABORTED)
//   - seq_pos_max == 10
//   - changed_state_bytes == 0 (vs 2,084,352 bytes before fix)
//   - max_abs_logits_diff == 0.0 (vs 1.9374 before fix)
//   - clean resume of the full 129-token append matches non-aborted reference with 0.0 diff
//   - fallback invalidation when MACFLASH_LF_MAX_SNAP_MIB=0 invalidates seq (pos_max == -1)

#include "llama.h"
#include "ggml-backend.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

struct abort_state {
    std::string target_tensor;
    int         target_hits  = 0;
    int         seen_hits    = 0;
    bool        should_abort = false;
};

static bool eval_cb(ggml_tensor * t, bool ask, void * ud) {
    auto * st = static_cast<abort_state *>(ud);
    if (!st || st->target_tensor.empty()) {
        return false;
    }
    if (ask) {
        return std::strcmp(t->name, st->target_tensor.c_str()) == 0;
    }
    if (std::strcmp(t->name, st->target_tensor.c_str()) == 0) {
        st->seen_hits++;
        if (st->seen_hits >= st->target_hits) {
            st->should_abort = true;
        }
    }
    return true;
}

static bool abort_cb(void * ud) {
    auto * st = static_cast<abort_state *>(ud);
    return st && st->should_abort;
}

static size_t count_changed_bytes(const std::vector<uint8_t> & a, const std::vector<uint8_t> & b) {
    if (a.size() != b.size()) {
        return std::max(a.size(), b.size());
    }
    size_t diff = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i] != b[i]) {
            diff++;
        }
    }
    return diff;
}

static float max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size()) {
        return INFINITY;
    }
    float mx = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        float d = std::fabs(a[i] - b[i]);
        if (d > mx) {
            mx = d;
        }
    }
    return mx;
}

static int decode_tokens(llama_context * ctx, const std::vector<llama_token> & toks, int32_t pos0, bool output_last) {
    llama_batch batch = llama_batch_init((int32_t) toks.size(), 0, 1);
    batch.n_tokens = (int32_t) toks.size();
    for (size_t i = 0; i < toks.size(); ++i) {
        batch.token[i]     = toks[i];
        batch.pos[i]       = pos0 + (int32_t) i;
        batch.n_seq_id[i]  = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i]    = (output_last && i + 1 == toks.size()) ? 1 : 0;
    }
    const int rc = llama_decode(ctx, batch);
    llama_batch_free(batch);
    return rc;
}

static std::vector<float> read_logits(llama_context * ctx, int32_t n_vocab) {
    const float * p = llama_get_logits_ith(ctx, -1);
    std::vector<float> out(n_vocab);
    std::memcpy(out.data(), p, (size_t) n_vocab * sizeof(float));
    return out;
}

static std::vector<uint8_t> save_seq0(llama_context * ctx) {
    llama_synchronize(ctx);
    const size_t sz = llama_state_seq_get_size(ctx, 0);
    std::vector<uint8_t> buf(sz);
    const size_t got = llama_state_seq_get_data(ctx, buf.data(), buf.size(), 0);
    buf.resize(got);
    return buf;
}

static void restore_seq0(llama_context * ctx, const std::vector<uint8_t> & buf) {
    llama_memory_clear(llama_get_memory(ctx), true);
    const size_t set = llama_state_seq_set_data(ctx, buf.data(), buf.size(), 0);
    if (set != buf.size()) {
        std::fprintf(stderr, "FATAL: restore_seq0 wrote %zu != %zu\n", set, buf.size());
        std::exit(2);
    }
}

static void quiet_log_cb(enum ggml_log_level level, const char * text, void * user_data) {
    (void) user_data;
    if (level >= GGML_LOG_LEVEL_WARN || std::strstr(text, "macflash") != nullptr) {
        std::fputs(text, stderr);
    }
}

int main(int argc, char ** argv) {
    const char * model_path = (argc > 1 && argv[1][0] != '\0') ? argv[1] : std::getenv("MACFLASH_MODEL");
    if (!model_path || model_path[0] == '\0') {
        std::fprintf(stderr, "Usage: %s /path/to/Qwen4-35B-A3B.gguf (or set MACFLASH_MODEL)\n", argv[0]);
        return 2;
    }

    llama_log_set(quiet_log_cb, nullptr);
    ggml_backend_load_all();
    llama_backend_init();

    // Find MTL0 buffer type for K=8 pinned layers
    ggml_backend_buffer_type_t mtl_buft = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            mtl_buft = ggml_backend_dev_buffer_type(dev);
            break;
        }
    }
    if (!mtl_buft) {
        std::fprintf(stderr, "FATAL: no Metal GPU device available\n");
        return 1;
    }

    llama_model_tensor_buft_override ovrs[] = {
        { "per_layer_token_embd",                                            ggml_backend_cpu_buffer_type() },
        { "blk\\.(39|13|9|1|22|23|2|5)\\.ffn_(gate|up|down)_exps\\.weight",  mtl_buft                       },
        { "\\.ffn_(gate|up|down)_exps\\.weight",                             ggml_backend_cpu_buffer_type() },
        { nullptr,                                                           nullptr                        },
    };

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers          = 99;
    mparams.load_mode             = LLAMA_LOAD_MODE_MMAP;
    mparams.lazy_mode             = LLAMA_LAZY_MODE_ON;
    mparams.use_extra_bufts       = false;
    mparams.tensor_buft_overrides = ovrs;

    llama_model * model = llama_model_load_from_file(model_path, mparams);
    if (!model) {
        std::fprintf(stderr, "FATAL: failed to load model\n");
        return 1;
    }

    const llama_vocab * vocab   = llama_model_get_vocab(model);
    const int32_t       n_vocab = llama_vocab_n_tokens(vocab);

    abort_state ab;

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx                = 4096;
    cparams.n_batch              = 2048;
    cparams.n_ubatch             = 64;   // 129 appended tokens -> 3 ubatches (triggers Layer-First!)
    cparams.n_seq_max            = 1;
    cparams.flash_attn_type      = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cparams.type_k               = GGML_TYPE_Q4_0;
    cparams.type_v               = GGML_TYPE_Q4_0;
    cparams.moe_cache_size       = 5888ull * 1024 * 1024;
    cparams.cb_eval              = eval_cb;
    cparams.cb_eval_user_data    = &ab;
    cparams.abort_callback       = abort_cb;
    cparams.abort_callback_data  = &ab;

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        std::fprintf(stderr, "FATAL: failed to init context\n");
        llama_model_free(model);
        return 1;
    }

    // Build deterministic 11-token prefix + 129-token append + 1-token probe
    const std::string text =
        "The quick brown fox jumps over the lazy dog while Apple Silicon unified memory streams sparse MoE "
        "experts efficiently across forty transformer and DeltaNet layers with zero macOS swap usage and exact "
        "numerical parity across chunked prefill boundaries. Let us verify that aborting a Layer-First super-chunk "
        "mid-execution restores every recurrent state tensor byte for byte without corrupting the prefix cache. "
        "Additional padding tokens ensure we have well over two hundred distinct tokens to slice cleanly "
        "into an eleven token prefix, a one hundred twenty nine token append batch, and a deterministic probe token. "
        "In computer architecture, loop interchange swaps the inner and outer iteration orders so weight matrices "
        "loaded from NVMe storage are reused across every micro-batch before advancing to the next transformer block, "
        "reducing disk bandwidth by nearly fifty times while preserving exact floating-point causality across "
        "gated DeltaNet recurrences, dilated per-layer n-gram convolutions, and block-sparse query-key indexers.";

    std::vector<llama_token> all_toks(512);
    const int n_tok = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), all_toks.data(), (int32_t) all_toks.size(), true, false);
    if (n_tok < 142) {
        std::fprintf(stderr, "FATAL: only tokenized %d tokens (need >= 142)\n", n_tok);
        return 1;
    }
    all_toks.resize(n_tok);

    std::vector<llama_token> prefix(all_toks.begin(), all_toks.begin() + 11);
    std::vector<llama_token> append(all_toks.begin() + 11, all_toks.begin() + 11 + 129);
    std::vector<llama_token> probe(all_toks.begin() + 11, all_toks.begin() + 12);

    llama_memory_t mem = llama_get_memory(ctx);

    // 1. Clean 11-token prefix baseline + clean probe logits + clean double-restore sanity check
    unsetenv("MACFLASH_LF_MAX_SNAP_MIB");
    setenv("MACFLASH_LAYER_FIRST", "1", 1);

    int rc = decode_tokens(ctx, prefix, 0, true);
    if (rc != 0) { std::fprintf(stderr, "FATAL: prefix decode rc=%d\n", rc); return 1; }
    const llama_pos pos_prefix = llama_memory_seq_pos_max(mem, 0);
    const auto state_clean = save_seq0(ctx);

    rc = decode_tokens(ctx, probe, 11, true);
    if (rc != 0) { std::fprintf(stderr, "FATAL: clean probe 1 rc=%d\n", rc); return 1; }
    const auto logits_ref = read_logits(ctx, n_vocab);

    // Verify clean restore determinism (0 diff)
    restore_seq0(ctx, state_clean);
    rc = decode_tokens(ctx, probe, 11, true);
    if (rc != 0) { std::fprintf(stderr, "FATAL: clean probe 2 rc=%d\n", rc); return 1; }
    const float clean_restore_diff = max_abs_diff(logits_ref, read_logits(ctx, n_vocab));

    // Also capture clean full 11+129 logits reference
    restore_seq0(ctx, state_clean);
    rc = decode_tokens(ctx, append, 11, true);
    if (rc != 0) { std::fprintf(stderr, "FATAL: clean full append rc=%d\n", rc); return 1; }
    const auto logits_full_ref = read_logits(ctx, n_vocab);

    std::printf("[BASELINE] prefix_len=%zu pos_max=%d state_bytes=%zu clean_restore_diff=%.6f\n",
                prefix.size(), pos_prefix, state_clean.size(), clean_restore_diff);

    // 2. Test 1: Abort right after Layer 0 completes all 3 ubatches (exact user P1 repro!)
    restore_seq0(ctx, state_clean);
    ab = { "l_last-0", 3, 0, false };
    rc = decode_tokens(ctx, append, 11, true);
    const llama_pos pos_after_L0 = llama_memory_seq_pos_max(mem, 0);
    const auto state_after_L0 = save_seq0(ctx);
    const size_t diff_bytes_L0 = count_changed_bytes(state_clean, state_after_L0);

    ab = {};
    const int rc_probe_L0 = decode_tokens(ctx, probe, 11, true);
    const float logits_diff_L0 = (rc_probe_L0 == 0) ? max_abs_diff(logits_ref, read_logits(ctx, n_vocab)) : INFINITY;

    std::printf("[ABORT_L0] rc=%d pos_max=%d changed_bytes=%zu probe_rc=%d max_logits_diff=%.6f\n",
                rc, pos_after_L0, diff_bytes_L0, rc_probe_L0, logits_diff_L0);

    // 3. Test 2: Abort right after Layer 4 completes all 3 ubatches (DeltaNet L0/L1/L2 + PLE L1 + QSA L3 + DeltaNet L4!)
    restore_seq0(ctx, state_clean);
    ab = { "l_last-4", 3, 0, false };
    const int rc_L4 = decode_tokens(ctx, append, 11, true);
    const llama_pos pos_after_L4 = llama_memory_seq_pos_max(mem, 0);
    const auto state_after_L4 = save_seq0(ctx);
    const size_t diff_bytes_L4 = count_changed_bytes(state_clean, state_after_L4);

    ab = {};
    const int rc_probe_L4 = decode_tokens(ctx, probe, 11, true);
    const float logits_diff_L4 = (rc_probe_L4 == 0) ? max_abs_diff(logits_ref, read_logits(ctx, n_vocab)) : INFINITY;

    std::printf("[ABORT_L4] rc=%d pos_max=%d changed_bytes=%zu probe_rc=%d max_logits_diff=%.6f\n",
                rc_L4, pos_after_L4, diff_bytes_L4, rc_probe_L4, logits_diff_L4);

    // 4. Test 3: Resume full 129-token append immediately after L4 abort rollback (without manual restore!)
    restore_seq0(ctx, state_clean);
    ab = { "l_last-4", 3, 0, false };
    const int rc_pre_resume = decode_tokens(ctx, append, 11, true);
    ab = {};
    const int rc_resume = decode_tokens(ctx, append, 11, true);
    const llama_pos pos_after_resume = llama_memory_seq_pos_max(mem, 0);
    const float logits_diff_resume = (rc_resume == 0) ? max_abs_diff(logits_full_ref, read_logits(ctx, n_vocab)) : INFINITY;

    std::printf("[RESUME_AFTER_L4_ABORT] pre_rc=%d resume_rc=%d pos_max=%d max_logits_diff=%.6f\n",
                rc_pre_resume, rc_resume, pos_after_resume, logits_diff_resume);

    // 5. Test 4: Fallback sequence invalidation when snapshot cap = 0 (MACFLASH_LF_MAX_SNAP_MIB=0)
    restore_seq0(ctx, state_clean);
    setenv("MACFLASH_LF_MAX_SNAP_MIB", "0", 1);
    ab = { "l_last-0", 3, 0, false };
    const int rc_cap0 = decode_tokens(ctx, append, 11, true);
    const llama_pos pos_after_cap0 = llama_memory_seq_pos_max(mem, 0);
    ab = {};
    unsetenv("MACFLASH_LF_MAX_SNAP_MIB");

    std::printf("[CAP0_INVALIDATE] rc=%d pos_max=%d (expected -1)\n", rc_cap0, pos_after_cap0);

    bool ok = true;
    ok &= (pos_prefix == 10 && clean_restore_diff == 0.0f);
    ok &= (rc == 2 && pos_after_L0 == 10 && diff_bytes_L0 == 0 && rc_probe_L0 == 0 && logits_diff_L0 == 0.0f);
    ok &= (rc_L4 == 2 && pos_after_L4 == 10 && diff_bytes_L4 == 0 && rc_probe_L4 == 0 && logits_diff_L4 == 0.0f);
    ok &= (rc_pre_resume == 2 && rc_resume == 0 && pos_after_resume == 139 && logits_diff_resume == 0.0f);
    ok &= (rc_cap0 == 2 && pos_after_cap0 == -1);

    std::printf("\nRESULT: %s\n", ok ? "ALL_PASS" : "FAILED");

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return ok ? 0 : 1;
}
