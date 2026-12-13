/*
 * main.c - Bare-Metal CLI Runner & HC Extractor for iie-gb10 (NVIDIA GB10 CUDA 13.0)
 */
#define _POSIX_C_SOURCE 200809L
#include "../include/iie_api.h"
#include "../include/iie_format.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stdbool.h>
#include <math.h>
#include <time.h>

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int stdout_cb(const char* piece, int len, void* user_data) {
    (void)user_data;
    fwrite(piece, 1, (size_t)len, stdout);
    fflush(stdout);
    return 0;
}

static void print_usage(const char* prog) {
    printf("iie-gb10: Bare-Metal CUDA 13.0 Qwen4-35B-A3B + 20B Native-FP8 PLE CLI\n"
           "Usage: %s [options]\n"
           "  --model <path>         Path to packed .iie binary\n"
           "  --engram <path>        Path to .iie_engram (or --no-engram)\n"
           "  --tokenizer <path>     Path to tokenizer.q4tok\n"
           "  --prompt <text>        User prompt\n"
           "  --prompt-file <file>   Read prompt from file\n"
           "  --system <text>        Optional system prompt\n"
           "  --thinking <mode>      off | none | low | high | xhigh (default: off)\n"
           "  --max-tokens <n>       Max tokens to generate (default: 128)\n"
           "  --temp <f>             Sampling temperature (0 = greedy, default: 0.0)\n"
           "  --top-k <n>            Top-K sampling (default: 20)\n"
           "  --top-p <f>            Top-P sampling (default: 0.80)\n"
           "  --presence-penalty <f> Presence penalty (default: 0.0)\n"
           "  --ctx <n>              Max context window (default: 8192)\n"
           "  --io-threads <n>       Async Engram NVMe threads (default: 16)\n"
           "  --raw-prompt           Skip ChatML template formatting\n"
           "  --no-lm-head           Skip loading LM head (for --extract-layers mode)\n"
           "  --extract-layers <csv> Extract 8192-d HC layers (e.g. 3,7,11,15,19,23,27,31,35,39)\n"
           "  --extract-out <file>   Write extracted FP32 [N,T,8192] binary tensor to file\n", prog);
}

static uint64_t parse_layer_csv(const char* csv, int* out_count) {
    uint64_t mask = 0;
    int cnt = 0;
    const char* p = csv;
    while (p && *p) {
        char* end = NULL;
        long l = strtol(p, &end, 10);
        if (end != p && l >= 0 && l < IIE_NUM_LAYERS) {
            if (!((mask >> l) & 1ULL)) {
                mask |= (1ULL << l);
                cnt++;
            }
        }
        if (!end || *end == '\0') break;
        p = (*end == ',') ? (end + 1) : end;
    }
    if (out_count) *out_count = cnt;
    return mask;
}

int main(int argc, char** argv) {
    iie_params_t p = iie_default_params();
    iie_gen_params_t g = iie_default_gen_params();
    g.max_tokens = 128;

    const char* prompt = "Explain in 3 concise bullet points how Mixture-of-Experts works.";
    const char* prompt_file = NULL;
    const char* extract_csv = NULL;
    const char* extract_out = NULL;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--version") == 0 || strcmp(argv[i], "-v") == 0) {
            printf("%s\n", iie_version());
            return 0;
        }
        else if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) p.model_path = argv[++i];
        else if (strcmp(argv[i], "--engram") == 0 && i + 1 < argc) p.engram_path = argv[++i];
        else if (strcmp(argv[i], "--no-engram") == 0) p.engram_path = "";
        else if (strcmp(argv[i], "--tokenizer") == 0 && i + 1 < argc) p.tokenizer_path = argv[++i];
        else if (strcmp(argv[i], "--ctx") == 0 && i + 1 < argc) p.max_ctx = atoi(argv[++i]);
        else if (strcmp(argv[i], "--io-threads") == 0 && i + 1 < argc) p.num_io_threads = atoi(argv[++i]);
        else if (strcmp(argv[i], "--no-lm-head") == 0) p.load_lm_head = 0;
        else if (strcmp(argv[i], "--resident-embed") == 0) p.resident_embed = 1;
        else if (strcmp(argv[i], "--device") == 0 && i + 1 < argc) p.device_id = atoi(argv[++i]);
        else if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) prompt = argv[++i];
        else if (strcmp(argv[i], "--prompt-file") == 0 && i + 1 < argc) prompt_file = argv[++i];
        else if (strcmp(argv[i], "--system") == 0 && i + 1 < argc) g.system_prompt = argv[++i];
        else if (strcmp(argv[i], "--thinking") == 0 && i + 1 < argc) g.thinking = argv[++i];
        else if (strcmp(argv[i], "--max-tokens") == 0 && i + 1 < argc) g.max_tokens = atoi(argv[++i]);
        else if (strcmp(argv[i], "--temp") == 0 && i + 1 < argc) g.temperature = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--top-k") == 0 && i + 1 < argc) g.top_k = atoi(argv[++i]);
        else if (strcmp(argv[i], "--top-p") == 0 && i + 1 < argc) g.top_p = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--presence-penalty") == 0 && i + 1 < argc) g.presence_penalty = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--raw-prompt") == 0) g.raw_prompt = 1;
        else if (strcmp(argv[i], "--extract-layers") == 0 && i + 1 < argc) extract_csv = argv[++i];
        else if (strcmp(argv[i], "--extract-out") == 0 && i + 1 < argc) extract_out = argv[++i];
        else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            print_usage(argv[0]);
            return 0;
        }
    }

    char* file_buf = NULL;
    if (prompt_file) {
        FILE* f = fopen(prompt_file, "rb");
        if (!f) { fprintf(stderr, "Cannot open prompt file %s\n", prompt_file); return 1; }
        fseek(f, 0, SEEK_END);
        long sz = ftell(f);
        fseek(f, 0, SEEK_SET);
        file_buf = (char*)malloc((size_t)sz + 1);
        if (fread(file_buf, 1, (size_t)sz, f) != (size_t)sz) { fclose(f); free(file_buf); return 1; }
        file_buf[sz] = '\0';
        fclose(f);
        prompt = file_buf;
    }

    if (extract_csv && !extract_out) {
        p.load_lm_head = 0;
    }

    double t0 = now_sec();
    iie_engine_t* eng = iie_engine_create(&p);
    if (!eng) {
        fprintf(stderr, "[iie-gb10] Failed to initialize engine!\n");
        free(file_buf);
        return 1;
    }
    printf("[iie-gb10] Ready in %.2f s (%s)\n", now_sec() - t0, iie_hardware_info(eng));

    if (extract_csv) {
        int num_tapped = 0;
        uint64_t mask = parse_layer_csv(extract_csv, &num_tapped);
        int32_t* ids = (int32_t*)malloc((size_t)p.max_ctx * sizeof(int32_t));
        int T = g.raw_prompt
            ? iie_tokenize(eng, prompt, ids, p.max_ctx)
            : iie_format_chat(eng, g.system_prompt, prompt, g.thinking, ids, p.max_ctx);
        if (T <= 0) {
            fprintf(stderr, "[iie-gb10] Tokenization failed\n");
            free(ids); free(file_buf); iie_engine_destroy(eng);
            return 1;
        }
        size_t hc_elems = (size_t)num_tapped * (size_t)T * IIE_HC_HIDDEN;
        float* hc_out  = num_tapped > 0 ? (float*)malloc(hc_elems * sizeof(float)) : NULL;
        float* fin_out = (float*)malloc((size_t)T * IIE_HIDDEN_SIZE * sizeof(float));

        double te0 = now_sec();
        int rc = iie_extract_layers(eng, ids, T, NULL, mask, 0, hc_out, fin_out, NULL);
        double dt = now_sec() - te0;
        if (rc != 0) {
            fprintf(stderr, "[iie-gb10] iie_extract_layers failed: rc=%d\n", rc);
            free(hc_out); free(fin_out); free(ids); free(file_buf); iie_engine_destroy(eng);
            return 1;
        }
        double norm2 = 0.0;
        for (size_t i = 0; i < (size_t)T * IIE_HIDDEN_SIZE; i++) norm2 += (double)fin_out[i] * fin_out[i];
        printf("[iie-gb10] Extracted %d layers x %d tokens x 8192d in %.2f ms (%.1f tok/s) | final_l2=%.4f\n",
               num_tapped, T, dt * 1e3, (double)T / (dt + 1e-9), sqrt(norm2));
        if (extract_out && hc_out) {
            FILE* of = fopen(extract_out, "wb");
            if (of) {
                fwrite(hc_out, sizeof(float), hc_elems, of);
                fclose(of);
                printf("[iie-gb10] Saved [%d, %d, 8192] FP32 tensor to %s\n", num_tapped, T, extract_out);
            }
        }
        free(hc_out); free(fin_out); free(ids); free(file_buf);
        iie_engine_destroy(eng);
        return 0;
    }

    iie_gen_stats_t st;
    memset(&st, 0, sizeof(st));
    printf("\n");
    int rc = iie_generate(eng, prompt, &g, NULL, 0, stdout_cb, NULL, &st);
    printf("\n\n[iie-gb10] Prefill: %d tok in %.1f ms (%.1f tok/s) | Decode: %d tok in %.1f ms (%.2f tok/s) | Engram NVMe wait: %.3f ms\n",
           st.prompt_tokens, st.prefill_ms, st.prefill_tok_s,
           st.generated_tokens, st.decode_ms, st.decode_tok_s, st.engram_nvme_wait_ms);

    free(file_buf);
    iie_engine_destroy(eng);
    return (rc >= 0) ? 0 : 1;
}
