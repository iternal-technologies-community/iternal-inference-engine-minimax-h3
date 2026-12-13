/*
 * server.c - Production Drop-In OpenAI-Compatible POSIX HTTP Server (iie-gb10-server)
 *
 * Pure POSIX C sockets (ZERO external dependencies, links libiie_gb10.so).
 * Drop-in `:8080` replacement for vLLM Qwen4-35B-A3B on NVIDIA GB10 (~19.2 GiB vs 56 GiB!).
 *
 * Endpoints:
 *   GET  /health               -> 200 OK {"status":"ok","version":"...","hardware":"..."}
 *   GET  /v1/models            -> advertises Qwen/Qwen4-35B-A3B, Qwen/Qwen4-35B-A3B-FP8, qwen4-35b-a3b, iie-gb10
 *   GET  /metrics              -> Last generation prefill/decode tok/s, latency, Engram NVMe wait, GPU MB
 *   POST /v1/chat/completions  -> OpenAI Chat Completions (SSE & JSON, reasoning_effort, reasoning_content, presence_penalty)
 *   POST /v1/completions       -> OpenAI Legacy Completions (SSE & JSON)
 *   POST /v1/iie/embed_tokens  -> Binary int32[L] -> float32[L, 2048] (zero-copy HyperBridge-AV ViT splice)
 *   POST /v1/iie/extract_layers-> Binary header + int32[L] (+ optional f32[L,2048]) -> f16[N_L, L, 8192]
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <stdint.h>
#include <stdbool.h>
#include <ctype.h>
#include <time.h>
#include <errno.h>
#include <signal.h>
#include <unistd.h>
#include <sys/types.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <arpa/inet.h>

#include "../include/iie_api.h"

static volatile sig_atomic_t g_stop_server = 0;

static void handle_signal(int sig) {
    (void)sig;
    g_stop_server = 1;
}

static int json_escape(const char* src, int src_len, char* dst, int dst_cap) {
    int o = 0;
    for (int i = 0; i < src_len && o + 6 < dst_cap; i++) {
        unsigned char c = (unsigned char)src[i];
        if (c == '"')       { dst[o++] = '\\'; dst[o++] = '"'; }
        else if (c == '\\') { dst[o++] = '\\'; dst[o++] = '\\'; }
        else if (c == '\n') { dst[o++] = '\\'; dst[o++] = 'n'; }
        else if (c == '\r') { dst[o++] = '\\'; dst[o++] = 'r'; }
        else if (c == '\t') { dst[o++] = '\\'; dst[o++] = 't'; }
        else if (c < 0x20)  { o += snprintf(dst + o, (size_t)(dst_cap - o), "\\u%04x", c); }
        else                { dst[o++] = (char)c; }
    }
    if (o < dst_cap) dst[o] = '\0';
    return o;
}

static const char* skip_ws(const char* p) {
    while (p && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) p++;
    return p;
}

static const char* json_parse_string(const char* p, char* out, int out_cap) {
    if (!p || *p != '"') return NULL;
    p++;
    int o = 0;
    while (*p && *p != '"') {
        if (*p == '\\' && p[1]) {
            p++;
            char c = *p++;
            if      (c == 'n')  { if (o + 1 < out_cap) out[o++] = '\n'; }
            else if (c == 'r')  { if (o + 1 < out_cap) out[o++] = '\r'; }
            else if (c == 't')  { if (o + 1 < out_cap) out[o++] = '\t'; }
            else if (c == 'b')  { if (o + 1 < out_cap) out[o++] = '\b'; }
            else if (c == 'f')  { if (o + 1 < out_cap) out[o++] = '\f'; }
            else if (c == 'u' && isxdigit((unsigned char)p[0]) && isxdigit((unsigned char)p[1]) &&
                     isxdigit((unsigned char)p[2]) && isxdigit((unsigned char)p[3])) {
                char hex[5] = { p[0], p[1], p[2], p[3], '\0' };
                unsigned int cp = (unsigned int)strtoul(hex, NULL, 16);
                p += 4;
                if (cp < 0x80) {
                    if (o + 1 < out_cap) out[o++] = (char)cp;
                } else if (cp < 0x800) {
                    if (o + 2 < out_cap) {
                        out[o++] = (char)(0xC0 | (cp >> 6));
                        out[o++] = (char)(0x80 | (cp & 0x3F));
                    }
                } else {
                    if (o + 3 < out_cap) {
                        out[o++] = (char)(0xE0 | (cp >> 12));
                        out[o++] = (char)(0x80 | ((cp >> 6) & 0x3F));
                        out[o++] = (char)(0x80 | (cp & 0x3F));
                    }
                }
            } else {
                if (o + 1 < out_cap) out[o++] = c;
            }
        } else {
            if (o + 1 < out_cap) out[o++] = *p;
            p++;
        }
    }
    if (out_cap > 0) out[o] = '\0';
    return (*p == '"') ? (p + 1) : p;
}

static const char* json_skip_value(const char* p) {
    p = skip_ws(p);
    if (!p || !*p) return p;
    if (*p == '"') {
        p++;
        while (*p && *p != '"') {
            if (*p == '\\' && p[1]) p += 2;
            else p++;
        }
        return (*p == '"') ? (p + 1) : p;
    }
    if (*p == '{' || *p == '[') {
        char open = *p, close = (open == '{') ? '}' : ']';
        int depth = 0;
        while (*p) {
            if (*p == '"') { p = json_skip_value(p); continue; }
            if (*p == open) depth++;
            else if (*p == close) {
                depth--;
                p++;
                if (depth == 0) break;
                continue;
            }
            p++;
        }
        return p;
    }
    while (*p && *p != ',' && *p != '}' && *p != ']' && *p != ' ' && *p != '\t' && *p != '\n' && *p != '\r') p++;
    return p;
}

static const char* json_find_key_in_object(const char* obj, const char* key) {
    if (!obj) return NULL;
    const char* p = skip_ws(obj);
    if (*p != '{') return NULL;
    p++;
    char kbuf[128];
    while (*p) {
        p = skip_ws(p);
        if (*p == '}' || !*p) break;
        if (*p == ',') { p++; continue; }
        if (*p != '"') break;
        p = json_parse_string(p, kbuf, sizeof(kbuf));
        if (!p) break;
        p = skip_ws(p);
        if (*p != ':') break;
        p = skip_ws(p + 1);
        if (strcmp(kbuf, key) == 0) return p;
        p = json_skip_value(p);
    }
    return NULL;
}

static bool json_find_key_str(const char* json, const char* key, char* out, int out_cap) {
    const char* v = json_find_key_in_object(json, key);
    if (!v || *v != '"') return false;
    json_parse_string(v, out, out_cap);
    return true;
}

static bool json_find_key_num(const char* json, const char* key, double* out) {
    const char* v = json_find_key_in_object(json, key);
    if (!v) return false;
    char* end = NULL;
    double val = strtod(v, &end);
    if (end == v) return false;
    *out = val;
    return true;
}

static bool json_find_key_bool(const char* json, const char* key, bool* out) {
    const char* v = json_find_key_in_object(json, key);
    if (!v) return false;
    if (strncmp(v, "true", 4) == 0)  { *out = true; return true; }
    if (strncmp(v, "false", 5) == 0) { *out = false; return true; }
    return false;
}

static bool extract_message_content(const char* val, char* out, int out_cap) {
    if (!val || out_cap <= 1) return false;
    out[0] = '\0';
    val = skip_ws(val);
    if (*val == '"') {
        json_parse_string(val, out, out_cap);
        return true;
    }
    if (*val == '[') {
        const char* p = val + 1;
        int len = 0;
        char* part_text = (char*)malloc((size_t)out_cap);
        if (!part_text) return false;
        while (*p) {
            p = skip_ws(p);
            if (*p == ']' || !*p) break;
            if (*p == ',') { p++; continue; }
            if (*p == '{') {
                const char* end_part = json_skip_value(p);
                char type_buf[64] = {0};
                if (json_find_key_str(p, "type", type_buf, sizeof(type_buf)) &&
                    strcmp(type_buf, "text") == 0 &&
                    json_find_key_str(p, "text", part_text, out_cap)) {
                    int tl = (int)strlen(part_text);
                    if (len > 0 && len + 1 < out_cap) out[len++] = '\n';
                    if (len + tl >= out_cap) tl = out_cap - 1 - len;
                    if (tl > 0) {
                        memcpy(out + len, part_text, (size_t)tl);
                        len += tl;
                        out[len] = '\0';
                    }
                }
                p = end_part;
            } else {
                p = json_skip_value(p);
            }
        }
        free(part_text);
        return len > 0;
    }
    return false;
}

static void buf_append(char* dst, int* len, int cap, const char* src) {
    int sl = (int)strlen(src);
    if (*len + sl >= cap) sl = cap - 1 - *len;
    if (sl > 0) {
        memcpy(dst + *len, src, (size_t)sl);
        *len += sl;
        dst[*len] = '\0';
    }
}

static bool format_chat_messages_chatml(const char* body, bool enable_thinking, char* out, int out_cap) {
    out[0] = '\0';
    const char* arr = json_find_key_in_object(body, "messages");
    if (!arr || *arr != '[') return false;
    const char* p = arr + 1;
    int len = 0;
    int msg_count = 0;
    char* content = (char*)malloc((size_t)out_cap);
    if (!content) return false;

    while (*p) {
        p = skip_ws(p);
        if (*p == ']' || !*p) break;
        if (*p == ',') { p++; continue; }
        if (*p != '{') { p = json_skip_value(p); continue; }
        const char* end_obj = json_skip_value(p);

        char role[64] = {0};
        json_find_key_str(p, "role", role, sizeof(role));
        const char* content_val = json_find_key_in_object(p, "content");
        content[0] = '\0';
        if (content_val) extract_message_content(content_val, content, out_cap);

        if (role[0]) {
            buf_append(out, &len, out_cap, "<|im_start|>");
            buf_append(out, &len, out_cap, role);
            buf_append(out, &len, out_cap, "\n");
            buf_append(out, &len, out_cap, content);
            buf_append(out, &len, out_cap, "<|im_end|>\n");
            msg_count++;
        }
        p = end_obj;
    }
    free(content);
    if (msg_count == 0) return false;

    buf_append(out, &len, out_cap, "<|im_start|>assistant\n<think>");
    if (!enable_thinking) {
        buf_append(out, &len, out_cap, "</think>");
    }
    return len > 0;
}

static bool send_all_bytes(int fd, const void* data, size_t len) {
    const char* ptr = (const char*)data;
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = send(fd, ptr + sent, len - sent, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        sent += (size_t)n;
    }
    return true;
}

static bool send_all(int fd, const char* data, int len) {
    return (len <= 0) ? true : send_all_bytes(fd, data, (size_t)len);
}

static void send_binary_response(int fd, const void* data, size_t len, const char* extra_hdrs) {
    char hdr[512];
    int hlen = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: application/octet-stream\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "%s"
        "Content-Length: %zu\r\n"
        "Connection: close\r\n\r\n",
        extra_hdrs ? extra_hdrs : "", len);
    send_all(fd, hdr, hlen);
    if (len > 0) send_all_bytes(fd, data, len);
}

static void send_json_response(int fd, int code, const char* status, const char* json_body) {
    int blen = (int)strlen(json_body);
    char hdr[512];
    int hlen = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: application/json; charset=utf-8\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        "Content-Length: %d\r\n"
        "Connection: close\r\n\r\n",
        code, status, blen);
    send_all(fd, hdr, hlen);
    send_all(fd, json_body, blen);
}

static const char* find_header_ci(const char* hdrs, const char* name) {
    size_t nlen = strlen(name);
    for (const char* p = hdrs; *p; p++) {
        if (p == hdrs || p[-1] == '\n') {
            if (strncasecmp(p, name, nlen) == 0 && p[nlen] == ':') {
                return p + nlen + 1;
            }
        }
    }
    return NULL;
}

typedef struct {
    int         sock;
    bool        is_chat;
    bool        enable_thinking;
    bool        in_think;
    bool        aborted;
    long long   created;
    const char* req_id;
    const char* model_id;
} StreamCtx;

static int sse_emit_delta(StreamCtx* c, const char* field, const char* piece, int len) {
    if (len <= 0) return 0;
    char esc[4096];
    json_escape(piece, len, esc, sizeof(esc));
    char frame[6144];
    int n = 0;
    if (c->is_chat) {
        n = snprintf(frame, sizeof(frame),
            "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%lld,"
            "\"model\":\"%s\",\"choices\":[{\"index\":0,\"delta\":{\"%s\":\"%s\"},\"finish_reason\":null}]}\n\n",
            c->req_id, c->created, c->model_id, field, esc);
    } else {
        n = snprintf(frame, sizeof(frame),
            "data: {\"id\":\"%s\",\"object\":\"text_completion\",\"created\":%lld,"
            "\"model\":\"%s\",\"choices\":[{\"index\":0,\"text\":\"%s\",\"finish_reason\":null}]}\n\n",
            c->req_id, c->created, c->model_id, esc);
    }
    if (!send_all(c->sock, frame, n)) {
        c->aborted = true;
        return 1;
    }
    return 0;
}

static int sse_token_cb(const char* piece, int len, void* user_data) {
    StreamCtx* c = (StreamCtx*)user_data;
    if (c->is_chat && c->enable_thinking) {
        if (len == 7 && memcmp(piece, "<think>", 7) == 0) {
            c->in_think = true;
            return 0;
        }
        if (len == 8 && memcmp(piece, "</think>", 8) == 0) {
            c->in_think = false;
            return 0;
        }
        return sse_emit_delta(c, c->in_think ? "reasoning_content" : "content", piece, len);
    }
    return sse_emit_delta(c, "content", piece, len);
}

/* Split non-streaming "<think>...</think>\n\nanswer" OR prefilled "... </think>\n\nanswer"
 * (Qwen4 official chat_template.jinja prefills `<|im_start|>assistant\n<think>` when thinking is on). */
static void split_thinking_output(const char* raw, int raw_len,
                                  const char** out_reason, int* out_rlen,
                                  const char** out_content, int* out_clen) {
    *out_reason = NULL; *out_rlen = 0;
    *out_content = raw; *out_clen = raw_len;
    const char* te = strstr(raw, "</think>");
    if (te) {
        const char* ts = strstr(raw, "<think>");
        const char* r0 = (ts && ts < te) ? (ts + 7) : raw;
        while (r0 < te && (*r0 == '\n' || *r0 == '\r')) r0++;
        const char* r1 = te;
        while (r1 > r0 && (r1[-1] == '\n' || r1[-1] == '\r')) r1--;
        *out_reason = r0;
        *out_rlen   = (int)(r1 - r0);
        const char* c0 = te + 8;
        while (c0 < raw + raw_len && (*c0 == '\n' || *c0 == '\r')) c0++;
        *out_content = c0;
        *out_clen    = (int)((raw + raw_len) - c0);
    } else {
        /* Max-tokens hit before </think>: everything emitted is still reasoning */
        *out_reason  = raw;
        *out_rlen    = raw_len;
        *out_content = "";
        *out_clen    = 0;
    }
}

static void print_usage(const char* prog) {
    printf("iie-gb10-server: OpenAI-Compatible Bare-Metal CUDA 13.0 Server for Qwen4-35B-A3B on GB10\n"
           "Usage: %s [options]\n"
           "  --version              Print version and exit\n"
           "  --host <ip>            Bind address (default: 0.0.0.0)\n"
           "  --port <port>          TCP port (default: 8080)\n"
           "  --model <path>         Packed .iie binary\n"
           "  --engram <path>        20B Native-FP8 .iie_engram (or --no-engram)\n"
           "  --tokenizer <path>     tokenizer.q4tok\n"
           "  --ctx <N>              Context window (default: 8192; auto YaRN > 262144)\n"
           "  --io-threads <N>       Async Engram NVMe threads (default: 16)\n"
           "  --resident-embed       Preload 970 MiB embed_tokens into RAM\n"
           "  --device <id>          CUDA device index (default: 0)\n", prog);
}

int main(int argc, char** argv) {
    signal(SIGPIPE, SIG_IGN);
    signal(SIGINT,  handle_signal);
    signal(SIGTERM, handle_signal);

    const char* host = "0.0.0.0";
    int port = 8080;
    iie_params_t p = iie_default_params();
    p.load_lm_head = 1;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--version") == 0 || strcmp(argv[i], "-v") == 0) {
            printf("%s\n", iie_version());
            return 0;
        }
        else if (strcmp(argv[i], "--host") == 0 && i + 1 < argc) host = argv[++i];
        else if (strcmp(argv[i], "--port") == 0 && i + 1 < argc) port = atoi(argv[++i]);
        else if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) p.model_path = argv[++i];
        else if (strcmp(argv[i], "--engram") == 0 && i + 1 < argc) p.engram_path = argv[++i];
        else if (strcmp(argv[i], "--no-engram") == 0) p.engram_path = "";
        else if (strcmp(argv[i], "--tokenizer") == 0 && i + 1 < argc) p.tokenizer_path = argv[++i];
        else if (strcmp(argv[i], "--ctx") == 0 && i + 1 < argc) p.max_ctx = atoi(argv[++i]);
        else if (strcmp(argv[i], "--io-threads") == 0 && i + 1 < argc) p.num_io_threads = atoi(argv[++i]);
        else if (strcmp(argv[i], "--resident-embed") == 0) p.resident_embed = 1;
        else if (strcmp(argv[i], "--device") == 0 && i + 1 < argc) p.device_id = atoi(argv[++i]);
        else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            print_usage(argv[0]);
            return 0;
        }
    }

    printf("[iie-gb10-server] Initializing %s...\n", iie_version());
    fflush(stdout);
    iie_engine_t* eng = iie_engine_create(&p);
    if (!eng) {
        fprintf(stderr, "[iie-gb10-server] Failed to initialize engine!\n");
        return 1;
    }

    int srv = socket(AF_INET, SOCK_STREAM, 0);
    if (srv < 0) {
        perror("[iie-gb10-server] socket");
        iie_engine_destroy(eng);
        return 1;
    }
    int yes = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port   = htons((uint16_t)port);
    if (inet_pton(AF_INET, host, &addr.sin_addr) != 1) {
        addr.sin_addr.s_addr = INADDR_ANY;
    }

    if (bind(srv, (struct sockaddr*)&addr, sizeof(addr)) < 0 || listen(srv, 32) < 0) {
        fprintf(stderr, "[iie-gb10-server] Failed to bind/listen on %s:%d: %s\n", host, port, strerror(errno));
        close(srv);
        iie_engine_destroy(eng);
        return 1;
    }

    printf("[iie-gb10-server] READY on http://%s:%d  (%s)\n", host, port, iie_hardware_info(eng));
    printf("[iie-gb10-server] Models: Qwen/Qwen4-35B-A3B, Qwen/Qwen4-35B-A3B-FP8, qwen4-35b-a3b, iie-gb10\n");
    printf("[iie-gb10-server] Endpoints: GET /health | GET /v1/models | GET /metrics | POST /v1/chat/completions | POST /v1/completions | POST /v1/iie/embed_tokens | POST /v1/iie/extract_layers\n");
    fflush(stdout);

    iie_gen_stats_t last_stats;
    memset(&last_stats, 0, sizeof(last_stats));
    int req_seq = 0;

    enum { REQ_CAP = 4 * 1024 * 1024, OUT_CAP = 512 * 1024 };
    char* req_buf    = (char*)malloc(REQ_CAP);
    char* out_buf    = (char*)malloc(OUT_CAP);
    char* resp_buf   = (char*)malloc(OUT_CAP * 2);
    char* prompt_buf = (char*)malloc(REQ_CAP);

    while (!g_stop_server) {
        int cli = accept(srv, NULL, NULL);
        if (cli < 0) {
            if (errno == EINTR) continue;
            break;
        }

        int nodelay = 1;
        setsockopt(cli, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));

        size_t tot = 0;
        ssize_t content_len = -1, hdr_end = -1;
        char* big_req = NULL;
        size_t cur_cap = (size_t)REQ_CAP;
        char* cur_buf = req_buf;
        const size_t MAX_BODY_CAP = 128ULL * 1024ULL * 1024ULL;
        while (tot < cur_cap - 1) {
            ssize_t n = recv(cli, cur_buf + tot, cur_cap - 1 - tot, 0);
            if (n <= 0) break;
            tot += (size_t)n;
            if (hdr_end < 0) {
                cur_buf[tot] = '\0';
                char* eoh = strstr(cur_buf, "\r\n\r\n");
                if (eoh) {
                    hdr_end = (ssize_t)(eoh - cur_buf) + 4;
                    const char* cl = find_header_ci(cur_buf, "Content-Length");
                    content_len = cl ? (ssize_t)strtoull(cl, NULL, 10) : 0;
                    if (content_len < 0 || (size_t)content_len > MAX_BODY_CAP) {
                        send_json_response(cli, 413, "Payload Too Large", "{\"error\":{\"message\":\"Body exceeds 128 MiB limit\"}}");
                        tot = 0;
                        break;
                    }
                    size_t needed = (size_t)hdr_end + (size_t)content_len + 1;
                    if (needed > cur_cap) {
                        big_req = (char*)malloc(needed);
                        if (!big_req) {
                            send_json_response(cli, 500, "Internal Server Error", "{\"error\":{\"message\":\"OOM allocating request buffer\"}}");
                            tot = 0;
                            break;
                        }
                        memcpy(big_req, cur_buf, tot);
                        cur_buf = big_req;
                        cur_cap = needed;
                    }
                }
            }
            if (hdr_end >= 0 && tot >= (size_t)(hdr_end + content_len)) break;
        }
        if (tot <= 0) { if (big_req) free(big_req); close(cli); continue; }
        cur_buf[tot] = '\0';

        char method[16] = {0}, path[256] = {0};
        sscanf(cur_buf, "%15s %255s", method, path);
        const char* body = (hdr_end >= 0) ? (cur_buf + hdr_end) : "";
        size_t body_len = (hdr_end >= 0 && tot >= (size_t)hdr_end) ? (tot - (size_t)hdr_end) : 0;

        if (strcmp(method, "OPTIONS") == 0) {
            send_json_response(cli, 200, "OK", "{}");
        } else if (strcmp(method, "GET") == 0 && strcmp(path, "/health") == 0) {
            char esc[512];
            const char* hw = iie_hardware_info(eng);
            json_escape(hw, (int)strlen(hw), esc, sizeof(esc));
            snprintf(resp_buf, OUT_CAP, "{\"status\":\"ok\",\"version\":\"1.0.0\",\"hardware\":\"%s\"}", esc);
            send_json_response(cli, 200, "OK", resp_buf);
        } else if (strcmp(method, "GET") == 0 && strcmp(path, "/v1/models") == 0) {
            long long ts = (long long)time(NULL);
            snprintf(resp_buf, OUT_CAP,
                "{\"object\":\"list\",\"data\":["
                "{\"id\":\"Qwen/Qwen4-35B-A3B\",\"object\":\"model\",\"created\":%lld,\"owned_by\":\"iie-gb10\",\"max_model_len\":%d},"
                "{\"id\":\"Qwen/Qwen4-35B-A3B-FP8\",\"object\":\"model\",\"created\":%lld,\"owned_by\":\"iie-gb10\",\"max_model_len\":%d},"
                "{\"id\":\"qwen4-35b-a3b\",\"object\":\"model\",\"created\":%lld,\"owned_by\":\"iie-gb10\",\"max_model_len\":%d},"
                "{\"id\":\"iie-gb10\",\"object\":\"model\",\"created\":%lld,\"owned_by\":\"iie-gb10\",\"max_model_len\":%d}"
                "]}",
                ts, p.max_ctx, ts, p.max_ctx, ts, p.max_ctx, ts, p.max_ctx);
            send_json_response(cli, 200, "OK", resp_buf);
        } else if (strcmp(method, "GET") == 0 && strcmp(path, "/metrics") == 0) {
            snprintf(resp_buf, OUT_CAP,
                "{\"prompt_tokens\":%d,\"generated_tokens\":%d,\"prefill_tok_s\":%.2f,\"decode_tok_s\":%.2f,"
                "\"prefill_ms\":%.1f,\"decode_ms\":%.1f,\"engram_nvme_wait_ms\":%.3f,\"gpu_mem_mb\":%.1f}",
                last_stats.prompt_tokens, last_stats.generated_tokens,
                last_stats.prefill_tok_s, last_stats.decode_tok_s,
                last_stats.prefill_ms, last_stats.decode_ms,
                last_stats.engram_nvme_wait_ms, last_stats.gpu_mem_mb);
            send_json_response(cli, 200, "OK", resp_buf);
        } else if (strcmp(method, "POST") == 0 &&
                   (strcmp(path, "/v1/chat/completions") == 0 || strcmp(path, "/v1/completions") == 0)) {
            bool is_chat = (strcmp(path, "/v1/chat/completions") == 0);
            iie_gen_params_t gp = iie_default_gen_params();
            gp.max_tokens = 2048;
            double dval = 0.0;
            bool stream = false;
            /* Match Qwen4 `:8080` contract (dell-gb10/qwen4-35b-a3b/OPENAI.md):
             * default thinking ON (reasoning_effort=high); turned OFF by reasoning_effort="none"|"off"
             * or enable_thinking=false. */
            bool enable_thinking = true;
            char req_model[128] = "Qwen/Qwen4-35B-A3B";
            char effort[64] = {0};

            json_find_key_str(body, "model", req_model, sizeof(req_model));
            if (json_find_key_str(body, "reasoning_effort", effort, sizeof(effort))) {
                if (strcasecmp(effort, "none") == 0 || strcasecmp(effort, "off") == 0) {
                    enable_thinking = false;
                } else {
                    enable_thinking = true;
                }
            }
            json_find_key_bool(body, "enable_thinking", &enable_thinking);
            const char* ctk = json_find_key_in_object(body, "chat_template_kwargs");
            if (ctk && *ctk == '{') {
                json_find_key_bool(ctk, "enable_thinking", &enable_thinking);
            }

            /* Official Qwen4 sampling defaults if client omits them */
            if (enable_thinking) {
                gp.temperature = 1.0f; gp.top_p = 0.95f; gp.top_k = 20; gp.presence_penalty = 0.0f;
            } else {
                gp.temperature = 0.7f; gp.top_p = 0.80f; gp.top_k = 20; gp.presence_penalty = 1.5f;
            }
            if (json_find_key_num(body, "max_tokens", &dval) && dval > 0) gp.max_tokens = (int)dval;
            if (json_find_key_num(body, "max_completion_tokens", &dval) && dval > 0) gp.max_tokens = (int)dval;
            if (json_find_key_num(body, "temperature", &dval))      gp.temperature = (float)dval;
            if (json_find_key_num(body, "top_p", &dval))            gp.top_p = (float)dval;
            if (json_find_key_num(body, "top_k", &dval))            gp.top_k = (int)dval;
            if (json_find_key_num(body, "presence_penalty", &dval)) gp.presence_penalty = (float)dval;
            if (json_find_key_num(body, "seed", &dval) && dval > 0) gp.seed = (uint64_t)dval;
            json_find_key_bool(body, "stream", &stream);

            bool ok_prompt = false;
            gp.raw_prompt = 1;
            if (is_chat) {
                ok_prompt = format_chat_messages_chatml(body, enable_thinking, prompt_buf, REQ_CAP);
            } else {
                ok_prompt = json_find_key_str(body, "prompt", prompt_buf, REQ_CAP);
            }

            if (!ok_prompt) {
                send_json_response(cli, 400, "Bad Request", "{\"error\":{\"message\":\"Missing prompt or messages\"}}");
            } else {
                char req_id[64];
                snprintf(req_id, sizeof(req_id), "iie-gb10-%d", ++req_seq);
                long long now_ts = (long long)time(NULL);
                if (stream) {
                    const char* sse_hdr =
                        "HTTP/1.1 200 OK\r\n"
                        "Content-Type: text/event-stream\r\n"
                        "Cache-Control: no-cache\r\n"
                        "Access-Control-Allow-Origin: *\r\n"
                        "Connection: close\r\n\r\n";
                    send_all(cli, sse_hdr, (int)strlen(sse_hdr));
                    StreamCtx sctx = { cli, is_chat, enable_thinking, enable_thinking, false, now_ts, req_id, req_model };
                    iie_generate(eng, prompt_buf, &gp, NULL, 0, sse_token_cb, &sctx, &last_stats);
                    if (!sctx.aborted) {
                        char done[1024];
                        int total_toks = last_stats.prompt_tokens + last_stats.generated_tokens;
                        int dn = snprintf(done, sizeof(done),
                            "data: {\"id\":\"%s\",\"object\":\"%s\",\"created\":%lld,\"model\":\"%s\","
                            "\"choices\":[{\"index\":0,%s,\"finish_reason\":\"stop\"}],"
                            "\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d},"
                            "\"timings\":{\"prompt_n\":%d,\"prompt_ms\":%.2f,\"prompt_per_second\":%.2f,"
                            "\"predicted_n\":%d,\"predicted_ms\":%.2f,\"predicted_per_second\":%.2f,"
                            "\"engram_nvme_wait_ms\":%.3f}}\n\ndata: [DONE]\n\n",
                            req_id, is_chat ? "chat.completion.chunk" : "text_completion", now_ts, req_model,
                            is_chat ? "\"delta\":{}" : "\"text\":\"\"",
                            last_stats.prompt_tokens, last_stats.generated_tokens, total_toks,
                            last_stats.prompt_tokens, last_stats.prefill_ms, last_stats.prefill_tok_s,
                            last_stats.generated_tokens, last_stats.decode_ms, last_stats.decode_tok_s,
                            last_stats.engram_nvme_wait_ms);
                        send_all(cli, done, dn);
                    }
                } else {
                    int n = iie_generate(eng, prompt_buf, &gp, out_buf, OUT_CAP, NULL, NULL, &last_stats);
                    if (n < 0) {
                        send_json_response(cli, 500, "Internal Server Error", "{\"error\":{\"message\":\"Generation failed\"}}");
                    } else {
                        int total_toks = last_stats.prompt_tokens + last_stats.generated_tokens;
                        if (is_chat) {
                            const char *rptr = NULL, *cptr = out_buf;
                            int rlen = 0, clen = n;
                            if (enable_thinking) {
                                split_thinking_output(out_buf, n, &rptr, &rlen, &cptr, &clen);
                            }
                            char* cesc = (char*)malloc((size_t)clen * 6 + 64);
                            json_escape(cptr, clen, cesc, clen * 6 + 64);
                            if (rptr && rlen > 0) {
                                char* resc = (char*)malloc((size_t)rlen * 6 + 64);
                                json_escape(rptr, rlen, resc, rlen * 6 + 64);
                                snprintf(resp_buf, OUT_CAP * 2,
                                    "{\"id\":\"%s\",\"object\":\"chat.completion\",\"created\":%lld,\"model\":\"%s\","
                                    "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\","
                                    "\"reasoning_content\":\"%s\",\"content\":\"%s\"},\"finish_reason\":\"stop\"}],"
                                    "\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d},"
                                    "\"timings\":{\"prompt_n\":%d,\"prompt_ms\":%.2f,\"prompt_per_second\":%.2f,"
                                    "\"predicted_n\":%d,\"predicted_ms\":%.2f,\"predicted_per_second\":%.2f,\"engram_nvme_wait_ms\":%.3f}}",
                                    req_id, now_ts, req_model, resc, cesc,
                                    last_stats.prompt_tokens, last_stats.generated_tokens, total_toks,
                                    last_stats.prompt_tokens, last_stats.prefill_ms, last_stats.prefill_tok_s,
                                    last_stats.generated_tokens, last_stats.decode_ms, last_stats.decode_tok_s,
                                    last_stats.engram_nvme_wait_ms);
                                free(resc);
                            } else {
                                snprintf(resp_buf, OUT_CAP * 2,
                                    "{\"id\":\"%s\",\"object\":\"chat.completion\",\"created\":%lld,\"model\":\"%s\","
                                    "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"%s\"},\"finish_reason\":\"stop\"}],"
                                    "\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d},"
                                    "\"timings\":{\"prompt_n\":%d,\"prompt_ms\":%.2f,\"prompt_per_second\":%.2f,"
                                    "\"predicted_n\":%d,\"predicted_ms\":%.2f,\"predicted_per_second\":%.2f,\"engram_nvme_wait_ms\":%.3f}}",
                                    req_id, now_ts, req_model, cesc,
                                    last_stats.prompt_tokens, last_stats.generated_tokens, total_toks,
                                    last_stats.prompt_tokens, last_stats.prefill_ms, last_stats.prefill_tok_s,
                                    last_stats.generated_tokens, last_stats.decode_ms, last_stats.decode_tok_s,
                                    last_stats.engram_nvme_wait_ms);
                            }
                            free(cesc);
                        } else {
                            char* esc = (char*)malloc((size_t)n * 6 + 64);
                            json_escape(out_buf, n, esc, n * 6 + 64);
                            snprintf(resp_buf, OUT_CAP * 2,
                                "{\"id\":\"%s\",\"object\":\"text_completion\",\"created\":%lld,\"model\":\"%s\","
                                "\"choices\":[{\"index\":0,\"text\":\"%s\",\"finish_reason\":\"stop\"}],"
                                "\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d},"
                                "\"timings\":{\"prompt_n\":%d,\"prompt_ms\":%.2f,\"prompt_per_second\":%.2f,"
                                "\"predicted_n\":%d,\"predicted_ms\":%.2f,\"predicted_per_second\":%.2f}}",
                                req_id, now_ts, req_model, esc,
                                last_stats.prompt_tokens, last_stats.generated_tokens, total_toks,
                                last_stats.prompt_tokens, last_stats.prefill_ms, last_stats.prefill_tok_s,
                                last_stats.generated_tokens, last_stats.decode_ms, last_stats.decode_tok_s);
                            free(esc);
                        }
                        send_json_response(cli, 200, "OK", resp_buf);
                    }
                }
                printf("[iie-gb10-server] %s %s | prompt=%d (%.1f tok/s) | gen=%d (%.2f tok/s) | stream=%d | think=%d\n",
                       method, path, last_stats.prompt_tokens, last_stats.prefill_tok_s,
                       last_stats.generated_tokens, last_stats.decode_tok_s, (int)stream, (int)enable_thinking);
                fflush(stdout);
            }
        } else if (strcmp(method, "POST") == 0 && strcmp(path, "/v1/iie/embed_tokens") == 0) {
            if (body_len == 0 || (body_len % sizeof(int32_t)) != 0) {
                send_json_response(cli, 400, "Bad Request", "{\"error\":{\"message\":\"Expected raw int32[L] body\"}}");
            } else {
                int L = (int)(body_len / sizeof(int32_t));
                size_t out_bytes = (size_t)L * 2048ULL * sizeof(float);
                float* emb = (float*)malloc(out_bytes);
                if (!emb) {
                    send_json_response(cli, 500, "Internal Server Error", "{\"error\":{\"message\":\"OOM allocating embed buffer\"}}");
                } else {
                    int rc = iie_embed_tokens(eng, (const int32_t*)body, L, emb);
                    if (rc != 0) {
                        send_json_response(cli, 500, "Internal Server Error", "{\"error\":{\"message\":\"iie_embed_tokens failed\"}}");
                    } else {
                        char xhdr[128];
                        snprintf(xhdr, sizeof(xhdr), "X-IIE-Num-Tokens: %d\r\nX-IIE-Dim: 2048\r\n", L);
                        send_binary_response(cli, emb, out_bytes, xhdr);
                    }
                    free(emb);
                }
            }
        } else if (strcmp(method, "POST") == 0 && strcmp(path, "/v1/iie/extract_layers") == 0) {
            typedef struct {
                uint32_t num_tokens;
                uint32_t has_custom_embeds;
                uint64_t tap_layer_mask;
            } ExtractReqHdr;
            if (body_len < sizeof(ExtractReqHdr)) {
                send_json_response(cli, 400, "Bad Request", "{\"error\":{\"message\":\"Missing 16-byte binary header\"}}");
            } else {
                ExtractReqHdr h;
                memcpy(&h, body, sizeof(h));
                size_t tok_bytes = (size_t)h.num_tokens * sizeof(int32_t);
                size_t emb_bytes = h.has_custom_embeds ? ((size_t)h.num_tokens * 2048ULL * sizeof(float)) : 0;
                int n_layers = __builtin_popcountll((unsigned long long)h.tap_layer_mask);
                if (h.num_tokens == 0 || h.num_tokens > 8192 || n_layers <= 0 ||
                    body_len < sizeof(ExtractReqHdr) + tok_bytes + emb_bytes) {
                    send_json_response(cli, 400, "Bad Request", "{\"error\":{\"message\":\"Invalid extract_layers payload size or mask\"}}");
                } else {
                    const int32_t* toks = (const int32_t*)(body + sizeof(ExtractReqHdr));
                    const float* custom_emb = h.has_custom_embeds ? (const float*)(body + sizeof(ExtractReqHdr) + tok_bytes) : NULL;
                    size_t out_bytes = (size_t)n_layers * (size_t)h.num_tokens * 8192ULL * sizeof(uint16_t);
                    uint16_t* out_hc = (uint16_t*)malloc(out_bytes);
                    if (!out_hc) {
                        send_json_response(cli, 500, "Internal Server Error", "{\"error\":{\"message\":\"OOM allocating HC buffer\"}}");
                    } else {
                        struct timespec ts0, ts1;
                        clock_gettime(CLOCK_MONOTONIC, &ts0);
                        int rc = iie_extract_layers(eng, toks, (int)h.num_tokens, custom_emb, h.tap_layer_mask, 1, out_hc, NULL, NULL);
                        clock_gettime(CLOCK_MONOTONIC, &ts1);
                        double ms = (ts1.tv_sec - ts0.tv_sec) * 1000.0 + (ts1.tv_nsec - ts0.tv_nsec) * 1e-6;
                        if (rc != 0) {
                            send_json_response(cli, 500, "Internal Server Error", "{\"error\":{\"message\":\"iie_extract_layers failed\"}}");
                        } else {
                            char xhdr[192];
                            snprintf(xhdr, sizeof(xhdr),
                                "X-IIE-Num-Layers: %d\r\nX-IIE-Num-Tokens: %u\r\nX-IIE-Extract-Ms: %.2f\r\n",
                                n_layers, h.num_tokens, ms);
                            send_binary_response(cli, out_hc, out_bytes, xhdr);
                            printf("[iie-gb10-server] POST /v1/iie/extract_layers | L=%u layers=%d custom=%u | %.1f ms (%.1f tok/s)\n",
                                   h.num_tokens, n_layers, h.has_custom_embeds, ms,
                                   ms > 0 ? (h.num_tokens / (ms / 1000.0)) : 0.0);
                            fflush(stdout);
                        }
                        free(out_hc);
                    }
                }
            }
        } else {
            send_json_response(cli, 404, "Not Found", "{\"error\":{\"message\":\"Unknown endpoint\"}}");
        }
        if (big_req) free(big_req);
        close(cli);
    }

    free(req_buf); free(out_buf); free(resp_buf); free(prompt_buf);
    close(srv);
    iie_engine_destroy(eng);
    return 0;
}
