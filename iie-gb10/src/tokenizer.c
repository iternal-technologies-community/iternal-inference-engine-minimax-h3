/*
 * tokenizer.c - Pure POSIX C Qwen4 BPE Tokenizer implementation
 */
#include "tokenizer.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t fnv1a_bytes(const uint8_t* p, uint32_t n) {
    uint64_t h = 14695981039346656037ULL;
    for (uint32_t i = 0; i < n; i++) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static int32_t ht_find(const IieTokenizer* tok, const uint8_t* p, uint32_t n) {
    uint32_t mask = tok->ht_cap - 1;
    uint32_t idx = (uint32_t)fnv1a_bytes(p, n) & mask;
    while (tok->ht_ids[idx] != -1) {
        int32_t id = tok->ht_ids[idx];
        if (tok->str_len[id] == n && memcmp(tok->str_pool + tok->str_off[id], p, n) == 0) {
            return id;
        }
        idx = (idx + 1) & mask;
    }
    return -1;
}

bool iie_tok_load(IieTokenizer* tok, const char* path) {
    memset(tok, 0, sizeof(*tok));
    tok->id_im_start = -1;
    tok->id_im_end = -1;
    tok->id_eos = IIE_EOS_TOKEN_ID;
    tok->id_think_start = -1;
    tok->id_think_end = -1;

    FILE* f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "[tokenizer] Cannot open %s\n", path);
        return false;
    }
    uint64_t magic = 0;
    uint32_t pool_bytes = 0;
    if (fread(&magic, 8, 1, f) != 1 || magic != IIE_TOK_MAGIC) {
        fprintf(stderr, "[tokenizer] Bad magic in %s (got 0x%llx)\n", path, (unsigned long long)magic);
        fclose(f);
        return false;
    }
    if (fread(&tok->vocab_size, 4, 1, f) != 1 ||
        fread(&pool_bytes, 4, 1, f) != 1 ||
        fread(&tok->num_special, 4, 1, f) != 1) {
        fprintf(stderr, "[tokenizer] Truncated header in %s\n", path);
        fclose(f);
        return false;
    }

    tok->str_off = (uint32_t*)malloc(tok->vocab_size * sizeof(uint32_t));
    tok->str_len = (uint32_t*)malloc(tok->vocab_size * sizeof(uint32_t));
    tok->str_pool = (uint8_t*)malloc((size_t)pool_bytes + 1);
    if (!tok->str_off || !tok->str_len || !tok->str_pool) {
        fclose(f);
        iie_tok_free(tok);
        return false;
    }
    if (fread(tok->str_off, 4, tok->vocab_size, f) != tok->vocab_size ||
        fread(tok->str_len, 4, tok->vocab_size, f) != tok->vocab_size ||
        fread(tok->str_pool, 1, pool_bytes, f) != pool_bytes) {
        fprintf(stderr, "[tokenizer] Truncated vocab pool in %s\n", path);
        fclose(f);
        iie_tok_free(tok);
        return false;
    }
    tok->str_pool[pool_bytes] = 0;

    /* Read special tokens */
    tok->specials = (IieSpecialTok*)calloc(tok->num_special ? tok->num_special : 1, sizeof(IieSpecialTok));
    if (!tok->specials) {
        fclose(f);
        iie_tok_free(tok);
        return false;
    }
    for (uint32_t i = 0; i < tok->num_special; i++) {
        int32_t id = 0;
        uint32_t len = 0;
        if (fread(&id, 4, 1, f) != 1 || fread(&len, 4, 1, f) != 1) {
            fclose(f);
            iie_tok_free(tok);
            return false;
        }
        char* s = (char*)malloc((size_t)len + 1);
        if (!s || (len > 0 && fread(s, 1, len, f) != len)) {
            free(s);
            fclose(f);
            iie_tok_free(tok);
            return false;
        }
        s[len] = 0;
        tok->specials[i].id = id;
        tok->specials[i].text = s;
        tok->specials[i].len = len;
        if (strcmp(s, "<|im_start|>") == 0) tok->id_im_start = id;
        else if (strcmp(s, "<|im_end|>") == 0) tok->id_im_end = id;
        else if (strcmp(s, "<|endoftext|>") == 0) tok->id_eos = id;
        else if (strcmp(s, "<think>") == 0) tok->id_think_start = id;
        else if (strcmp(s, "</think>") == 0) tok->id_think_end = id;
    }
    fclose(f);

    /* Build power-of-2 open-addressing hash table (load factor < 0.5) */
    uint32_t cap = 1;
    while (cap < tok->vocab_size * 2) cap <<= 1;
    tok->ht_cap = cap;
    tok->ht_ids = (int32_t*)malloc(cap * sizeof(int32_t));
    if (!tok->ht_ids) {
        iie_tok_free(tok);
        return false;
    }
    for (uint32_t i = 0; i < cap; i++) tok->ht_ids[i] = -1;

    uint32_t mask = cap - 1;
    for (uint32_t id = 0; id < tok->vocab_size; id++) {
        uint32_t len = tok->str_len[id];
        if (len == 0) continue;
        const uint8_t* p = tok->str_pool + tok->str_off[id];
        uint32_t idx = (uint32_t)fnv1a_bytes(p, len) & mask;
        while (tok->ht_ids[idx] != -1) idx = (idx + 1) & mask;
        tok->ht_ids[idx] = (int32_t)id;
    }
    return true;
}

void iie_tok_free(IieTokenizer* tok) {
    if (!tok) return;
    free(tok->str_pool);
    free(tok->str_off);
    free(tok->str_len);
    free(tok->ht_ids);
    if (tok->specials) {
        for (uint32_t i = 0; i < tok->num_special; i++) free(tok->specials[i].text);
        free(tok->specials);
    }
    memset(tok, 0, sizeof(*tok));
}

/* Tiktoken-style rank-ordered BPE on a raw byte chunk (lower token_id = higher priority merge) */
static int bpe_encode_chunk(const IieTokenizer* tok, const uint8_t* bytes, size_t len, int32_t* out, int max_out) {
    if (len == 0) return 0;

    if (len <= 256) {
        int32_t whole = ht_find(tok, bytes, (uint32_t)len);
        if (whole >= 0) {
            if (max_out > 0) out[0] = whole;
            return 1;
        }
    }

    typedef struct { uint32_t off; uint32_t len; int prev; int next; int32_t id; } Part;
    Part* parts = (Part*)malloc((len + 1) * sizeof(Part));
    if (!parts) return 0;
    for (size_t i = 0; i < len; i++) {
        parts[i].off = (uint32_t)i;
        parts[i].len = 1;
        parts[i].prev = (int)i - 1;
        parts[i].next = (i + 1 < len) ? (int)(i + 1) : -1;
        parts[i].id = ht_find(tok, bytes + i, 1);
    }

    for (;;) {
        int best_i = -1;
        int32_t best_id = 0x7FFFFFFF;
        for (int i = 0; i >= 0; i = parts[i].next) {
            int j = parts[i].next;
            if (j < 0) break;
            uint32_t comb_len = parts[i].len + parts[j].len;
            int32_t mid = ht_find(tok, bytes + parts[i].off, comb_len);
            if (mid >= 0 && mid < best_id) {
                best_id = mid;
                best_i = i;
            }
        }
        if (best_i < 0) break;
        int j = parts[best_i].next;
        parts[best_i].len += parts[j].len;
        parts[best_i].id = best_id;
        parts[best_i].next = parts[j].next;
        if (parts[j].next >= 0) parts[parts[j].next].prev = best_i;
    }

    int n_out = 0;
    for (int i = 0; i >= 0 && n_out < max_out; i = parts[i].next) {
        out[n_out++] = parts[i].id;
    }
    free(parts);
    return n_out;
}

static inline bool is_ascii_letter(uint8_t c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c >= 0x80;
}
static inline bool is_ascii_digit(uint8_t c) { return c >= '0' && c <= '9'; }

int iie_tok_encode(const IieTokenizer* tok, const char* text, int32_t* out_ids, int max_ids) {
    if (!tok || !tok->ht_ids || !text || !out_ids || max_ids <= 0) return 0;
    int n_out = 0;
    size_t slen = strlen(text);
    size_t pos = 0;

    while (pos < slen && n_out < max_ids) {
        /* 1. Check special tokens first (longest match) */
        int matched_sp = -1;
        uint32_t matched_len = 0;
        if (text[pos] == '<') {
            for (uint32_t s = 0; s < tok->num_special; s++) {
                uint32_t l = tok->specials[s].len;
                if (l > matched_len && pos + l <= slen &&
                    memcmp(text + pos, tok->specials[s].text, l) == 0) {
                    matched_sp = (int)s;
                    matched_len = l;
                }
            }
        }
        if (matched_sp >= 0) {
            out_ids[n_out++] = tok->specials[matched_sp].id;
            pos += matched_len;
            continue;
        }

        /* 2. Extract next pre-token chunk (Qwen/tiktoken split rules) */
        size_t start = pos;
        uint8_t c = (uint8_t)text[pos];
        if (c == '\r' || c == '\n') {
            pos++;
            while (pos < slen && (text[pos] == '\r' || text[pos] == '\n')) pos++;
        } else if (c == ' ' || c == '\t') {
            pos++;
            if (pos < slen && is_ascii_letter((uint8_t)text[pos])) {
                while (pos < slen && is_ascii_letter((uint8_t)text[pos])) pos++;
            } else if (pos < slen && !is_ascii_digit((uint8_t)text[pos]) &&
                       text[pos] != ' ' && text[pos] != '\t' &&
                       text[pos] != '\r' && text[pos] != '\n' && text[pos] != '<') {
                while (pos < slen && !is_ascii_letter((uint8_t)text[pos]) &&
                       !is_ascii_digit((uint8_t)text[pos]) &&
                       text[pos] != ' ' && text[pos] != '\t' &&
                       text[pos] != '\r' && text[pos] != '\n' && text[pos] != '<') {
                    pos++;
                }
            } else if (pos < slen && (text[pos] == ' ' || text[pos] == '\t')) {
                while (pos + 1 < slen && (text[pos] == ' ' || text[pos] == '\t') &&
                       (text[pos + 1] == ' ' || text[pos + 1] == '\t')) pos++;
            }
        } else if (is_ascii_letter(c)) {
            pos++;
            while (pos < slen && is_ascii_letter((uint8_t)text[pos])) pos++;
        } else if (is_ascii_digit(c)) {
            pos++;
        } else {
            pos++;
            if (pos < slen && is_ascii_letter((uint8_t)text[pos])) {
                /* Exact Qwen/tiktoken regex: [^\r\n\p{L}\p{N}]?\p{L}+ attaches single non-alnum prefix to letters */
                while (pos < slen && is_ascii_letter((uint8_t)text[pos])) pos++;
            } else {
                while (pos < slen && !is_ascii_letter((uint8_t)text[pos]) &&
                       !is_ascii_digit((uint8_t)text[pos]) &&
                       text[pos] != ' ' && text[pos] != '\t' &&
                       text[pos] != '\r' && text[pos] != '\n' && text[pos] != '<') {
                    pos++;
                }
            }
        }

        n_out += bpe_encode_chunk(tok, (const uint8_t*)(text + start), pos - start,
                                  out_ids + n_out, max_ids - n_out);
    }
    return n_out;
}

const char* iie_tok_decode(const IieTokenizer* tok, int32_t id, uint32_t* out_len) {
    if (!tok || id < 0 || (uint32_t)id >= tok->vocab_size) {
        if (out_len) *out_len = 0;
        return "";
    }
    if (out_len) *out_len = tok->str_len[id];
    return (const char*)(tok->str_pool + tok->str_off[id]);
}

int iie_tok_format_chat(const IieTokenizer* tok, const char* system_prompt,
                        const char* user_prompt, const char* thinking_mode,
                        int32_t* out_ids, int max_ids) {
    size_t slen = system_prompt ? strlen(system_prompt) : 0;
    size_t ulen = user_prompt ? strlen(user_prompt) : 0;
    size_t cap = slen + ulen + 256;
    char* buf = (char*)malloc(cap);
    if (!buf) return 0;
    size_t off = 0;
    if (slen > 0) {
        off += (size_t)snprintf(buf + off, cap - off, "<|im_start|>system\n%s<|im_end|>\n", system_prompt);
    }
    off += (size_t)snprintf(buf + off, cap - off, "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n", user_prompt);
    bool thinking_off = !thinking_mode ||
                        strcmp(thinking_mode, "off") == 0 ||
                        strcmp(thinking_mode, "none") == 0;
    if (thinking_off) {
        off += (size_t)snprintf(buf + off, cap - off, "<think>\n\n</think>\n\n");
    }
    int n = iie_tok_encode(tok, buf, out_ids, max_ids);
    free(buf);
    return n;
}
