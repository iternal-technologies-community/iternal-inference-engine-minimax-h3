/*
 * tokenizer.h - Pure POSIX C Qwen4 BPE Tokenizer (zero external dependencies)
 * Loads compact .q4tok binary vocab/merges table built from Qwen/Qwen4-35B-A3B tokenizer.json.
 */
#ifndef IIE_TOKENIZER_H
#define IIE_TOKENIZER_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include "../include/iie_format.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int32_t  id;
    char*    text;
    uint32_t len;
} IieSpecialTok;

typedef struct {
    uint32_t       vocab_size;
    uint32_t       num_merges;
    uint32_t       num_special;

    /* Token byte strings */
    uint8_t*       str_pool;
    uint32_t*      str_off;
    uint32_t*      str_len;

    /* Power-of-2 open-addressing hash table: byte_string -> token_id */
    uint32_t       ht_cap;
    int32_t*       ht_ids; /* -1 = empty */

    /* Special tokens (matched greedily before BPE) */
    IieSpecialTok* specials;

    /* Key Qwen4 control token IDs */
    int32_t        id_im_start;
    int32_t        id_im_end;
    int32_t        id_eos;
    int32_t        id_think_start;
    int32_t        id_think_end;
} IieTokenizer;

bool        iie_tok_load(IieTokenizer* tok, const char* path);
void        iie_tok_free(IieTokenizer* tok);

/* Encode UTF-8 text (handling special tokens like <|im_start|>) into token IDs */
int         iie_tok_encode(const IieTokenizer* tok, const char* text, int32_t* out_ids, int max_ids);

/* Decode single token ID to raw UTF-8 bytes (returns pointer & byte length) */
const char* iie_tok_decode(const IieTokenizer* tok, int32_t id, uint32_t* out_len);

/* Format a user prompt using Qwen4 ChatML template (thinking: "off"/"none" vs "low"/"high"/"xhigh") */
int         iie_tok_format_chat(const IieTokenizer* tok, const char* system_prompt,
                                const char* user_prompt, const char* thinking_mode,
                                int32_t* out_ids, int max_ids);

#ifdef __cplusplus
}
#endif

#endif /* IIE_TOKENIZER_H */
