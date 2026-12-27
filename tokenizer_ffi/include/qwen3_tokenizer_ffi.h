// Fallible calls return null on success, or an error message (panics included)
// to release with qwen3_tokenizer_free_error.
#ifndef QWEN3_TOKENIZER_FFI_H
#define QWEN3_TOKENIZER_FFI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct Qwen3Tokenizer Qwen3Tokenizer;

char* qwen3_tokenizer_load(const uint8_t* json, size_t len, Qwen3Tokenizer** out);

// *ids is released with qwen3_tokenizer_free_ids.
char* qwen3_tokenizer_encode(const Qwen3Tokenizer* tokenizer, const uint8_t* text, size_t len,
                             uint32_t** ids, size_t* count);

void qwen3_tokenizer_free_ids(uint32_t* ids, size_t count);
void qwen3_tokenizer_free(Qwen3Tokenizer* tokenizer);
void qwen3_tokenizer_free_error(char* error);

#ifdef __cplusplus
}
#endif

#endif
