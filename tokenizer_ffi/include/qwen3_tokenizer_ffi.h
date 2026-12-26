// C ABI of tokenizer_ffi (Hugging Face tokenizers). Each function that can
// fail returns null on success, or an error message that the caller releases
// with qwen3_tokenizer_free_error. Panics in the Rust code are reported the
// same way, never as an abort.
#ifndef QWEN3_TOKENIZER_FFI_H
#define QWEN3_TOKENIZER_FFI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct Qwen3Tokenizer Qwen3Tokenizer;

// Builds a tokenizer from the bytes of a tokenizer.json.
char* qwen3_tokenizer_load(const uint8_t* json, size_t len, Qwen3Tokenizer** out);

// Encodes UTF-8 text with add_special_tokens=false. On success *ids holds
// *count IDs, released with qwen3_tokenizer_free_ids. Safe to call from
// several threads on one tokenizer.
char* qwen3_tokenizer_encode(const Qwen3Tokenizer* tokenizer, const uint8_t* text, size_t len,
                             uint32_t** ids, size_t* count);

void qwen3_tokenizer_free_ids(uint32_t* ids, size_t count);
void qwen3_tokenizer_free(Qwen3Tokenizer* tokenizer);
void qwen3_tokenizer_free_error(char* error);

#ifdef __cplusplus
}
#endif

#endif
