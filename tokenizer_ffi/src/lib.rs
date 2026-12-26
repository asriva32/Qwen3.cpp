//! C ABI over the Hugging Face `tokenizers` crate, used by src/backend/tokenizer.
//!
//! Every function returns null on success or an error message owned by the
//! caller (free it with `qwen3_tokenizer_free_error`). Panics are caught, so
//! no input makes the process abort. See include/qwen3_tokenizer_ffi.h.

use std::ffi::{c_char, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;
use std::slice;
use std::str::FromStr;

use tokenizers::Tokenizer;

pub struct Qwen3Tokenizer {
    inner: Tokenizer,
}

fn error_string(message: impl Into<Vec<u8>>) -> *mut c_char {
    let mut bytes: Vec<u8> = message.into();
    bytes.retain(|&byte| byte != 0);
    CString::new(bytes).map_or(ptr::null_mut(), CString::into_raw)
}

/// Runs `body`, turning an `Err` or a panic into an error string.
fn guarded(body: impl FnOnce() -> Result<(), String>) -> *mut c_char {
    match catch_unwind(AssertUnwindSafe(body)) {
        Ok(Ok(())) => ptr::null_mut(),
        Ok(Err(message)) => error_string(message),
        Err(payload) => {
            let detail = payload
                .downcast_ref::<&str>()
                .map(|s| s.to_string())
                .or_else(|| payload.downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "unknown panic".to_string());
            error_string(format!("tokenizer panicked: {detail}"))
        }
    }
}

/// # Safety
/// `data` must point to `len` readable bytes (or be anything if `len` is 0).
unsafe fn bytes<'a>(data: *const u8, len: usize) -> &'a [u8] {
    if len == 0 {
        &[]
    } else {
        slice::from_raw_parts(data, len)
    }
}

/// Builds a tokenizer from tokenizer.json bytes and stores it in `*out`.
///
/// # Safety
/// `json` must point to `len` readable bytes and `out` must be writable.
#[no_mangle]
pub unsafe extern "C" fn qwen3_tokenizer_load(
    json: *const u8,
    len: usize,
    out: *mut *mut Qwen3Tokenizer,
) -> *mut c_char {
    guarded(|| {
        if out.is_null() || (json.is_null() && len != 0) {
            return Err("null pointer passed to qwen3_tokenizer_load".into());
        }
        *out = ptr::null_mut();
        let text = std::str::from_utf8(bytes(json, len))
            .map_err(|e| format!("tokenizer.json is not valid UTF-8: {e}"))?;
        let mut inner = Tokenizer::from_str(text)
            .map_err(|e| format!("cannot load tokenizer.json: {e}"))?;
        // A tokenizer.json may save truncation and padding settings. They
        // would cut or pad every prompt, so drop them: encode returns the
        // full IDs of the text.
        inner
            .with_truncation(None)
            .map_err(|e| format!("cannot disable truncation: {e}"))?;
        inner.with_padding(None);
        *out = Box::into_raw(Box::new(Qwen3Tokenizer { inner }));
        Ok(())
    })
}

/// Encodes UTF-8 `text` without special tokens. On success `*ids` holds
/// `*count` IDs, to be released with `qwen3_tokenizer_free_ids`.
///
/// # Safety
/// `tokenizer` must come from `qwen3_tokenizer_load`, `text` must point to
/// `len` readable bytes, and `ids` and `count` must be writable.
#[no_mangle]
pub unsafe extern "C" fn qwen3_tokenizer_encode(
    tokenizer: *const Qwen3Tokenizer,
    text: *const u8,
    len: usize,
    ids: *mut *mut u32,
    count: *mut usize,
) -> *mut c_char {
    guarded(|| {
        if tokenizer.is_null() || ids.is_null() || count.is_null() || (text.is_null() && len != 0)
        {
            return Err("null pointer passed to qwen3_tokenizer_encode".into());
        }
        *ids = ptr::null_mut();
        *count = 0;
        let text = std::str::from_utf8(bytes(text, len))
            .map_err(|e| format!("text is not valid UTF-8: {e}"))?;
        let encoding = (*tokenizer)
            .inner
            .encode(text, false)
            .map_err(|e| format!("cannot encode text: {e}"))?;
        let boxed: Box<[u32]> = encoding.get_ids().into();
        *count = boxed.len();
        *ids = Box::into_raw(boxed).cast::<u32>();
        Ok(())
    })
}

/// # Safety
/// `ids` and `count` must come from one successful `qwen3_tokenizer_encode`.
#[no_mangle]
pub unsafe extern "C" fn qwen3_tokenizer_free_ids(ids: *mut u32, count: usize) {
    if !ids.is_null() {
        drop(Box::from_raw(ptr::slice_from_raw_parts_mut(ids, count)));
    }
}

/// # Safety
/// `tokenizer` must come from `qwen3_tokenizer_load` or be null.
#[no_mangle]
pub unsafe extern "C" fn qwen3_tokenizer_free(tokenizer: *mut Qwen3Tokenizer) {
    if !tokenizer.is_null() {
        drop(Box::from_raw(tokenizer));
    }
}

/// # Safety
/// `error` must be returned by this library or be null.
#[no_mangle]
pub unsafe extern "C" fn qwen3_tokenizer_free_error(error: *mut c_char) {
    if !error.is_null() {
        drop(CString::from_raw(error));
    }
}
