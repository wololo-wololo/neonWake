//! `D3D12_HEAP_FLAG_CREATE_NOT_ZEROED` for heaps and committed buffers whose
//! callers overwrite every byte before reading it.
//!
//! Without this flag, Windows WDDM clears newly created GPU heaps and committed
//! buffers to zero on the GPU before returning (e.g., 128 MiB heaps in
//! [`crate::heaps`], 300–500 MiB alias-pool heaps in [`crate::poolheap`], and
//! large RT/upload buffers), adding allocation stalls during world entry and
//! frame resets.
//!
//! Only allocations explicitly documented as non-zeroed or overwritten before
//! read use [`flag`]. Allocations that rely on zero-initialized memory (such as
//! [`crate::ownedslab`] and committed title-memory shadow copies) must NOT use
//! this flag.
//!
//! `LARP_CREATE_NOT_ZEROED=0` (or `off`/`false`/`no`) disables the flag.

use std::sync::OnceLock;

use windows::Win32::Graphics::Direct3D12::{
    D3D12_HEAP_FLAG_CREATE_NOT_ZEROED, D3D12_HEAP_FLAG_NONE, D3D12_HEAP_FLAGS,
};

static ON: OnceLock<bool> = OnceLock::new();

fn env_allows(value: Option<&str>) -> bool {
    !value.map(str::trim).is_some_and(|v| {
        v == "0"
            || v.eq_ignore_ascii_case("off")
            || v.eq_ignore_ascii_case("false")
            || v.eq_ignore_ascii_case("no")
    })
}

/// Returns `D3D12_HEAP_FLAG_CREATE_NOT_ZEROED` when enabled, or
/// `D3D12_HEAP_FLAG_NONE` when disabled via `LARP_CREATE_NOT_ZEROED=0`.
#[inline]
pub(crate) fn flag() -> D3D12_HEAP_FLAGS {
    let on = *ON.get_or_init(|| {
        let on = env_allows(std::env::var("LARP_CREATE_NOT_ZEROED").ok().as_deref());
        if !on {
            tracing::info!("D3D12_HEAP_FLAG_CREATE_NOT_ZEROED: off (LARP_CREATE_NOT_ZEROED=0)");
        }
        on
    });
    if on {
        D3D12_HEAP_FLAG_CREATE_NOT_ZEROED
    } else {
        D3D12_HEAP_FLAG_NONE
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn env_allows_defaults_on_and_respects_off_words() {
        assert!(env_allows(None));
        assert!(env_allows(Some("")));
        assert!(env_allows(Some("1")));
        assert!(env_allows(Some("on")));
        for off in ["0", "off", "OFF", " false ", "no"] {
            assert!(!env_allows(Some(off)), "{off}");
        }
    }
}
