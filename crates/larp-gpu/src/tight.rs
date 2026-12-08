//! Direct3D 12 Tight Placed Resource Alignment (`D3D12_FEATURE_TIGHT_ALIGNMENT`,
//! Agility SDK 1.616+).
//!
//! Legacy D3D12 forces 64 KiB placement alignment on buffers and small textures,
//! causing significant VRAM padding waste in [`crate::ownedslab`] (thousands of
//! small GPU-owned buffers) and [`crate::poolheap`] (the title's alias pool).
//! When the host driver reports `D3D12_TIGHT_ALIGNMENT_TIER_1` and accepts a
//! probe allocation, placed resources opt in with
//! `D3D12_RESOURCE_FLAG_USE_TIGHT_ALIGNMENT` (`0x400`) and query their exact
//! `(SizeInBytes, Alignment)` via `GetResourceAllocationInfo`.
//!
//! `LARP_TIGHT_ALIGNMENT=0` (or `off`/`false`/`no`) disables tight alignment
//! and keeps legacy 64 KiB placement alignment.

use std::sync::OnceLock;

use windows::Win32::Graphics::Direct3D12::{
    D3D12_FEATURE, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_BUFFER,
    D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    D3D12_RESOURCE_FLAGS, D3D12_TEXTURE_LAYOUT_64KB_STANDARD_SWIZZLE,
    D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ID3D12Device,
};
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;

/// `D3D12_FEATURE_D3D12_TIGHT_ALIGNMENT` (Agility SDK 1.616+, right after
/// `D3D12_FEATURE_D3D12_OPTIONS21 = 53`).
const FEATURE_TIGHT_ALIGNMENT: D3D12_FEATURE = D3D12_FEATURE(54);

/// `D3D12_RESOURCE_FLAG_USE_TIGHT_ALIGNMENT`.
pub(crate) const USE_TIGHT_ALIGNMENT: D3D12_RESOURCE_FLAGS = D3D12_RESOURCE_FLAGS(0x400);

/// `D3D12_TIGHT_ALIGNMENT_TIER_1`.
const TIER_1: u32 = 1;

/// Minimum buffer width granularity when tight alignment is active (256 bytes,
/// safe for CBV/SRV/UAV views and well below 64 KiB).
const TIGHT_BUFFER_GRANULARITY: u64 = 256;

/// Legacy 64 KiB placement granularity.
const LEGACY_PAGE: u64 = 1 << 16;

/// `D3D12_FEATURE_DATA_TIGHT_ALIGNMENT`.
#[repr(C)]
#[derive(Default)]
struct FeatureData {
    support_tier: u32,
}
const _: () = assert!(size_of::<FeatureData>() == 4);

static ENABLED: OnceLock<bool> = OnceLock::new();

fn env_allows(value: Option<&str>) -> bool {
    !value.map(str::trim).is_some_and(|v| {
        v == "0"
            || v.eq_ignore_ascii_case("off")
            || v.eq_ignore_ascii_case("false")
            || v.eq_ignore_ascii_case("no")
    })
}

/// Probes the host device once for D3D12 Tight Placed Resource Alignment.
pub(crate) fn init(device: &ID3D12Device) {
    let _ = ENABLED.get_or_init(|| {
        if !env_allows(std::env::var("LARP_TIGHT_ALIGNMENT").ok().as_deref()) {
            tracing::info!("tight placed resource alignment: off (LARP_TIGHT_ALIGNMENT=0)");
            return false;
        }
        let mut data = FeatureData::default();
        // SAFETY: `data` is a `#[repr(C)]` `D3D12_FEATURE_DATA_TIGHT_ALIGNMENT`
        // matching `FEATURE_TIGHT_ALIGNMENT` and its exact byte size.
        let asked = unsafe {
            device.CheckFeatureSupport(
                FEATURE_TIGHT_ALIGNMENT,
                (&raw mut data).cast(),
                size_of::<FeatureData>() as u32,
            )
        };
        let tier_ok = asked.is_ok() && data.support_tier >= TIER_1;
        let probe = if tier_ok {
            probe_buffer_alloc(device, TIGHT_BUFFER_GRANULARITY)
        } else {
            None
        };
        let on = probe.is_some();
        tracing::info!(
            supported = tier_ok,
            tier = data.support_tier,
            probe_alignment = probe.map(|p| p.1),
            on,
            "tight placed resource alignment (D3D12_FEATURE_TIGHT_ALIGNMENT)"
        );
        on
    });
}

/// Whether tight placed resource alignment is active on the host device.
#[inline]
pub(crate) fn enabled() -> bool {
    ENABLED.get().copied().unwrap_or(false)
}

/// Width of a GPU-owned host buffer copy for `len` title bytes: 256-byte
/// rounded when tight alignment is active, legacy 64 KiB rounded otherwise.
#[inline]
pub(crate) fn owned_buffer_width(len: u64) -> u64 {
    owned_buffer_width_for(len, enabled())
}

#[inline]
fn owned_buffer_width_for(len: u64, tight: bool) -> u64 {
    if tight {
        len.max(1).next_multiple_of(TIGHT_BUFFER_GRANULARITY)
    } else {
        len.next_multiple_of(LEGACY_PAGE)
    }
}

/// Whether a texture description may opt in to `USE_TIGHT_ALIGNMENT`:
/// cross-adapter and 64 KiB swizzled (reserved/tiled) layouts are disallowed
/// by the D3D12 Tight Placed Resource Alignment specification.
pub(crate) fn texture_eligible(desc: &D3D12_RESOURCE_DESC) -> bool {
    desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER
        && (desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER).0 == 0
        && desc.Layout != D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE
        && desc.Layout != D3D12_TEXTURE_LAYOUT_64KB_STANDARD_SWIZZLE
}

/// Queries `(SizeInBytes, Alignment)` for a tightly aligned UAV buffer of
/// `size` bytes. Returns `None` if tight alignment is disabled or the driver
/// refuses the query.
pub(crate) fn buffer_alloc_info(device: &ID3D12Device, size: u64) -> Option<(u64, u64)> {
    if !enabled() {
        return None;
    }
    probe_buffer_alloc(device, size)
}

fn probe_buffer_alloc(device: &ID3D12Device, size: u64) -> Option<(u64, u64)> {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Alignment: 0,
        Width: size.max(1),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS | USE_TIGHT_ALIGNMENT,
        ..Default::default()
    };
    // SAFETY: plain `GetResourceAllocationInfo` query on a live device with a
    // single valid buffer description.
    let info = unsafe { device.GetResourceAllocationInfo(0, &[desc]) };
    if info.SizeInBytes == u64::MAX
        || info.SizeInBytes == 0
        || info.Alignment == 0
        || !info.Alignment.is_power_of_two()
    {
        return None;
    }
    Some((info.SizeInBytes, info.Alignment))
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_TEXTURE_LAYOUT_UNKNOWN,
    };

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

    #[test]
    fn owned_buffer_width_uses_tight_or_legacy_granularity() {
        assert_eq!(owned_buffer_width_for(1, true), 256);
        assert_eq!(owned_buffer_width_for(256, true), 256);
        assert_eq!(owned_buffer_width_for(257, true), 512);
        assert_eq!(owned_buffer_width_for(4096, true), 4096);

        assert_eq!(owned_buffer_width_for(1, false), LEGACY_PAGE);
        assert_eq!(owned_buffer_width_for(4096, false), LEGACY_PAGE);
        assert_eq!(owned_buffer_width_for(LEGACY_PAGE, false), LEGACY_PAGE);
    }

    #[test]
    fn texture_eligibility_rejects_buffers_cross_adapter_and_64kb_swizzle() {
        let base = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            ..Default::default()
        };
        assert!(texture_eligible(&base));

        let buf = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            ..base
        };
        assert!(!texture_eligible(&buf));

        let cross = D3D12_RESOURCE_DESC {
            Flags: D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER,
            ..base
        };
        assert!(!texture_eligible(&cross));

        let swz_undef = D3D12_RESOURCE_DESC {
            Layout: D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE,
            ..base
        };
        assert!(!texture_eligible(&swz_undef));

        let swz_std = D3D12_RESOURCE_DESC {
            Layout: D3D12_TEXTURE_LAYOUT_64KB_STANDARD_SWIZZLE,
            ..base
        };
        assert!(!texture_eligible(&swz_std));
    }
}
