//! Native Unordered Access Views of depth/stencil textures
//! (Agility SDK 1.621+ / D3D12 driver support).
//!
//! Legacy D3D12 forbids combining `D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL` and
//! `D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS`, forcing [`crate::resource`] to
//! allocate colour twin textures and [`crate::barriers`] to copy between depth
//! and twin on every `UNORDERED_ACCESS` transition.
//!
//! When the host runtime and driver accept `ALLOW_DEPTH_STENCIL | ALLOW_UNORDERED_ACCESS`
//! on single-plane depth (`R32_TYPELESS`) and/or depth+stencil (`R32G8X24_TYPELESS`)
//! textures, `neonWake` keeps `ALLOW_UNORDERED_ACCESS` on the depth texture itself
//! and skips allocating/copying twins for those formats.
//!
//! `LARP_DEPTH_UAV=0` (or `off`/`false`/`no`) disables native depth UAVs and
//! falls back to colour twins.

use std::sync::OnceLock;

use windows::Win32::Graphics::Direct3D12::{
    D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_DESC,
    D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON,
    D3D12_TEXTURE_LAYOUT_UNKNOWN, ID3D12Device, ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT, DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_R32G8X24_TYPELESS, DXGI_SAMPLE_DESC,
};

use crate::resource::{family, pc_format};

/// Typeless families of single-plane depth formats (`R32_TYPELESS`, `R16_TYPELESS`).
const ONE_PLANE: [u32; 2] = [39, 53];
/// Typeless families of depth+stencil formats (`R32G8X24_TYPELESS`, `R24G8_TYPELESS`).
const WITH_STENCIL: [u32; 2] = [19, 44];

const BUFFER: u32 = 1;
const DEPTH_AND_UNORDERED: u32 = 6;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Support {
    one_plane: bool,
    with_stencil: bool,
}

static SUPPORT: OnceLock<Support> = OnceLock::new();

fn env_allows(value: Option<&str>) -> bool {
    !value.map(str::trim).is_some_and(|v| {
        v == "0"
            || v.eq_ignore_ascii_case("off")
            || v.eq_ignore_ascii_case("false")
            || v.eq_ignore_ascii_case("no")
    })
}

/// Probes the host device once for native depth/stencil UAV creation support.
pub(crate) fn init(device: &ID3D12Device) {
    let _ = SUPPORT.get_or_init(|| {
        if !env_allows(std::env::var("LARP_DEPTH_UAV").ok().as_deref()) {
            tracing::info!("native depth/stencil UAVs: off (LARP_DEPTH_UAV=0), using colour twins");
            return Support::default();
        }
        let support = Support {
            one_plane: probe_format(device, DXGI_FORMAT_R32_TYPELESS),
            with_stencil: probe_format(device, DXGI_FORMAT_R32G8X24_TYPELESS),
        };
        tracing::info!(
            one_plane = support.one_plane,
            with_stencil = support.with_stencil,
            "native depth/stencil UAVs (Agility SDK 1.621+): eliminates depth-twin copies where supported"
        );
        support
    });
}

fn probe_format(device: &ID3D12Device, format: DXGI_FORMAT) -> bool {
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Alignment: 0,
        Width: 4,
        Height: 4,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    };
    let mut resource: Option<ID3D12Resource> = None;
    // SAFETY: throwaway 4x4 probe resource on a live device; dropped immediately.
    let made = unsafe {
        device.CreateCommittedResource(
            &heap,
            D3D12_HEAP_FLAG_NONE,
            &desc,
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &mut resource,
        )
    };
    made.is_ok() && resource.is_some()
}

/// Whether the host supports native `ALLOW_DEPTH_STENCIL | ALLOW_UNORDERED_ACCESS`
/// for a texture of `(dimension, format, sample_count, flags)` (eliminating
/// the colour twin for it).
pub(crate) fn supports(dimension: u32, format: u32, sample_count: u32, flags: u32) -> bool {
    let support = SUPPORT.get().copied().unwrap_or_default();
    supports_with(dimension, format, sample_count, flags, support)
}

fn supports_with(
    dimension: u32,
    format: u32,
    sample_count: u32,
    flags: u32,
    support: Support,
) -> bool {
    if dimension == BUFFER || sample_count > 1 || flags & DEPTH_AND_UNORDERED != DEPTH_AND_UNORDERED
    {
        return false;
    }
    let typeless = family(pc_format(format));
    (ONE_PLANE.contains(&typeless) && support.one_plane)
        || (WITH_STENCIL.contains(&typeless) && support.with_stencil)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn env_allows_defaults_on_and_respects_off_words() {
        assert!(env_allows(None));
        assert!(env_allows(Some("1")));
        assert!(env_allows(Some("on")));
        for off in ["0", "off", "OFF", " false ", "no"] {
            assert!(!env_allows(Some(off)), "{off}");
        }
    }

    #[test]
    fn supports_matches_depth_families_and_rejects_msaa_or_non_uav() {
        let all = Support { one_plane: true, with_stencil: true };
        let one_only = Support { one_plane: true, with_stencil: false };

        // D32_FLOAT (40) -> R32_TYPELESS (39)
        assert!(supports_with(3, 40, 1, DEPTH_AND_UNORDERED, all));
        assert!(supports_with(3, 40, 1, DEPTH_AND_UNORDERED, one_only));
        assert!(!supports_with(3, 40, 1, DEPTH_AND_UNORDERED, Support::default()));

        // D32_FLOAT_S8X24_UINT (20) -> R32G8X24_TYPELESS (19)
        assert!(supports_with(3, 20, 1, DEPTH_AND_UNORDERED, all));
        assert!(!supports_with(3, 20, 1, DEPTH_AND_UNORDERED, one_only));

        // Buffer, MSAA, or missing UAV flag rejected
        assert!(!supports_with(BUFFER, 40, 1, DEPTH_AND_UNORDERED, all));
        assert!(!supports_with(3, 40, 4, DEPTH_AND_UNORDERED, all));
        assert!(!supports_with(3, 40, 1, 2, all));
    }
}
