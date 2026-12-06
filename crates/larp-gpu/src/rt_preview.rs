//! Pure-Rust D3D12 Raytracing 2 preview paths: Partitioned TLAS (PTLAS with GPU
//! dirty-diff incremental updates) and Clustered Geometry (CLAS + BLAS-from-CLAS
//! for both `<= 85`-tri pool meshes and `<= 256`-tri indexed `UINT16` meshes).
//!
//! Calls Agility SDK 1.722 preview COM interfaces (`ID3D12Device16`,
//! `ID3D12DeviceRaytracing2`, `ID3D12CommandListRaytracing2`) directly through
//! their ABI vtables without any C++ shim or preview header dependency.

mod copy;
pub(crate) use copy::{record_cluster_copy, record_ptlas_copy};

use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_RAYTRACING_GEOMETRY_DESC, D3D12_RAYTRACING_GEOMETRY_FLAG_NO_DUPLICATE_ANYHIT_INVOCATION,
    D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE, ID3D12Device, ID3D12GraphicsCommandList, ID3D12PipelineState,
    ID3D12Resource, ID3D12RootSignature,
};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R16_UINT, DXGI_FORMAT_R32G32B32_FLOAT};
use windows::core::Interface;

/// Max triangles per cluster when sourcing unindexed `float3` triples from the positions pool:
/// `85 * 3 = 255 <= 256` unique vertices per cluster.
pub(crate) const MAX_POOL_CLUSTER_TRIANGLES: u32 = 85;

/// Max triangles and unique vertices per cluster when sourcing indexed `R32G32B32_FLOAT` +
/// `R16_UINT` geometry directly (1 cluster per geometry, exact `PrimitiveIndex()`).
pub(crate) const MAX_DIRECT_CLUSTER_TRIANGLES: u32 = 256;
pub(crate) const MAX_DIRECT_CLUSTER_VERTICES: u32 = 256;

/// Instances per partition for Partitioned TLAS.
/// Bucketed capacity `cap = partitions * PTLAS_PER_PARTITION` keeps PTLAS prebuild sizes
/// monotonic with `count` and lets small frame-to-frame instance count changes stay on the
/// in-place incremental dirty-diff update path.
pub(crate) const PTLAS_PER_PARTITION: u32 = 256;

/// `D3D12_RTAS_PARTITIONED_TLAS_OPERATION` (24 bytes).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct PtlasOp {
    pub op_type: u32,
    pub arg_count: u32,
    pub arg_start_addr: u64,
    pub arg_stride: u64,
}
const _: () = assert!(size_of::<PtlasOp>() == 24);

/// `D3D12_RTAS_OPERATION_BUILD_CLAS_FROM_TRIANGLES_ARGS` (80 bytes).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct ClasTriArgs {
    pub cluster_id: u32,
    pub cluster_flags: u32,
    pub triangle_count: u16,
    pub unique_vertex_index_count: u16,
    pub base_geometry_index_and_flags: u32,
    pub opacity_micromap_base_location: u32,
    pub vertex_buffer_stride: u16,
    pub index_buffer_stride: u16,
    pub opacity_micromap_index_buffer_stride: u16,
    pub geometry_index_and_flags_array_stride: u16,
    pub position_truncate_bit_count: u16,
    pub reserved_padding: u16,
    pub vertex_buffer: u64,
    pub index_buffer: u64,
    pub geometry_index_and_flags_array: u64,
    pub geometry_index_and_flags_index_buffer: u64,
    pub opacity_micromap_array: u64,
    pub opacity_micromap_index_buffer: u64,
}
const _: () = assert!(size_of::<ClasTriArgs>() == 80);

/// `D3D12_RTAS_OPERATION_BUILD_BLAS_FROM_CLAS_ARGS` (16 bytes).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct CblasArgs {
    pub clas_address_count: u32,
    pub clas_address_stride: u32,
    pub clas_address_array: u64,
}
const _: () = assert!(size_of::<CblasArgs>() == 16);

/// Prebuilt plan for a Partitioned TLAS job.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PtlasPlan {
    pub flags: u32,
    /// Actual instance count written by this build (`<= cap`).
    pub count: u32,
    /// Bucketed PTLAS capacity (`partitions * PTLAS_PER_PARTITION`).
    pub cap: u32,
    pub partitions: u32,
    pub per_partition: u32,
    pub result_size: u64,
    pub scratch_size: u64,
}

impl PtlasPlan {
    /// Key that must match between source and destination for an in-place PTLAS update.
    pub(crate) fn key(self) -> (u32, u32, u32, u32) {
        (self.flags & 0xC, self.cap, self.partitions, self.per_partition)
    }

    /// A dirty diff is valid only for the same PTLAS storage and unchanged BLAS
    /// contents. Identical instance descriptors do not imply identical BLAS bounds.
    fn matches_previous(
        self,
        previous: Self,
        previous_gpu: u64,
        gpu: u64,
        previous_blas_revision: u64,
        blas_revision: u64,
    ) -> bool {
        self.key() == previous.key()
            && previous_gpu == gpu
            && previous_blas_revision == blas_revision
    }
}

/// Previous PTLAS state retained on `Structure` for GPU dirty-diff incremental updates.
#[derive(Clone)]
pub(crate) struct PtlasPrev {
    pub plan: PtlasPlan,
    pub acceleration_structure_gpu: u64,
    pub blas_revision: u64,
    pub count: u32,
    /// Resolved 64-byte instance buffer (`NON_PIXEL_SHADER_RESOURCE`) from the previous build.
    pub instances: ID3D12Resource,
    pub instances_gpu: u64,
}

impl PtlasPrev {
    pub(crate) fn matches(&self, plan: PtlasPlan, gpu: u64, blas_revision: u64) -> bool {
        plan.matches_previous(self.plan, self.acceleration_structure_gpu, gpu, self.blas_revision, blas_revision)
    }
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for PtlasPrev {}
// SAFETY: as above.
unsafe impl Sync for PtlasPrev {}

/// Geometry data source for a Clustered Geometry BLAS batch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum ClusterSource {
    /// Unindexed `float3` triples from the positions pool + static `UINT8` identity indices (`<= 85` tris/geom).
    PoolUint8,
    /// Direct `R32G32B32_FLOAT` VB + `R16_UINT` IB with `Transform3x4 == 0` (`<= 256` tris, `<= 256` verts/geom).
    DirectUint16,
}

/// Prebuilt plan for a Clustered Geometry BLAS job (1 cluster per non-empty geometry).
#[derive(Clone, Copy, Debug)]
pub(crate) struct ClusterPlan {
    pub flags: u32,
    pub source: ClusterSource,
    pub clusters: u32,
    pub max_tris: u32,
    pub max_verts: u32,
    pub total_tris: u32,
    pub sum_verts: u32,
    pub max_geom: u32,
    pub result_size: u64,
    pub scratch_size: u64,
}

/// Shared resources and runtime switches for D3D12 RT2 preview paths.
pub(crate) struct Preview {
    pub ptlas_enabled: bool,
    pub ptlas_incremental: bool,
    pub clusters_enabled: bool,
    /// Compute pass converting resolved 64-byte instance descs to 104-byte PTLAS write args.
    pub ptlas_instances_root: ID3D12RootSignature,
    pub ptlas_instances_pso: ID3D12PipelineState,
    /// Compute pass emitting 104-byte PTLAS write args only for dirty/changed instances.
    pub ptlas_diff_root: ID3D12RootSignature,
    pub ptlas_diff_pso: ID3D12PipelineState,
    /// Shared static 256-byte `UINT8` identity index buffer `[0, 1, ..., 254, 0]` for pool CLAS builds.
    pub clas_indices: ID3D12Resource,
    pub clas_indices_gpu: u64,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Preview {}
// SAFETY: as above.
unsafe impl Sync for Preview {}

pub(crate) const PTLAS_INSTANCES_HLSL: &str = include_str!("ptlas_instances.hlsl");
pub(crate) const PTLAS_DIFF_HLSL: &str = include_str!("ptlas_diff.hlsl");

static PTLAS_BUILDS: AtomicU64 = AtomicU64::new(0);
static PTLAS_UPDATES: AtomicU64 = AtomicU64::new(0);
static PTLAS_FALLBACKS: AtomicU64 = AtomicU64::new(0);
static CLAS_BLASES: AtomicU64 = AtomicU64::new(0);
static CLAS_DIRECT_BLASES: AtomicU64 = AtomicU64::new(0);
static CLAS_CLUSTERS: AtomicU64 = AtomicU64::new(0);
static CLAS_TRIANGLES: AtomicU64 = AtomicU64::new(0);
static CLAS_FALLBACKS: AtomicU64 = AtomicU64::new(0);

// ---- Pure-Rust Agility SDK 1.722 preview COM ABI ----

const D3D12_PREVIEW_SDK_VERSION: u32 = 722;
const D3D12_FEATURE_OPTIONS_RAYTRACING2: u32 = 75;

const D3D12_RTAS_OP_BUILD_BLAS_FROM_CLAS: u32 = 0x1;
const D3D12_RTAS_OP_BUILD_CLAS_FROM_TRIANGLES: u32 = 0x2;
const D3D12_RTAS_OP_PARTITIONED_TLAS: u32 = 0x8;

const D3D12_RTAS_MODE_IMPLICIT_DESTINATIONS: u32 = 0;
const D3D12_RTAS_MODE_EXPLICIT_DESTINATIONS: u32 = 1;

const D3D12_VERTEX_FORMAT_FLOAT32_3: u32 = 2;
const D3D12_INDEX_FORMAT_UINT8: u32 = 1;
const D3D12_INDEX_FORMAT_UINT16: u32 = 2;

const D3D12_BUILD_FLAG_PREFER_FAST_TRACE: u32 = 0x4;
const D3D12_BUILD_FLAG_PREFER_FAST_BUILD: u32 = 0x8;

const IID_D3D12_RAYTRACING_PREVIEW: windows::core::GUID =
    windows::core::GUID::from_u128(0xb56e238b_e886_46d8_9be1_341030314509);
const IID_ID3D12_DEVICE16: windows::core::GUID =
    windows::core::GUID::from_u128(0xb34a50dd_e102_428f_82a0_82294a27bbe6);
const IID_ID3D12_DEVICE_RAYTRACING2: windows::core::GUID =
    windows::core::GUID::from_u128(0x26f298b3_2e8b_4326_888d_6e06ec5c1982);
const IID_ID3D12_COMMAND_LIST_RAYTRACING2: windows::core::GUID =
    windows::core::GUID::from_u128(0x7a2f39e7_4db3_4488_b04f_0fb3117a0062);

#[repr(C)]
#[derive(Default)]
struct OptionsRaytracing2 {
    clusters_and_ptlas_supported: i32,
    template_instance_prefers_compressed1: i32,
}

#[repr(C)]
#[derive(Default)]
struct RtasOperationPrebuildInfo {
    result_data_max_size_in_bytes: u64,
    scratch_data_size_in_bytes: u64,
}

#[repr(C)]
#[derive(Default)]
struct RtasClusterLimits {
    max_arg_count: u32,
    max_geometry_index_value: u32,
    max_unique_geometry_index_and_flags_count_per_cluster: u32,
    max_triangle_count_per_cluster: u32,
    max_unique_vertex_index_count_per_cluster: u32,
    max_total_triangle_count: u32,
    max_sum_of_unique_vertex_index_counts: u32,
    max_opacity_micromap_indices_per_cluster: u32,
}

#[repr(C)]
#[derive(Default)]
struct RtasClusterTrianglesInputsDesc {
    cluster_limits: RtasClusterLimits,
    flags: u32,
    mode: u32,
    vertex_format: u32,
    index_format: u32,
    geometry_index_and_flags_index_format: u32,
    opacity_micromap_index_format: u32,
    min_position_truncate_bit_count: u32,
}

#[repr(C)]
#[derive(Default)]
struct RtasClasInputsDesc {
    flags: u32,
    max_arg_count: u32,
    mode: u32,
    max_total_clas_count: u32,
    max_clas_count_per_arg: u32,
}

#[repr(C)]
#[derive(Default)]
struct RtasPartitionedTlasInputsDesc {
    flags: u32,
    instance_count: u32,
    max_instance_per_partition_count: u32,
    partition_count: u32,
    max_instance_in_global_partition_count: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct GpuVaAndStride {
    start_address: u64,
    stride_in_bytes: u64,
}

#[repr(C)]
#[derive(Default)]
struct RtasBatchedOperationData {
    address_resolution_flags: u32,
    _pad: u32,
    batch_result_data: u64,
    batch_scratch_data: u64,
    result_address_array: GpuVaAndStride,
    result_size_array: GpuVaAndStride,
    indirect_argument_array: GpuVaAndStride,
    indirect_argument_array_size: u64,
    tools_info: u64,
}

#[repr(C)]
#[derive(Default)]
struct RtasPartitionedTlasOperationData {
    source_acceleration_structure_data: u64,
    dest_acceleration_structure_data: u64,
    scratch_acceleration_structure_data: u64,
    indirect_partitioned_tlas_op_count: u64,
    indirect_partitioned_tlas_ops: u64,
}

#[repr(C)]
struct RtasOperationInputs {
    op_type: u32,
    _pad: u32,
    desc_ptr: *const c_void,
}

#[repr(C)]
struct RtasOperationDesc {
    inputs: RtasOperationInputs,
    data_ptr: *const c_void,
}

#[link(name = "d3d12")]
unsafe extern "system" {
    fn D3D12EnableExperimentalFeatures(
        num_features: u32,
        iid_list: *const windows::core::GUID,
        configuration_structs: *mut c_void,
        configuration_struct_sizes: *mut u32,
    ) -> i32;
}

/// RAII wrapper for a raw COM interface pointer queried via `IUnknown::QueryInterface`.
struct ComPtr(*mut c_void);

impl ComPtr {
    /// Queries `iid` from a live COM interface pointer `raw`.
    ///
    /// # Safety
    /// `raw` must be a valid, non-null COM object pointer whose vtable starts with `IUnknown`.
    unsafe fn query(raw: *mut c_void, iid: &windows::core::GUID) -> Result<Self, i32> {
        if raw.is_null() {
            return Err(-2147024809); // E_INVALIDARG
        }
        // SAFETY: COM object layout: `*raw` is the vtable pointer; slot 0 is `QueryInterface`.
        let vtbl = unsafe { *(raw as *const *const usize) };
        let qi: unsafe extern "system" fn(*mut c_void, *const windows::core::GUID, *mut *mut c_void) -> i32 =
            unsafe { std::mem::transmute(*vtbl.add(0)) };
        let mut out = std::ptr::null_mut();
        let hr = unsafe { qi(raw, iid, &mut out) };
        if hr >= 0 && !out.is_null() { Ok(Self(out)) } else { Err(hr) }
    }

    /// Reads vtable slot `slot` from this COM object.
    ///
    /// # Safety
    /// `slot` must be a valid vtable index for the queried interface.
    unsafe fn vtbl_slot(&self, slot: usize) -> usize {
        // SAFETY: `self.0` is a live COM pointer held until `Drop`.
        unsafe {
            let vtbl = *(self.0 as *const *const usize);
            *vtbl.add(slot)
        }
    }
}

impl Drop for ComPtr {
    fn drop(&mut self) {
        // SAFETY: `self.0` is a live COM pointer; slot 2 is `IUnknown::Release`.
        unsafe {
            let release: unsafe extern "system" fn(*mut c_void) -> u32 =
                std::mem::transmute(self.vtbl_slot(2));
            release(self.0);
        }
    }
}

fn map_ptlas_flags(build_flags: u32) -> u32 {
    if build_flags & D3D12_BUILD_FLAG_PREFER_FAST_TRACE != 0 {
        0x1 // D3D12_RTAS_PARTITIONED_TLAS_FLAG_FAST_TRACE
    } else if build_flags & D3D12_BUILD_FLAG_PREFER_FAST_BUILD != 0 {
        0x2 // D3D12_RTAS_PARTITIONED_TLAS_FLAG_FAST_BUILD
    } else {
        0
    }
}

fn map_cluster_flags(build_flags: u32) -> u32 {
    if build_flags & D3D12_BUILD_FLAG_PREFER_FAST_TRACE != 0 {
        0x4 // D3D12_RTAS_OPERATION_FLAG_FAST_TRACE
    } else if build_flags & D3D12_BUILD_FLAG_PREFER_FAST_BUILD != 0 {
        0x8 // D3D12_RTAS_OPERATION_FLAG_FAST_OPERATION
    } else {
        0
    }
}

/// Enables the D3D12 Raytracing Preview experimental feature before device creation.
pub(crate) fn enable_experimental() -> i32 {
    // SAFETY: `IID_D3D12_RAYTRACING_PREVIEW` is a valid static GUID; null config pointers are
    // documented for this feature.
    unsafe { D3D12EnableExperimentalFeatures(1, &IID_D3D12_RAYTRACING_PREVIEW, std::ptr::null_mut(), std::ptr::null_mut()) }
}

/// Queries `ID3D12Device16::CheckFeatureSupport1(D3D12_FEATURE_D3D12_OPTIONS_RAYTRACING2)`.
pub(crate) fn check_supported(device: &ID3D12Device) -> (i32, bool) {
    // SAFETY: `device` is a live `ID3D12Device`; slot 103 on `ID3D12Device16` is `CheckFeatureSupport1`.
    let dev16 = match unsafe { ComPtr::query(device.as_raw(), &IID_ID3D12_DEVICE16) } {
        Ok(p) => p,
        Err(hr) => return (hr, false),
    };
    let mut options = OptionsRaytracing2::default();
    let hr = unsafe {
        let check: unsafe extern "system" fn(*mut c_void, u32, *mut c_void, u32, u32) -> i32 =
            std::mem::transmute(dev16.vtbl_slot(103));
        check(
            dev16.0,
            D3D12_FEATURE_OPTIONS_RAYTRACING2,
            (&raw mut options).cast(),
            size_of::<OptionsRaytracing2>() as u32,
            D3D12_PREVIEW_SDK_VERSION,
        )
    };
    (hr, hr >= 0 && options.clusters_and_ptlas_supported != 0)
}

fn get_prebuild_info(device: &ID3D12Device, inputs: &RtasOperationInputs) -> Option<RtasOperationPrebuildInfo> {
    // SAFETY: `device` is a live `ID3D12Device`; slot 3 on `ID3D12DeviceRaytracing2` is
    // `GetRTASOperationPrebuildInfo`.
    let rt = unsafe { ComPtr::query(device.as_raw(), &IID_ID3D12_DEVICE_RAYTRACING2) }.ok()?;
    let mut info = RtasOperationPrebuildInfo::default();
    unsafe {
        let f: unsafe extern "system" fn(*mut c_void, *const RtasOperationInputs, *mut RtasOperationPrebuildInfo) =
            std::mem::transmute(rt.vtbl_slot(3));
        f(rt.0, inputs, &mut info);
    }
    Some(info)
}

fn execute_indirect_rtas(list: &ID3D12GraphicsCommandList, desc: &RtasOperationDesc) -> Result<(), i32> {
    // SAFETY: `list` is an open `ID3D12GraphicsCommandList`; slot 3 on `ID3D12CommandListRaytracing2`
    // is `ExecuteIndirectRTASOperations`.
    let rt = unsafe { ComPtr::query(list.as_raw(), &IID_ID3D12_COMMAND_LIST_RAYTRACING2) }?;
    unsafe {
        let f: unsafe extern "system" fn(*mut c_void, u32, *const RtasOperationDesc, u32) =
            std::mem::transmute(rt.vtbl_slot(3));
        f(rt.0, 1, desc, 0);
    }
    Ok(())
}

fn env_enabled(name: &str, default: bool) -> bool {
    match std::env::var(name) {
        Ok(v) => !matches!(v.trim(), "0" | "false" | "off" | "no" | "FALSE" | "OFF" | "NO"),
        Err(_) => default,
    }
}

pub(crate) fn is_supported(device: &ID3D12Device) -> bool {
    check_supported(device).1
}

pub(crate) fn env_flags() -> (bool, bool, bool) {
    if !env_enabled("LARP_RT_PREVIEW", true) {
        return (false, false, false);
    }
    let ptlas = env_enabled("LARP_RT_PTLAS", true);
    let ptlas_inc = ptlas && env_enabled("LARP_RT_PTLAS_INCREMENTAL", true);
    let clusters = env_enabled("LARP_RT_CLUSTERS", true);
    (ptlas, ptlas_inc, clusters)
}

pub(crate) fn ptlas_partitioning(count: u32) -> Option<(u32, u32, u32)> {
    // Only use Partitioned TLAS when there are at least 2 partitions; small
    // single-partition TLASes (e.g. 11–37 instances) are smaller and faster on
    // the standard TLAS path without the ~1 MB PTLAS scratch overhead.
    if count <= PTLAS_PER_PARTITION {
        return None;
    }
    let partitions = count.div_ceil(PTLAS_PER_PARTITION);
    let cap = partitions.checked_mul(PTLAS_PER_PARTITION)?;
    Some((cap, partitions, PTLAS_PER_PARTITION))
}

pub(crate) fn plan_ptlas(device: &ID3D12Device, flags: u32, count: u32) -> Option<PtlasPlan> {
    // PTLAS cannot produce compacted-size queries or traditional compact copies.
    if flags & 0x2 != 0 {
        return None;
    }
    let (cap, partitions, per_partition) = ptlas_partitioning(count)?;
    let pt = RtasPartitionedTlasInputsDesc {
        flags: map_ptlas_flags(flags),
        instance_count: cap,
        max_instance_per_partition_count: per_partition,
        partition_count: partitions,
        max_instance_in_global_partition_count: 0,
    };
    let inputs = RtasOperationInputs {
        op_type: D3D12_RTAS_OP_PARTITIONED_TLAS,
        _pad: 0,
        desc_ptr: (&raw const pt).cast(),
    };
    let info = get_prebuild_info(device, &inputs)?;
    if info.result_data_max_size_in_bytes == 0 {
        return None;
    }
    Some(PtlasPlan {
        flags,
        count,
        cap,
        partitions,
        per_partition,
        result_size: info.result_data_max_size_in_bytes,
        scratch_size: info.scratch_data_size_in_bytes,
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn record_ptlas(
    list: &ID3D12GraphicsCommandList,
    plan: PtlasPlan,
    source: u64,
    dest: u64,
    scratch: u64,
    op_count_gpu: u64,
    ops_gpu: u64,
) -> bool {
    if plan.cap == 0 || plan.partitions == 0 || dest == 0 || scratch == 0 || op_count_gpu == 0 || ops_gpu == 0 {
        return false;
    }
    let pt = RtasPartitionedTlasInputsDesc {
        flags: map_ptlas_flags(plan.flags),
        instance_count: plan.cap,
        max_instance_per_partition_count: plan.per_partition,
        partition_count: plan.partitions,
        max_instance_in_global_partition_count: 0,
    };
    let data = RtasPartitionedTlasOperationData {
        source_acceleration_structure_data: source,
        dest_acceleration_structure_data: dest,
        scratch_acceleration_structure_data: scratch,
        indirect_partitioned_tlas_op_count: op_count_gpu,
        indirect_partitioned_tlas_ops: ops_gpu,
    };
    let desc = RtasOperationDesc {
        inputs: RtasOperationInputs {
            op_type: D3D12_RTAS_OP_PARTITIONED_TLAS,
            _pad: 0,
            desc_ptr: (&raw const pt).cast(),
        },
        data_ptr: (&raw const data).cast(),
    };
    match execute_indirect_rtas(list, &desc) {
        Ok(()) => {
            let total = PTLAS_BUILDS.fetch_add(1, Ordering::Relaxed) + 1;
            if source != 0 {
                PTLAS_UPDATES.fetch_add(1, Ordering::Relaxed);
            }
            if total == 1 || total == 50 || total % 500 == 0 {
                tracing::info!(
                    builds = total,
                    updates = PTLAS_UPDATES.load(Ordering::Relaxed),
                    fallbacks = PTLAS_FALLBACKS.load(Ordering::Relaxed),
                    instances = plan.count,
                    cap = plan.cap,
                    partitions = plan.partitions,
                    "host ray tracing: Partitioned TLAS active"
                );
            }
            true
        }
        Err(hr) => {
            PTLAS_FALLBACKS.fetch_add(1, Ordering::Relaxed);
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| {
                tracing::warn!(
                    hresult = format_args!("{hr:#x}"),
                    "host ray tracing: PTLAS record failed; falling back to standard TLAS"
                );
            });
            false
        }
    }
}

pub(crate) fn note_ptlas_fallback() {
    PTLAS_FALLBACKS.fetch_add(1, Ordering::Relaxed);
}

pub(crate) fn note_clas_fallback() {
    CLAS_FALLBACKS.fetch_add(1, Ordering::Relaxed);
}

/// Checks whether a bottom-level AS's geometries are eligible for Clustered Geometry
/// (1 cluster per non-empty geometry, preserving exact `GeometryIndex()` and `PrimitiveIndex()`).
pub(crate) fn plan_cluster_blas(
    device: &ID3D12Device,
    flags: u32,
    geometries: &[D3D12_RAYTRACING_GEOMETRY_DESC],
    triangles_of: impl Fn(&D3D12_RAYTRACING_GEOMETRY_DESC) -> u32,
) -> Option<ClusterPlan> {
    // Cluster BLAS cannot be a standard update source or emit compacted sizes,
    // including when the input came from a rehydrated guest structure.
    if flags & (0x1 | 0x2 | 0x20) != 0 || geometries.is_empty() {
        return None;
    }
    let mut clusters = 0u32;
    let mut max_tris = 0u32;
    let mut total_tris = 0u32;
    let mut max_geom = 0u32;
    let mut can_pool = true;
    let mut can_direct = true;
    let mut direct_max_verts = 0u32;
    let mut direct_sum_verts = 0u32;

    for (idx, g) in geometries.iter().enumerate() {
        let t = triangles_of(g);
        if t == 0 {
            continue;
        }
        if t > MAX_DIRECT_CLUSTER_TRIANGLES {
            return None;
        }
        if t > MAX_POOL_CLUSTER_TRIANGLES {
            can_pool = false;
        }
        // SAFETY: triangle descriptions (`geometry`/`describe` only produce triangles).
        let tri = unsafe { g.Anonymous.Triangles };
        let direct_ok = tri.Transform3x4 == 0
            && tri.VertexFormat == DXGI_FORMAT_R32G32B32_FLOAT
            && tri.IndexFormat == DXGI_FORMAT_R16_UINT
            && tri.IndexBuffer != 0
            && tri.VertexBuffer.StartAddress != 0
            && tri.VertexCount > 0
            && tri.VertexCount <= MAX_DIRECT_CLUSTER_VERTICES
            && tri.VertexBuffer.StrideInBytes <= u64::from(u16::MAX);
        if direct_ok {
            direct_max_verts = direct_max_verts.max(tri.VertexCount);
            direct_sum_verts = direct_sum_verts.checked_add(tri.VertexCount)?;
        } else {
            can_direct = false;
        }
        if !can_pool && !can_direct {
            return None;
        }
        clusters = clusters.checked_add(1)?;
        max_tris = max_tris.max(t);
        total_tris = total_tris.checked_add(t)?;
        max_geom = idx as u32;
    }
    if clusters == 0 || max_geom > 0x00ff_ffff {
        return None;
    }
    let (source, max_verts, sum_verts) = if can_pool {
        (ClusterSource::PoolUint8, max_tris.checked_mul(3)?, total_tris.checked_mul(3)?)
    } else if can_direct {
        (ClusterSource::DirectUint16, direct_max_verts, direct_sum_verts)
    } else {
        return None;
    };
    let (result_size, scratch_size) = cblas_batch_sizes(device, flags, 1, clusters, clusters)?;
    Some(ClusterPlan {
        flags,
        source,
        clusters,
        max_tris,
        max_verts,
        total_tris,
        sum_verts,
        max_geom,
        result_size,
        scratch_size,
    })
}

fn make_clas_desc(
    flags: u32,
    source: ClusterSource,
    clusters: u32,
    max_tris: u32,
    max_verts: u32,
    total_tris: u32,
    sum_verts: u32,
    max_geom: u32,
) -> Option<RtasClusterTrianglesInputsDesc> {
    if clusters == 0
        || max_tris == 0
        || max_verts == 0
        || total_tris == 0
        || sum_verts == 0
        || max_tris > 256
        || max_verts > 256
        || max_geom > 0x00ff_ffff
    {
        return None;
    }
    Some(RtasClusterTrianglesInputsDesc {
        cluster_limits: RtasClusterLimits {
            max_arg_count: clusters,
            max_geometry_index_value: max_geom,
            max_unique_geometry_index_and_flags_count_per_cluster: 1,
            max_triangle_count_per_cluster: max_tris,
            max_unique_vertex_index_count_per_cluster: max_verts,
            max_total_triangle_count: total_tris,
            max_sum_of_unique_vertex_index_counts: sum_verts,
            max_opacity_micromap_indices_per_cluster: 0,
        },
        flags: map_cluster_flags(flags),
        mode: D3D12_RTAS_MODE_IMPLICIT_DESTINATIONS,
        vertex_format: D3D12_VERTEX_FORMAT_FLOAT32_3,
        index_format: match source {
            ClusterSource::PoolUint8 => D3D12_INDEX_FORMAT_UINT8,
            ClusterSource::DirectUint16 => D3D12_INDEX_FORMAT_UINT16,
        },
        geometry_index_and_flags_index_format: 0,
        opacity_micromap_index_format: 0,
        min_position_truncate_bit_count: 0,
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn clas_batch_sizes(
    device: &ID3D12Device,
    flags: u32,
    source: ClusterSource,
    clusters: u32,
    max_tris: u32,
    max_verts: u32,
    total_tris: u32,
    sum_verts: u32,
    max_geom: u32,
) -> Option<(u64, u64)> {
    let cluster = make_clas_desc(flags, source, clusters, max_tris, max_verts, total_tris, sum_verts, max_geom)?;
    let inputs = RtasOperationInputs {
        op_type: D3D12_RTAS_OP_BUILD_CLAS_FROM_TRIANGLES,
        _pad: 0,
        desc_ptr: (&raw const cluster).cast(),
    };
    let info = get_prebuild_info(device, &inputs)?;
    (info.result_data_max_size_in_bytes > 0).then_some((info.result_data_max_size_in_bytes, info.scratch_data_size_in_bytes))
}

pub(crate) fn cblas_batch_sizes(
    device: &ID3D12Device,
    flags: u32,
    blas_count: u32,
    total_clas: u32,
    max_clas_per_blas: u32,
) -> Option<(u64, u64)> {
    if blas_count == 0 || total_clas == 0 || max_clas_per_blas == 0 || max_clas_per_blas > total_clas {
        return None;
    }
    let clas = RtasClasInputsDesc {
        flags: map_cluster_flags(flags),
        max_arg_count: blas_count,
        mode: D3D12_RTAS_MODE_EXPLICIT_DESTINATIONS,
        max_total_clas_count: total_clas,
        max_clas_count_per_arg: max_clas_per_blas,
    };
    let inputs = RtasOperationInputs {
        op_type: D3D12_RTAS_OP_BUILD_BLAS_FROM_CLAS,
        _pad: 0,
        desc_ptr: (&raw const clas).cast(),
    };
    let info = get_prebuild_info(device, &inputs)?;
    (info.result_data_max_size_in_bytes > 0).then_some((info.result_data_max_size_in_bytes, info.scratch_data_size_in_bytes))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn record_clas_batch(
    list: &ID3D12GraphicsCommandList,
    flags: u32,
    source: ClusterSource,
    clusters: u32,
    max_tris: u32,
    max_verts: u32,
    total_tris: u32,
    sum_verts: u32,
    max_geom: u32,
    batch_result: u64,
    batch_scratch: u64,
    result_addrs: u64,
    args_gpu: u64,
    arg_count_gpu: u64,
) -> bool {
    if batch_result == 0 || batch_scratch == 0 || result_addrs == 0 || args_gpu == 0 || arg_count_gpu == 0 {
        return false;
    }
    let Some(cluster) = make_clas_desc(flags, source, clusters, max_tris, max_verts, total_tris, sum_verts, max_geom)
    else {
        return false;
    };
    let data = RtasBatchedOperationData {
        batch_result_data: batch_result,
        batch_scratch_data: batch_scratch,
        result_address_array: GpuVaAndStride { start_address: result_addrs, stride_in_bytes: 8 },
        indirect_argument_array: GpuVaAndStride {
            start_address: args_gpu,
            stride_in_bytes: size_of::<ClasTriArgs>() as u64,
        },
        indirect_argument_array_size: arg_count_gpu,
        ..Default::default()
    };
    let desc = RtasOperationDesc {
        inputs: RtasOperationInputs {
            op_type: D3D12_RTAS_OP_BUILD_CLAS_FROM_TRIANGLES,
            _pad: 0,
            desc_ptr: (&raw const cluster).cast(),
        },
        data_ptr: (&raw const data).cast(),
    };
    execute_indirect_rtas(list, &desc).is_ok()
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn record_cblas_batch(
    list: &ID3D12GraphicsCommandList,
    flags: u32,
    source: ClusterSource,
    blas_count: u32,
    total_clas: u32,
    max_clas_per_blas: u32,
    total_tris: u32,
    batch_scratch: u64,
    dest_addrs: u64,
    args_gpu: u64,
    arg_count_gpu: u64,
) -> bool {
    if blas_count == 0
        || total_clas == 0
        || max_clas_per_blas == 0
        || max_clas_per_blas > total_clas
        || batch_scratch == 0
        || dest_addrs == 0
        || args_gpu == 0
        || arg_count_gpu == 0
    {
        return false;
    }
    let clas = RtasClasInputsDesc {
        flags: map_cluster_flags(flags),
        max_arg_count: blas_count,
        mode: D3D12_RTAS_MODE_EXPLICIT_DESTINATIONS,
        max_total_clas_count: total_clas,
        max_clas_count_per_arg: max_clas_per_blas,
    };
    let data = RtasBatchedOperationData {
        batch_result_data: 0, // explicit destinations in result_address_array
        batch_scratch_data: batch_scratch,
        result_address_array: GpuVaAndStride { start_address: dest_addrs, stride_in_bytes: 8 },
        indirect_argument_array: GpuVaAndStride {
            start_address: args_gpu,
            stride_in_bytes: size_of::<CblasArgs>() as u64,
        },
        indirect_argument_array_size: arg_count_gpu,
        ..Default::default()
    };
    let desc = RtasOperationDesc {
        inputs: RtasOperationInputs {
            op_type: D3D12_RTAS_OP_BUILD_BLAS_FROM_CLAS,
            _pad: 0,
            desc_ptr: (&raw const clas).cast(),
        },
        data_ptr: (&raw const data).cast(),
    };
    if execute_indirect_rtas(list, &desc).is_ok() {
        let prev = CLAS_BLASES.fetch_add(u64::from(blas_count), Ordering::Relaxed);
        let now = prev + u64::from(blas_count);
        if source == ClusterSource::DirectUint16 {
            CLAS_DIRECT_BLASES.fetch_add(u64::from(blas_count), Ordering::Relaxed);
        }
        let clusters = CLAS_CLUSTERS.fetch_add(u64::from(total_clas), Ordering::Relaxed) + u64::from(total_clas);
        let tris = CLAS_TRIANGLES.fetch_add(u64::from(total_tris), Ordering::Relaxed) + u64::from(total_tris);
        if prev == 0 || (prev < 50 && now >= 50) || (prev / 500) != (now / 500) {
            tracing::info!(
                blases = now,
                direct_u16 = CLAS_DIRECT_BLASES.load(Ordering::Relaxed),
                clusters,
                triangles = tris,
                fallbacks = CLAS_FALLBACKS.load(Ordering::Relaxed),
                "host ray tracing: Clustered Geometry (CLAS + BLAS-from-CLAS) active"
            );
        }
        true
    } else {
        CLAS_FALLBACKS.fetch_add(u64::from(blas_count), Ordering::Relaxed);
        false
    }
}

/// Encodes `BaseGeometryIndexAndFlags` for `D3D12_RTAS_OPERATION_BUILD_CLAS_FROM_TRIANGLES_ARGS`.
pub(crate) fn geometry_index_and_flags(geom_idx: u32, desc: &D3D12_RAYTRACING_GEOMETRY_DESC) -> u32 {
    let mut v = geom_idx & 0x00ff_ffff;
    if desc.Flags.0 & D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE.0 != 0 {
        v |= 0x8000_0000;
    }
    if desc.Flags.0 & D3D12_RAYTRACING_GEOMETRY_FLAG_NO_DUPLICATE_ANYHIT_INVOCATION.0 != 0 {
        v |= 0x4000_0000;
    }
    v
}

#[cfg(feature = "diagnostics")]
pub(crate) fn report_counts() -> (u64, u64, u64, u64, u64, u64, u64) {
    (
        PTLAS_BUILDS.load(Ordering::Relaxed),
        PTLAS_UPDATES.load(Ordering::Relaxed),
        PTLAS_FALLBACKS.load(Ordering::Relaxed),
        CLAS_BLASES.load(Ordering::Relaxed),
        CLAS_CLUSTERS.load(Ordering::Relaxed),
        CLAS_TRIANGLES.load(Ordering::Relaxed),
        CLAS_FALLBACKS.load(Ordering::Relaxed),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plan(count: u32) -> PtlasPlan {
        let (cap, partitions, per_partition) = ptlas_partitioning(count).unwrap();
        PtlasPlan { flags: 4, count, cap, partitions, per_partition, result_size: 4096, scratch_size: 4096 }
    }

    #[test]
    fn ptlas_refreshes_bounds_after_in_place_blas_writes() {
        let previous = plan(300);
        assert!(previous.matches_previous(previous, 4096, 4096, 7, 7));
        assert!(!previous.matches_previous(previous, 4096, 4096, 7, 8));
    }

    #[test]
    fn ptlas_relocation_and_capacity_changes_require_a_full_build() {
        let previous = plan(300);
        assert!(!previous.matches_previous(previous, 4096, 8192, 7, 7));
        assert!(!plan(513).matches_previous(previous, 4096, 4096, 7, 7));
        assert!(plan(301).matches_previous(previous, 4096, 4096, 7, 7));
        assert!(plan(257).matches_previous(previous, 4096, 4096, 7, 7));
        let mut changed_flags = previous;
        changed_flags.flags = 8;
        assert!(!changed_flags.matches_previous(previous, 4096, 4096, 7, 7));
    }

    #[test]
    fn ptlas_partitioning_bounds() {
        assert_eq!(ptlas_partitioning(0), None);
        assert_eq!(ptlas_partitioning(256), None);
        assert_eq!(ptlas_partitioning(257), Some((512, 2, 256)));
        assert_eq!(ptlas_partitioning(512), Some((512, 2, 256)));
        assert_eq!(ptlas_partitioning(u32::MAX), None);
    }

}
