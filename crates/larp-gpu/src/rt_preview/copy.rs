//! Copies for the preview formats, which cannot use the traditional AS clone API.
//!
//! Contracts: https://microsoft.github.io/DirectX-Specs/d3d/Raytracing2.html
//! (`D3D12_RTAS_CLUSTER_MOVES_DESC` and `D3D12_RTAS_PARTITIONED_TLAS_OPERATION_DATA`).

use super::{
    D3D12_RTAS_MODE_EXPLICIT_DESTINATIONS, GpuVaAndStride, PtlasPlan, RtasBatchedOperationData,
    RtasOperationDesc, RtasOperationInputs, execute_indirect_rtas, get_prebuild_info, record_ptlas,
};
use crate::host::{Host, HostList};
use windows::Win32::Graphics::Direct3D12::{
    D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, ID3D12Resource,
};

const D3D12_RTAS_OP_MOVE_CLUSTER_OBJECTS: u32 = 0;
const D3D12_RTAS_MOVE_TYPE_CLUSTER_BLAS: u32 = 0;

/// Agility's `D3D12_RTAS_CLUSTER_MOVES_DESC`.
#[repr(C)]
struct ClusterMovesDesc {
    flags: u32,
    max_arg_count: u32,
    mode: u32,
    object_type: u32,
    max_bytes_moved: u64,
}
const _: () = {
    assert!(size_of::<ClusterMovesDesc>() == 24);
    assert!(std::mem::offset_of!(ClusterMovesDesc, max_bytes_moved) == 16);
};

/// A new scratch buffer, retained by the list and transitioned for RT operations.
/// The caller is recording `list`; nothing else has used the new buffer.
fn scratch(host: &Host, list: &HostList, size: u64) -> Option<(ID3D12Resource, u64)> {
    let buffer = host.uav_buffer(crate::hostmem::Pool::RayTracing, size.max(256))?;
    list.keep(&buffer);
    // SAFETY: this live buffer was just created in COMMON; the recording list retains it
    // through execution. D3D12 buffer GPU addresses satisfy the required 256-byte alignment.
    let gpu = unsafe {
        list.list.ResourceBarrier(&[crate::host::transition(
            &buffer,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )]);
        buffer.GetGPUVirtualAddress()
    };
    Some((buffer, gpu))
}

/// Records a Cluster BLAS copy using `MOVE_CLUSTER_OBJECTS`.
/// Returns false when no copy was recorded; traditional clone is not a valid fallback.
///
/// # Safety
/// `list` must be open on `host.device`. `source` must name a valid Cluster BLAS made
/// without OMMs, of at most `size` bytes, and `dest` must name at least `size` writable
/// bytes. Both addresses must be 256-byte aligned and in AS resource state. The caller
/// must order prior accesses before this copy, order subsequent accesses after it, and
/// retain the source, destination and referenced CLAS until the list finishes. If tiled
/// source/destination physical memory overlaps, it must overlap at the same virtual
/// addresses as required by the cluster-move contract.
pub(crate) unsafe fn record_cluster_copy(
    host: &Host,
    list: &HostList,
    source: u64,
    dest: u64,
    size: u64,
) -> bool {
    let moves = ClusterMovesDesc {
        flags: 0,
        max_arg_count: 1,
        mode: D3D12_RTAS_MODE_EXPLICIT_DESTINATIONS,
        object_type: D3D12_RTAS_MOVE_TYPE_CLUSTER_BLAS,
        max_bytes_moved: size,
    };
    let inputs = RtasOperationInputs {
        op_type: D3D12_RTAS_OP_MOVE_CLUSTER_OBJECTS,
        _pad: 0,
        desc_ptr: (&raw const moves).cast(),
    };
    let Some(info) = get_prebuild_info(&host.device, &inputs) else {
        return false;
    };
    // MOVE reports only scratch requirements; a zero result size is expected here.
    let Some((_scratch, scratch_gpu)) = scratch(host, list, info.scratch_data_size_in_bytes) else {
        return false;
    };
    let Some((args_gpu, args_data)) = list.scratch(24) else {
        return false;
    };
    // The first qword is MOVE_CLUSTER_OBJECTS_ARGS, the second is ResultAddressArray,
    // and the low DWORD of the third is IndirectArgumentArraySize.
    let args = [source, dest, 1u64];
    // SAFETY: `scratch(24)` lends 24 distinct writable upload bytes held through list
    // execution. `args` is a fully initialized, padding-free 24-byte array on the stack.
    unsafe { std::ptr::copy_nonoverlapping(args.as_ptr().cast::<u8>(), args_data, 24) };
    let data = RtasBatchedOperationData {
        batch_scratch_data: scratch_gpu,
        result_address_array: GpuVaAndStride {
            start_address: args_gpu + 8,
            stride_in_bytes: 8,
        },
        indirect_argument_array: GpuVaAndStride {
            start_address: args_gpu,
            stride_in_bytes: 8,
        },
        indirect_argument_array_size: args_gpu + 16,
        // ResultSizeArray is optional. No consumer needs it for a same-size copy.
        ..Default::default()
    };
    let desc = RtasOperationDesc {
        inputs,
        data_ptr: (&raw const data).cast(),
    };
    // The CPU descriptions live through the synchronous recording call; the scratch
    // and indirect arguments are retained by the list. Source/destination are the
    // caller's responsibility as described above.
    execute_indirect_rtas(&list.list, &desc).is_ok()
}

/// Copies a PTLAS using its existing layout and an empty set of instance operations.
/// Returns false when no copy was recorded; traditional clone is not a valid fallback.
///
/// # Safety
/// `list` must be open on `host.device`. `source` must name a valid PTLAS built with
/// `plan`; `dest` must name at least `plan.result_size` writable bytes. Both addresses
/// must be 256-byte aligned, in AS resource state, and either equal or nonoverlapping.
/// The caller must order prior/subsequent accesses around this copy and retain both
/// allocations and their referenced BLAS/CLAS until the list finishes.
pub(crate) unsafe fn record_ptlas_copy(
    host: &Host,
    list: &HostList,
    plan: PtlasPlan,
    source: u64,
    dest: u64,
) -> bool {
    let Some((_scratch, scratch_gpu)) = scratch(host, list, plan.scratch_size) else {
        return false;
    };
    // Give the zero-count operation array a valid aligned address as well: no driver
    // needs to accept a null pointer to an empty array.
    let Some((ops_gpu, ops_data)) = list.scratch(32) else {
        return false;
    };
    // SAFETY: `scratch(32)` provides 32 writable upload bytes retained through execution.
    // Zeroing the entire allocation initializes an empty op and the count at byte 24.
    unsafe { std::ptr::write_bytes(ops_data, 0, 32) };
    record_ptlas(
        &list.list,
        plan,
        source,
        dest,
        scratch_gpu,
        ops_gpu + 24,
        ops_gpu,
    )
}
