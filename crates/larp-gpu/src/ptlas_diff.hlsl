// GPU dirty-diff pass for incremental Partitioned TLAS updates.
// Compares current vs previous resolved 64-byte D3D12_RAYTRACING_INSTANCE_DESCs
// and emits 104-byte WRITE_INSTANCE records ONLY for instances that changed,
// were added, or were removed at the tail.
cbuffer Constants : register(b0) {
    uint curr_count;
    uint prev_count;
    uint instances_per_partition;
    uint unused;
};
ByteAddressBuffer curr_instances : register(t0);
ByteAddressBuffer prev_instances : register(t1);
RWByteAddressBuffer writes : register(u0);
// 32-byte D3D12_RTAS_PARTITIONED_TLAS_OPERATION (+ op_count at +24);
// ArgCount sits at byte offset 4 and is atomically incremented per dirty instance.
RWByteAddressBuffer op_buf : register(u1);

[numthreads(64, 1, 1)]
void main(uint3 dispatch_id : SV_DispatchThreadID) {
    uint i = dispatch_id.x;
    uint total = max(curr_count, prev_count);
    if (i >= total) return;

    uint src = i * 64;
    if (i < curr_count) {
        uint4 c0 = curr_instances.Load4(src);
        uint4 c1 = curr_instances.Load4(src + 16);
        uint4 c2 = curr_instances.Load4(src + 32);
        uint4 c3 = curr_instances.Load4(src + 48);
        if (i < prev_count) {
            uint4 p0 = prev_instances.Load4(src);
            uint4 p1 = prev_instances.Load4(src + 16);
            uint4 p2 = prev_instances.Load4(src + 32);
            uint4 p3 = prev_instances.Load4(src + 48);
            if (all(c0 == p0) && all(c1 == p1) && all(c2 == p2) && all(c3 == p3)) {
                return;
            }
        }
        uint slot;
        op_buf.InterlockedAdd(4, 1, slot);
        uint dst = slot * 104;
        writes.Store4(dst, c0);
        writes.Store4(dst + 16, c1);
        writes.Store4(dst + 32, c2);
        writes.Store(dst + 48, c3.x & 0x00ffffff);
        writes.Store(dst + 52, c3.x >> 24);
        writes.Store(dst + 56, c3.y & 0x00ffffff);
        writes.Store(dst + 60, c3.y >> 24);
        writes.Store2(dst + 64, c3.zw);
        writes.Store(dst + 72, i);
        writes.Store(dst + 76, i / instances_per_partition);
        writes.Store4(dst + 80, uint4(0, 0, 0, 0));
        writes.Store2(dst + 96, uint2(0, 0));
    } else {
        // Instance removed at tail (curr_count <= i < prev_count): clear slot.
        uint slot;
        op_buf.InterlockedAdd(4, 1, slot);
        uint dst = slot * 104;
        writes.Store4(dst, uint4(0, 0, 0, 0));
        writes.Store4(dst + 16, uint4(0, 0, 0, 0));
        writes.Store4(dst + 32, uint4(0, 0, 0, 0));
        writes.Store4(dst + 48, uint4(0, 0, 0, 0));
        writes.Store2(dst + 64, uint2(0, 0));
        writes.Store(dst + 72, i);
        writes.Store(dst + 76, i / instances_per_partition);
        writes.Store4(dst + 80, uint4(0, 0, 0, 0));
        writes.Store2(dst + 96, uint2(0, 0));
    }
}
