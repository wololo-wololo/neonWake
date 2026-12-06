// Convert resolved D3D12_RAYTRACING_INSTANCE_DESCs to PTLAS WRITE_INSTANCE
// arguments. Each partition receives a contiguous range of instance indices.
// The input is the output of the existing instance-address resolution pass.
cbuffer Constants : register(b0) {
    uint instance_count;
    uint instances_per_partition;
};
ByteAddressBuffer instances : register(t0);
RWByteAddressBuffer writes : register(u0);

[numthreads(64, 1, 1)]
void main(uint3 dispatch_id : SV_DispatchThreadID) {
    uint i = dispatch_id.x;
    if (i >= instance_count) return;
    uint src = i * 64;
    uint dst = i * 104;
    writes.Store4(dst, instances.Load4(src));
    writes.Store4(dst + 16, instances.Load4(src + 16));
    writes.Store4(dst + 32, instances.Load4(src + 32));
    uint4 packed = instances.Load4(src + 48);
    writes.Store(dst + 48, packed.x & 0x00ffffff);
    writes.Store(dst + 52, packed.x >> 24);
    writes.Store(dst + 56, packed.y & 0x00ffffff);
    writes.Store(dst + 60, packed.y >> 24);
    writes.Store2(dst + 64, packed.zw);
    writes.Store(dst + 72, i);
    writes.Store(dst + 76, i / instances_per_partition);
    // Explicit AABBs are disabled, but initialize the whole record.
    writes.Store4(dst + 80, uint4(0, 0, 0, 0));
    writes.Store2(dst + 96, uint2(0, 0));
}
