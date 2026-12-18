// Metal Shading Language source, compiled at runtime (device.makeLibrary(source:)) so the same file builds for macOS and visionOS.
// Pipeline per frame: project (cull + EWA covariance + SH) -> bitonic depth sort -> write indirect args -> instanced alpha-blended quads.
let splatShaderSource = #"""
#include <metal_stdlib>
using namespace metal;

struct Params {
    float4x4 view;     // world -> camera (OpenCV axes: x right, y down, z forward), column-major
    float4 intr;       // fx fy cx cy
    float4 vp;         // width height scaleBoost near
    uint4  cnt;        // activeCount padCount shDeg writeKeys
    float4 camPos;     // xyz = camera position (world), w = cull guard band (px)
};

constant float SH_C1 = 0.4886025119029199f;

kernel void project_splats(device const half*  frame [[buffer(0)]],
                           device const float* rgb   [[buffer(1)]],
                           device const float* opa   [[buffer(2)]],
                           device const float* shr   [[buffer(3)]],   // N*9 floats (deg-1 SH rest) or dummy
                           device float4* pA [[buffer(4)]],
                           device float4* pB [[buffer(5)]],
                           device float4* pC [[buffer(6)]],
                           device uint2*  kv [[buffer(7)]],
                           device atomic_uint* vis [[buffer(8)]],
                           constant Params& P [[buffer(9)]],
                           constant uint& N [[buffer(10)]],
                           uint i [[thread_position_in_grid]])
{
    if (i >= P.cnt.y) return;
    bool writeKeys = P.cnt.w != 0;
    bool ok = false;
    float4 a = float4(0), b = float4(0), c = float4(0);
    float z = 0;
    if (i < P.cnt.x) {
        device const half* mp = frame + i * 3;
        device const half* sp = frame + N * 3 + i * 3;
        device const half* qp = frame + N * 6 + i * 4;
        float3 m = float3(float(mp[0]), float(mp[1]), float(mp[2]));
        float3 s = float3(float(sp[0]), float(sp[1]), float(sp[2])) * P.vp.z;
        float4 q = float4(float(qp[0]), float(qp[1]), float(qp[2]), float(qp[3]));   // w x y z
        q = q * rsqrt(max(dot(q, q), 1e-12f));
        float w = q.x, x = q.y, y = q.z, zq = q.w;
        // rotation columns (matches gsplat_torch.quat_to_rotmat)
        float3 c0 = float3(1 - 2 * (y * y + zq * zq), 2 * (x * y + w * zq), 2 * (x * zq - w * y));
        float3 c1 = float3(2 * (x * y - w * zq), 1 - 2 * (x * x + zq * zq), 2 * (y * zq + w * x));
        float3 c2 = float3(2 * (x * zq + w * y), 2 * (y * zq - w * x), 1 - 2 * (x * x + y * y));
        float3x3 M = float3x3(c0 * s.x, c1 * s.y, c2 * s.z);
        float3x3 cov3 = M * transpose(M);
        float3x3 Rv = float3x3(P.view.columns[0].xyz, P.view.columns[1].xyz, P.view.columns[2].xyz);
        float3 t = P.view.columns[3].xyz;
        float3 pc = Rv * m + t;
        z = pc.z;
        float fx = P.intr.x, fy = P.intr.y, cx = P.intr.z, cy = P.intr.w;
        float W = P.vp.x, H = P.vp.y;
        float zc = max(z, P.vp.w);
        float limx = 1.3f * W / (2 * fx), limy = 1.3f * H / (2 * fy);
        float xc = clamp(pc.x / zc, -limx, limx) * zc, yc = clamp(pc.y / zc, -limy, limy) * zc;
        float2 m2 = float2(fx * pc.x / zc + cx, fy * pc.y / zc + cy);
        float3 j0 = float3(fx / zc, 0, -fx * xc / (zc * zc));
        float3 j1 = float3(0, fy / zc, -fy * yc / (zc * zc));
        float3 T0 = float3(dot(j0, Rv.columns[0]), dot(j0, Rv.columns[1]), dot(j0, Rv.columns[2]));
        float3 T1 = float3(dot(j1, Rv.columns[0]), dot(j1, Rv.columns[1]), dot(j1, Rv.columns[2]));
        float ca = dot(T0, cov3 * T0) + 0.3f, cb = dot(T0, cov3 * T1), cc = dot(T1, cov3 * T1) + 0.3f;
        float det = max(ca * cc - cb * cb, 1e-8f);
        float3 conic = float3(cc / det, -cb / det, ca / det);
        float mid = 0.5f * (ca + cc);
        float lam = mid + sqrt(max(mid * mid - det, 0.1f));
        float radius = min(3.0f * sqrt(lam), 1024.0f);
        float g = P.camPos.w;
        ok = (z > P.vp.w) && (opa[i] > 0.0f) &&
             (m2.x + radius > -g) && (m2.x - radius < W + g) && (m2.y + radius > -g) && (m2.y - radius < H + g);
        // colour: DC (+ optional degree-1 SH)
        float3 col = float3(rgb[i * 3], rgb[i * 3 + 1], rgb[i * 3 + 2]);
        if (P.cnt.z >= 1) {
            float3 d = normalize(m - P.camPos.xyz);
            device const float* r = shr + i * 9;   // layout [coef][channel]: 3 coefs x rgb
            col += -SH_C1 * d.y * float3(r[0], r[1], r[2]) + SH_C1 * d.z * float3(r[3], r[4], r[5]) - SH_C1 * d.x * float3(r[6], r[7], r[8]);
        }
        col = max(col, 0.0f);
        a = float4(m2, conic.xy);
        b = float4(conic.z, opa[i], ok ? radius : 0.0f, z);
        c = float4(col, 0);
    }
    pA[i] = a; pB[i] = b; pC[i] = c;
    if (writeKeys) {
        // ascending sort on ~bits(depth): far splats first (back-to-front); culled/padding last
        kv[i] = uint2(ok ? ~as_type<uint>(z) : 0xFFFFFFFFu, i);
        if (ok) atomic_fetch_add_explicit(vis, 1u, memory_order_relaxed);
    }
}

inline void cswap(threadgroup uint2* s, uint a, uint b, bool asc) {
    uint2 x = s[a], y = s[b];
    if ((x.x > y.x) == asc) { s[a] = y; s[b] = x; }
}

kernel void bitonic_local_sort(device uint2* kv [[buffer(0)]], uint tid [[thread_position_in_threadgroup]], uint gid [[thread_position_in_grid]])
{
    threadgroup uint2 sh[1024];
    sh[tid] = kv[gid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = 2; k <= 1024; k <<= 1) {
        for (uint j = k >> 1; j > 0; j >>= 1) {
            uint ixj = tid ^ j;
            if (ixj > tid) cswap(sh, tid, ixj, (gid & k) == 0);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    kv[gid] = sh[tid];
}

kernel void bitonic_global(device uint2* kv [[buffer(0)]], constant uint2& kj [[buffer(1)]], uint i [[thread_position_in_grid]])
{
    uint k = kj.x, j = kj.y;
    uint ixj = i ^ j;
    if (ixj > i) {
        bool asc = (i & k) == 0;
        uint2 a = kv[i], b = kv[ixj];
        if ((a.x > b.x) == asc) { kv[i] = b; kv[ixj] = a; }
    }
}

kernel void bitonic_local_merge(device uint2* kv [[buffer(0)]], constant uint& k [[buffer(1)]], uint tid [[thread_position_in_threadgroup]], uint gid [[thread_position_in_grid]])
{
    threadgroup uint2 sh[1024];
    sh[tid] = kv[gid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = 512; j > 0; j >>= 1) {
        uint ixj = tid ^ j;
        if (ixj > tid) cswap(sh, tid, ixj, (gid & k) == 0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    kv[gid] = sh[tid];
}

kernel void write_args(device const uint* vis [[buffer(0)]], device uint* args [[buffer(1)]], uint t [[thread_position_in_grid]])
{
    if (t == 0) { args[0] = 4; args[1] = vis[0]; args[2] = 0; args[3] = 0; }
}

struct VOut {
    float4 pos [[position]];
    float4 a [[flat]];
    float4 b [[flat]];
    float3 col [[flat]];
};

vertex VOut splat_vertex(uint vid [[vertex_id]], uint iid [[instance_id]],
                         device const uint2* kv [[buffer(0)]], device const float4* pA [[buffer(1)]],
                         device const float4* pB [[buffer(2)]], device const float4* pC [[buffer(3)]],
                         constant float2& size [[buffer(4)]])
{
    uint idx = kv[iid].y;
    float4 a = pA[idx], b = pB[idx];
    float2 corner = float2((vid & 1) ? 1.0f : -1.0f, (vid & 2) ? 1.0f : -1.0f);
    float2 px = a.xy + corner * b.z;
    VOut o;
    o.pos = float4(px.x / size.x * 2.0f - 1.0f, 1.0f - px.y / size.y * 2.0f, 0.5f, 1.0f);
    o.a = a; o.b = b; o.col = pC[idx].xyz;
    return o;
}

fragment float4 splat_fragment(VOut in [[stage_in]])
{
    float2 d = in.pos.xy - in.a.xy;                       // pixel centre minus splat centre
    float3 c = float3(in.a.zw, in.b.x);
    float power = -0.5f * (c.x * d.x * d.x + c.z * d.y * d.y) - c.y * d.x * d.y;
    if (power > 0.0f) discard_fragment();
    float alpha = min(0.99f, in.b.y * exp(power));
    if (alpha < 1.0f / 255.0f) discard_fragment();
    return float4(in.col * alpha, alpha);                  // premultiplied
}
"""#
