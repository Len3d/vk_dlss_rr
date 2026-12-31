// Real-time path tracer (ray queries; compiled to SPIR-V for Vulkan) producing DLSS Ray Reconstruction guide buffers.
// Scenes: textured PBR materials (base / metal-rough / normal / emissive maps), alpha-tested geometry, emissive-triangle
// lights and an importance-sampled HDRI, combined with multiple importance sampling. Texture LOD from ray cones.

[[vk::binding(0, 0)]] cbuffer Params : register(b0)
{
    row_major float4x4 viewProj;
    row_major float4x4 prevViewProj;
    float3 camPos;    float tanHalfFov;
    float3 camRight;  float aspect;
    float3 camUp;     uint frame;
    float3 camFwd;    float exposure;
    float2 jitter;    uint renderW;   uint renderH;
    uint   dispW;     uint dispH;     uint maxBounces; uint tonemapSrc; // 0 = raw color, 1 = dlss output
    uint spp; uint ditherOn; float clampMax; uint nOpaque;              // triangles >= nOpaque are alpha-tested (BLAS geometry 1)
    uint numLights; uint envW; uint envH; uint envOn;
    float envCos; float envSin; float envScale; float preExposure;
    float pEnv; float pixelSpread; float texBias; uint skyFallback;     // pEnv: NEE probability of sampling the HDRI instead of a light triangle
    uint maskOn; uint nDynStart; uint dynV0; uint padM;                 // maskOn: adaptive reference sampling, skip pixels with gActive == 0
                                                                        // triangles >= nDynStart are animated (TLAS instance 1), their vertices start at dynV0
};

#if defined(USE_SW_BVH)
// Binding 1 is a dummy storage buffer in the compute-only path. The actual
// software acceleration structure is the flat BVH at bindings 22/23.
[[vk::binding(1, 0)]] ByteAddressBuffer gAccelUnused : register(t0);
#else
[[vk::binding(1, 0)]] RaytracingAccelerationStructure gScene : register(t0);
#endif
[[vk::binding(2, 0)]] ByteAddressBuffer gVerts   : register(t1); // pos.xyz, normal.xyz, uv (32 bytes)
[[vk::binding(3, 0)]] ByteAddressBuffer gIdx     : register(t2);
[[vk::binding(4, 0)]] ByteAddressBuffer gTriInfo : register(t3); // (material, light-selection pdf per unit area) per triangle
[[vk::binding(5, 0)]] ByteAddressBuffer gMats    : register(t4); // 128 bytes per material (see Material)
[[vk::binding(6, 0)]] Texture2D<float4> gColorIn : register(t5);
[[vk::binding(7, 0)]] Texture2D<float4> gDlssOut : register(t6);

[[vk::binding(8, 0)]]  [[vk::image_format("rgba16f")]] RWTexture2D<float4> oColor    : register(u0);
[[vk::binding(9, 0)]]  [[vk::image_format("rgba8")]]   RWTexture2D<float4> oDiffuse  : register(u1);
[[vk::binding(10, 0)]] [[vk::image_format("rgba8")]]   RWTexture2D<float4> oSpecular : register(u2);
[[vk::binding(11, 0)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> oNormRgh  : register(u3);
[[vk::binding(12, 0)]] [[vk::image_format("r32f")]]    RWTexture2D<float>  oDepth    : register(u4);
[[vk::binding(13, 0)]] [[vk::image_format("rg16f")]]   RWTexture2D<float2> oMotion   : register(u5);
[[vk::binding(14, 0)]] [[vk::image_format("rgba8")]]   RWTexture2D<float4> oLdr      : register(u6);
[[vk::binding(15, 0)]] [[vk::image_format("r32f")]]    RWTexture2D<float>  oExpZ     : register(u7); // linear depth the same surface point had in the previous frame (history validation)

[[vk::binding(16, 0)]] ByteAddressBuffer gLights;  // (triangle, cdf) per emissive triangle
[[vk::binding(17, 0)]] ByteAddressBuffer gEnvDist; // row conditional CDFs [h*w] | marginal CDF [h] | texel pmf [h*w]
[[vk::binding(18, 0)]] Texture2D<float4> gEnvTex;
[[vk::binding(19, 0)]] SamplerState gSamp;
[[vk::binding(20, 0)]] Texture2D<float4> gTex[];
[[vk::binding(21, 0)]] ByteAddressBuffer gActive; // one uint per render pixel (adaptive reference sampling)
[[vk::binding(22, 0)]] ByteAddressBuffer gBvhNodes; // 32-byte ComputeBvhNode records (compute fallback)
[[vk::binding(23, 0)]] ByteAddressBuffer gBvhTris;  // triangle-index permutation for BVH leaves (compute fallback)
[[vk::binding(24, 0)]] ByteAddressBuffer gPrevPos; // previous-frame world position (float3) per animated vertex (index - dynV0)

static const float PI = 3.14159265359;

struct Material { float3 base; float metal; float3 emission; float rough; float checker; int texBase, texMR, texNrm, texEmis; uint alphaMode; float alphaCutoff; float normalScale;
                  float transmission, ior, coat, coatRough; float3 sigma; uint flags;
                  float4 uvM; float2 uvOff; uint video; float videoT; };
static const uint MAT_STRIDE = 128;
static const uint MAT_UVXFORM = 2, MAT_VIDEO_EMIS = 4, MAT_VIDEO_BASE = 8;
static const float PASS_ALPHA = 0.12;  // glass up to this GGX alpha casts transparent shadows (and is transparent for light MIS)
static const float PSR_ALPHA = 0.012;  // glass up to this alpha is replaced in the guide buffers by the surface seen through it

Material LoadMat(uint id)
{
    uint o = id * MAT_STRIDE;
    float4 a = asfloat(gMats.Load4(o)), b = asfloat(gMats.Load4(o + 16));
    uint4 c = gMats.Load4(o + 32), d = gMats.Load4(o + 48);
    float4 e = asfloat(gMats.Load4(o + 64)); uint4 f = gMats.Load4(o + 80);
    Material m;
    m.base = a.xyz; m.metal = a.w; m.emission = b.xyz; m.rough = b.w; m.checker = asfloat(c.x);
    m.texBase = int(c.y); m.texMR = int(c.z); m.texNrm = int(c.w); m.texEmis = int(d.x);
    m.alphaMode = d.y; m.alphaCutoff = asfloat(d.z); m.normalScale = asfloat(d.w);
    m.transmission = e.x; m.ior = e.y; m.coat = e.z; m.coatRough = e.w; m.sigma = asfloat(f.xyz); m.flags = f.w;
    m.uvM = asfloat(gMats.Load4(o + 96)); uint4 g = gMats.Load4(o + 112);
    m.uvOff = asfloat(g.xy); m.video = g.z; m.videoT = asfloat(g.w);
    return m;
}
float2 MatUV(Material m, float2 uv) { return (m.flags & MAT_UVXFORM) ? float2(dot(m.uvM.xy, uv), dot(m.uvM.zw, uv)) + m.uvOff : uv; }

// ---------------- RNG ----------------
uint PcgHash(uint v)
{
    uint s = v * 747796405u + 2891336453u;
    uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}
struct Rng { uint s; };
float Next(inout Rng r)
{
    r.s = PcgHash(r.s);
    return float(r.s >> 8) * (1.0 / 16777216.0);
}

// ---------------- helpers ----------------
void Basis(float3 n, out float3 t, out float3 b)
{
    float s = n.z >= 0 ? 1.0 : -1.0;
    float a = -1.0 / (s + n.z);
    float k = n.x * n.y * a;
    t = float3(1 + s * n.x * n.x * a, s * k, -s * n.x);
    b = float3(k, s + n.y * n.y * a, -n.y);
}

float3 SkyColor(float3 d)
{
    float t = saturate(d.y * 0.5 + 0.5);
    return lerp(float3(0.05, 0.05, 0.07), float3(0.15, 0.25, 0.5), t);
}

float D_GGX(float NoH, float a)
{
    float a2 = a * a;
    float d = NoH * NoH * (a2 - 1) + 1;
    return a2 / (PI * d * d);
}
float G1(float n, float a)
{
    float a2 = a * a;
    return 2 * n / (n + sqrt(a2 + (1 - a2) * n * n));
}
float3 Fresnel(float3 f0, float vh)
{
    return f0 + (1 - f0) * pow(1 - vh, 5);
}
float SchlickF(float f0, float c) { return f0 + (1 - f0) * pow(1 - saturate(c), 5); }
// unpolarised dielectric reflectance; eta = n_transmitted / n_incident
float FrDielectric(float cosI, float eta)
{
    cosI = saturate(cosI);
    float s2 = (1 - cosI * cosI) / (eta * eta);
    if (s2 >= 1) return 1;
    float cosT = sqrt(1 - s2);
    float rs = (cosI - eta * cosT) / (cosI + eta * cosT), rp = (eta * cosI - cosT) / (eta * cosI + cosT);
    return 0.5 * (rs * rs + rp * rp);
}
// reflectance of a thin slab (both interfaces, multiple internal reflections, no absorption)
float FrThin(float cosI, float ior) { float r = FrDielectric(cosI, ior); return 2 * r / (1 + r); }

// Karis' analytic environment BRDF approximation (specular albedo guide for DLSS-RR).
float3 EnvBRDFApprox(float3 f0, float rough, float NoV)
{
    const float4 c0 = float4(-1, -0.0275, -0.572, 0.022);
    const float4 c1 = float4(1, 0.0425, 1.04, -0.04);
    float4 r = rough * c0 + c1;
    float a004 = min(r.x * r.x, exp2(-9.28 * NoV)) * r.x + r.y;
    float2 AB = float2(-1.04, 1.04) * a004 + r.zw;
    return f0 * AB.x + AB.y;
}

// ---------------- geometry ----------------
struct Tri { float3 p0, p1, p2, n0, n1, n2; float2 t0, t1, t2; };
Tri LoadTri(uint prim)
{
    uint3 idx = gIdx.Load3(prim * 12);
    Tri t;
    float4 a = asfloat(gVerts.Load4(idx.x * 32)), b = asfloat(gVerts.Load4(idx.x * 32 + 16));
    t.p0 = a.xyz; t.n0 = float3(a.w, b.xy); t.t0 = b.zw;
    a = asfloat(gVerts.Load4(idx.y * 32)); b = asfloat(gVerts.Load4(idx.y * 32 + 16));
    t.p1 = a.xyz; t.n1 = float3(a.w, b.xy); t.t1 = b.zw;
    a = asfloat(gVerts.Load4(idx.z * 32)); b = asfloat(gVerts.Load4(idx.z * 32 + 16));
    t.p2 = a.xyz; t.n2 = float3(a.w, b.xy); t.t2 = b.zw;
    return t;
}

float4 SampleTexL(int ti, float2 uv, float lod)
{
    return gTex[NonUniformResourceIndex(ti)].SampleLevel(gSamp, uv, max(lod, 0.0));
}
// lodNoRes: ray-cone LOD without the texture-resolution term
float4 SampleTex(int ti, float2 uv, float lodNoRes)
{
    uint w, h, levels; gTex[NonUniformResourceIndex(ti)].GetDimensions(0, w, h, levels);
    return SampleTexL(ti, uv, lodNoRes + 0.5 * log2(float(w * h)));
}

// Procedural "video" textures (animated material patterns, anim.h): rgb in [0, 1] at uv and time t. fw: uv footprint of a pixel;
// patterns fade to their mean when minified (no mips).
float3 VideoPattern(uint id, float2 uv, float t, float fw)
{
    float3 c = 0, avg = 0.5; float freq = 8;
    if (id == 1) { float2 q = floor((uv + float2(t * 0.25, t * 0.1)) * 8); c = ((int(q.x) + int(q.y)) & 1) ? float3(0.9, 0.9, 0.9) : float3(0.08, 0.08, 0.08); avg = 0.49; }
    else if (id == 2) { float s = frac(uv.x * 6 + uv.y * 2 + t * 0.6); c = s < 0.5 ? float3(1, 0.35, 0.1) : float3(0.1, 0.45, 1); avg = float3(0.55, 0.4, 0.55); freq = 7; }
    else if (id == 3)
    {
        float2 cell = floor(uv * 6), g = frac(uv * 6) - 0.5; float r = 0.28 + 0.14 * sin(t * 3 + dot(cell, float2(1.7, 2.3)));
        c = length(g) < r ? float3(1, 0.85, 0.35) : float3(0.04, 0.05, 0.14); avg = float3(0.3, 0.27, 0.2); freq = 12;
    }
    else if (id == 4)
    {
        float2 p = frac(uv); float v = 0;
        [unroll] for (int k = 0; k < 3; ++k) { float2 cc = 0.5 + 0.33 * float2(sin(t * (0.7 + 0.3 * k) + k * 2.1), cos(t * (0.9 + 0.2 * k) + k * 1.3)); float2 dd = p - cc; v += 0.012 / (dot(dd, dd) + 0.01); }
        c = saturate(v * float3(0.35, 0.6, 1.0)); avg = float3(0.3, 0.45, 0.6); freq = 2;
    }
    else if (id == 5) { float v = sin(uv.x * 9 + t) + sin(uv.y * 8 + t * 1.3) + sin((uv.x + uv.y) * 6 + t * 0.7); c = 0.5 + 0.5 * cos(v + float3(0, 2.1, 4.2)); freq = 3; }
    else if (id == 6)
    {
        uint sh = PcgHash(uint(floor(t / 1.5)) * 747796405u + 1u); float2 q = floor(frac(uv) * float2(2 + sh % 5, 2 + (sh >> 4) % 4));
        uint cl = PcgHash(sh ^ uint(q.x * 7 + q.y * 13)); c = float3(cl & 255, (cl >> 8) & 255, (cl >> 16) & 255) / 255.0; freq = 6;
    }
    else if (id == 7)
    {
        float row = floor(frac(uv.y) * 5); uint hs = PcgHash(uint(floor(uv.x * 12 + t * (1 + row) * 2) + 4096) + uint(row) * 1000u);
        c = (hs & 1) ? float3(0.95, 0.85, 0.2) : float3(0.04, 0.04, 0.04); avg = float3(0.5, 0.45, 0.12); freq = 24;
    }
    else return 1;
    return lerp(c, avg, saturate(fw * freq * 2 - 0.5));
}

// alpha test for candidates on the non-opaque geometry (alpha-masked, constant-coverage or transmissive materials).
// Coverage materials (alphaMode 3) are kept with probability alphaCutoff, decided by a per-ray seed hashed with the primitive.
bool AlphaPass(uint prim, float2 bc, uint seed)
{
    uint mid = (gTriInfo.Load(prim * 8) & 0x7fffffffu);
    uint4 c = gMats.Load4(mid * MAT_STRIDE + 32), d = gMats.Load4(mid * MAT_STRIDE + 48);
    if (d.y == 3) return (PcgHash(seed ^ (prim * 0x9E3779B9u)) >> 8) * (1.0 / 16777216.0) < asfloat(d.z);
    int texBase = int(c.y);
    if (texBase < 0 || d.y != 1) return true;
    uint3 idx = gIdx.Load3(prim * 12);
    float2 t0 = asfloat(gVerts.Load2(idx.x * 32 + 24)), t1 = asfloat(gVerts.Load2(idx.y * 32 + 24)), t2 = asfloat(gVerts.Load2(idx.z * 32 + 24));
    float2 uv = t0 * (1 - bc.x - bc.y) + t1 * bc.x + t2 * bc.y;
    return SampleTexL(texBase, uv, 0).a >= asfloat(d.z);
}

struct Hit { bool hit; float t; uint prim; float2 bc; };

#if defined(USE_SW_BVH)
struct SwBvhNode { float3 bmin; float3 bmax; uint child; uint primCount; };

SwBvhNode SwLoadNode(uint index)
{
    const uint off = index * 32;
    const float4 a = asfloat(gBvhNodes.Load4(off));
    const float4 b = asfloat(gBvhNodes.Load4(off + 16));
    SwBvhNode n;
    n.bmin = a.xyz;
    n.bmax = float3(a.w, b.x, b.y);
    n.child = asuint(b.z);
    n.primCount = asuint(b.w);
    return n;
}

// Watertight ray/triangle intersection (JCGT 2013), matching the traversal in
// Open Shading Language's testrender/bvh.cpp. Returned u/v are barycentric
// weights of the second and third triangle vertices.
bool SwTriangleHit(uint prim, float3 org, float3 dir, float tMin, float tMax,
                   out float outT, out float outU, out float outV)
{
    outT = outU = outV = 0.0f;
    Tri tri = LoadTri(prim);
    const float3 A = tri.p0 - org;
    const float3 B = tri.p1 - org;
    const float3 C = tri.p2 - org;

    int kz = 0;
    if (abs(dir.y) > abs(dir[kz])) kz = 1;
    if (abs(dir.z) > abs(dir[kz])) kz = 2;
    const int kx = kz == 2 ? 0 : kz + 1;
    const int ky = kx == 2 ? 0 : kx + 1;
    const float3 shear = float3(dir[kx] / dir[kz], dir[ky] / dir[kz], 1.0f / dir[kz]);

    const float Ax = A[kx] - shear.x * A[kz];
    const float Ay = A[ky] - shear.y * A[kz];
    const float Bx = B[kx] - shear.x * B[kz];
    const float By = B[ky] - shear.y * B[kz];
    const float Cx = C[kx] - shear.x * C[kz];
    const float Cy = C[ky] - shear.y * C[kz];

    const float U = Cx * By - Cy * Bx;
    const float V = Ax * Cy - Ay * Cx;
    const float W = Bx * Ay - By * Ax;
    if ((U < 0 || V < 0 || W < 0) && (U > 0 || V > 0 || W > 0)) return false;

    const float det = U + V + W;
    if (det == 0) return false;

    const float T = shear.z * (U * A[kz] + V * B[kz] + W * C[kz]);
    const uint signMask = asuint(det) & 0x80000000u;
    const float signedT = asfloat(asuint(T) ^ signMask);
    const float signedDet = asfloat(asuint(det) ^ signMask);
    if (signedT < tMin * signedDet || signedT > tMax * signedDet) return false;

    const float rcpDet = 1.0f / det;
    outT = T * rcpDet;
    outU = V * rcpDet;
    outV = W * rcpDet;
    return true;
}

bool SwBoxHit(SwBvhNode n, float3 org, float3 invDir, float tMin, float tMax, out float nearT)
{
    float t0 = tMin;
    float t1 = tMax;
    [unroll] for (int a = 0; a < 3; ++a) {
        const float ta = (n.bmin[a] - org[a]) * invDir[a];
        const float tb = (n.bmax[a] - org[a]) * invDir[a];
        t0 = max(t0, min(ta, tb));
        t1 = min(t1, max(ta, tb));
    }
    nearT = t0;
    return t0 <= t1 && t1 >= tMin;
}

// Deterministic alpha-cutout rejection for shadow rays. Coverage materials are
// intentionally returned as hits so Transmittance can accumulate fractional
// opacity; stochastic camera visibility uses AlphaPass() instead.
bool SwShadowCutoutRejected(uint prim, float2 bc)
{
    const uint mid = (gTriInfo.Load(prim * 8) & 0x7fffffffu);
    const uint4 c = gMats.Load4(mid * MAT_STRIDE + 32);
    const uint4 d = gMats.Load4(mid * MAT_STRIDE + 48);
    if (d.y != 1 || int(c.y) < 0) return false;

    const uint3 idx = gIdx.Load3(prim * 12);
    const float2 t0 = asfloat(gVerts.Load2(idx.x * 32 + 24));
    const float2 t1 = asfloat(gVerts.Load2(idx.y * 32 + 24));
    const float2 t2 = asfloat(gVerts.Load2(idx.z * 32 + 24));
    const float2 uv = t0 * (1 - bc.x - bc.y) + t1 * bc.x + t2 * bc.y;
    return SampleTexL(int(c.y), uv, 0).a < asfloat(d.z);
}

bool SwClosestHit(float3 org, float3 dir, float tMin, float tMax, uint seed,
                  bool cameraAlpha, out float hitT, out float hitU, out float hitV, out uint hitPrim)
{
    float3 invDir;
    invDir.x = abs(dir.x) > 1e-20f ? 1.0f / dir.x : (dir.x >= 0 ? 1e30f : -1e30f);
    invDir.y = abs(dir.y) > 1e-20f ? 1.0f / dir.y : (dir.y >= 0 ? 1e30f : -1e30f);
    invDir.z = abs(dir.z) > 1e-20f ? 1.0f / dir.z : (dir.z >= 0 ? 1e30f : -1e30f);

    uint stack[96];
    int sp = 0;
    stack[sp++] = 0;

    float bestT = tMax;
    bool found = false;
    hitT = tMax;
    hitU = hitV = 0;
    hitPrim = ~0u;

    while (sp > 0) {
        const SwBvhNode node = SwLoadNode(stack[--sp]);
        float boxNear;
        if (!SwBoxHit(node, org, invDir, tMin, bestT, boxNear)) continue;

        if (node.primCount != 0) {
            for (uint k = 0; k < node.primCount; ++k) {
                const uint prim = gBvhTris.Load((node.child + k) * 4);
                float t, u, v;
                if (!SwTriangleHit(prim, org, dir, tMin, bestT, t, u, v)) continue;
                if (prim >= nOpaque) {
                    if (cameraAlpha) {
                        if (!AlphaPass(prim, float2(u, v), seed)) continue;
                    } else if (SwShadowCutoutRejected(prim, float2(u, v))) {
                        continue;
                    }
                }
                if (t < bestT) {
                    bestT = t;
                    hitT = t;
                    hitU = u;
                    hitV = v;
                    hitPrim = prim;
                    found = true;
                }
            }
        } else {
            const uint a = node.child;
            const uint b = node.child + 1;
            float nearA, nearB;
            const bool hitA = SwBoxHit(SwLoadNode(a), org, invDir, tMin, bestT, nearA);
            const bool hitB = SwBoxHit(SwLoadNode(b), org, invDir, tMin, bestT, nearB);
            if (hitA && hitB) {
                if (nearA < nearB) {
                    if (sp + 2 < 96) { stack[sp++] = b; stack[sp++] = a; }
                } else if (sp + 2 < 96) {
                    stack[sp++] = a; stack[sp++] = b;
                }
            } else if (hitA && sp < 96) {
                stack[sp++] = a;
            } else if (hitB && sp < 96) {
                stack[sp++] = b;
            }
        }
    }
    return found;
}
#endif // USE_SW_BVH

Hit TraceRay(float3 o, float3 d, float tmax, uint seed)
{
    Hit h = (Hit)0;
#if defined(USE_SW_BVH)
    float t, u, v;
    uint prim;
    if (SwClosestHit(o, d, 0.0f, tmax, seed, true, t, u, v, prim)) {
        h.hit = true;
        h.t = t;
        h.prim = prim;
        h.bc = float2(u, v);
    }
    return h;
#else
    RayDesc ray;
    ray.Origin = o; ray.Direction = d; ray.TMin = 0.0; ray.TMax = tmax;
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(gScene, RAY_FLAG_NONE, 0xFF, ray);
    while (q.Proceed())
    {
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE)
        {
            uint prim = q.CandidatePrimitiveIndex() + (q.CandidateGeometryIndex() == 1 ? nOpaque : 0);
            if (AlphaPass(prim, q.CandidateTriangleBarycentrics(), seed)) q.CommitNonOpaqueTriangleHit();
        }
    }
    if (q.CommittedStatus() != COMMITTED_TRIANGLE_HIT) return h;
    h.hit = true;
    h.t = q.CommittedRayT();
    h.prim = q.CommittedInstanceID() == 1 ? nDynStart + q.CommittedPrimitiveIndex() : q.CommittedPrimitiveIndex() + (q.CommittedGeometryIndex() == 1 ? nOpaque : 0);
    h.bc = q.CommittedTriangleBarycentrics();
    return h;
#endif
}

// Shadow-ray transmittance. Smooth-ish glass is treated as a straight-through filter (Fresnel transmission and base tint per
// interface, Beer absorption from the signed front/back hit distances, so candidate order does not matter); anything else blocks.
float3 Transmittance(float3 o, float3 d, float tmax)
{
    float3 T = 1, tau = 0;

#if defined(USE_SW_BVH)
    // The compute path walks transparent layers in ray order by repeatedly
    // finding the next closest surface. Alpha-cutout rays are discarded inside
    // SwClosestHit; coverage and glass are accumulated here.
    float tMin = 0.0f;
    [loop] for (int layer = 0; layer < 128; ++layer) {
        float hitT, u, v;
        uint prim;
        if (!SwClosestHit(o, d, tMin, tmax, 0, false, hitT, u, v, prim)) break;

        const uint mid = (gTriInfo.Load(prim * 8) & 0x7fffffffu);
        const Material m = LoadMat(mid);

        if (m.alphaMode == 3) {  // constant coverage: fractional opacity
            T *= 1.0f - m.alphaCutoff;
            tMin = hitT + max(1e-6f, hitT * 1e-6f);
            if (max(T.r, max(T.g, T.b)) < 1e-4) return 0;
            continue;
        }

        if (m.transmission <= 0 || m.rough * m.rough > PASS_ALPHA) return 0;

        Tri tri = LoadTri(prim);
        float3 ng = normalize(cross(tri.p1 - tri.p0, tri.p2 - tri.p0));
        if (dot(ng, tri.n0 + tri.n1 + tri.n2) < 0) ng = -ng;
        const float cd = dot(ng, d);
        const bool front = cd < 0;
        const bool thin = (m.flags & 1u) != 0;
        const float F = thin ? FrThin(abs(cd), m.ior)
                             : FrDielectric(abs(cd), front ? m.ior : 1.0f / m.ior);

        T *= m.transmission * m.base * (1 - F);
        if (!thin) tau += (front ? -1.0f : 1.0f) * hitT * m.sigma;
        if (max(T.r, max(T.g, T.b)) < 1e-4) return 0;

        tMin = hitT + max(1e-6f, hitT * 1e-6f);
    }
    return T * exp(-max(tau, 0));
#else
    RayDesc ray;
    ray.Origin = o; ray.Direction = d; ray.TMin = 0.0; ray.TMax = tmax;
    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> q;
    q.TraceRayInline(gScene, RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH, 0xFF, ray);
    bool dead = false;
    while (q.Proceed())
    {
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE)
        {
            uint prim = q.CandidatePrimitiveIndex() + (q.CandidateGeometryIndex() == 1 ? nOpaque : 0);
            float2 bc = q.CandidateTriangleBarycentrics();
            uint mid = (gTriInfo.Load(prim * 8) & 0x7fffffffu);
            uint o4 = mid * MAT_STRIDE;
            if (gMats.Load(o4 + 52) == 3) { T *= 1 - asfloat(gMats.Load(o4 + 56)); continue; }  // constant coverage: fractional
            if (!AlphaPass(prim, bc, 0)) continue;
            float4 g = asfloat(gMats.Load4(o4 + 64));
            float rough = asfloat(gMats.Load(o4 + 28));
            if (g.x <= 0 || rough * rough > PASS_ALPHA) { q.CommitNonOpaqueTriangleHit(); continue; }
            float3 base = asfloat(gMats.Load3(o4));
            uint4 sg = gMats.Load4(o4 + 80);
            Tri t = LoadTri(prim);
            float3 ng = normalize(cross(t.p1 - t.p0, t.p2 - t.p0));
            if (dot(ng, t.n0 + t.n1 + t.n2) < 0) ng = -ng;
            float cd = dot(ng, d);
            bool front = cd < 0, thin = (sg.w & 1) != 0;
            float F = thin ? FrThin(abs(cd), g.y) : FrDielectric(abs(cd), front ? g.y : 1 / g.y);
            T *= g.x * base * (1 - F);
            if (!thin) tau += (front ? -1.0 : 1.0) * q.CandidateTriangleRayT() * asfloat(sg.xyz);
            if (max(T.r, max(T.g, T.b)) < 1e-4) { dead = true; q.Abort(); }
        }
    }
    if (dead || q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) return 0;
    return T * exp(-max(tau, 0));
#endif
}

// ---------------- environment ----------------
float3 EnvToLocal(float3 d) { return float3(envCos * d.x - envSin * d.z, d.y, envSin * d.x + envCos * d.z); }
float3 EnvToWorld(float3 l) { return float3(envCos * l.x + envSin * l.z, l.y, -envSin * l.x + envCos * l.z); }
float2 EnvUV(float3 d)
{
    float3 l = EnvToLocal(d);
    float u = atan2(l.x, -l.z) * (0.5 / PI); u = u < 0 ? u + 1 : u;
    return float2(u, acos(clamp(l.y, -1.0, 1.0)) / PI);
}
float3 EnvRadiance(float3 d) { return gEnvTex.SampleLevel(gSamp, EnvUV(d), 0).rgb * envScale; }
float EnvPdf(float3 d)
{
    float2 uv = EnvUV(d);
    uint x = min(uint(uv.x * envW), envW - 1), y = min(uint(uv.y * envH), envH - 1);
    float st = sin(PI * (y + 0.5) / envH);
    float p = asfloat(gEnvDist.Load((envW * envH + envH + y * envW + x) * 4));
    return p * envW * envH / (2 * PI * PI * max(st, 1e-4));
}
// first index in [base, base + n) whose CDF value is >= u
uint CdfSearch(uint base, uint n, float u)
{
    uint lo = 0, hi = n - 1;
    while (lo < hi) { uint mid = (lo + hi) >> 1; if (asfloat(gEnvDist.Load((base + mid) * 4)) < u) lo = mid + 1; else hi = mid; }
    return lo;
}
float3 SampleEnv(float u1, float u2, out float pdf)
{
    uint y = CdfSearch(envW * envH, envH, u1);
    float c0 = y ? asfloat(gEnvDist.Load((envW * envH + y - 1) * 4)) : 0, c1 = asfloat(gEnvDist.Load((envW * envH + y) * 4));
    float fy = saturate((u1 - c0) / max(c1 - c0, 1e-9));
    uint x = CdfSearch(y * envW, envW, u2);
    float d0 = x ? asfloat(gEnvDist.Load((y * envW + x - 1) * 4)) : 0, d1 = asfloat(gEnvDist.Load((y * envW + x) * 4));
    float fx = saturate((u2 - d0) / max(d1 - d0, 1e-9));
    float u = (x + fx) / envW, v = (y + fy) / envH;
    float th = v * PI, ph = u * 2 * PI, st = sin(th);
    float3 l = float3(st * sin(ph), cos(th), -st * cos(ph));
    float p = asfloat(gEnvDist.Load((envW * envH + envH + y * envW + x) * 4));
    pdf = p * envW * envH / (2 * PI * PI * max(sin(PI * (y + 0.5) / envH), 1e-4));
    return EnvToWorld(l);
}

float3 Background(float3 d)
{
    if (envOn) return EnvRadiance(d);
    return skyFallback ? SkyColor(d) : 0;
}

// ---------------- surfaces ----------------
struct Surface
{
    float3 diffuseColor;
    float3 f0;
    float  alpha;
    float  pSpec;
    float  coat, coatAlpha, pCoat;
};

Surface MakeSurface(float3 base, float metal, float rough, float coat = 0, float coatRough = 0, float ior = 1.5)
{
    Surface s;
    float fd = (ior - 1) / (ior + 1); fd *= fd;
    s.diffuseColor = base * (1 - metal);
    s.f0 = lerp(float3(fd, fd, fd), base, metal);
    s.alpha = max(rough * rough, 0.002);
    s.pSpec = lerp(0.35, 1.0, metal);
    s.coat = coat; s.coatAlpha = max(coatRough * coatRough, 0.002); s.pCoat = 0.25 * coat;
    return s;
}

// Evaluates BRDF * cos and the mixture pdf of sampling direction L.
// Clear coat: f = coat * GGX(coatAlpha, F0 0.04) + (1 - coat Fc(NoV)) (1 - coat Fc(NoL)) * base BRDF
void EvalBsdf(Surface s, float3 N, float3 V, float3 L, out float3 fCos, out float pdf)
{
    float NoL = dot(N, L), NoV = dot(N, V);
    fCos = 0; pdf = 0;
    if (NoL <= 0 || NoV <= 0) return;
    float3 H = normalize(V + L);
    float NoH = saturate(dot(N, H)), VoH = saturate(dot(V, H));
    float D = D_GGX(NoH, s.alpha);
    float G = G1(NoL, s.alpha) * G1(NoV, s.alpha);
    float3 F = Fresnel(s.f0, VoH);
    float3 spec = D * G * F / (4 * NoV);           // already multiplied by NoL
    float3 diff = s.diffuseColor * NoL / PI;
    fCos = spec + diff;
    float pdfSpec = D * NoH / (4 * VoH + 1e-6);
    pdf = (1 - s.pSpec) * NoL / PI + s.pSpec * pdfSpec;
    if (s.coat > 0)
    {
        float Dc = D_GGX(NoH, s.coatAlpha);
        float Gc = G1(NoL, s.coatAlpha) * G1(NoV, s.coatAlpha);
        float atten = (1 - s.coat * SchlickF(0.04, NoV)) * (1 - s.coat * SchlickF(0.04, NoL));
        fCos = fCos * atten + s.coat * Dc * Gc * SchlickF(0.04, VoH) / (4 * NoV);
        pdf = (1 - s.pCoat) * pdf + s.pCoat * Dc * NoH / (4 * VoH + 1e-6);
    }
}

float3 SampleGgxH(float3 N, float alpha, float u1, float u2)
{
    float3 T, B; Basis(N, T, B);
    float a2 = alpha * alpha;
    float cosT = sqrt((1 - u1) / (1 + (a2 - 1) * u1));
    float sinT = sqrt(max(0, 1 - cosT * cosT));
    float phi = 2 * PI * u2;
    return T * (sinT * cos(phi)) + B * (sinT * sin(phi)) + N * cosT;
}

bool SampleBsdf(Surface s, float3 N, float3 V, inout Rng rng, out float3 L, out bool diffuseLobe)
{
    float3 T, B; Basis(N, T, B);
    float u1 = Next(rng), u2 = Next(rng), u3 = Next(rng);
    diffuseLobe = false;
    if (u3 < s.pCoat)
    {
        L = reflect(-V, SampleGgxH(N, s.coatAlpha, u1, u2));
        return dot(L, N) > 0;
    }
    u3 = (u3 - s.pCoat) / (1 - s.pCoat);
    diffuseLobe = u3 >= s.pSpec;
    if (!diffuseLobe)
        L = reflect(-V, SampleGgxH(N, s.alpha, u1, u2));
    else
    {
        float r = sqrt(u1), phi = 2 * PI * u2;
        L = T * (r * cos(phi)) + B * (r * sin(phi)) + N * sqrt(max(0, 1 - u1));
    }
    return dot(L, N) > 0;
}

// Full shading state at a ray hit.
struct SurfHit
{
    float3 P;
    float3 prevP;  // the same surface point in the previous frame (animated geometry), else P
    float3 N;      // shading normal (normal-mapped) facing the viewer
    float3 Ng;     // geometric normal facing the viewer
    bool   front;  // hit the side the vertex normals point to (emitters are one-sided)
    float  cosFront; // |cos| between the ray and the geometric normal
    float3 base; float metal; float rough;
    float3 emission;
    bool   pureEmitter; // black, untextured emitter: the path ends here
    float  pdfA;        // light-selection pdf per unit area (0: not in the light list)
    float  transmission, ior, coat, coatRough; float3 sigma; bool thin;
    bool   planar;      // part of a large planar mirror (scene.h MarkMirrors): only these get mirror PSR guides (padM bit 1)
};

bool IsGlass(SurfHit s, float maxAlpha) { return s.transmission >= 0.5 && s.rough * s.rough <= maxAlpha; }

SurfHit Shade(Hit h, float3 d, float coneWidth)
{
    Tri t = LoadTri(h.prim);
    float3 w = float3(1 - h.bc.x - h.bc.y, h.bc.x, h.bc.y);
    uint2 info = gTriInfo.Load2(h.prim * 8);
    Material m = LoadMat(info.x & 0x7fffffffu);
    t.t0 = MatUV(m, t.t0); t.t1 = MatUV(m, t.t1); t.t2 = MatUV(m, t.t2);
    SurfHit s;
    s.pdfA = asfloat(info.y);
    s.P = t.p0 * w.x + t.p1 * w.y + t.p2 * w.z;
    s.prevP = s.P;
    if (h.prim >= nDynStart)
    {
        uint3 idx = gIdx.Load3(h.prim * 12) - dynV0;
        s.prevP = asfloat(gPrevPos.Load3(idx.x * 12)) * w.x + asfloat(gPrevPos.Load3(idx.y * 12)) * w.y + asfloat(gPrevPos.Load3(idx.z * 12)) * w.z;
    }
    float3 e1 = t.p1 - t.p0, e2 = t.p2 - t.p0;
    float3 gc = cross(e1, e2); float a2 = length(gc);
    float3 Nv = t.n0 * w.x + t.n1 * w.y + t.n2 * w.z;
    float3 Ng = a2 > 1e-20 ? gc / a2 : (dot(Nv, Nv) > 0 ? normalize(Nv) : float3(0, 1, 0));
    s.planar = (info.x >> 31) != 0;  // scene.h MarkMirrors: large flat-shaded coplanar smooth-metal group
    Nv = dot(Nv, Nv) > 1e-12 ? normalize(Nv) : Ng;
    if (dot(Ng, Nv) < 0) Ng = -Ng;            // geometric normal on the vertex-normal side
    s.front = dot(Ng, d) < 0;
    s.cosFront = abs(dot(Ng, d));
    float2 uv = t.t0 * w.x + t.t1 * w.y + t.t2 * w.z;
    float2 duv1 = t.t1 - t.t0, duv2 = t.t2 - t.t0;
    float det = duv1.x * duv2.y - duv1.y * duv2.x;
    // ray-cone texture LOD (without the per-texture resolution term)
    float lod = 0.5 * log2(max(abs(det), 1e-20) / max(a2, 1e-20)) + log2(max(coneWidth, 1e-8) / max(s.cosFront, 0.05)) + texBias;

    float3 base = m.base, emis = m.emission; float rough = m.rough, metal = m.metal;
    if (m.texBase >= 0) base *= SampleTex(m.texBase, uv, lod).rgb;
    if (m.texMR >= 0) { float4 mr = SampleTex(m.texMR, uv, lod); rough *= mr.g; metal *= mr.b; }
    if (m.texEmis >= 0 && any(emis > 0)) emis *= SampleTex(m.texEmis, uv, lod).rgb;
    if (m.video != 0 && (m.flags & (MAT_VIDEO_BASE | MAT_VIDEO_EMIS)))
    {
        float3 vc = VideoPattern(m.video, uv, m.videoT, exp2(lod - texBias));
        if (m.flags & MAT_VIDEO_BASE) base *= vc;
        if (m.flags & MAT_VIDEO_EMIS) emis *= vc;
    }
    if (m.checker > 0.5)
    {
        int2 c = (int2)floor(s.P.xz * 1.0);
        base *= ((c.x + c.y) & 1) ? 1.0 : 0.25;
    }
    float3 Ns = Nv;
    if (m.texNrm >= 0 && abs(det) > 1e-12)
    {
        float r = 1.0 / det;
        float3 Tg = (e1 * duv2.y - e2 * duv1.y) * r, Bg = (e2 * duv1.x - e1 * duv2.x) * r;
        float3 T = Tg - Nv * dot(Nv, Tg);
        if (dot(T, T) > 1e-16)
        {
            T = normalize(T);
            float3 B = cross(Nv, T) * (dot(cross(Nv, T), Bg) < 0 ? -1.0 : 1.0);
            float3 tn = SampleTex(m.texNrm, uv, lod).xyz * 2 - 1; tn.xy *= m.normalScale;
            float3 nm = T * tn.x + B * tn.y + Nv * max(tn.z, 1e-3);
            if (dot(nm, nm) > 1e-12) Ns = normalize(nm);
        }
    }
    // orient toward the viewer
    float flip = dot(Nv, d) > 0 ? -1.0 : 1.0;
    Ns *= flip;
    if (dot(Ng, d) > 0) Ng = -Ng;
    float3 V = -d;
    float nv = dot(Ns, V);
    if (nv < 0.02) Ns = normalize(Ns + V * (0.02 - nv)); // keep normal-mapped normals visible
    s.N = Ns; s.Ng = Ng;
    s.base = base; s.metal = saturate(metal); s.rough = clamp(rough, 0.0, 1.0);
    s.emission = s.front ? emis : 0;
    s.pureEmitter = any(m.emission > 0) && all(m.base == 0) && m.texBase < 0;
    s.transmission = saturate(m.transmission); s.ior = m.ior > 1 ? m.ior : 1.5;
    s.coat = saturate(m.coat); s.coatRough = saturate(m.coatRough); s.sigma = max(m.sigma, 0); s.thin = (m.flags & 1) != 0;
    return s;
}

// Samples the dielectric lobe (GGX microfacet reflection/refraction after Walter et al. 2007; exact delta lobes for very smooth
// glass; thin-walled glass transmits along the mirrored reflection, i.e. straight through when smooth). wgt = f cos / pdf.
bool SampleGlass(SurfHit s, float3 V, inout Rng rng, out float3 L, out float3 wgt, out bool refracted)
{
    float3 N = s.N;
    float alpha = s.rough * s.rough;
    bool smooth = alpha < 1e-4;
    float u1 = Next(rng), u2 = Next(rng), u3 = Next(rng);
    float3 H = smooth ? N : SampleGgxH(N, alpha, u1, u2);
    float VoH = dot(V, H);
    L = 0; wgt = 0; refracted = false;
    if (VoH <= 0) return false;
    float eta = s.thin ? s.ior : (s.front ? s.ior : 1 / s.ior);
    float F = s.thin ? FrThin(VoH, s.ior) : FrDielectric(VoH, eta);
    refracted = u3 >= F;
    if (!refracted)
    {
        L = reflect(-V, H);
        if (dot(L, N) <= 0 || dot(L, s.Ng) <= 0) return false;
        wgt = 1;
    }
    else
    {
        if (s.thin) { float3 Lr = reflect(-V, H); L = Lr - 2 * dot(Lr, N) * N; }
        else L = refract(-V, H, 1 / eta);
        if (dot(L, N) >= 0 || dot(L, s.Ng) >= 0) return false;
        wgt = s.base;
    }
    if (!smooth)
    {
        float NoV = max(dot(N, V), 1e-4), NoH = max(dot(N, H), 1e-4);
        wgt *= VoH * G1(NoV, alpha) * G1(abs(dot(N, L)), alpha) / (NoV * NoH);
    }
    return true;
}

float2 ProjectToPixel(float4x4 vp, float3 P, uint2 dim)
{
    float4 c = mul(float4(P, 1), vp);
    float2 ndc = c.xy / c.w;
    return float2((ndc.x * 0.5 + 0.5) * dim.x, (0.5 - ndc.y * 0.5) * dim.y);
}

// --guide-abl (padM bits 3..7, diagnostic): replace a guide channel by a constant to measure how much a denoiser relies on it.
// 1: specular albedo = 0, 2: roughness = 1, 4: roughness = 0, 8: diffuse albedo = 0.5 grey, 16: normal = view direction
void AblateGuides(uint2 px, float3 V)
{
    const uint ab = padM >> 3;
    if (ab == 0) return;
    if ((ab & 1) != 0) oSpecular[px] = float4(0, 0, 0, 1);
    if ((ab & 8) != 0) oDiffuse[px] = float4(0.5, 0.5, 0.5, oDiffuse[px].a);
    float4 n = oNormRgh[px];
    if ((ab & 2) != 0) n.w = 1;
    if ((ab & 4) != 0) n.w = 0;
    if ((ab & 16) != 0) n.xyz = V;
    oNormRgh[px] = n;
}

// tint: transmittance of the smooth glass in front of the surface (primary surface replacement), specAdd: that glass' reflectance
void WriteGuides(uint2 px, SurfHit s, float3 V, bool emitter, float3 tint = 1, float specAdd = 0)
{
    if (emitter) { oDiffuse[px] = float4(0, 0, 0, 1); oSpecular[px] = float4(specAdd.xxx, 1); oNormRgh[px] = float4(s.N, 1); }
    else
    {
        Surface su = MakeSurface(s.base, s.metal, s.rough, s.coat, s.coatRough, s.ior);
        float NoV = saturate(dot(s.N, V));
        float3 spec = EnvBRDFApprox(su.f0, s.rough, NoV), diff = su.diffuseColor;
        float rgh = s.rough;
        if (s.coat > 0)
        {
            float fc = s.coat * EnvBRDFApprox(0.04, s.coatRough, NoV).x;
            diff *= 1 - fc; spec = spec * (1 - fc) + fc;
            if (s.coat >= 0.5) rgh = min(rgh, s.coatRough);
        }
        oDiffuse[px] = float4(saturate(diff * tint), 1);
        oSpecular[px] = float4(saturate(spec * tint + specAdd), 1);
        oNormRgh[px] = float4(s.N, rgh);
    }
    oDepth[px] = dot(s.P - camPos, camFwd); oExpZ[px] = mul(float4(s.prevP, 1), prevViewProj).w;
    float2 cur = ProjectToPixel(viewProj, s.P, uint2(renderW, renderH));
    float2 prv = ProjectToPixel(prevViewProj, s.prevP, uint2(renderW, renderH));
    oMotion[px] = prv - cur;
    AblateGuides(px, V);
}

void WriteSkyGuides(uint2 px, float3 dir, float3 tint = 1)
{
    oDiffuse[px] = float4(tint, 1);
    oSpecular[px] = float4(0, 0, 0, 1);
    oNormRgh[px] = float4(-dir, 1);
    oDepth[px] = 1e5; oExpZ[px] = 1e5;
    oMotion[px] = 0;
    AblateGuides(px, -dir);
}

// Primary hit on smooth glass: follow the dominant refraction chain deterministically and write the guides (albedo tinted by
// the glass transmittance, depth, motion) of the first non-glass surface, so denoisers see the content behind the glass.
void WriteGuidesPsr(uint2 px, SurfHit s, float3 d, uint seed)
{
    float3 tint = 1; float specAdd = 0;
    SurfHit s0 = s; float3 d0 = d;
    for (uint i = 0; i < 8; ++i)
    {
        if (!IsGlass(s, PSR_ALPHA)) break;
        float cosI = saturate(dot(s.N, -d));
        float eta = s.thin ? s.ior : (s.front ? s.ior : 1 / s.ior);
        float F = s.thin ? FrThin(cosI, s.ior) : FrDielectric(cosI, eta);
        if (i == 0) specAdd = F;
        float3 nd = d;
        if (!s.thin)
        {
            nd = refract(d, s.N, 1 / eta);
            if (F >= 1 || dot(nd, nd) < 1e-6) nd = reflect(d, s.N); else tint *= s.base * (1 - F);
        }
        else tint *= s.base * (1 - F);
        float eps = 2e-3 * max(1.0, length(s.P) * 1e-3);
        float3 o = s.P + s.Ng * (dot(nd, s.Ng) < 0 ? -eps : eps);
        Hit h = TraceRay(o, nd, 1e4, seed + i);
        if (!h.hit) { WriteSkyGuides(px, nd, saturate(tint)); return; }
        s = Shade(h, nd, 0);
        // total internal reflection can fold the chain back towards/behind the camera: keep the glass surface itself as primary
        if (dot(s.P - camPos, camFwd) <= dot(s0.P - camPos, camFwd) || mul(float4(s.prevP, 1), prevViewProj).w <= 1e-3) { WriteGuides(px, s0, -d0, false); return; }
        if (s.transmission > 0 && !s.thin && !s.front) tint *= exp(-s.sigma * h.t);
        d = nd;
    }
    WriteGuides(px, s, -d, s.pureEmitter, tint, specAdd);
}

// --mirror-psr (padM bit 0): smooth opaque metal is replaced in the guide buffers by the surface it reflects, placed at its virtual
// (mirror-image) position: albedo tinted by the mirror reflectance, normal mirrored back, depth / motion of the virtual point.
bool IsMirror(SurfHit s) { return (padM & 1) != 0 && ((padM & 2) == 0 || s.planar) && s.transmission < 0.5 && s.metal >= 0.9 && s.coat < 0.5 && s.rough * s.rough <= PSR_ALPHA; }

// padM bit 2 (dump mode only): flag PSR-mirror pixels in the diffuse alpha (training loss mask; no runtime consumer reads it)
void MarkMirrorPx(uint2 px) { if ((padM & 4) != 0) { float4 t = oDiffuse[px]; oDiffuse[px] = float4(t.rgb, 0); } }

void WriteGuidesMirror(uint2 px, SurfHit s, float3 d, uint seed)
{
    const float3 d0 = d; float3 tint = 1; float tv = length(s.P - camPos);
    float3 mN[4]; uint nm = 0;
    float3 mDisp = s.prevP - s.P;  // motion of the first mirror itself (moving mirrors carry their virtual image along)
    for (uint i = 0; i < 4; ++i)
    {
        if (!IsMirror(s)) break;
        Surface su = MakeSurface(s.base, s.metal, s.rough, s.coat, s.coatRough, s.ior);
        tint *= EnvBRDFApprox(su.f0, s.rough, saturate(dot(s.N, -d)));
        float3 nd = reflect(d, s.N);
        float eps = 2e-3 * max(1.0, length(s.P) * 1e-3);
        Hit h = TraceRay(s.P + s.Ng * (dot(nd, s.Ng) < 0 ? -eps : eps), nd, 1e4, seed + i);
        mN[nm++] = s.N;
        if (!h.hit) { WriteSkyGuides(px, d0, saturate(tint)); MarkMirrorPx(px); return; }
        tv += h.t; d = nd;
        s = Shade(h, nd, 0);
    }
    float3 Nv = s.N, disp = s.prevP - s.P;
    for (int k = (int)nm - 1; k >= 0; --k) { Nv = reflect(Nv, mN[k]); disp = reflect(disp, mN[k]); }
    SurfHit sv = s;
    sv.P = camPos + d0 * tv; sv.prevP = sv.P + disp + mDisp; sv.N = Nv;
    WriteGuides(px, sv, -d0, s.pureEmitter, saturate(tint), 0);
    MarkMirrorPx(px);
}

[numthreads(8, 8, 1)]
void PT(uint3 tid : SV_DispatchThreadID)
{
    if (tid.x >= renderW || tid.y >= renderH) return;
    uint2 px = tid.xy, opx = tid.xy;
    // maskOn 1: skip pixels whose gActive entry is 0. maskOn 2 (tail of adaptive sampling): gActive is a work list, entry = packed pixel
    // (y << 16 | x) or ~0; many threads replicate one pixel with independent RNG streams and write their mean to their own slot opx.
    if (maskOn == 1 && gActive.Load((px.y * renderW + px.x) * 4) == 0) return;
    if (maskOn == 2) { uint e = gActive.Load((px.y * renderW + px.x) * 4); if (e == 0xffffffffu) return; px = uint2(e & 0xffffu, e >> 16); }
    Rng rng; rng.s = PcgHash(opx.x + PcgHash(opx.y + PcgHash(frame * 9781u + 1u)));

    const float pTri = 1 - pEnv;

    float3 accum = 0;
    for (uint sIdx = 0; sIdx < spp; ++sIdx)
    {
    // sample 0 uses the frame jitter (guide buffers are written for it); further samples box-filter the pixel (anti-aliasing)
    float2 sub = (sIdx == 0 && maskOn != 2) ? jitter : float2(Next(rng), Next(rng)) - 0.5;
    float2 uv = (float2(px) + 0.5 + sub) / float2(renderW, renderH);
    float2 ndc = float2(uv.x * 2 - 1, 1 - uv.y * 2);
    float3 radiance = 0, thr = 1;
    float lastPdf = 0;      // solid-angle pdf of the last scattering event (0: delta / no MIS)
    float3 misP = camPos;   // position of that event (emitters seen through smooth glass are MIS-weighted from here)
    float3 org = camPos, dir = normalize(camFwd + camRight * (ndc.x * tanHalfFov * aspect) + camUp * (ndc.y * tanHalfFov));
    float coneW = 0, coneSpread = pixelSpread;
    uint bounce = 0;

    for (uint step = 0; step < maxBounces + 17; ++step)
    {
        bool first = step == 0 && sIdx == 0;
        Hit h = TraceRay(org, dir, 1e4, PcgHash(rng.s + step * 0x9E3779B9u));
        if (!h.hit)
        {
            float w = 1;
            if (envOn && lastPdf > 0) { float pl = pEnv * EnvPdf(dir); w = lastPdf * lastPdf / (lastPdf * lastPdf + pl * pl); }
            radiance += thr * Background(dir) * w;
            if (first) WriteSkyGuides(px, dir);
            break;
        }

        float width = coneW + coneSpread * h.t;
        SurfHit s = Shade(h, dir, width);
        float3 V = -dir;
        if (s.transmission > 0 && !s.thin && !s.front) thr *= exp(-s.sigma * h.t); // leaving an absorbing medium

        if (any(s.emission > 0))
        {
            float w = 1;
            if (s.pdfA > 0 && lastPdf > 0)
            {
                float3 dl = s.P - misP;
                float pl = pTri * s.pdfA * dot(dl, dl) / max(s.cosFront, 1e-6);
                w = lastPdf * lastPdf / (lastPdf * lastPdf + pl * pl);
            }
            radiance += thr * s.emission * w;
        }
        if (s.pureEmitter)
        {
            if (first) WriteGuides(px, s, V, true);
            break;
        }
        if (first) { if (IsGlass(s, PSR_ALPHA)) WriteGuidesPsr(px, s, dir, PcgHash(rng.s ^ 0x5bd1e995u)); else if (IsMirror(s)) WriteGuidesMirror(px, s, dir, PcgHash(rng.s ^ 0x5bd1e995u)); else WriteGuides(px, s, V, false); }

        float eps = 2e-3 * max(1.0, length(s.P) * 1e-3);
        float3 Po = s.P + s.Ng * eps;

        // dielectric lobe (chosen with probability = transmission): no light sampling at this vertex
        if (s.transmission > 0 && (s.transmission >= 1 || Next(rng) < s.transmission))
        {
            float3 L, wgt; bool refr;
            if (!SampleGlass(s, V, rng, L, wgt, refr)) break;
            thr *= wgt;
            coneW = width; coneSpread += 2 * s.rough * s.rough;
            org = refr ? s.P - s.Ng * eps : Po; dir = L;
            // transmission through smooth-ish glass is "transparent" for light MIS (shadow rays pass through it too):
            // keep lastPdf / misP and do not count a bounce
            if (refr && s.rough * s.rough <= PASS_ALPHA) continue;
            lastPdf = 0; misP = s.P;
            if (bounce >= 2)
            {
                float p = clamp(max(thr.r, max(thr.g, thr.b)), 0.1, 0.95);
                if (Next(rng) > p) break;
                thr /= p;
            }
            if (++bounce > maxBounces) break;
            continue;
        }

        Surface su = MakeSurface(s.base, s.metal, s.rough, s.coat, s.coatRough, s.ior);

        // next-event estimation: one light triangle or one HDRI direction
        if (numLights > 0 || envOn)
        {
            bool doEnv = pEnv >= 1 || (pEnv > 0 && Next(rng) < pEnv);
            if (doEnv)
            {
                float pdfE; float3 L = SampleEnv(Next(rng), Next(rng), pdfE);
                if (pdfE > 0 && dot(s.N, L) > 0 && dot(s.Ng, L) > 0)
                {
                    float3 fCos; float pb; EvalBsdf(su, s.N, V, L, fCos, pb);
                    float3 Tr = any(fCos > 0) ? Transmittance(Po, L, 1e4) : 0;
                    if (any(Tr > 0))
                    {
                        float pl = pEnv * pdfE;
                        float w = pl * pl / (pl * pl + pb * pb);
                        radiance += thr * Tr * fCos * EnvRadiance(L) / pl * w;
                    }
                }
            }
            else
            {
                float u = Next(rng);
                uint lo = 0, hi = numLights - 1;
                while (lo < hi) { uint mid = (lo + hi) >> 1; if (asfloat(gLights.Load(mid * 8 + 4)) < u) lo = mid + 1; else hi = mid; }
                uint lt = gLights.Load(lo * 8);
                Tri t = LoadTri(lt);
                float su1 = sqrt(Next(rng)), u2 = Next(rng);
                float b0 = 1 - su1, b1 = u2 * su1, b2 = 1 - b0 - b1;
                float3 lp = t.p0 * b0 + t.p1 * b1 + t.p2 * b2;
                float3 nl = cross(t.p1 - t.p0, t.p2 - t.p0); nl = normalize(nl);
                if (dot(nl, t.n0 + t.n1 + t.n2) < 0) nl = -nl;
                float3 toL = lp - Po;
                float dist2 = dot(toL, toL), dist = sqrt(dist2);
                float3 L = toL / dist;
                float cosL = -dot(nl, L);
                if (cosL > 0 && dot(s.N, L) > 0 && dot(s.Ng, L) > 0)
                {
                    uint2 li = gTriInfo.Load2(lt * 8);
                    Material lm = LoadMat(li.x & 0x7fffffffu);
                    float3 Le = lm.emission;
                    float2 luv = MatUV(lm, t.t0 * b0 + t.t1 * b1 + t.t2 * b2);
                    if (lm.texEmis >= 0) Le *= SampleTexL(lm.texEmis, luv, 2).rgb;
                    if (lm.video != 0 && (lm.flags & MAT_VIDEO_EMIS)) Le *= VideoPattern(lm.video, luv, lm.videoT, 0);
                    if (any(Le > 0))
                    {
                        float3 fCos; float pb; EvalBsdf(su, s.N, V, L, fCos, pb);
                        float3 Tr = any(fCos > 0) ? Transmittance(Po, L, dist * (1 - 1e-3) - 2e-3) : 0;
                        if (any(Tr > 0))
                        {
                            float pl = pTri * asfloat(li.y) * dist2 / cosL;
                            float w = pl * pl / (pl * pl + pb * pb);
                            radiance += thr * Tr * fCos * Le / pl * w;
                        }
                    }
                }
            }
        }

        float3 L; bool diffuseLobe;
        if (!SampleBsdf(su, s.N, V, rng, L, diffuseLobe)) break;
        if (dot(L, s.Ng) <= 0) break;
        float3 fCos; float pdf;
        EvalBsdf(su, s.N, V, L, fCos, pdf);
        if (pdf < 1e-6) break;
        thr *= fCos / pdf;
        lastPdf = pdf; misP = s.P;
        coneW = width; coneSpread += diffuseLobe ? 0.5 : 2 * su.alpha;

        if (bounce >= 2)
        {
            float p = clamp(max(thr.r, max(thr.g, thr.b)), 0.1, 0.95);
            if (Next(rng) > p) break;
            thr /= p;
        }
        org = Po; dir = L;
        if (++bounce > maxBounces) break;
    }

    radiance *= preExposure;
    if (any(isnan(radiance)) || any(isinf(radiance))) radiance = 0;
    float lm = max(radiance.r, max(radiance.g, radiance.b));
    if (lm > clampMax) radiance *= clampMax / lm;
    accum += radiance;
    }
    float3 outc = accum / spp;
    if (any(isnan(outc)) || any(isinf(outc))) outc = 0;
    oColor[opx] = float4(min(outc, 65504.0), 1);  // rgba16f target: clamp to the fp16 max so a firefly can never be stored as inf
}

float3 ACES(float3 x)
{
    return saturate((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14));
}

[numthreads(8, 8, 1)]
void Tonemap(uint3 tid : SV_DispatchThreadID)
{
    if (tid.x >= dispW || tid.y >= dispH) return;
    float3 c;
    if (tonemapSrc == 1)
        c = gDlssOut.Load(int3(tid.xy, 0)).rgb;
    else
    {
        // bilinear upscale of the raw render-resolution color
        float2 q = (float2(tid.xy) + 0.5) * float2(renderW, renderH) / float2(dispW, dispH) - 0.5;
        float2 q0 = floor(q), f = q - q0;
        int2 lo = clamp(int2(q0), int2(0, 0), int2(renderW - 1, renderH - 1)), hi = clamp(int2(q0) + 1, int2(0, 0), int2(renderW - 1, renderH - 1));
        float3 c00 = gColorIn.Load(int3(lo, 0)).rgb, c10 = gColorIn.Load(int3(hi.x, lo.y, 0)).rgb;
        float3 c01 = gColorIn.Load(int3(lo.x, hi.y, 0)).rgb, c11 = gColorIn.Load(int3(hi, 0)).rgb;
        c = lerp(lerp(c00, c10, f.x), lerp(c01, c11, f.x), f.y);
    }
    c = ACES(max(c, 0) * exposure);
    c = pow(c, 1.0 / 2.2);
    if (ditherOn)
    {
        // Fixed (non-animated) triangular dither: removes banding contours; a static image stays static.
        uint hsh = PcgHash(tid.x + PcgHash(tid.y * 7919u + 12345u));
        uint hsh2 = PcgHash(hsh ^ 0x9E3779B9u);
        float tri = (float(hsh >> 8) + float(hsh2 >> 8)) * (1.0 / 16777216.0) - 1.0;
        c += tri / 255.0;
    }
    oLdr[tid.xy] = float4(c, 1);
}
