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
};

[[vk::binding(1, 0)]] RaytracingAccelerationStructure gScene : register(t0);
[[vk::binding(2, 0)]] ByteAddressBuffer gVerts   : register(t1); // pos.xyz, normal.xyz, uv (32 bytes)
[[vk::binding(3, 0)]] ByteAddressBuffer gIdx     : register(t2);
[[vk::binding(4, 0)]] ByteAddressBuffer gTriInfo : register(t3); // (material, light-selection pdf per unit area) per triangle
[[vk::binding(5, 0)]] ByteAddressBuffer gMats    : register(t4); // 64 bytes per material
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

static const float PI = 3.14159265359;

struct Material { float3 base; float metal; float3 emission; float rough; float checker; int texBase, texMR, texNrm, texEmis; uint alphaMode; float alphaCutoff; float normalScale; };

Material LoadMat(uint id)
{
    uint o = id * 64;
    float4 a = asfloat(gMats.Load4(o)), b = asfloat(gMats.Load4(o + 16));
    uint4 c = gMats.Load4(o + 32), d = gMats.Load4(o + 48);
    Material m;
    m.base = a.xyz; m.metal = a.w; m.emission = b.xyz; m.rough = b.w; m.checker = asfloat(c.x);
    m.texBase = int(c.y); m.texMR = int(c.z); m.texNrm = int(c.w); m.texEmis = int(d.x);
    m.alphaMode = d.y; m.alphaCutoff = asfloat(d.z); m.normalScale = asfloat(d.w);
    return m;
}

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

// alpha test for candidates on the non-opaque geometry
bool AlphaPass(uint prim, float2 bc)
{
    uint mid = gTriInfo.Load(prim * 8);
    uint4 c = gMats.Load4(mid * 64 + 32), d = gMats.Load4(mid * 64 + 48);
    int texBase = int(c.y);
    if (texBase < 0) return true;
    uint3 idx = gIdx.Load3(prim * 12);
    float2 t0 = asfloat(gVerts.Load2(idx.x * 32 + 24)), t1 = asfloat(gVerts.Load2(idx.y * 32 + 24)), t2 = asfloat(gVerts.Load2(idx.z * 32 + 24));
    float2 uv = t0 * (1 - bc.x - bc.y) + t1 * bc.x + t2 * bc.y;
    return SampleTexL(texBase, uv, 0).a >= asfloat(d.z);
}

struct Hit { bool hit; float t; uint prim; float2 bc; };

Hit TraceRay(float3 o, float3 d, float tmax)
{
    RayDesc ray;
    ray.Origin = o; ray.Direction = d; ray.TMin = 0.0; ray.TMax = tmax;
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(gScene, RAY_FLAG_NONE, 0xFF, ray);
    while (q.Proceed())
    {
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE)
        {
            uint prim = q.CandidatePrimitiveIndex() + (q.CandidateGeometryIndex() == 1 ? nOpaque : 0);
            if (AlphaPass(prim, q.CandidateTriangleBarycentrics())) q.CommitNonOpaqueTriangleHit();
        }
    }
    Hit h = (Hit)0;
    if (q.CommittedStatus() != COMMITTED_TRIANGLE_HIT) return h;
    h.hit = true;
    h.t = q.CommittedRayT();
    h.prim = q.CommittedPrimitiveIndex() + (q.CommittedGeometryIndex() == 1 ? nOpaque : 0);
    h.bc = q.CommittedTriangleBarycentrics();
    return h;
}

bool Occluded(float3 o, float3 d, float tmax)
{
    RayDesc ray;
    ray.Origin = o; ray.Direction = d; ray.TMin = 0.0; ray.TMax = tmax;
    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> q;
    q.TraceRayInline(gScene, RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH, 0xFF, ray);
    while (q.Proceed())
    {
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE)
        {
            uint prim = q.CandidatePrimitiveIndex() + (q.CandidateGeometryIndex() == 1 ? nOpaque : 0);
            if (AlphaPass(prim, q.CandidateTriangleBarycentrics())) q.CommitNonOpaqueTriangleHit();
        }
    }
    return q.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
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
};

Surface MakeSurface(float3 base, float metal, float rough)
{
    Surface s;
    s.diffuseColor = base * (1 - metal);
    s.f0 = lerp(float3(0.04, 0.04, 0.04), base, metal);
    s.alpha = max(rough * rough, 0.002);
    s.pSpec = lerp(0.35, 1.0, metal);
    return s;
}

// Evaluates BRDF * cos and the mixture pdf of sampling direction L.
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
}

bool SampleBsdf(Surface s, float3 N, float3 V, inout Rng rng, out float3 L, out bool diffuseLobe)
{
    float3 T, B; Basis(N, T, B);
    float u1 = Next(rng), u2 = Next(rng), u3 = Next(rng);
    diffuseLobe = u3 >= s.pSpec;
    if (!diffuseLobe)
    {
        float a2 = s.alpha * s.alpha;
        float cosT = sqrt((1 - u1) / (1 + (a2 - 1) * u1));
        float sinT = sqrt(max(0, 1 - cosT * cosT));
        float phi = 2 * PI * u2;
        float3 H = T * (sinT * cos(phi)) + B * (sinT * sin(phi)) + N * cosT;
        L = reflect(-V, H);
    }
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
    float3 N;      // shading normal (normal-mapped) facing the viewer
    float3 Ng;     // geometric normal facing the viewer
    bool   front;  // hit the side the vertex normals point to (emitters are one-sided)
    float  cosFront; // |cos| between the ray and the geometric normal
    float3 base; float metal; float rough;
    float3 emission;
    bool   pureEmitter; // black, untextured emitter: the path ends here
    float  pdfA;        // light-selection pdf per unit area (0: not in the light list)
};

SurfHit Shade(Hit h, float3 d, float coneWidth)
{
    Tri t = LoadTri(h.prim);
    float3 w = float3(1 - h.bc.x - h.bc.y, h.bc.x, h.bc.y);
    uint2 info = gTriInfo.Load2(h.prim * 8);
    Material m = LoadMat(info.x);
    SurfHit s;
    s.pdfA = asfloat(info.y);
    s.P = t.p0 * w.x + t.p1 * w.y + t.p2 * w.z;
    float3 e1 = t.p1 - t.p0, e2 = t.p2 - t.p0;
    float3 gc = cross(e1, e2); float a2 = length(gc);
    float3 Nv = t.n0 * w.x + t.n1 * w.y + t.n2 * w.z;
    float3 Ng = a2 > 1e-20 ? gc / a2 : (dot(Nv, Nv) > 0 ? normalize(Nv) : float3(0, 1, 0));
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
    return s;
}

float2 ProjectToPixel(float4x4 vp, float3 P, uint2 dim)
{
    float4 c = mul(float4(P, 1), vp);
    float2 ndc = c.xy / c.w;
    return float2((ndc.x * 0.5 + 0.5) * dim.x, (0.5 - ndc.y * 0.5) * dim.y);
}

void WriteGuides(uint2 px, SurfHit s, float3 V, bool emitter)
{
    if (emitter) { oDiffuse[px] = float4(0, 0, 0, 1); oSpecular[px] = float4(0, 0, 0, 1); oNormRgh[px] = float4(s.N, 1); }
    else
    {
        Surface su = MakeSurface(s.base, s.metal, s.rough);
        oDiffuse[px] = float4(su.diffuseColor, 1);
        oSpecular[px] = float4(EnvBRDFApprox(su.f0, s.rough, saturate(dot(s.N, V))), 1);
        oNormRgh[px] = float4(s.N, s.rough);
    }
    oDepth[px] = dot(s.P - camPos, camFwd); oExpZ[px] = mul(float4(s.P, 1), prevViewProj).w;
    float2 cur = ProjectToPixel(viewProj, s.P, uint2(renderW, renderH));
    float2 prv = ProjectToPixel(prevViewProj, s.P, uint2(renderW, renderH));
    oMotion[px] = prv - cur;
}

[numthreads(8, 8, 1)]
void PT(uint3 tid : SV_DispatchThreadID)
{
    if (tid.x >= renderW || tid.y >= renderH) return;
    uint2 px = tid.xy;
    Rng rng; rng.s = PcgHash(px.x + PcgHash(px.y + PcgHash(frame * 9781u + 1u)));

    float2 uv = (float2(px) + 0.5 + jitter) / float2(renderW, renderH);
    float2 ndc = float2(uv.x * 2 - 1, 1 - uv.y * 2);
    const float pTri = 1 - pEnv;

    float3 accum = 0;
    for (uint sIdx = 0; sIdx < spp; ++sIdx)
    {
    float3 radiance = 0, thr = 1;
    float lastPdf = 0;
    float3 org = camPos, dir = normalize(camFwd + camRight * (ndc.x * tanHalfFov * aspect) + camUp * (ndc.y * tanHalfFov));
    float coneW = 0, coneSpread = pixelSpread;

    for (uint bounce = 0; bounce <= maxBounces; ++bounce)
    {
        Hit h = TraceRay(org, dir, 1e4);
        if (!h.hit)
        {
            float w = 1;
            if (envOn && bounce > 0 && lastPdf > 0) { float pl = pEnv * EnvPdf(dir); w = lastPdf * lastPdf / (lastPdf * lastPdf + pl * pl); }
            radiance += thr * Background(dir) * w;
            if (bounce == 0 && sIdx == 0)
            {
                oDiffuse[px] = float4(1, 1, 1, 1);
                oSpecular[px] = float4(0, 0, 0, 1);
                oNormRgh[px] = float4(-dir, 1);
                oDepth[px] = 1e5; oExpZ[px] = 1e5;
                oMotion[px] = 0;
            }
            break;
        }

        float width = coneW + coneSpread * h.t;
        SurfHit s = Shade(h, dir, width);
        float3 V = -dir;

        if (any(s.emission > 0))
        {
            float w = 1;
            if (bounce > 0 && s.pdfA > 0 && lastPdf > 0)
            {
                float pl = pTri * s.pdfA * h.t * h.t / max(s.cosFront, 1e-6);
                w = lastPdf * lastPdf / (lastPdf * lastPdf + pl * pl);
            }
            radiance += thr * s.emission * w;
        }
        if (s.pureEmitter)
        {
            if (bounce == 0 && sIdx == 0) WriteGuides(px, s, V, true);
            break;
        }
        if (bounce == 0 && sIdx == 0) WriteGuides(px, s, V, false);

        Surface su = MakeSurface(s.base, s.metal, s.rough);
        float3 Po = s.P + s.Ng * 2e-3 * max(1.0, length(s.P) * 1e-3);

        // next-event estimation: one light triangle or one HDRI direction
        if (numLights > 0 || envOn)
        {
            bool doEnv = pEnv >= 1 || (pEnv > 0 && Next(rng) < pEnv);
            if (doEnv)
            {
                float pdfE; float3 L = SampleEnv(Next(rng), Next(rng), pdfE);
                if (pdfE > 0 && dot(s.N, L) > 0 && dot(s.Ng, L) > 0 && !Occluded(Po, L, 1e4))
                {
                    float3 fCos; float pb; EvalBsdf(su, s.N, V, L, fCos, pb);
                    float pl = pEnv * pdfE;
                    float w = pl * pl / (pl * pl + pb * pb);
                    radiance += thr * fCos * EnvRadiance(L) / pl * w;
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
                    Material lm = LoadMat(li.x);
                    float3 Le = lm.emission;
                    if (lm.texEmis >= 0) Le *= SampleTexL(lm.texEmis, t.t0 * b0 + t.t1 * b1 + t.t2 * b2, 2).rgb;
                    if (any(Le > 0) && !Occluded(Po, L, dist * (1 - 1e-3) - 2e-3))
                    {
                        float3 fCos; float pb; EvalBsdf(su, s.N, V, L, fCos, pb);
                        float pl = pTri * asfloat(li.y) * dist2 / cosL;
                        float w = pl * pl / (pl * pl + pb * pb);
                        radiance += thr * fCos * Le / pl * w;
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
        lastPdf = pdf;
        coneW = width; coneSpread += diffuseLobe ? 0.5 : 2 * su.alpha;

        if (bounce >= 2)
        {
            float p = clamp(max(thr.r, max(thr.g, thr.b)), 0.1, 0.95);
            if (Next(rng) > p) break;
            thr /= p;
        }
        org = Po; dir = L;
    }

    radiance *= preExposure;
    if (any(isnan(radiance)) || any(isinf(radiance))) radiance = 0;
    float lm = max(radiance.r, max(radiance.g, radiance.b));
    if (lm > clampMax) radiance *= clampMax / lm;
    accum += radiance;
    }
    oColor[px] = float4(accum / spp, 1);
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
