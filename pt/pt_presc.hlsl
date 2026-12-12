// Real-time path tracer (ray queries; compiled to SPIR-V for Vulkan) producing DLSS Ray Reconstruction guide buffers.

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
    float3 lightCenter; float lightHalf;
    float3 lightRadiance; float lightArea;
    uint spp; uint ditherOn; float clampMax; uint pad1;
};

[[vk::binding(1, 0)]] RaytracingAccelerationStructure gScene : register(t0);
[[vk::binding(2, 0)]] ByteAddressBuffer gVerts   : register(t1); // pos.xyz, normal.xyz (24 bytes)
[[vk::binding(3, 0)]] ByteAddressBuffer gIdx     : register(t2);
[[vk::binding(4, 0)]] ByteAddressBuffer gTriMat  : register(t3);
[[vk::binding(5, 0)]] ByteAddressBuffer gMats    : register(t4); // 3 x float4 per material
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

static const float PI = 3.14159265359;

struct Material { float3 base; float metal; float3 emission; float rough; float checker; };

Material LoadMat(uint id)
{
    float4 a = asfloat(gMats.Load4(id * 48 + 0));
    float4 b = asfloat(gMats.Load4(id * 48 + 16));
    float4 c = asfloat(gMats.Load4(id * 48 + 32));
    Material m;
    m.base = a.xyz; m.metal = a.w; m.emission = b.xyz; m.rough = b.w; m.checker = c.x;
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

struct Hit
{
    bool   hit;
    float  t;
    float3 P;
    float3 N;   // shading normal facing the viewer
    float3 Ng;  // geometric normal facing the viewer
    uint   matId;
};

Hit Trace(float3 o, float3 d, float tmax)
{
    RayDesc ray;
    ray.Origin = o; ray.Direction = d; ray.TMin = 0.0; ray.TMax = tmax;
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(gScene, RAY_FLAG_NONE, 0xFF, ray);
    while (q.Proceed()) {}

    Hit h = (Hit)0;
    if (q.CommittedStatus() != COMMITTED_TRIANGLE_HIT) return h;

    h.hit = true;
    h.t = q.CommittedRayT();
    uint prim = q.CommittedPrimitiveIndex();
    uint3 idx = gIdx.Load3(prim * 12);
    float2 bc = q.CommittedTriangleBarycentrics();
    float3 w = float3(1 - bc.x - bc.y, bc.x, bc.y);

    float3 p0 = asfloat(gVerts.Load3(idx.x * 24)), n0 = asfloat(gVerts.Load3(idx.x * 24 + 12));
    float3 p1 = asfloat(gVerts.Load3(idx.y * 24)), n1 = asfloat(gVerts.Load3(idx.y * 24 + 12));
    float3 p2 = asfloat(gVerts.Load3(idx.z * 24)), n2 = asfloat(gVerts.Load3(idx.z * 24 + 12));

    h.P = p0 * w.x + p1 * w.y + p2 * w.z;
    h.N = normalize(n0 * w.x + n1 * w.y + n2 * w.z);
    h.Ng = normalize(cross(p1 - p0, p2 - p0));
    if (dot(h.Ng, d) > 0) h.Ng = -h.Ng;
    if (dot(h.N, d) > 0) h.N = -h.N;
    h.matId = gTriMat.Load(prim * 4);
    return h;
}

bool Occluded(float3 o, float3 d, float tmax)
{
    RayDesc ray;
    ray.Origin = o; ray.Direction = d; ray.TMin = 0.0; ray.TMax = tmax;
    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> q;
    q.TraceRayInline(gScene, RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH, 0xFF, ray);
    while (q.Proceed()) {}
    return q.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
}

struct Surface
{
    float3 diffuseColor;
    float3 f0;
    float  alpha;
    float  pSpec;
};

Surface MakeSurface(Material m, float3 P)
{
    float3 base = m.base;
    if (m.checker > 0.5)
    {
        int2 c = (int2)floor(P.xz * 1.0);
        float k = ((c.x + c.y) & 1) ? 1.0 : 0.25;
        base *= k;
    }
    Surface s;
    s.diffuseColor = base * (1 - m.metal);
    s.f0 = lerp(float3(0.04, 0.04, 0.04), base, m.metal);
    s.alpha = max(m.rough * m.rough, 0.002);
    s.pSpec = lerp(0.35, 1.0, m.metal);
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

bool SampleBsdf(Surface s, float3 N, float3 V, inout Rng rng, out float3 L)
{
    float3 T, B; Basis(N, T, B);
    float u1 = Next(rng), u2 = Next(rng), u3 = Next(rng);
    if (u3 < s.pSpec)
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

float2 ProjectToPixel(float4x4 vp, float3 P, uint2 dim)
{
    float4 c = mul(float4(P, 1), vp);
    float2 ndc = c.xy / c.w;
    return float2((ndc.x * 0.5 + 0.5) * dim.x, (0.5 - ndc.y * 0.5) * dim.y);
}

[numthreads(8, 8, 1)]
void PT(uint3 tid : SV_DispatchThreadID)
{
    if (tid.x >= renderW || tid.y >= renderH) return;
    uint2 px = tid.xy;
    Rng rng; rng.s = PcgHash(px.x + PcgHash(px.y + PcgHash(frame * 9781u + 1u)));

    float2 uv = (float2(px) + 0.5 + jitter) / float2(renderW, renderH);
    float2 ndc = float2(uv.x * 2 - 1, 1 - uv.y * 2);
    float3 dir = normalize(camFwd + camRight * (ndc.x * tanHalfFov * aspect) + camUp * (ndc.y * tanHalfFov));
    float3 org = camPos;

    float3 accum = 0;
    for (uint sIdx = 0; sIdx < spp; ++sIdx)
    {
    float3 radiance = 0, thr = 1;
    float lastPdf = 0;
    org = camPos; dir = normalize(camFwd + camRight * (ndc.x * tanHalfFov * aspect) + camUp * (ndc.y * tanHalfFov));

    for (uint bounce = 0; bounce <= maxBounces; ++bounce)
    {
        Hit h = Trace(org, dir, 1e4);
        if (!h.hit)
        {
            radiance += thr * SkyColor(dir);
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

        Material m = LoadMat(h.matId);
        float3 V = -dir;

        if (any(m.emission > 0))
        {
            float w = 1;
            if (bounce > 0)
            {
                float cosL = abs(dot(h.Ng, V));
                float pl = h.t * h.t / max(cosL * lightArea, 1e-6);
                w = lastPdf * lastPdf / (lastPdf * lastPdf + pl * pl);
            }
            radiance += thr * m.emission * w;
            if (bounce == 0 && sIdx == 0)
            {
                oDiffuse[px] = float4(0, 0, 0, 1);
                oSpecular[px] = float4(0, 0, 0, 1);
                oNormRgh[px] = float4(h.N, 1);
                oDepth[px] = dot(h.P - camPos, camFwd); oExpZ[px] = mul(float4(h.P, 1), prevViewProj).w;
                float2 cur = ProjectToPixel(viewProj, h.P, uint2(renderW, renderH));
                float2 prv = ProjectToPixel(prevViewProj, h.P, uint2(renderW, renderH));
                oMotion[px] = prv - cur;
            }
            break;
        }

        Surface s = MakeSurface(m, h.P);
        float NoV = saturate(dot(h.N, V));

        if (bounce == 0 && sIdx == 0)
        {
            oDiffuse[px] = float4(s.diffuseColor, 1);
            oSpecular[px] = float4(EnvBRDFApprox(s.f0, m.rough, NoV), 1);
            oNormRgh[px] = float4(h.N, m.rough);
            oDepth[px] = dot(h.P - camPos, camFwd); oExpZ[px] = mul(float4(h.P, 1), prevViewProj).w;
            float2 cur = ProjectToPixel(viewProj, h.P, uint2(renderW, renderH));
            float2 prv = ProjectToPixel(prevViewProj, h.P, uint2(renderW, renderH));
            oMotion[px] = prv - cur;
        }

        float3 Po = h.P + h.Ng * 2e-3;

        // Next-event estimation on the rectangular ceiling light.
        {
            float3 lp = lightCenter + float3((Next(rng) * 2 - 1) * lightHalf, 0, (Next(rng) * 2 - 1) * lightHalf);
            float3 toL = lp - Po;
            float dist2 = dot(toL, toL), dist = sqrt(dist2);
            float3 L = toL / dist;
            float cosL = L.y;
            if (cosL > 0 && dot(h.N, L) > 0 && dot(h.Ng, L) > 0)
            {
                if (!Occluded(Po, L, dist - 4e-3))
                {
                    float3 fCos; float pb;
                    EvalBsdf(s, h.N, V, L, fCos, pb);
                    float pl = dist2 / (cosL * lightArea);
                    float w = pl * pl / (pl * pl + pb * pb);
                    radiance += thr * fCos * lightRadiance / pl * w;
                }
            }
        }

        float3 L;
        if (!SampleBsdf(s, h.N, V, rng, L)) break;
        if (dot(L, h.Ng) <= 0) break;
        float3 fCos; float pdf;
        EvalBsdf(s, h.N, V, L, fCos, pdf);
        if (pdf < 1e-6) break;
        thr *= fCos / pdf;
        lastPdf = pdf;

        if (bounce >= 2)
        {
            float p = clamp(max(thr.r, max(thr.g, thr.b)), 0.1, 0.95);
            if (Next(rng) > p) break;
            thr /= p;
        }
        org = Po; dir = L;
    }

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


