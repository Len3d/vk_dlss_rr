// Dynamic scene content (training data for games / film style content, and the demo): animated objects with rigid motion and
// deformation (appended after the static geometry; separate BLAS, TLAS instance 1), PBR material parameter animation, UV
// transforms, procedural "video" textures, emission animation (intensity, colour, on/off, moving emitters) and environment
// rotation / intensity. Everything is a deterministic function of (seed, t), so references and noisy renders of a sequence
// match, and previous-frame positions (motion vectors of animated geometry) are exact.
// Texture / video / environment motion has no motion vectors (as in games: the denoiser must handle it).
#pragma once
#include "scene.h"

enum { kShSphere, kShBox, kShCyl, kShTorus, kShCloth, kShCount };
enum { kDfNone, kDfWave, kDfTwist, kDfPulse, kDfBend, kDfJelly, kDfFlag };
enum { kMoStill, kMoLinear, kMoCircle, kMoBounce, kMoFig8 };
enum { kMaHue, kMaRough, kMaMetal, kMaAlbedo, kMaCoat, kMaUvScroll, kMaUvRot, kMaUvScale, kMaVideo,
       kMaEmPulse, kMaEmFlicker, kMaEmOnOff, kMaEmHue, kMaEmTemp };

struct DynObj {
    std::vector<Vertex> rest; std::vector<uint32_t> idx;   // local space, bounding radius 1 before deformation
    uint32_t mat = 0, v0 = 0; int shape = 0, motion = 0, deform = 0;
    float size = 1, bound = 1;                             // world scale; bound: bounding-radius growth of the deformation
    XMFLOAT3 c0 = {}, dir = { 1, 0, 0 }; float amp = 0, amp2 = 0, w = 1, ph = 0;
    XMFLOAT4 q0 = { 0, 0, 0, 1 }; XMFLOAT3 spinAx = { 0, 1, 0 }, tumbleAx = { 1, 0, 0 }; float spin = 0, tumble = 0, tumbleW = 0;
    float dA = 0, dW = 1, dK = 1, dPh = 0;
};
struct MatAnim { uint32_t mat; int type; float rate, ph, amp, p[4]; };
struct AnimSet {
    bool on = false; uint32_t seed = 0;
    std::vector<DynObj> objs; std::vector<MatAnim> mats; std::vector<Mat> base;   // base: rest materials (static + dynamic)
    float envRate = 0, envScaleAmp = 0, envScaleW = 0, envPh = 0;                 // env rotation (degrees / s), intensity modulation
    uint32_t nDynV = 0, nDynT = 0;
    std::string desc;
};
struct StaticCounts { size_t v = 0, i = 0, tm = 0, mats = 0; uint32_t nOpaque = 0; };

static float AnimHash(uint32_t x) { x ^= x >> 16; x *= 0x7feb352d; x ^= x >> 15; x *= 0x846ca68b; x ^= x >> 16; return (x >> 8) / 16777216.0f; }
static float AnimNoise(float t, uint32_t k) { float f = floorf(t), u = t - f; u = u * u * (3 - 2 * u); return AnimHash((uint32_t)(int)f * 2654435761u + k) * (1 - u) + AnimHash((uint32_t)((int)f + 1) * 2654435761u + k) * u; }
static float Frac(float x) { return x - floorf(x); }

// ---------------------------------------------------------------- shapes
template <class F> static void AnimGrid(DynObj& o, int nu, int nv, F f, float su, float sv) {
    const uint32_t b = (uint32_t)o.rest.size();
    for (int j = 0; j <= nv; ++j) for (int i = 0; i <= nu; ++i) {
        Vertex x = {}; f(i / (float)nu, j / (float)nv, x.p, x.n); x.uv[0] = i / (float)nu * su; x.uv[1] = j / (float)nv * sv; o.rest.push_back(x);
    }
    for (int j = 0; j < nv; ++j) for (int i = 0; i < nu; ++i) {
        uint32_t a = b + j * (nu + 1) + i, c = a + nu + 1;
        const uint32_t tri[2][3] = { { a, c, a + 1 }, { a + 1, c, c + 1 } };
        for (auto& q : tri) {
            const float *p0 = o.rest[q[0]].p, *p1 = o.rest[q[1]].p, *p2 = o.rest[q[2]].p;
            float e1[3] = { p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2] }, e2[3] = { p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2] };
            float n[3] = { e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0] }, vn[3] = {};
            for (int k = 0; k < 3; ++k) for (int c3 = 0; c3 < 3; ++c3) vn[c3] += o.rest[q[k]].n[c3];
            const bool flip = n[0] * vn[0] + n[1] * vn[1] + n[2] * vn[2] < 0;   // winding follows the vertex normals (front = outside)
            o.idx.push_back(q[0]); o.idx.push_back(flip ? q[2] : q[1]); o.idx.push_back(flip ? q[1] : q[2]);
        }
    }
}
static void BuildShape(DynObj& o, int shape, SRng& r, float tile) {
    o.shape = shape; o.rest.clear(); o.idx.clear();
    const float PI = 3.14159265f;
    if (shape == kShSphere) {
        AnimGrid(o, 64, 32, [&](float u, float v, float* p, float* n) { float ph = 2 * PI * u, th = PI * v; n[0] = sinf(th) * cosf(ph); n[1] = cosf(th); n[2] = sinf(th) * sinf(ph); for (int k = 0; k < 3; ++k) p[k] = n[k]; }, 2 * tile, tile);
    } else if (shape == kShBox) {
        float e[3] = { r.R(0.4f, 1), r.R(0.4f, 1), r.R(0.4f, 1) }, l = sqrtf(e[0] * e[0] + e[1] * e[1] + e[2] * e[2]); for (float& x : e) x /= l;
        for (int a = 0; a < 3; ++a) for (int s = -1; s <= 1; s += 2) {
            const int b = (a + 1) % 3, c = (a + 2) % 3;
            AnimGrid(o, 10, 10, [&](float u, float v, float* p, float* n) { p[a] = s * e[a]; p[b] = (2 * u - 1) * e[b]; p[c] = (2 * v - 1) * e[c]; n[a] = (float)s; n[b] = n[c] = 0; }, 2 * e[b] * tile, 2 * e[c] * tile);
        }
    } else if (shape == kShCyl) {
        const float rr = r.R(0.35f, 0.85f), h = sqrtf(1 - rr * rr);
        AnimGrid(o, 64, 12, [&](float u, float v, float* p, float* n) { float ph = 2 * PI * u; p[0] = rr * cosf(ph); p[1] = h * (2 * v - 1); p[2] = rr * sinf(ph); n[0] = cosf(ph); n[1] = 0; n[2] = sinf(ph); }, 2 * PI * rr * tile, 2 * h * tile);
        for (int s = -1; s <= 1; s += 2)
            AnimGrid(o, 64, 6, [&](float u, float v, float* p, float* n) { float ph = 2 * PI * u, q = rr * (1 - v); p[0] = q * cosf(ph); p[1] = s * h; p[2] = q * sinf(ph); n[0] = n[2] = 0; n[1] = (float)s; }, 2 * PI * rr * tile, rr * tile);
    } else if (shape == kShTorus) {
        const float a = r.R(0.18f, 0.4f), R = 1 - a;
        AnimGrid(o, 72, 24, [&](float u, float v, float* p, float* n) {
            float al = 2 * PI * u, be = 2 * PI * v; n[0] = cosf(be) * cosf(al); n[1] = sinf(be); n[2] = cosf(be) * sinf(al);
            p[0] = (R + a * cosf(be)) * cosf(al); p[1] = a * sinf(be); p[2] = (R + a * cosf(be)) * sinf(al); }, 3 * tile, tile);
    } else {  // cloth / panel: unit square in the local xy plane facing +z
        const float h = 0.70710678f;
        AnimGrid(o, 32, 32, [&](float u, float v, float* p, float* n) { p[0] = (2 * u - 1) * h; p[1] = (1 - 2 * v) * h; p[2] = 0; n[0] = n[1] = 0; n[2] = 1; }, tile, tile);
    }
}

// local deformation field (p: rest position, radius <= 1)
static XMFLOAT3 Deform(const DynObj& o, XMFLOAT3 p, float t) {
    const float s = sinf(o.dW * t + o.dPh);
    switch (o.deform) {
    case kDfWave: { float f = 1 + o.dA * sinf(o.dK * 3.14159f * p.y + o.dW * t + o.dPh); return { p.x * f, p.y * f, p.z * f }; }
    case kDfTwist: { float a = o.dA * s * p.y, c = cosf(a), sn = sinf(a); return { p.x * c - p.z * sn, p.y, p.x * sn + p.z * c }; }
    case kDfPulse: { float k = 1 + o.dA * s; return { p.x * k, p.y / k, p.z * k }; }
    case kDfBend: return { p.x + o.dA * s * p.y * p.y, p.y, p.z };
    case kDfJelly: { float w = (p.y + 1) * 0.5f; return { p.x + o.dA * w * sinf(o.dW * t + o.dK * p.y + o.dPh), p.y, p.z + o.dA * w * cosf(1.3f * o.dW * t + o.dK * p.y + o.dPh) }; }
    case kDfFlag: { float w = (p.x + 0.70710678f) / 1.41421356f; return { p.x, p.y, p.z + o.dA * w * sinf(o.dK * 3.14159f * p.x - o.dW * t + o.dPh + 0.8f * p.y) }; }
    default: return p;
    }
}
static XMFLOAT3 AnimCenter(const DynObj& o, float t) {
    const float s = o.w * t + o.ph; XMFLOAT3 c = o.c0, d = o.dir, pp = { -d.z, 0, d.x };
    switch (o.motion) {
    case kMoLinear: { float a = o.amp * sinf(s); c.x += d.x * a; c.y += d.y * a; c.z += d.z * a; break; }
    case kMoCircle: c.x += o.amp * cosf(s); c.z += o.amp * sinf(s); c.y += o.amp2 * sinf(2 * s); break;
    case kMoBounce: { float a = o.amp * sinf(0.5f * s); c.x += d.x * a; c.z += d.z * a; c.y += o.amp2 * fabsf(sinf(s)); break; }
    case kMoFig8: { float a = o.amp * sinf(s), b = 0.5f * o.amp * sinf(2 * s); c.x += d.x * a + pp.x * b; c.z += d.z * a + pp.z * b; c.y += o.amp2 * sinf(s + 1.0f); break; }
    default: break;
    }
    return c;
}
static XMVECTOR AnimRot(const DynObj& o, float t) {
    XMVECTOR q = XMLoadFloat4(&o.q0);
    if (o.spin != 0) q = XMQuaternionMultiply(q, XMQuaternionRotationAxis(XMLoadFloat3(&o.spinAx), o.spin * t));
    if (o.tumble != 0) q = XMQuaternionMultiply(q, XMQuaternionRotationAxis(XMLoadFloat3(&o.tumbleAx), o.tumble * sinf(o.tumbleW * t)));
    return q;
}
// world-space vertices of one object at time t (normals through the deformation Jacobian's cofactor matrix)
static void EvalObj(const DynObj& o, float t, Vertex* out, XMFLOAT3* posOnly = nullptr) {
    const XMMATRIX R = XMMatrixRotationQuaternion(AnimRot(o, t)); const XMFLOAT3 c = AnimCenter(o, t); const float e = 1e-3f;
    for (size_t k = 0; k < o.rest.size(); ++k) {
        const Vertex& v = o.rest[k]; XMFLOAT3 p = { v.p[0], v.p[1], v.p[2] }, d = Deform(o, p, t);
        XMVECTOR P = XMVector3TransformNormal(XMLoadFloat3(&d), R) * o.size + XMLoadFloat3(&c);
        if (posOnly) { XMStoreFloat3(&posOnly[k], P); continue; }
        XMFLOAT3 n = { v.n[0], v.n[1], v.n[2] };
        if (o.deform != kDfNone) {
            auto D = [&](float dx, float dy, float dz) { return XMLoadFloat3(&Deform(o, { p.x + dx, p.y + dy, p.z + dz }, t)); };
            XMVECTOR a = (D(e, 0, 0) - D(-e, 0, 0)), b = (D(0, e, 0) - D(0, -e, 0)), cc = (D(0, 0, e) - D(0, 0, -e));
            XMVECTOR N = XMVector3Cross(b, cc) * n.x + XMVector3Cross(cc, a) * n.y + XMVector3Cross(a, b) * n.z;
            if (XMVectorGetX(XMVector3LengthSq(N)) > 1e-20f) XMStoreFloat3(&n, XMVector3Normalize(N));
        }
        Vertex& w = out[k]; XMStoreFloat3((XMFLOAT3*)w.p, P); XMStoreFloat3((XMFLOAT3*)w.n, XMVector3Normalize(XMVector3TransformNormal(XMLoadFloat3(&n), R)));
        w.uv[0] = v.uv[0]; w.uv[1] = v.uv[1];
    }
}
static void EvalVerts(const AnimSet& a, float t, std::vector<Vertex>& out) { out.resize(a.nDynV); for (auto& o : a.objs) EvalObj(o, t, &out[o.v0]); }
static void EvalPos(const AnimSet& a, float t, std::vector<XMFLOAT3>& out) { out.resize(std::max<uint32_t>(a.nDynV, 1)); for (auto& o : a.objs) EvalObj(o, t, nullptr, &out[o.v0]); }

// ---------------------------------------------------------------- materials / environment
static void EvalMats(const AnimSet& a, float t, std::vector<Mat>& out) {
    out = a.base;
    for (const MatAnim& m : a.mats) {
        Mat& x = out[m.mat]; const Mat& b = a.base[m.mat]; const float s = sinf(m.rate * t + m.ph), s01 = 0.5f + 0.5f * s;
        switch (m.type) {
        case kMaHue: { float c[3]; HsvToRgb(Frac(m.p[0] + m.rate * t), m.amp, 1, c); for (int k = 0; k < 3; ++k) x.base[k] = b.base[k] * c[k]; break; }
        case kMaRough: x.rough = std::clamp(m.p[0] + m.amp * s, 0.03f, 1.0f); break;
        case kMaMetal: x.metal = std::clamp(m.p[0] + m.amp * s, 0.0f, 1.0f); break;
        case kMaAlbedo: for (int k = 0; k < 3; ++k) x.base[k] = b.base[k] * (1 - m.amp * s01); break;
        case kMaCoat: x.coat = m.amp * s01; x.coatRough = m.p[0]; break;
        case kMaUvScroll: x.flags |= kMatUvXform; x.uvOff[0] = m.p[0] * t; x.uvOff[1] = m.p[1] * t; break;
        case kMaUvRot: { float an = m.amp * s + m.p[1] * t, c = cosf(an), sn = sinf(an); x.flags |= kMatUvXform;
                         x.uvM[0] = c; x.uvM[1] = -sn; x.uvM[2] = sn; x.uvM[3] = c; x.uvOff[0] = 0.5f - (c * 0.5f - sn * 0.5f); x.uvOff[1] = 0.5f - (sn * 0.5f + c * 0.5f); break; }
        case kMaUvScale: { float k = 1 + m.amp * s; x.flags |= kMatUvXform; x.uvM[0] = x.uvM[3] = k; x.uvM[1] = x.uvM[2] = 0; x.uvOff[0] = x.uvOff[1] = 0.5f - 0.5f * k; break; }
        case kMaVideo: x.videoT = m.rate * t + m.ph; break;
        case kMaEmPulse: for (int k = 0; k < 3; ++k) x.emis[k] = b.emis[k] * (1 - m.amp * s01); break;
        case kMaEmFlicker: { float f = 1 - m.amp * AnimNoise(m.rate * t, (uint32_t)(m.ph * 1000)); for (int k = 0; k < 3; ++k) x.emis[k] = b.emis[k] * f; break; }
        case kMaEmOnOff: { bool on = Frac(m.rate * t + m.ph) < m.p[0]; for (int k = 0; k < 3; ++k) x.emis[k] = b.emis[k] * (on ? 1 : m.amp); break; }
        case kMaEmHue: { float c[3], mx = std::max({ b.emis[0], b.emis[1], b.emis[2] }); HsvToRgb(Frac(m.p[0] + m.rate * t), m.amp, 1, c); for (int k = 0; k < 3; ++k) x.emis[k] = mx * c[k]; break; }
        case kMaEmTemp: { float c[3], l = Lum(b.emis); Blackbody(m.p[0] + m.p[1] * s, c); for (int k = 0; k < 3; ++k) x.emis[k] = l * c[k]; break; }
        }
    }
}
static float AnimEnvRot(const AnimSet& a, float t) { return a.on ? a.envRate * t : 0.f; }
static float AnimEnvScale(const AnimSet& a, float t) { return a.on && a.envScaleAmp > 0 ? 1 - a.envScaleAmp * (0.5f + 0.5f * sinf(a.envScaleW * t + a.envPh)) : 1.f; }

// ---------------------------------------------------------------- generation
// poses: camera trajectory (frame f at time f * dt) used for visibility / clearance; dur: animated time span to validate (s)
// backFrac: tolerated fraction of backface hits around an object (scenes with single-sided walls need more than 0.2)
static AnimSet GenAnim(const SceneData& s, const StaticCounts& sc, const CpuBvh& bvh, const Placer& pl, const std::vector<Pose>& poses, float dt, uint32_t seed, float dur, float backFrac = 0.2f) {
    AnimSet a; a.on = true; a.seed = seed; a.base.assign(s.mats.begin(), s.mats.begin() + sc.mats); const size_t nMats = sc.mats;
    SRng r(seed * 2246822519u + 77);
    char tmp[256];
    const size_t nStaticT = sc.tm;
    // per-material visible area and emissive power (static geometry)
    std::vector<double> area(nMats, 0.0);
    for (size_t t = 0; t < nStaticT; ++t) {
        XMVECTOR p0 = XMLoadFloat3((const XMFLOAT3*)s.v[s.i[3 * t]].p), p1 = XMLoadFloat3((const XMFLOAT3*)s.v[s.i[3 * t + 1]].p), p2 = XMLoadFloat3((const XMFLOAT3*)s.v[s.i[3 * t + 2]].p);
        area[s.tm[t]] += 0.5 * XMVectorGetX(XMVector3Length(XMVector3Cross(p1 - p0, p2 - p0)));
    }
    std::vector<int> texMats;  // opaque textured static materials (texture donors / UV animation)
    for (size_t m = 0; m < nMats; ++m) { const Mat& x = s.mats[m]; if (x.texBase >= 0 && x.alphaMode == kAlphaOpaque && x.transmission <= 0 && Lum(x.emis) <= 0 && area[m] > 0) texMats.push_back((int)m); }
    const bool otherLight = s.env.w != 0;

    // ---- animated objects
    const float sceneExt = std::max({ s.bmax.x - s.bmin.x, s.bmax.y - s.bmin.y, s.bmax.z - s.bmin.z });
    const int nObj = poses.empty() ? 0 : r.F() < 0.8f ? 1 + r.I(4) : 0;
    const int nCheck = 40; std::vector<std::vector<XMFLOAT3>> paths;  // sampled centres of placed objects
    std::vector<float> radii;
    for (int oi = 0; oi < nObj; ++oi) {
        bool placed = false;
        for (int tries = 0; tries < 60 && !placed; ++tries) {
            DynObj o; const int fr = r.I((int)poses.size()); const Pose& q = poses[fr];
            const XMFLOAT3 cam = { q.x, q.y, q.z }, d = Fwd(q.yaw + r.R(-0.45f, 0.45f), q.pitch + r.R(-0.3f, 0.15f));
            float th; if (!bvh.Ray(cam, d, 1e3f, th)) th = std::min(sceneExt * 0.3f, 8.f);
            if (th < 0.4f) continue;
            const float dist = th * r.R(0.3f, 0.7f);
            o.size = std::clamp(th * r.R(0.05f, 0.16f), 0.03f, 1.5f);
            const float us = r.F(); const int shape = us < 0.3f ? kShSphere : us < 0.5f ? kShBox : us < 0.65f ? kShCyl : us < 0.82f ? kShTorus : kShCloth;
            // material
            const float um = r.F(); Mat m = DefaultMat(); bool emissive = false; const char* mk = "pbr";
            float hsv[3] = { r.F(), r.R(0.0f, 0.9f), r.R(0.15f, 0.9f) }; HsvToRgb(hsv[0], hsv[1], hsv[2], m.base);
            m.rough = r.R(0.04f, 0.9f); m.metal = r.F() < 0.3f ? 1.f : 0.f; if (r.F() < 0.2f) { m.coat = 1; m.coatRough = r.R(0.0f, 0.2f); }
            float tile = r.R(1, 3);
            if (um < 0.3f && !texMats.empty()) {
                const Mat& src = s.mats[texMats[r.I((int)texMats.size())]]; m.texBase = src.texBase; m.texMR = src.texMR; m.texNrm = src.texNrm; m.normalScale = src.normalScale;
                m.base[0] = m.base[1] = m.base[2] = 1; m.metal = src.metal; m.rough = src.rough; mk = "tex";
            } else if (um < 0.5f) { m.video = 1 + r.I(7); m.flags |= kMatVideoBase; m.base[0] = m.base[1] = m.base[2] = r.R(0.6f, 1.0f); m.metal = 0; mk = "video"; }
            else if (um < 0.68f) {  // emitter: glowing primitive or video screen; rigid (the light CDF uses its rest shape)
                emissive = true; float c[3]; HsvToRgb(r.F(), r.R(0, 0.8f), 1, c); const float L = r.R(2.f, 25.f);
                for (int k = 0; k < 3; ++k) { m.emis[k] = c[k] * L / std::max(Lum(c), 1e-3f); m.base[k] = 0.02f; }
                if (r.F() < 0.5f) { m.video = 1 + r.I(7); m.flags |= kMatVideoEmis; mk = "screen"; } else mk = "emitter";
                m.metal = 0; m.rough = 0.5f;
            }
            BuildShape(o, emissive && strcmp(mk, "screen") == 0 && r.F() < 0.6f ? kShBox : shape, r, tile);
            // motion / deformation
            const float umo = r.F(); o.motion = umo < 0.15f ? kMoStill : umo < 0.4f ? kMoLinear : umo < 0.65f ? kMoCircle : umo < 0.85f ? kMoBounce : kMoFig8;
            o.w = r.R(0.5f, 3.0f); o.ph = r.R(0, 6.283f); o.amp = o.size * r.R(0.8f, 4.0f); o.amp2 = o.size * r.R(0.0f, 1.0f);
            { float an = r.R(0, 6.283f), el = o.motion == kMoLinear ? r.R(-0.5f, 0.5f) : 0.f; o.dir = { cosf(an) * cosf(el), sinf(el), sinf(an) * cosf(el) }; }
            if (!emissive && r.F() < (o.shape == kShCloth ? 0.9f : 0.5f)) {
                if (o.shape == kShCloth) o.deform = r.F() < 0.75f ? kDfFlag : kDfWave;
                else { const int df[5] = { kDfWave, kDfTwist, kDfPulse, kDfBend, kDfJelly }; o.deform = df[r.I(5)]; }
                o.dW = r.R(1.0f, 6.0f); o.dK = r.R(0.7f, 2.5f); o.dPh = r.R(0, 6.283f);
                o.dA = o.deform == kDfTwist ? r.R(0.4f, 1.5f) : o.deform == kDfFlag ? r.R(0.08f, 0.25f) : r.R(0.06f, 0.2f);
            }
            o.bound = o.deform == kDfTwist || o.deform == kDfNone ? 1.f : o.deform == kDfPulse ? 1 / (1 - o.dA) : o.deform == kDfJelly ? 1 + 1.42f * o.dA : 1 + o.dA;
            {   // orientation, spin, tumble
                XMFLOAT3 ax = { r.R(-1, 1), r.R(-1, 1), r.R(-1, 1) }; XMVECTOR A = XMVector3Normalize(XMLoadFloat3(&ax) + XMVectorSet(0, 1e-3f, 0, 0));
                XMStoreFloat4(&o.q0, o.shape == kShCloth ? XMQuaternionRotationAxis(XMVectorSet(0, 1, 0, 0), r.R(0, 6.283f)) : XMQuaternionRotationAxis(A, r.R(0, 6.283f)));
                const float u2 = r.F();
                if (o.shape != kShCloth && u2 < 0.6f) { o.spin = r.R(-3.f, 3.f); XMFLOAT3 sa = { r.R(-0.3f, 0.3f), 1, r.R(-0.3f, 0.3f) }; XMStoreFloat3(&o.spinAx, XMVector3Normalize(XMLoadFloat3(&sa))); }
                if (u2 > 0.4f) { o.tumble = r.R(0.2f, o.shape == kShCloth ? 0.5f : 1.2f); o.tumbleW = r.R(0.5f, 2.5f); XMFLOAT3 ta = { r.R(-1, 1), r.R(-0.2f, 0.2f), r.R(-1, 1) }; XMStoreFloat3(&o.tumbleAx, XMVector3Normalize(XMLoadFloat3(&ta) + XMVectorSet(1e-3f, 0, 0, 0))); }
            }
            const float R = o.size * o.bound;
            o.c0 = { cam.x + d.x * dist, cam.y + d.y * dist, cam.z + d.z * dist };
            if (o.motion == kMoBounce) {  // rest on the floor below
                float fy; uint32_t tri;
                if (!bvh.Ray(o.c0, { 0, -1, 0 }, 1e3f, fy, nullptr, &tri) || bvh.tn[tri].y < 0.7f) continue;
                o.c0.y -= fy - R * 1.02f; o.amp2 = o.size * r.R(0.5f, 2.5f);
            }
            // validate: clearance from static geometry along the whole motion, camera clearance, other objects
            std::vector<XMFLOAT3> path(nCheck); bool ok = true;
            const float span = std::min(std::max(dur, 0.5f), 12.f);
            for (int k = 0; k < nCheck && ok; ++k) {
                const float t = span * k / (nCheck - 1); path[k] = AnimCenter(o, t);
                ok = pl.Free(path[k], o.motion == kMoBounce ? R * 1.0f : R * 1.15f, nullptr, backFrac);
                for (size_t j = 0; j < paths.size() && ok; ++j) { XMVECTOR dd = XMLoadFloat3(&path[k]) - XMLoadFloat3(&paths[j][k]); ok = XMVectorGetX(XMVector3Length(dd)) > (R + radii[j]) * 1.1f; }
            }
            for (size_t f = 0; f < poses.size() && ok; f += 2) {
                const float t = f * dt; XMFLOAT3 c = AnimCenter(o, t); const Pose& p2 = poses[f];
                ok = sqrtf((c.x - p2.x) * (c.x - p2.x) + (c.y - p2.y) * (c.y - p2.y) + (c.z - p2.z) * (c.z - p2.z)) > R * 1.3f + 0.1f;
            }
            if (!ok) continue;
            if (o.motion == kMoBounce && o.deform == kDfNone && o.tumble == 0 && o.spin == 0) o.spin = r.R(-2.f, 2.f);  // bounce with some rotation
            o.mat = (uint32_t)a.base.size(); a.base.push_back(m);
            if (m.video) a.mats.push_back({ o.mat, kMaVideo, r.R(0.5f, 2.0f), r.R(0, 50), 0, {} });
            if (!emissive && r.F() < 0.3f) {  // PBR changes on the object itself
                const int ty = r.F() < 0.5f ? kMaRough : r.F() < 0.5f ? kMaHue : kMaMetal;
                a.mats.push_back({ o.mat, ty, r.R(0.3f, 2.0f), r.R(0, 6.283f), ty == kMaHue ? r.R(0.3f, 0.9f) : 0.45f, { ty == kMaHue ? r.F() : 0.5f } });
            }
            if (emissive && r.F() < 0.4f) a.mats.push_back({ o.mat, kMaEmPulse, r.R(1.f, 6.f), r.R(0, 6.283f), r.R(0.3f, 0.9f), {} });
            paths.push_back(path); radii.push_back(R);
            o.v0 = a.nDynV; a.nDynV += (uint32_t)o.rest.size(); a.nDynT += (uint32_t)o.idx.size() / 3;
            static const char* shn[] = { "sphere", "box", "cyl", "torus", "cloth" }; static const char* mon[] = { "still", "linear", "circle", "bounce", "fig8" };
            static const char* dfn[] = { "rigid", "wave", "twist", "pulse", "bend", "jelly", "flag" };
            sprintf_s(tmp, " obj(%s %s %s %s r%.2f)", shn[o.shape], mon[o.motion], dfn[o.deform], mk, o.size); a.desc += tmp;
            a.objs.push_back(std::move(o)); placed = true;
        }
    }

    // ---- static material animation: opaque visible materials, chosen by sqrt(area)
    if (r.F() < 0.6f) {
        std::vector<int> cand; std::vector<double> w; double tw = 0;
        for (size_t m = 0; m < nMats; ++m) { const Mat& x = s.mats[m]; if (area[m] <= 0 || x.alphaMode != kAlphaOpaque || x.transmission > 0 || Lum(x.emis) > 0) continue; cand.push_back((int)m); tw += sqrt(area[m]); w.push_back(tw); }
        const int n = cand.empty() ? 0 : 1 + r.I(3);
        for (int k = 0; k < n; ++k) {
            const float pick = r.F() * (float)tw; int m = cand.back(); for (size_t j = 0; j < w.size(); ++j) if (pick <= w[j]) { m = cand[j]; break; }
            const Mat& x = s.mats[m]; const bool tex = x.texBase >= 0;
            int ty; const float u = r.F();
            if (tex && u < 0.45f) ty = u < 0.2f ? kMaUvScroll : u < 0.33f ? kMaUvRot : kMaUvScale;
            else { const int ts[6] = { kMaHue, kMaRough, kMaMetal, kMaAlbedo, kMaCoat, kMaVideo }; ty = ts[r.I(6)]; }
            MatAnim ma = { (uint32_t)m, ty, r.R(0.3f, 2.5f), r.R(0, 6.283f), 0, {} };
            switch (ty) {
            case kMaHue: ma.amp = r.R(0.3f, 0.9f); ma.p[0] = r.F(); ma.rate = r.R(0.05f, 0.4f); break;
            case kMaRough: ma.p[0] = 0.5f; ma.amp = r.R(0.2f, 0.47f); break;
            case kMaMetal: ma.p[0] = 0.5f; ma.amp = 0.5f; break;
            case kMaAlbedo: ma.amp = r.R(0.3f, 0.8f); break;
            case kMaCoat: ma.amp = 1; ma.p[0] = r.R(0.0f, 0.15f); break;
            case kMaUvScroll: { float an = r.R(0, 6.283f), sp = r.R(0.05f, 0.6f); ma.p[0] = cosf(an) * sp; ma.p[1] = sinf(an) * sp; break; }
            case kMaUvRot: ma.amp = r.R(0.2f, 1.2f); ma.p[1] = r.F() < 0.5f ? r.R(-0.6f, 0.6f) : 0; break;
            case kMaUvScale: ma.amp = r.R(0.1f, 0.4f); break;
            case kMaVideo: a.base[m].video = 1 + r.I(7); a.base[m].flags |= kMatVideoBase; ma.rate = r.R(0.5f, 2.0f); ma.ph = r.R(0, 50); break;
            }
            a.mats.push_back(ma);
            static const char* tn[] = { "hue", "rough", "metal", "albedo", "coat", "uvscroll", "uvrot", "uvscale", "video" };
            sprintf_s(tmp, " mat%d(%s)", m, tn[ty]); a.desc += tmp;
        }
    }
    // ---- emission animation (static emitters, chosen by power)
    {
        std::vector<int> em; for (size_t m = 0; m < nMats; ++m) if (Lum(s.mats[m].emis) > 0 && area[m] > 0) em.push_back((int)m);
        std::sort(em.begin(), em.end(), [&](int x, int y) { return Lum(s.mats[x].emis) * area[x] > Lum(s.mats[y].emis) * area[y]; });
        if (!em.empty() && r.F() < 0.5f) {
            const int n = 1 + (em.size() > 1 && r.F() < 0.4f);
            for (int k = 0; k < n; ++k) {
                const int m = em[std::min<int>(r.I(std::min<int>((int)em.size(), 3)), (int)em.size() - 1)];
                const int ty = kMaEmPulse + r.I(5); MatAnim ma = { (uint32_t)m, ty, r.R(0.3f, 3.f), r.R(0, 6.283f), 0, {} };
                switch (ty) {
                case kMaEmPulse: ma.amp = r.R(0.3f, 0.9f); break;
                case kMaEmFlicker: ma.amp = r.R(0.3f, 0.9f); ma.rate = r.R(2.f, 12.f); break;
                case kMaEmOnOff: ma.amp = (otherLight || em.size() > 1) ? 0.f : 0.15f; ma.rate = r.R(0.2f, 1.0f); ma.p[0] = r.R(0.35f, 0.75f); break;
                case kMaEmHue: ma.amp = r.R(0.4f, 1.0f); ma.p[0] = r.F(); ma.rate = r.R(0.05f, 0.4f); break;
                case kMaEmTemp: ma.p[0] = r.R(3500.f, 6000.f); ma.p[1] = r.R(1000.f, 2500.f); ma.rate = r.R(0.2f, 1.5f); break;
                }
                a.mats.push_back(ma);
                static const char* tn[] = { "pulse", "flicker", "onoff", "hue", "temp" };
                sprintf_s(tmp, " light%d(%s)", m, tn[ty - kMaEmPulse]); a.desc += tmp;
            }
        }
    }
    // ---- environment
    if (s.env.w && r.F() < 0.4f) {
        if (r.F() < 0.7f) { a.envRate = r.R(3.f, 20.f) * (r.F() < 0.5f ? -1 : 1); sprintf_s(tmp, " env(rot %.0f/s)", a.envRate); a.desc += tmp; }
        if (r.F() < 0.5f) { a.envScaleAmp = r.R(0.3f, 0.8f); a.envScaleW = r.R(0.3f, 2.f); a.envPh = r.R(0, 6.283f); sprintf_s(tmp, " env(scale %.2f)", a.envScaleAmp); a.desc += tmp; }
    }
    if (a.desc.empty()) a.desc = " none";
    return a;
}

// Appends the animated objects to the scene (after the static range, restored first) and rebuilds the light list.
// Triangles >= counts.tm are animated; their vertices start at counts.v.
static void AppendAnim(SceneData& s, const StaticCounts& c, const AnimSet& a) {
    s.v.resize(c.v); s.i.resize(c.i); s.tm.resize(c.tm); s.mats.resize(c.mats); s.nOpaque = c.nOpaque;
    if (!a.on) { BuildLights(s, false); return; }
    for (size_t m = c.mats; m < a.base.size(); ++m) s.mats.push_back(a.base[m]);
    std::vector<Vertex> v; EvalVerts(a, 0, v);   // rest-time geometry: emitters are rigid, so the light pdfs stay valid
    for (auto& o : a.objs) {
        for (size_t k = 0; k < o.rest.size(); ++k) s.v.push_back(v[o.v0 + k]);
        for (uint32_t x : o.idx) s.i.push_back((uint32_t)c.v + o.v0 + x);
        for (size_t t = 0; t < o.idx.size() / 3; ++t) s.tm.push_back(o.mat);
    }
    BuildLights(s, false);
}
