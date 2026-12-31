// Scene system: built-in Cornell room, OBJ (tinyobj) / glTF (cgltf) loading with stb_image textures, procedural rooms,
// emissive-triangle light list, HDRI importance-sampling tables, CPU BVH for camera placement and collision-aware trajectories.
#pragma once
#include <string>
#include <vector>
#include <map>
#include <tuple>
#include <unordered_map>
#include <functional>
#include <filesystem>
#include <cmath>
#include <cstdint>
#include <algorithm>
#include <DirectXMath.h>

#pragma warning(push)
#pragma warning(disable : 4244 4267 4996 4456 4457 4100 4505 4701 4702 4703 4706)
#define TINYOBJLOADER_IMPLEMENTATION
#include "tiny_obj_loader.h"
#define CGLTF_IMPLEMENTATION
#include "cgltf.h"
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#pragma warning(pop)

using namespace DirectX;
namespace fs = std::filesystem;

struct Vertex { float p[3]; float n[3]; float uv[2]; };
// texture indices are -1 when unused; texMR: glTF layout (G = roughness, B = metalness)
// transmission > 0: dielectric (glass) lobe with index ior; sigma: interior absorption coefficient (1 / scene unit), flags bit 0: thin-walled
// coat > 0: clear coat (ior 1.5) with roughness coatRough over the base BRDF
struct Mat {
    float base[3]; float metal; float emis[3]; float rough; float checker; int32_t texBase, texMR, texNrm; int32_t texEmis; uint32_t alphaMode; float alphaCutoff; float normalScale;
    float transmission, ior, coat, coatRough; float sigma[3]; uint32_t flags;
    // animation (anim.h): uv' = uvM * uv + uvOff when flags & kMatUvXform; video: procedural animated pattern id (0 = none) at time videoT,
    // multiplied into the base colour (kMatVideoBase) and/or the emission (kMatVideoEmis)
    float uvM[4]; float uvOff[2]; uint32_t video; float videoT;
};
static_assert(sizeof(Vertex) == 32 && sizeof(Mat) == 128, "GPU layout");
enum { kAlphaOpaque = 0, kAlphaMask = 1, kAlphaInvisible = 2, kAlphaCoverage = 3 };  // coverage: constant opacity alphaCutoff, stochastic
enum { kMatThin = 1, kMatUvXform = 2, kMatVideoEmis = 4, kMatVideoBase = 8 };
enum TexKind { kTexBase, kTexMR, kTexNormal, kTexEmis };

struct TexImage { uint32_t w = 0, h = 0; bool srgb = true; std::vector<std::vector<uint8_t>> mips; float avgLum = 1; bool cutout = false; };
struct LightTri { uint32_t tri; float cdf; };
struct EnvMap { uint32_t w = 0, h = 0; std::vector<float> rgba; std::vector<float> dist; std::string path; };
struct Pose { float x, y, z, yaw, pitch; };

struct SceneData {
    std::vector<Vertex> v; std::vector<uint32_t> i; std::vector<uint32_t> tm; // tm: material per triangle
    std::vector<Mat> mats; std::vector<TexImage> tex; std::map<std::string, int> texCache;
    // built by Finalize(): triangles [0, nOpaque) are opaque, the rest alpha-tested; triInfo = (material, light-selection pdf per unit area) per triangle
    std::vector<uint32_t> triInfo; std::vector<LightTri> lights; uint32_t nOpaque = 0;
    EnvMap env; float envScale = 1;
    bool cornell = false;
    XMFLOAT3 bmin = { 0, 0, 0 }, bmax = { 0, 0, 0 };
    std::string name;
    Pose start = { 0.0f, 1.5f, 2.6f, 0.0f, -0.05f };
    XMFLOAT3 focus = {}; float focusR = 0; // > 0: single-object showcase, cameras orbit the focus sphere
};

static int g_texMax = 1024;        // textures are box-downsampled until they fit
static float g_minEnclosed = 0.5f; // camera placement: minimum fraction of probe rays that must hit geometry (1 = fully enclosed interior)

// ---------------------------------------------------------------- small helpers
struct SRng {
    uint32_t s;
    explicit SRng(uint32_t seed) : s(seed * 2654435761u + 0x9E3779B9u) { for (int k = 0; k < 4; ++k) Next(); }
    uint32_t Next() { s = s * 1664525u + 1013904223u; uint32_t x = s; x ^= x >> 15; x *= 2246822519u; x ^= x >> 13; x *= 3266489917u; x ^= x >> 16; return x; }
    float F() { return (Next() >> 8) / 16777216.0f; }
    float R(float a, float b) { return a + (b - a) * F(); }
    int I(int n) { return (int)(F() * n) % std::max(n, 1); }
};
static float Lum(const float* c) { return 0.2126f * c[0] + 0.7152f * c[1] + 0.0722f * c[2]; }
static std::string Lower(std::string s) { for (auto& c : s) c = (char)tolower((unsigned char)c); return s; }

static float s_s2l[256];
static void InitSrgbLut() { static bool done = false; if (done) return; done = true; for (int i = 0; i < 256; ++i) { float c = i / 255.0f; s_s2l[i] = c <= 0.04045f ? c / 12.92f : powf((c + 0.055f) / 1.055f, 2.4f); } }
static uint8_t L2S(float l) { l = std::clamp(l, 0.0f, 1.0f); float s = l <= 0.0031308f ? l * 12.92f : 1.055f * powf(l, 1 / 2.4f) - 0.055f; return (uint8_t)(s * 255 + 0.5f); }

static std::vector<uint8_t> Half(const std::vector<uint8_t>& src, uint32_t w, uint32_t h, bool srgb, uint32_t& ow, uint32_t& oh) {
    ow = std::max(1u, w / 2); oh = std::max(1u, h / 2); std::vector<uint8_t> d((size_t)ow * oh * 4);
    for (uint32_t y = 0; y < oh; ++y) for (uint32_t x = 0; x < ow; ++x) {
        uint32_t x0 = std::min(2 * x, w - 1), x1 = std::min(2 * x + 1, w - 1), y0 = std::min(2 * y, h - 1), y1 = std::min(2 * y + 1, h - 1);
        const uint8_t* p[4] = { &src[((size_t)y0 * w + x0) * 4], &src[((size_t)y0 * w + x1) * 4], &src[((size_t)y1 * w + x0) * 4], &src[((size_t)y1 * w + x1) * 4] };
        uint8_t* o = &d[((size_t)y * ow + x) * 4];
        for (int c = 0; c < 4; ++c) {
            if (srgb && c < 3) o[c] = L2S(0.25f * (s_s2l[p[0][c]] + s_s2l[p[1][c]] + s_s2l[p[2][c]] + s_s2l[p[3][c]]));
            else o[c] = (uint8_t)((p[0][c] + p[1][c] + p[2][c] + p[3][c] + 2) / 4);
        }
    }
    return d;
}

// Takes ownership of an RGBA8 image (nch = channel count in the file) and appends it to the scene's texture list.
static int FinishTexture(SceneData& s, const std::string& key, std::vector<uint8_t> px, uint32_t w, uint32_t h, int nch, TexKind kind) {
    InitSrgbLut();
    TexImage t; t.srgb = kind == kTexBase || kind == kTexEmis;
    if (kind == kTexNormal) {
        // bump/height maps (grey) are converted to tangent-space normal maps; real normal maps are blue-dominant
        double dr = 0, db = 0, mb = 0; size_t n = (size_t)w * h, step = std::max<size_t>(1, n / 4096), cnt = 0;
        for (size_t k = 0; k < n; k += step, ++cnt) { const uint8_t* p = &px[k * 4]; dr += fabs(p[0] - p[1]); db += fabs(p[1] - p[2]); mb += p[2]; }
        bool height = nch <= 2 || (dr / cnt < 4 && db / cnt < 4) || mb / cnt < 160;
        if (height) {
            std::vector<uint8_t> o(px.size()); const float k = 6.0f / 255.0f;
            auto H = [&](int x, int y) { x = (x + (int)w) % (int)w; y = (y + (int)h) % (int)h; return (float)px[((size_t)y * w + x) * 4]; };
            for (uint32_t y = 0; y < h; ++y) for (uint32_t x = 0; x < w; ++x) {
                float gx = (H(x + 1, y) - H(x - 1, y)) * 0.5f * k, gy = (H(x, y + 1) - H(x, y - 1)) * 0.5f * k; // gy: image-down gradient
                float nx = -gx, ny = gy, nz = 1, l = sqrtf(nx * nx + ny * ny + nz * nz);
                uint8_t* q = &o[((size_t)y * w + x) * 4]; q[0] = (uint8_t)((nx / l * 0.5f + 0.5f) * 255); q[1] = (uint8_t)((ny / l * 0.5f + 0.5f) * 255); q[2] = (uint8_t)((nz / l * 0.5f + 0.5f) * 255); q[3] = 255;
            }
            px.swap(o);
        }
    }
    while (std::max(w, h) > (uint32_t)g_texMax) { uint32_t nw, nh; px = Half(px, w, h, t.srgb, nw, nh); w = nw; h = nh; }
    if (kind == kTexBase) { size_t c = 0, n = (size_t)w * h; for (size_t k = 0; k < n; ++k) c += px[k * 4 + 3] < 128; t.cutout = c > n / 1000; }
    t.w = w; t.h = h; t.mips.push_back(std::move(px));
    while (w > 1 || h > 1) { uint32_t nw, nh; auto m = Half(t.mips.back(), w, h, t.srgb, nw, nh); t.mips.push_back(std::move(m)); w = nw; h = nh; }
    const uint8_t* top = t.mips.back().data(); float c[3] = { t.srgb ? s_s2l[top[0]] : top[0] / 255.f, t.srgb ? s_s2l[top[1]] : top[1] / 255.f, t.srgb ? s_s2l[top[2]] : top[2] / 255.f };
    t.avgLum = Lum(c);
    s.tex.push_back(std::move(t)); int id = (int)s.tex.size() - 1; s.texCache[key] = id; return id;
}

static int AddTextureFile(SceneData& s, const std::string& path, TexKind kind, const std::string& alphaPath = "") {
    std::string key = Lower(path) + "|" + Lower(alphaPath) + "|" + std::to_string((int)kind);
    auto it = s.texCache.find(key); if (it != s.texCache.end()) return it->second;
    int w, h, n; uint8_t* d = stbi_load(path.c_str(), &w, &h, &n, 4);
    if (!d) { printf("  texture load failed: %s (%s)\n", path.c_str(), stbi_failure_reason()); s.texCache[key] = -1; return -1; }
    std::vector<uint8_t> px(d, d + (size_t)w * h * 4); stbi_image_free(d);
    if (!alphaPath.empty()) {
        int aw, ah, an; uint8_t* a = stbi_load(alphaPath.c_str(), &aw, &ah, &an, 4);
        if (a) {
            for (int y = 0; y < h; ++y) for (int x = 0; x < w; ++x) { const uint8_t* q = &a[(((size_t)y * ah / h) * aw + (size_t)x * aw / w) * 4]; px[((size_t)y * w + x) * 4 + 3] = an == 4 || an == 2 ? q[3] : q[0]; }
            stbi_image_free(a);
        }
    }
    return FinishTexture(s, key, std::move(px), w, h, n, kind);
}
static int AddTextureMem(SceneData& s, const std::string& key0, const uint8_t* data, size_t size, TexKind kind) {
    std::string key = key0 + "|" + std::to_string((int)kind);
    auto it = s.texCache.find(key); if (it != s.texCache.end()) return it->second;
    int w, h, n; uint8_t* d = stbi_load_from_memory(data, (int)size, &w, &h, &n, 4);
    if (!d) { printf("  embedded texture decode failed: %s (%s)\n", key0.c_str(), stbi_failure_reason()); s.texCache[key] = -1; return -1; }
    std::vector<uint8_t> px(d, d + (size_t)w * h * 4); stbi_image_free(d);
    return FinishTexture(s, key, std::move(px), w, h, n, kind);
}

static Mat DefaultMat() { Mat m = {}; m.base[0] = m.base[1] = m.base[2] = 0.7f; m.rough = 0.7f; m.texBase = m.texMR = m.texNrm = m.texEmis = -1; m.alphaCutoff = 0.5f; m.normalScale = 1; m.ior = 1.5f; m.uvM[0] = m.uvM[3] = 1; return m; }

// ---------------------------------------------------------------- built-in geometry helpers
static void AddQuad(SceneData& s, XMFLOAT3 a, XMFLOAT3 b, XMFLOAT3 c, XMFLOAT3 d, XMFLOAT3 n, uint32_t m, float tile = 0) {
    uint32_t base = (uint32_t)s.v.size();
    float lu = 1, lv = 1;
    if (tile > 0) { XMVECTOR A = XMLoadFloat3(&a); lu = XMVectorGetX(XMVector3Length(XMLoadFloat3(&b) - A)) / tile; lv = XMVectorGetX(XMVector3Length(XMLoadFloat3(&d) - A)) / tile; }
    const float uv[4][2] = { { 0, lv }, { lu, lv }, { lu, 0 }, { 0, 0 } };
    int k = 0; for (auto& p : { a, b, c, d }) { s.v.push_back({ { p.x, p.y, p.z }, { n.x, n.y, n.z }, { uv[k][0], uv[k][1] } }); ++k; }
    for (uint32_t q : { 0u, 1u, 2u, 0u, 2u, 3u }) s.i.push_back(base + q);
    s.tm.push_back(m); s.tm.push_back(m);
}
static void AddBox(SceneData& s, XMFLOAT3 c, XMFLOAT3 h, float yaw, uint32_t m, float tile = 0) {
    XMMATRIX R = XMMatrixRotationY(yaw);
    auto P = [&](float x, float y, float z) { XMFLOAT3 o; XMStoreFloat3(&o, XMVector3Transform(XMVectorSet(x * h.x, y * h.y, z * h.z, 1), R) + XMVectorSet(c.x, c.y, c.z, 0)); return o; };
    auto N = [&](float x, float y, float z) { XMFLOAT3 o; XMStoreFloat3(&o, XMVector3TransformNormal(XMVectorSet(x, y, z, 0), R)); return o; };
    AddQuad(s, P(-1,-1, 1), P( 1,-1, 1), P( 1, 1, 1), P(-1, 1, 1), N(0, 0, 1), m, tile);
    AddQuad(s, P( 1,-1,-1), P(-1,-1,-1), P(-1, 1,-1), P( 1, 1,-1), N(0, 0,-1), m, tile);
    AddQuad(s, P( 1,-1, 1), P( 1,-1,-1), P( 1, 1,-1), P( 1, 1, 1), N(1, 0, 0), m, tile);
    AddQuad(s, P(-1,-1,-1), P(-1,-1, 1), P(-1, 1, 1), P(-1, 1,-1), N(-1,0, 0), m, tile);
    AddQuad(s, P(-1, 1, 1), P( 1, 1, 1), P( 1, 1,-1), P(-1, 1,-1), N(0, 1, 0), m, tile);
    AddQuad(s, P(-1,-1,-1), P( 1,-1,-1), P( 1,-1, 1), P(-1,-1, 1), N(0,-1, 0), m, tile);
}
static void AddSphere(SceneData& s, XMFLOAT3 c, float r, uint32_t m, int stacks = 48, int slices = 96, float tile = 0) {
    uint32_t base = (uint32_t)s.v.size(); float su = tile > 0 ? XM_2PI * r / tile : 1, sv = tile > 0 ? XM_PI * r / tile : 1;
    for (int i = 0; i <= stacks; ++i) {
        float th = XM_PI * i / stacks;
        for (int j = 0; j <= slices; ++j) {
            float ph = XM_2PI * j / slices;
            float nx = sinf(th) * cosf(ph), ny = cosf(th), nz = sinf(th) * sinf(ph);
            s.v.push_back({ { c.x + r * nx, c.y + r * ny, c.z + r * nz }, { nx, ny, nz }, { su * j / slices, sv * i / stacks } });
        }
    }
    for (int i = 0; i < stacks; ++i)
        for (int j = 0; j < slices; ++j) {
            uint32_t a = base + i * (slices + 1) + j, b = a + slices + 1;
            for (uint32_t k : { a, b, a + 1, a + 1, b, b + 1 }) s.i.push_back(k);
            s.tm.push_back(m); s.tm.push_back(m);
        }
}
static void AddCylinder(SceneData& s, XMFLOAT3 c, float r, float hh, uint32_t m, int slices = 64, float tile = 0) {
    uint32_t base = (uint32_t)s.v.size(); float su = tile > 0 ? XM_2PI * r / tile : 1, sv = tile > 0 ? 2 * hh / tile : 1;
    for (int j = 0; j <= slices; ++j) {
        float ph = XM_2PI * j / slices, nx = cosf(ph), nz = sinf(ph);
        s.v.push_back({ { c.x + r * nx, c.y - hh, c.z + r * nz }, { nx, 0, nz }, { su * j / slices, sv } });
        s.v.push_back({ { c.x + r * nx, c.y + hh, c.z + r * nz }, { nx, 0, nz }, { su * j / slices, 0 } });
    }
    for (int j = 0; j < slices; ++j) { uint32_t a = base + 2 * j; for (uint32_t k : { a, a + 1, a + 2, a + 2, a + 1, a + 3 }) s.i.push_back(k); s.tm.push_back(m); s.tm.push_back(m); }
    for (int cap = 0; cap < 2; ++cap) { // fans
        float y = cap ? c.y + hh : c.y - hh, ny = cap ? 1.f : -1.f; uint32_t ctr = (uint32_t)s.v.size(); s.v.push_back({ { c.x, y, c.z }, { 0, ny, 0 }, { 0.5f, 0.5f } });
        for (int j = 0; j <= slices; ++j) { float ph = XM_2PI * j / slices; s.v.push_back({ { c.x + r * cosf(ph), y, c.z + r * sinf(ph) }, { 0, ny, 0 }, { 0.5f + 0.5f * cosf(ph), 0.5f + 0.5f * sinf(ph) } }); }
        for (int j = 0; j < slices; ++j) { s.i.push_back(ctr); s.i.push_back(ctr + 1 + j + (cap ? 1 : 0)); s.i.push_back(ctr + 1 + j + (cap ? 0 : 1)); s.tm.push_back(m); }
    }
}

static const float kRoomX = 2.5f, kRoomH = 3.5f, kRoomZ = 3.0f;
static const XMFLOAT3 kLightCenter = { 0.0f, kRoomH - 0.01f, -0.3f };
static const float kLightHalf = 0.6f;
static const XMFLOAT3 kLightRadiance = { 14.0f, 12.5f, 10.0f };

static void BuildCornell(SceneData& s) {
    s.cornell = true; s.name = "cornell";
    auto M = [&](float r, float g, float b, float metal, float rough, float er = 0, float eg = 0, float eb = 0, float chk = 0) {
        Mat m = DefaultMat(); m.base[0] = r; m.base[1] = g; m.base[2] = b; m.metal = metal; m.rough = rough;
        m.emis[0] = er; m.emis[1] = eg; m.emis[2] = eb; m.checker = chk; s.mats.push_back(m);
    };
    M(0.75f, 0.75f, 0.75f, 0, 0.9f);                                   // 0 white
    M(0.65f, 0.08f, 0.06f, 0, 0.9f);                                   // 1 red
    M(0.10f, 0.50f, 0.10f, 0, 0.9f);                                   // 2 green
    M(0.80f, 0.80f, 0.80f, 0, 0.10f, 0, 0, 0, 1);                      // 3 glossy checker floor
    M(0, 0, 0, 0, 1, kLightRadiance.x, kLightRadiance.y, kLightRadiance.z); // 4 light
    M(1.00f, 0.78f, 0.34f, 1, 0.04f);                                  // 5 gold mirror
    M(0.10f, 0.30f, 0.90f, 0, 0.20f);                                  // 6 blue plastic
    M(0.90f, 0.90f, 0.92f, 1, 0.28f);                                  // 7 brushed silver
    M(0.80f, 0.80f, 0.78f, 0, 0.55f);                                  // 8 box
    const float X = kRoomX, H = kRoomH, Z = kRoomZ;
    AddQuad(s, { -X, 0, Z }, { X, 0, Z }, { X, 0, -Z }, { -X, 0, -Z }, { 0, 1, 0 }, 3);   // floor
    AddQuad(s, { -X, H, -Z }, { X, H, -Z }, { X, H, Z }, { -X, H, Z }, { 0, -1, 0 }, 0);  // ceiling
    AddQuad(s, { -X, 0, -Z }, { X, 0, -Z }, { X, H, -Z }, { -X, H, -Z }, { 0, 0, 1 }, 0); // back
    AddQuad(s, { X, 0, Z }, { -X, 0, Z }, { -X, H, Z }, { X, H, Z }, { 0, 0, -1 }, 0);    // front
    AddQuad(s, { -X, 0, Z }, { -X, 0, -Z }, { -X, H, -Z }, { -X, H, Z }, { 1, 0, 0 }, 1); // left (red)
    AddQuad(s, { X, 0, -Z }, { X, 0, Z }, { X, H, Z }, { X, H, -Z }, { -1, 0, 0 }, 2);    // right (green)
    const XMFLOAT3 lc = kLightCenter; const float lh = kLightHalf;
    AddQuad(s, { lc.x - lh, lc.y, lc.z + lh }, { lc.x + lh, lc.y, lc.z + lh }, { lc.x + lh, lc.y, lc.z - lh }, { lc.x - lh, lc.y, lc.z - lh }, { 0, -1, 0 }, 4);
    AddSphere(s, { -1.1f, 0.7f, -0.9f }, 0.7f, 5);
    AddSphere(s, { 1.2f, 0.5f, 0.3f }, 0.5f, 6);
    AddSphere(s, { -0.2f, 0.35f, 0.8f }, 0.35f, 7);
    AddBox(s, { 1.0f, 1.0f, -1.8f }, { 0.5f, 1.0f, 0.5f }, 0.45f, 8);
}

// ---------------------------------------------------------------- OBJ
static std::string FixPath(const std::string& dir, std::string n) {
    for (auto& c : n) if (c == '\\') c = '/';
    while (!n.empty() && (n.back() == ' ' || n.back() == '\r')) n.pop_back();
    if (n.empty()) return "";
    fs::path p = fs::path(dir) / n; if (fs::exists(p)) return p.string();
    fs::path q = fs::path(dir) / fs::path(n).filename(); if (fs::exists(q)) return q.string();
    return p.string();
}

static bool LoadObj(SceneData& s, const std::string& path, const XMMATRIX& M, float emisScale) {
    tinyobj::ObjReaderConfig cfg; cfg.triangulate = true; cfg.vertex_color = false; cfg.mtl_search_path = fs::path(path).parent_path().string();
    tinyobj::ObjReader r;
    if (!r.ParseFromFile(path, cfg)) { printf("OBJ load failed: %s\n%s\n", path.c_str(), r.Error().c_str()); return false; }
    const auto& at = r.GetAttrib(); const auto& shapes = r.GetShapes(); const auto& mtls = r.GetMaterials();
    const std::string dir = cfg.mtl_search_path;
    uint32_t mbase = (uint32_t)s.mats.size();
    for (auto& om : mtls) {
        Mat m = DefaultMat();
        for (int c = 0; c < 3; ++c) { m.base[c] = (float)om.diffuse[c]; m.emis[c] = (float)om.emission[c] * emisScale; }
        float ks = std::max({ (float)om.specular[0], (float)om.specular[1], (float)om.specular[2] });
        float ap = sqrtf(2.0f / ((float)om.shininess + 2.0f)); m.rough = std::clamp(sqrtf(ap), 0.08f, 1.0f);
        if (ks < 0.01f) m.rough = std::max(m.rough, 0.7f);
        if (om.roughness > 0) m.rough = std::clamp((float)om.roughness, 0.03f, 1.0f);
        if (om.metallic > 0) m.metal = (float)om.metallic;
        else if (Lum(m.base) < 0.05f && ks > 0.3f && om.diffuse_texname.empty()) { m.metal = 1; for (int c = 0; c < 3; ++c) m.base[c] = (float)om.specular[c]; }
        std::string alpha = om.alpha_texname.empty() ? "" : FixPath(dir, om.alpha_texname);
        if (!om.diffuse_texname.empty()) {
            m.texBase = AddTextureFile(s, FixPath(dir, om.diffuse_texname), kTexBase, alpha);
            if (m.texBase >= 0 && Lum(m.base) < 0.01f) m.base[0] = m.base[1] = m.base[2] = 1;
        }
        std::string nrm = !om.normal_texname.empty() ? om.normal_texname : om.bump_texname;
        if (!nrm.empty()) m.texNrm = AddTextureFile(s, FixPath(dir, nrm), kTexNormal);
        // photogrammetry scans ship map_Ke == map_Kd (baked lighting, meant to be unlit): treat as plain diffuse
        bool baked = !om.emissive_texname.empty() && Lower(om.emissive_texname) == Lower(om.diffuse_texname);
        if (baked) { m.emis[0] = m.emis[1] = m.emis[2] = 0; }
        else if (!om.emissive_texname.empty()) { m.texEmis = AddTextureFile(s, FixPath(dir, om.emissive_texname), kTexEmis); if (m.texEmis >= 0 && Lum(m.emis) <= 0) m.emis[0] = m.emis[1] = m.emis[2] = emisScale; }
        if (m.texBase >= 0 && s.tex[m.texBase].cutout) m.alphaMode = kAlphaMask;
        else if (om.dissolve < 0.5f && alpha.empty()) m.alphaMode = kAlphaInvisible;
        s.mats.push_back(m);
    }
    uint32_t mdef = (uint32_t)s.mats.size(); s.mats.push_back(DefaultMat());
    XMMATRIX NM = XMMatrixTranspose(XMMatrixInverse(nullptr, M));
    struct KeyH { size_t operator()(const tinyobj::index_t& k) const { return ((size_t)k.vertex_index * 73856093u) ^ ((size_t)k.normal_index * 19349663u) ^ ((size_t)k.texcoord_index * 83492791u); } };
    struct KeyE { bool operator()(const tinyobj::index_t& a, const tinyobj::index_t& b) const { return a.vertex_index == b.vertex_index && a.normal_index == b.normal_index && a.texcoord_index == b.texcoord_index; } };
    std::unordered_map<tinyobj::index_t, uint32_t, KeyH, KeyE> map;
    auto pos = [&](int vi) { XMFLOAT3 o; XMStoreFloat3(&o, XMVector3Transform(XMVectorSet(at.vertices[3 * vi], at.vertices[3 * vi + 1], at.vertices[3 * vi + 2], 1), M)); return o; };
    size_t tris0 = s.tm.size();
    for (auto& sh : shapes) {
        size_t off = 0;
        for (size_t f = 0; f < sh.mesh.num_face_vertices.size(); ++f) {
            int fv = sh.mesh.num_face_vertices[f]; if (fv != 3) { off += fv; continue; }
            tinyobj::index_t id[3] = { sh.mesh.indices[off], sh.mesh.indices[off + 1], sh.mesh.indices[off + 2] }; off += 3;
            int mid = sh.mesh.material_ids.empty() ? -1 : sh.mesh.material_ids[f];
            XMFLOAT3 P[3] = { pos(id[0].vertex_index), pos(id[1].vertex_index), pos(id[2].vertex_index) };
            XMVECTOR fn = XMVector3Cross(XMLoadFloat3(&P[1]) - XMLoadFloat3(&P[0]), XMLoadFloat3(&P[2]) - XMLoadFloat3(&P[0]));
            if (XMVectorGetX(XMVector3LengthSq(fn)) <= 0) continue;
            fn = XMVector3Normalize(fn);
            bool flat = id[0].normal_index < 0 || id[1].normal_index < 0 || id[2].normal_index < 0;
            for (int k = 0; k < 3; ++k) {
                if (!flat) { auto it = map.find(id[k]); if (it != map.end()) { s.i.push_back(it->second); continue; } }
                Vertex vx = {}; vx.p[0] = P[k].x; vx.p[1] = P[k].y; vx.p[2] = P[k].z;
                XMVECTOR n = fn;
                if (!flat) { int ni = id[k].normal_index; n = XMVector3TransformNormal(XMVectorSet(at.normals[3 * ni], at.normals[3 * ni + 1], at.normals[3 * ni + 2], 0), NM); if (XMVectorGetX(XMVector3LengthSq(n)) < 1e-20f) n = fn; n = XMVector3Normalize(n); }
                XMFLOAT3 nn; XMStoreFloat3(&nn, n); vx.n[0] = nn.x; vx.n[1] = nn.y; vx.n[2] = nn.z;
                if (id[k].texcoord_index >= 0) { vx.uv[0] = at.texcoords[2 * id[k].texcoord_index]; vx.uv[1] = 1.0f - at.texcoords[2 * id[k].texcoord_index + 1]; }
                uint32_t vi = (uint32_t)s.v.size(); s.v.push_back(vx); s.i.push_back(vi);
                if (!flat) map[id[k]] = vi;
            }
            s.tm.push_back(mid >= 0 ? mbase + mid : mdef);
        }
    }
    printf("  OBJ %s: %zu tris, %zu materials, %zu textures total\n", fs::path(path).filename().string().c_str(), s.tm.size() - tris0, mtls.size(), s.tex.size());
    return true;
}

// ---------------------------------------------------------------- glTF
static bool LoadGltf(SceneData& s, const std::string& path, const XMMATRIX& M, float emisScale) {
    cgltf_options opt = {}; cgltf_data* data = nullptr;
    if (cgltf_parse_file(&opt, path.c_str(), &data) != cgltf_result_success) { printf("glTF parse failed: %s\n", path.c_str()); return false; }
    if (cgltf_load_buffers(&opt, data, path.c_str()) != cgltf_result_success) { printf("glTF buffers failed: %s\n", path.c_str()); cgltf_free(data); return false; }
    const std::string dir = fs::path(path).parent_path().string();
    auto texOf = [&](const cgltf_texture_view& tv, TexKind kind) -> int {
        if (!tv.texture || !tv.texture->image) return -1;
        const cgltf_image* im = tv.texture->image; size_t ii = im - data->images;
        if (im->buffer_view) return AddTextureMem(s, Lower(path) + "#" + std::to_string(ii), cgltf_buffer_view_data(im->buffer_view), im->buffer_view->size, kind);
        if (im->uri && strncmp(im->uri, "data:", 5) != 0) { std::string u = im->uri; std::vector<char> b(u.begin(), u.end()); b.push_back(0); cgltf_decode_uri(b.data()); return AddTextureFile(s, FixPath(dir, b.data()), kind); }
        return -1;
    };
    std::map<const cgltf_material*, uint32_t> mmap;
    auto matOf = [&](const cgltf_material* gm) -> uint32_t {
        auto it = mmap.find(gm); if (it != mmap.end()) return it->second;
        Mat m = DefaultMat();
        if (gm) {
            float factorA = 1;
            if (gm->has_pbr_metallic_roughness) {
                auto& p = gm->pbr_metallic_roughness;
                for (int c = 0; c < 3; ++c) m.base[c] = p.base_color_factor[c]; factorA = p.base_color_factor[3];
                m.metal = p.metallic_factor; m.rough = p.roughness_factor;
                m.texBase = texOf(p.base_color_texture, kTexBase); m.texMR = texOf(p.metallic_roughness_texture, kTexMR);
            }
            m.texNrm = texOf(gm->normal_texture, kTexNormal); if (m.texNrm >= 0) m.normalScale = gm->normal_texture.scale;
            float es = gm->has_emissive_strength ? gm->emissive_strength.emissive_strength : 1.0f;
            for (int c = 0; c < 3; ++c) m.emis[c] = gm->emissive_factor[c] * es * emisScale;
            m.texEmis = texOf(gm->emissive_texture, kTexEmis);
            if (gm->alpha_mode == cgltf_alpha_mode_mask) { m.alphaMode = kAlphaMask; m.alphaCutoff = gm->alpha_cutoff / std::max(factorA, 1e-3f); }
            else if (gm->alpha_mode == cgltf_alpha_mode_blend) { if (m.texBase >= 0 && s.tex[m.texBase].cutout) { m.alphaMode = kAlphaMask; m.alphaCutoff = 0.5f / std::max(factorA, 1e-3f); } else if (factorA < 0.02f) m.alphaMode = kAlphaInvisible; else if (factorA < 0.98f) { m.alphaMode = kAlphaCoverage; m.alphaCutoff = factorA; } }
            if (gm->has_ior && gm->ior.ior > 1.0f) m.ior = gm->ior.ior;
            if (gm->has_transmission && gm->transmission.transmission_factor > 0) {
                m.transmission = std::min(gm->transmission.transmission_factor, 1.0f); m.metal = 0;
                if (m.alphaMode == kAlphaInvisible || m.alphaMode == kAlphaCoverage) m.alphaMode = kAlphaOpaque;
                // KHR_materials_volume: thickness 0 (or no extension) means thin-walled
                if (gm->has_volume && gm->volume.thickness_factor > 0) {
                    float d = gm->volume.attenuation_distance;
                    if (d > 0 && d < 1e30f) for (int c = 0; c < 3; ++c) m.sigma[c] = -logf(std::clamp(gm->volume.attenuation_color[c], 1e-4f, 1.0f)) / d;
                } else m.flags |= kMatThin;
            }
            if (gm->has_clearcoat && gm->clearcoat.clearcoat_factor > 0) { m.coat = std::min(gm->clearcoat.clearcoat_factor, 1.0f); m.coatRough = gm->clearcoat.clearcoat_roughness_factor; }
            if (m.alphaMode == kAlphaMask && (m.texBase < 0 || !s.tex[m.texBase].cutout)) m.alphaMode = kAlphaOpaque;
        }
        m.rough = std::max(m.rough, m.transmission > 0 ? 0.0f : 0.02f);
        uint32_t id = (uint32_t)s.mats.size(); s.mats.push_back(m); mmap[gm] = id; return id;
    };
    size_t tris0 = s.tm.size();
    std::function<void(const cgltf_node*)> visit = [&](const cgltf_node* nd) {
        if (nd->mesh) {
            float W[16]; cgltf_node_transform_world(nd, W);
            XMMATRIX T = XMLoadFloat4x4((const XMFLOAT4X4*)W) * M, NT = XMMatrixTranspose(XMMatrixInverse(nullptr, T));
            for (cgltf_size pi = 0; pi < nd->mesh->primitives_count; ++pi) {
                const cgltf_primitive& pr = nd->mesh->primitives[pi];
                if (pr.type != cgltf_primitive_type_triangles) continue;
                const cgltf_accessor *ap = nullptr, *an = nullptr, *at = nullptr;
                for (cgltf_size a = 0; a < pr.attributes_count; ++a) {
                    auto& A = pr.attributes[a];
                    if (A.type == cgltf_attribute_type_position) ap = A.data; else if (A.type == cgltf_attribute_type_normal) an = A.data;
                    else if (A.type == cgltf_attribute_type_texcoord && A.index == 0) at = A.data;
                }
                if (!ap) continue;
                uint32_t mid = matOf(pr.material); if (s.mats[mid].alphaMode == kAlphaInvisible) continue;
                uint32_t vb = (uint32_t)s.v.size(); size_t nv = ap->count;
                for (size_t k = 0; k < nv; ++k) {
                    float p[3] = {}, n[3] = { 0, 1, 0 }, t[2] = {};
                    cgltf_accessor_read_float(ap, k, p, 3); if (an) cgltf_accessor_read_float(an, k, n, 3); if (at) cgltf_accessor_read_float(at, k, t, 2);
                    Vertex vx = {}; XMFLOAT3 o; XMStoreFloat3(&o, XMVector3Transform(XMVectorSet(p[0], p[1], p[2], 1), T)); vx.p[0] = o.x; vx.p[1] = o.y; vx.p[2] = o.z;
                    XMStoreFloat3(&o, XMVector3Normalize(XMVector3TransformNormal(XMVectorSet(n[0], n[1], n[2], 0), NT))); vx.n[0] = o.x; vx.n[1] = o.y; vx.n[2] = o.z;
                    vx.uv[0] = t[0]; vx.uv[1] = t[1]; s.v.push_back(vx);
                }
                size_t ni = pr.indices ? pr.indices->count : nv; size_t i0 = s.i.size();
                for (size_t k = 0; k + 2 < ni; k += 3) {
                    uint32_t a = (uint32_t)(pr.indices ? cgltf_accessor_read_index(pr.indices, k) : k), b = (uint32_t)(pr.indices ? cgltf_accessor_read_index(pr.indices, k + 1) : k + 1), c = (uint32_t)(pr.indices ? cgltf_accessor_read_index(pr.indices, k + 2) : k + 2);
                    s.i.push_back(vb + a); s.i.push_back(vb + b); s.i.push_back(vb + c); s.tm.push_back(mid);
                }
                if (!an) { // area-weighted smooth normals
                    for (size_t k = vb; k < s.v.size(); ++k) s.v[k].n[0] = s.v[k].n[1] = s.v[k].n[2] = 0;
                    for (size_t k = i0; k < s.i.size(); k += 3) {
                        XMVECTOR p0 = XMLoadFloat3((XMFLOAT3*)s.v[s.i[k]].p), p1 = XMLoadFloat3((XMFLOAT3*)s.v[s.i[k + 1]].p), p2 = XMLoadFloat3((XMFLOAT3*)s.v[s.i[k + 2]].p);
                        XMFLOAT3 fn; XMStoreFloat3(&fn, XMVector3Cross(p1 - p0, p2 - p0));
                        for (int q = 0; q < 3; ++q) { auto& n = s.v[s.i[k + q]].n; n[0] += fn.x; n[1] += fn.y; n[2] += fn.z; }
                    }
                    for (size_t k = vb; k < s.v.size(); ++k) { auto& n = s.v[k].n; float l = sqrtf(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]); if (l > 0) { n[0] /= l; n[1] /= l; n[2] /= l; } else n[1] = 1; }
                }
            }
        }
        for (cgltf_size c = 0; c < nd->children_count; ++c) visit(nd->children[c]);
    };
    const cgltf_scene* sc = data->scene ? data->scene : (data->scenes_count ? &data->scenes[0] : nullptr);
    if (sc) for (cgltf_size k = 0; k < sc->nodes_count; ++k) visit(sc->nodes[k]);
    else for (cgltf_size k = 0; k < data->nodes_count; ++k) if (!data->nodes[k].parent) visit(&data->nodes[k]);
    cgltf_free(data);
    printf("  glTF %s: %zu tris, %zu textures total\n", fs::path(path).filename().string().c_str(), s.tm.size() - tris0, s.tex.size());
    return true;
}

static bool LoadModel(SceneData& s, const std::string& path, const XMMATRIX& M, float emisScale = 1) {
    std::string e = Lower(fs::path(path).extension().string());
    if (e == ".obj") return LoadObj(s, path, M, emisScale);
    if (e == ".gltf" || e == ".glb") return LoadGltf(s, path, M, emisScale);
    printf("unsupported model format: %s\n", path.c_str()); return false;
}

static void Bounds(const SceneData& s, size_t v0, XMFLOAT3& mn, XMFLOAT3& mx) {
    mn = { 1e30f, 1e30f, 1e30f }; mx = { -1e30f, -1e30f, -1e30f };
    for (size_t k = v0; k < s.v.size(); ++k) { auto& p = s.v[k].p; mn.x = std::min(mn.x, p[0]); mn.y = std::min(mn.y, p[1]); mn.z = std::min(mn.z, p[2]); mx.x = std::max(mx.x, p[0]); mx.y = std::max(mx.y, p[1]); mx.z = std::max(mx.z, p[2]); }
}

// ---------------------------------------------------------------- environment map
static bool LoadEnv(EnvMap& e, const std::string& path) {
    int w, h, n; float* d = stbi_loadf(path.c_str(), &w, &h, &n, 4);
    if (!d) { printf("HDRI load failed: %s (%s)\n", path.c_str(), stbi_failure_reason()); return false; }
    std::vector<float> px(d, d + (size_t)w * h * 4); stbi_image_free(d);
    while (w > 2048) {
        int nw = w / 2, nh = h / 2; std::vector<float> o((size_t)nw * nh * 4);
        for (int y = 0; y < nh; ++y) for (int x = 0; x < nw; ++x) for (int c = 0; c < 4; ++c)
            o[((size_t)y * nw + x) * 4 + c] = 0.25f * (px[((size_t)(2 * y) * w + 2 * x) * 4 + c] + px[((size_t)(2 * y) * w + 2 * x + 1) * 4 + c] + px[((size_t)(2 * y + 1) * w + 2 * x) * 4 + c] + px[((size_t)(2 * y + 1) * w + 2 * x + 1) * 4 + c]);
        px.swap(o); w = nw; h = nh;
    }
    for (size_t k = 0; k < px.size(); ++k) { float& v = px[k]; if (!(v >= 0) || v > 65000.f) v = v > 0 ? 65000.f : 0.f; if (k % 4 == 3) v = 1; }
    e.w = w; e.h = h; e.rgba = std::move(px); e.path = path;
    // importance-sampling tables: conditional CDFs per row [h*w] | marginal CDF [h] | texel pmf [h*w]
    std::vector<double> f((size_t)w * h); double avg = 0;
    for (size_t k = 0; k < f.size(); ++k) { f[k] = Lum(&e.rgba[k * 4]); avg += f[k]; }
    avg /= f.size();
    for (int y = 0; y < h; ++y) { double st = sin(XM_PI * (y + 0.5) / h); for (int x = 0; x < w; ++x) f[(size_t)y * w + x] = (f[(size_t)y * w + x] + 0.01 * avg + 1e-9) * st; }
    e.dist.assign((size_t)2 * w * h + h, 0.f); std::vector<double> rows(h); double tot = 0;
    for (int y = 0; y < h; ++y) {
        double acc = 0; for (int x = 0; x < w; ++x) acc += f[(size_t)y * w + x];
        double run = 0; for (int x = 0; x < w; ++x) { run += f[(size_t)y * w + x]; e.dist[(size_t)y * w + x] = (float)(run / acc); }
        e.dist[(size_t)y * w + w - 1] = 1.f; rows[y] = acc; tot += acc;
    }
    double run = 0; for (int y = 0; y < h; ++y) { run += rows[y]; e.dist[(size_t)w * h + y] = (float)(run / tot); } e.dist[(size_t)w * h + h - 1] = 1.f;
    for (size_t k = 0; k < f.size(); ++k) e.dist[(size_t)w * h + h + k] = (float)(f[k] / tot);
    printf("  HDRI %s: %dx%d\n", fs::path(path).filename().string().c_str(), w, h);
    return true;
}

// ---------------------------------------------------------------- finalize: drop invisible triangles, opaque-first ordering, light list
static void BuildLights(SceneData& s, bool verbose = true);
static void Finalize(SceneData& s) {
    size_t nt = s.tm.size(); std::vector<uint32_t> op, ms;
    for (size_t t = 0; t < nt; ++t) {
        const Mat& m = s.mats[s.tm[t]];
        if (m.alphaMode == kAlphaInvisible) continue;
        ((m.alphaMode == kAlphaMask && m.texBase >= 0) || m.alphaMode == kAlphaCoverage || m.transmission > 0 ? ms : op).push_back((uint32_t)t);
    }
    std::vector<uint32_t> ni, nm; ni.reserve((op.size() + ms.size()) * 3);
    for (auto* L : { &op, &ms }) for (uint32_t t : *L) { ni.push_back(s.i[3 * t]); ni.push_back(s.i[3 * t + 1]); ni.push_back(s.i[3 * t + 2]); nm.push_back(s.tm[t]); }
    s.i.swap(ni); s.tm.swap(nm); s.nOpaque = (uint32_t)op.size();
    Bounds(s, 0, s.bmin, s.bmax);
    BuildLights(s);
    printf("Scene '%s': %zu verts, %zu tris (%zu alpha-tested), %zu materials, %zu textures, %zu emissive tris, env %s, bounds (%.1f %.1f %.1f)-(%.1f %.1f %.1f)\n",
        s.name.c_str(), s.v.size(), s.tm.size(), ms.size(), s.mats.size(), s.tex.size(), s.lights.size(), s.env.w ? fs::path(s.env.path).filename().string().c_str() : "none",
        s.bmin.x, s.bmin.y, s.bmin.z, s.bmax.x, s.bmax.y, s.bmax.z);
}
// triInfo (material, light-selection pdf per unit area) and the emissive-triangle CDF for the current triangle list (re-run after
// dynamic geometry is appended: anim.h)
// Mirror PSR guides (pt.hlsl IsMirror) are only meaningful on large planar mirrors: a virtual image seen in a few-pixel-wide flat
// facet of a tap or a chrome bar changes abruptly from facet to facet and pops under motion. Flag (bit 31 of the triInfo material
// entry) the flat-shaded, smooth, opaque metal triangles whose connected coplanar same-material patch covers at least
// (kMirrorMinFrac * scene extent)^2; roughness from a texture is left to the per-pixel test.
static const float kMirrorMinFrac = 0.05f;
static void MarkMirrors(SceneData& s, bool verbose) {
    const size_t nt = s.tm.size();
    const float ext = std::max({ s.bmax.x - s.bmin.x, s.bmax.y - s.bmin.y, s.bmax.z - s.bmin.z, 1e-3f });
    std::map<std::tuple<uint32_t, int, int, int, long long>, std::pair<double, std::vector<uint32_t>>> groups;
    for (size_t t = 0; t < nt; ++t) {
        const Mat& m = s.mats[s.tm[t]];
        if (!(m.metal >= 0.9f && (m.texMR >= 0 || m.rough * m.rough <= 0.012f) && m.transmission < 0.5f && m.coat < 0.5f && m.texNrm < 0)) continue;
        const Vertex* v[3] = { &s.v[s.i[3 * t]], &s.v[s.i[3 * t + 1]], &s.v[s.i[3 * t + 2]] };
        const float e1[3] = { v[1]->p[0] - v[0]->p[0], v[1]->p[1] - v[0]->p[1], v[1]->p[2] - v[0]->p[2] };
        const float e2[3] = { v[2]->p[0] - v[0]->p[0], v[2]->p[1] - v[0]->p[1], v[2]->p[2] - v[0]->p[2] };
        float n[3] = { e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0] };
        const float a2 = sqrtf(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
        if (a2 <= 1e-20f) continue;
        for (float& c : n) c /= a2;
        bool flat = true;
        for (int k = 0; k < 3 && flat; ++k) {
            const float* vn = v[k]->n; const float l = sqrtf(vn[0] * vn[0] + vn[1] * vn[1] + vn[2] * vn[2]);
            if (l > 1e-6f) flat = fabsf((vn[0] * n[0] + vn[1] * n[1] + vn[2] * n[2]) / l) > 0.9995f;
        }
        if (!flat) continue;
        const int big = fabsf(n[0]) >= fabsf(n[1]) && fabsf(n[0]) >= fabsf(n[2]) ? 0 : (fabsf(n[1]) >= fabsf(n[2]) ? 1 : 2);
        if (n[big] < 0) for (float& c : n) c = -c;  // both windings of one plane share a group
        const float d = n[0] * v[0]->p[0] + n[1] * v[0]->p[1] + n[2] * v[0]->p[2];
        auto& g = groups[{ s.tm[t], (int)lroundf(n[0] * 100), (int)lroundf(n[1] * 100), (int)lroundf(n[2] * 100), llroundf(d / (ext * 2e-3f)) }];
        g.first += 0.5 * a2; g.second.push_back((uint32_t)t);
    }
    const double minA = (double)kMirrorMinFrac * ext * kMirrorMinFrac * ext;
    size_t nm = 0, ng = 0;
    for (auto& [key, g] : groups) {
        if (g.first < minA) continue;
        // connected components (shared vertex positions) of the coplanar group
        std::unordered_map<uint64_t, uint32_t> vid; std::vector<uint32_t> par;
        auto find = [&](uint32_t x) { while (par[x] != x) x = par[x] = par[par[x]]; return x; };
        const float q = ext * 1e-5f;
        std::vector<uint32_t> tv(g.second.size() * 3);
        for (size_t j = 0; j < g.second.size(); ++j)
            for (int k = 0; k < 3; ++k) {
                const float* p = s.v[s.i[3 * g.second[j] + k]].p;
                const uint64_t h = ((uint64_t)(uint32_t)lroundf(p[0] / q) * 73856093ull) ^ ((uint64_t)(uint32_t)lroundf(p[1] / q) * 19349663ull) ^ ((uint64_t)(uint32_t)lroundf(p[2] / q) * 83492791ull);
                auto [it, ins] = vid.emplace(h, (uint32_t)par.size()); if (ins) par.push_back((uint32_t)par.size());
                tv[3 * j + k] = it->second;
            }
        for (size_t j = 0; j < g.second.size(); ++j) { uint32_t a = find(tv[3 * j]); par[find(tv[3 * j + 1])] = a; par[find(tv[3 * j + 2])] = a; }
        struct Comp { double area = 0; float lo[3] = { 1e30f, 1e30f, 1e30f }, hi[3] = { -1e30f, -1e30f, -1e30f }; std::vector<uint32_t> tris; };
        std::unordered_map<uint32_t, Comp> comps;
        for (size_t j = 0; j < g.second.size(); ++j) {
            Comp& c = comps[find(tv[3 * j])]; const uint32_t t = g.second[j]; c.tris.push_back(t);
            const float* p[3] = { s.v[s.i[3 * t]].p, s.v[s.i[3 * t + 1]].p, s.v[s.i[3 * t + 2]].p };
            XMVECTOR p0 = XMLoadFloat3((XMFLOAT3*)p[0]), p1 = XMLoadFloat3((XMFLOAT3*)p[1]), p2 = XMLoadFloat3((XMFLOAT3*)p[2]);
            c.area += 0.5 * XMVectorGetX(XMVector3Length(XMVector3Cross(p1 - p0, p2 - p0)));
            for (int k = 0; k < 3; ++k) for (int a = 0; a < 3; ++a) { c.lo[a] = std::min(c.lo[a], p[k][a]); c.hi[a] = std::max(c.hi[a], p[k][a]); }
        }
        for (auto& [r, c] : comps) {
            if (verbose && c.area >= 0.1 * minA) {
                float d[3] = { c.hi[0] - c.lo[0], c.hi[1] - c.lo[1], c.hi[2] - c.lo[2] }; std::sort(d, d + 3);
                printf("  planar metal comp: mat %u (rough %.3g%s), %zu tris, area %.4g (%.3g x thr), dims %.3g x %.3g, centre (%.2f %.2f %.2f)%s\n", std::get<0>(key),
                    s.mats[std::get<0>(key)].rough, s.mats[std::get<0>(key)].texMR >= 0 ? " x tex" : "", c.tris.size(), c.area, c.area / minA,
                    d[2], d[1], 0.5f * (c.lo[0] + c.hi[0]), 0.5f * (c.lo[1] + c.hi[1]), 0.5f * (c.lo[2] + c.hi[2]), c.area >= minA ? " -> mirror" : "");
            }
            if (c.area < minA) continue;
            ++ng; nm += c.tris.size();
            for (uint32_t t : c.tris) s.triInfo[2 * t] |= 0x80000000u;
        }
    }
    if (verbose) printf("  PSR mirrors: %zu planar components, %zu triangles\n", ng, nm);
}
static void BuildLights(SceneData& s, bool verbose) {
    const size_t nt = s.tm.size();
    s.triInfo.assign(nt * 2, 0); s.lights.clear();
    std::vector<double> pw; std::vector<float> area; double tot = 0;
    for (size_t t = 0; t < nt; ++t) {
        s.triInfo[2 * t] = s.tm[t];
        const Mat& m = s.mats[s.tm[t]]; float e = Lum(m.emis);
        if (e <= 0) continue;
        if (m.texEmis >= 0) {
            // per-triangle emission estimate from a <=256 px mip (3 vertices, 3 edge midpoints, centroid); dark triangles are left to BSDF sampling
            const TexImage& tx = s.tex[m.texEmis]; size_t lv = 0; uint32_t w = tx.w, h = tx.h;
            while (std::max(w, h) > 256 && lv + 1 < tx.mips.size()) { w = std::max(1u, w / 2); h = std::max(1u, h / 2); ++lv; }
            const float* uv[3] = { s.v[s.i[3 * t]].uv, s.v[s.i[3 * t + 1]].uv, s.v[s.i[3 * t + 2]].uv };
            static const float bc[7][3] = { { 1, 0, 0 }, { 0, 1, 0 }, { 0, 0, 1 }, { .5f, .5f, 0 }, { 0, .5f, .5f }, { .5f, 0, .5f }, { 1 / 3.f, 1 / 3.f, 1 / 3.f } };
            float sum = 0;
            for (auto& b : bc) {
                float u = b[0] * uv[0][0] + b[1] * uv[1][0] + b[2] * uv[2][0], v = b[0] * uv[0][1] + b[1] * uv[1][1] + b[2] * uv[2][1];
                u -= floorf(u); v -= floorf(v);
                const uint8_t* p = &tx.mips[lv][((size_t)std::min(h - 1, (uint32_t)(v * h)) * w + std::min(w - 1, (uint32_t)(u * w))) * 4];
                float c[3] = { s_s2l[p[0]], s_s2l[p[1]], s_s2l[p[2]] }; sum += Lum(c);
            }
            if (sum / 7 < 0.01f) continue;
            e *= sum / 7;
        }
        XMVECTOR p0 = XMLoadFloat3((XMFLOAT3*)s.v[s.i[3 * t]].p), p1 = XMLoadFloat3((XMFLOAT3*)s.v[s.i[3 * t + 1]].p), p2 = XMLoadFloat3((XMFLOAT3*)s.v[s.i[3 * t + 2]].p);
        float a = 0.5f * XMVectorGetX(XMVector3Length(XMVector3Cross(p1 - p0, p2 - p0))); if (a <= 1e-12f) continue;
        s.lights.push_back({ (uint32_t)t, 0 }); pw.push_back(e * a); area.push_back(a); tot += e * a;
    }
    double run = 0;
    for (size_t k = 0; k < s.lights.size(); ++k) {
        run += pw[k]; s.lights[k].cdf = (float)(run / tot);
        float pdfA = (float)(pw[k] / tot / area[k]); memcpy(&s.triInfo[2 * s.lights[k].tri + 1], &pdfA, 4);
    }
    if (!s.lights.empty()) s.lights.back().cdf = 1.0f;
    MarkMirrors(s, verbose);
    if (verbose) {
        std::map<uint32_t, size_t> cnt; for (auto& L : s.lights) cnt[s.tm[L.tri]]++; int shown = 0;
        for (auto& [mi, c] : cnt) { if (shown++ >= 6) break; const Mat& m = s.mats[mi]; printf("  emissive mat %u: %zu tris, Ke (%.3g %.3g %.3g) texEmis %d\n", mi, c, m.emis[0], m.emis[1], m.emis[2], m.texEmis); }
    }
}

// ---------------------------------------------------------------- CPU BVH (camera placement, collision)
struct CpuBvh {
    struct Node { float mn[3], mx[3]; uint32_t first, count; }; // count == 0: interior, children first / first + 1
    std::vector<Node> nodes; std::vector<uint32_t> ids; std::vector<XMFLOAT3> tp; std::vector<XMFLOAT3> tn; // per-triangle positions / geometric normal (vertex-normal oriented)
    void Build(const SceneData& s) {
        size_t nt = s.tm.size(); tp.resize(nt * 3); tn.resize(nt); ids.resize(nt);
        std::vector<XMFLOAT3> cen(nt);
        for (size_t t = 0; t < nt; ++t) {
            for (int k = 0; k < 3; ++k) { auto& p = s.v[s.i[3 * t + k]].p; tp[3 * t + k] = { p[0], p[1], p[2] }; }
            XMVECTOR a = XMLoadFloat3(&tp[3 * t]), b = XMLoadFloat3(&tp[3 * t + 1]), c = XMLoadFloat3(&tp[3 * t + 2]);
            XMVECTOR n = XMVector3Normalize(XMVector3Cross(b - a, c - a)), vn = XMLoadFloat3((XMFLOAT3*)s.v[s.i[3 * t]].n);
            if (XMVectorGetX(XMVector3Dot(n, vn)) < 0) n = -n; XMStoreFloat3(&tn[t], n);
            XMStoreFloat3(&cen[t], (a + b + c) / 3); ids[t] = (uint32_t)t;
        }
        nodes.clear(); nodes.reserve(nt * 2 / 3 + 2); nodes.push_back({});
        struct Job { uint32_t node, first, count; }; std::vector<Job> st = { { 0, 0, (uint32_t)nt } };
        while (!st.empty()) {
            Job j = st.back(); st.pop_back(); Node& nd = nodes[j.node];
            float mn[3] = { 1e30f, 1e30f, 1e30f }, mx[3] = { -1e30f, -1e30f, -1e30f }, cmn[3] = { 1e30f, 1e30f, 1e30f }, cmx[3] = { -1e30f, -1e30f, -1e30f };
            for (uint32_t k = j.first; k < j.first + j.count; ++k) {
                uint32_t t = ids[k];
                for (int q = 0; q < 3; ++q) { const float* p = &tp[3 * t + q].x; for (int a = 0; a < 3; ++a) { mn[a] = std::min(mn[a], p[a]); mx[a] = std::max(mx[a], p[a]); } }
                const float* c = &cen[t].x; for (int a = 0; a < 3; ++a) { cmn[a] = std::min(cmn[a], c[a]); cmx[a] = std::max(cmx[a], c[a]); }
            }
            memcpy(nd.mn, mn, 12); memcpy(nd.mx, mx, 12);
            int ax = 0; for (int a = 1; a < 3; ++a) if (cmx[a] - cmn[a] > cmx[ax] - cmn[ax]) ax = a;
            if (j.count <= 4 || cmx[ax] - cmn[ax] <= 0) { nd.first = j.first; nd.count = j.count; continue; }
            uint32_t half = j.count / 2;
            std::nth_element(ids.begin() + j.first, ids.begin() + j.first + half, ids.begin() + j.first + j.count, [&](uint32_t a, uint32_t b) { return (&cen[a].x)[ax] < (&cen[b].x)[ax]; });
            uint32_t c0 = (uint32_t)nodes.size(); nodes.push_back({}); nodes.push_back({});
            nodes[j.node].first = c0; nodes[j.node].count = 0;
            st.push_back({ c0, j.first, half }); st.push_back({ c0 + 1, j.first + half, j.count - half });
        }
    }
    // closest hit; back = the ray hit the back side of the surface (oriented by vertex normals)
    bool Ray(XMFLOAT3 o, XMFLOAT3 d, float tmax, float& tHit, bool* back = nullptr, uint32_t* triOut = nullptr) const {
        if (nodes.empty()) return false;
        float inv[3] = { 1.0f / (fabsf(d.x) > 1e-12f ? d.x : 1e-12f), 1.0f / (fabsf(d.y) > 1e-12f ? d.y : 1e-12f), 1.0f / (fabsf(d.z) > 1e-12f ? d.z : 1e-12f) };
        const float O[3] = { o.x, o.y, o.z };
        uint32_t stack[128]; int sp = 0; stack[sp++] = 0; tHit = tmax; bool hit = false;
        while (sp) {
            const Node& n = nodes[stack[--sp]];
            float t0 = 0, t1 = tHit;
            for (int a = 0; a < 3; ++a) { float ta = (n.mn[a] - O[a]) * inv[a], tb = (n.mx[a] - O[a]) * inv[a]; if (ta > tb) std::swap(ta, tb); t0 = std::max(t0, ta); t1 = std::min(t1, tb); }
            if (t0 > t1) continue;
            if (n.count == 0) { if (sp < 126) { stack[sp++] = n.first; stack[sp++] = n.first + 1; } continue; }
            for (uint32_t k = n.first; k < n.first + n.count; ++k) {
                uint32_t t = ids[k]; const XMFLOAT3 &a = tp[3 * t], &b = tp[3 * t + 1], &c = tp[3 * t + 2];
                float e1[3] = { b.x - a.x, b.y - a.y, b.z - a.z }, e2[3] = { c.x - a.x, c.y - a.y, c.z - a.z };
                float p[3] = { d.y * e2[2] - d.z * e2[1], d.z * e2[0] - d.x * e2[2], d.x * e2[1] - d.y * e2[0] };
                float det = e1[0] * p[0] + e1[1] * p[1] + e1[2] * p[2]; if (fabsf(det) < 1e-12f) continue;
                float id = 1 / det, s[3] = { o.x - a.x, o.y - a.y, o.z - a.z };
                float u = (s[0] * p[0] + s[1] * p[1] + s[2] * p[2]) * id; if (u < 0 || u > 1) continue;
                float q[3] = { s[1] * e1[2] - s[2] * e1[1], s[2] * e1[0] - s[0] * e1[2], s[0] * e1[1] - s[1] * e1[0] };
                float v = (d.x * q[0] + d.y * q[1] + d.z * q[2]) * id; if (v < 0 || u + v > 1) continue;
                float tt = (e2[0] * q[0] + e2[1] * q[1] + e2[2] * q[2]) * id;
                if (tt > 1e-4f && tt < tHit) { tHit = tt; hit = true; if (back) *back = tn[t].x * d.x + tn[t].y * d.y + tn[t].z * d.z > 0; if (triOut) *triOut = t; }
            }
        }
        return hit;
    }
};

// ---------------------------------------------------------------- camera placement and trajectories
static XMFLOAT3 Fwd(float yaw, float pitch) { return { sinf(yaw) * cosf(pitch), sinf(pitch), -cosf(yaw) * cosf(pitch) }; }

struct Placer {
    const SceneData* s = nullptr; const CpuBvh* bvh = nullptr; std::vector<uint32_t> walk; std::vector<float> wcdf;
    XMFLOAT3 fc = {}; float focusR = 0; // object-showcase scenes: cameras circle this sphere and look at it
    bool hasAuth = false; Pose auth = {}; float authR = 0, authClr = 0.15f, authBack = 0.2f; int minHits = 18, minOff = 6; float minDR = 1.8f; mutable int lastHits = 0, lastOff = 0; mutable float lastDR = 0; XMFLOAT3 authT = {}; // converted scenes: most spots view the authored camera's subject
    void SetAuthored(const Pose& a) {
        hasAuth = true; auth = a;
        float ext = std::max({ s->bmax.x - s->bmin.x, s->bmax.y - s->bmin.y, s->bmax.z - s->bmin.z });
        authR = std::clamp(ext * 0.04f, 0.1f, 1.5f);
        XMFLOAT3 f = Fwd(a.yaw, a.pitch); float t; if (!bvh->Ray({ a.x, a.y, a.z }, f, 1e4f, t)) t = 5.f;
        authT = { a.x + f.x * t, a.y + f.y * t, a.z + f.z * t };
        {   // subject: the nearest non-floor surface near the view centre (the forward ray often passes an off-centre object)
            XMFLOAT3 rt = { cosf(a.yaw), 0, sinf(a.yaw) }, up = { rt.y * f.z - rt.z * f.y, rt.z * f.x - rt.x * f.z, rt.x * f.y - rt.y * f.x };
            float best = 1e30f;
            for (int j = 0; j < 5; ++j) for (int i = 0; i < 7; ++i) {
                float sx = (i / 3.f - 1) * 0.35f, sy = (j / 2.f - 1) * 0.2f;
                XMFLOAT3 d = { f.x + rt.x * sx + up.x * sy, f.y + rt.y * sx + up.y * sy, f.z + rt.z * sx + up.z * sy };
                float l = sqrtf(d.x * d.x + d.y * d.y + d.z * d.z); d = { d.x / l, d.y / l, d.z / l };
                float th; uint32_t tri;
                if (!bvh->Ray({ a.x, a.y, a.z }, d, 1e4f, th, nullptr, &tri) || fabsf(bvh->tn[tri].y) > 0.7f) continue;
                float sc = th * (1 + 2 * sqrtf(sx * sx + sy * sy));
                if (sc < best) { best = sc; authT = { a.x + d.x * th, a.y + d.y * th, a.z + d.z * th }; }
            }
        }
        // required clearance: 0.15, but never more than the authored camera itself has
        float mn = 1e30f;
        for (int k = 0; k < 48; ++k) {
            float z = 1 - 2 * (k + 0.5f) / 48, rr = sqrtf(std::max(0.f, 1 - z * z)), ph = k * 2.39996323f, th;
            if (bvh->Ray({ a.x, a.y, a.z }, { rr * cosf(ph), z, rr * sinf(ph) }, 200.f, th)) mn = std::min(mn, th);
        }
        authClr = std::min({ 0.15f, authR, 0.7f * mn });
        // backface tolerance: the authored camera may see some backfaces (single-sided walls, curtains): allow as many as it sees
        int hb = 0, bb = 0;
        for (int k = 0; k < 48; ++k) {
            float z = 1 - 2 * (k + 0.5f) / 48, rr = sqrtf(std::max(0.f, 1 - z * z)), ph = k * 2.39996323f, th; bool bk = false;
            if (bvh->Ray({ a.x, a.y, a.z }, { rr * cosf(ph), z, rr * sinf(ph) }, 200.f, th, &bk)) { ++hb; bb += bk; }
        }
        authBack = std::clamp(hb ? bb / (float)hb + 0.05f : 0.2f, 0.2f, 1.0f);
        // object-on-void scenes: content thresholds no stricter than what the authored view itself achieves
        minHits = 0; minOff = 0; minDR = 0; lastHits = lastOff = 0; lastDR = 0; ViewOk({ a.x, a.y, a.z }, a.yaw, a.pitch);
        minDR = std::clamp(1 + (lastDR - 1) * 0.6f, 1.02f, 1.8f);
        minHits = std::clamp(lastHits - 2, 3, 18); minOff = std::clamp(lastOff - 1, 1, 6);
        printf("Placer: authored view hits %d off-plane %d depth ratio %.2f, clearance %.3f, backface tol %.2f\n", lastHits, lastOff, lastDR, authClr, authBack);
    }
    // frustum-content check: most of a 6x4 ray grid hits front faces, with some depth variation (not a blank wall or the sky)
    bool ViewOk(XMFLOAT3 q, float yaw, float pitch) const {
        XMFLOAT3 f = Fwd(yaw, pitch), rt = { cosf(yaw), 0, sinf(yaw) };
        XMFLOAT3 up = { rt.y * f.z - rt.z * f.y, rt.z * f.x - rt.x * f.z, rt.x * f.y - rt.y * f.x };
        int hits = 0; float tmn = 1e30f, tmx = 0; XMFLOAT3 ns[24];
        for (int j = 0; j < 4; ++j) for (int i = 0; i < 6; ++i) {
            float sx = ((i + 0.5f) / 6 * 2 - 1) * 0.7f, sy = ((j + 0.5f) / 4 * 2 - 1) * 0.4f;
            XMFLOAT3 d = { f.x + rt.x * sx + up.x * sy, f.y + rt.y * sx + up.y * sy, f.z + rt.z * sx + up.z * sy };
            float l = sqrtf(d.x * d.x + d.y * d.y + d.z * d.z); d = { d.x / l, d.y / l, d.z / l };
            float t; bool back = false; uint32_t tri;
            if (bvh->Ray(q, d, 1e4f, t, &back, &tri)) { if (back && authBack < 0.4f) return false; ns[hits++] = bvh->tn[tri]; tmn = std::min(tmn, t); tmx = std::max(tmx, t); }
        }
        lastHits = hits; lastDR = hits ? tmx / tmn : 0;
        if (hits < minHits || tmx <= minDR * tmn) return false;
        // not dominated by one plane (empty floor, backdrop): at least 6 hits off the largest normal cluster
        int dom = 0;
        for (int a = 0; a < hits; ++a) { int c = 0; for (int b = 0; b < hits; ++b) c += fabsf(ns[a].x * ns[b].x + ns[a].y * ns[b].y + ns[a].z * ns[b].z) > 0.95f; dom = std::max(dom, c); }
        lastOff = hits - dom;
        return hits - dom >= minOff;
    }
    // candidate stays inside the scene bounds (inset) and, if from is given, is directly reachable from it (not through a wall)
    bool Reach(XMFLOAT3 q, const XMFLOAT3* from = nullptr) const {
        const float m = 0.02f; // fraction of each axis extent
        // the authored camera may sit at (or beyond) the bounds: never reject moving back towards the interior from it
        auto out = [&](float v, float lo, float hi, float a) { float e = m * (hi - lo); return v < std::min(lo + e, a) || v > std::max(hi - e, a); };
        if (hasAuth ? (out(q.x, s->bmin.x, s->bmax.x, auth.x) || out(q.y, s->bmin.y, s->bmax.y, auth.y) || out(q.z, s->bmin.z, s->bmax.z, auth.z))
                    : (out(q.x, s->bmin.x, s->bmax.x, q.x) || out(q.y, s->bmin.y, s->bmax.y, q.y) || out(q.z, s->bmin.z, s->bmax.z, q.z))) return false;
        if (!from) return true;
        float dx = q.x - from->x, dy = q.y - from->y, dz = q.z - from->z, l = sqrtf(dx * dx + dy * dy + dz * dz), t;
        return l < 1e-4f || !bvh->Ray(*from, { dx / l, dy / l, dz / l }, l + 0.05f, t);
    }
    void Init(const SceneData& sc, const CpuBvh& b) {
        fc = sc.focus; focusR = sc.focusR; hasAuth = false; minHits = 18; minOff = 6; minDR = 1.8f; authBack = 0.2f; authClr = 0.15f;
        s = &sc; bvh = &b; walk.clear(); wcdf.clear(); double acc = 0;
        for (size_t t = 0; t < b.tn.size(); ++t) {
            if (b.tn[t].y < 0.7f) continue;
            XMVECTOR a = XMLoadFloat3(&b.tp[3 * t]), c1 = XMLoadFloat3(&b.tp[3 * t + 1]), c2 = XMLoadFloat3(&b.tp[3 * t + 2]);
            float ar = 0.5f * XMVectorGetX(XMVector3Length(XMVector3Cross(c1 - a, c2 - a))); if (ar <= 0) continue;
            acc += ar; walk.push_back((uint32_t)t); wcdf.push_back((float)acc);
        }
        for (auto& c : wcdf) c /= (float)acc;
    }
    // free-space test: minimum clearance, not inside closed geometry, and enough surrounding geometry (enclosure)
    bool Free(XMFLOAT3 p, float clear, float* enclosed = nullptr, float backFrac = 0.2f) const {
        int hits = 0, backs = 0; const int N = 48;
        for (int k = 0; k < N; ++k) {
            float z = 1 - 2 * (k + 0.5f) / N, r = sqrtf(std::max(0.f, 1 - z * z)), ph = k * 2.39996323f;
            XMFLOAT3 d = { r * cosf(ph), z, r * sinf(ph) }; float t; bool back = false;
            if (bvh->Ray(p, d, 200.f, t, &back)) { if (t < clear) return false; ++hits; backs += back; }
        }
        if (enclosed) *enclosed = hits / (float)N;
        return backs <= hits * backFrac;
    }
    bool Spot(SRng& r, XMFLOAT3& p, float& yaw, float& pitch) const {
        float dx = s->bmax.x - s->bmin.x, dy = s->bmax.y - s->bmin.y, dz = s->bmax.z - s->bmin.z;
        const float ua = hasAuth ? r.F() : 2.f;
        if (ua < 0.55f) for (int tries = 0; tries < 300; ++tries) {
            // circle the authored subject: rotate the authored camera about the vertical through it, change distance and height
            float th = r.R(-1.1f, 1.1f) * (tries < 150 ? 1.f : 0.4f), ds = r.R(0.5f, 1.3f), el = r.R(-0.2f, 0.25f);
            float ox = auth.x - authT.x, oz = auth.z - authT.z, c = cosf(th), sn = sinf(th);
            float hx = (ox * c - oz * sn) * ds, hz = (ox * sn + oz * c) * ds, hd = sqrtf(hx * hx + hz * hz);
            float hy = (auth.y - authT.y) * ds + hd * el;
            XMFLOAT3 q = { authT.x + hx, authT.y + hy, authT.z + hz };
            float ax = authT.x - q.x, ay = authT.y - q.y, az = authT.z - q.z, al = sqrtf(ax * ax + ay * ay + az * az), t;
            if (al < 1e-3f || !Reach(q) || !Free(q, authClr, nullptr, authBack)) continue;
            if (bvh->Ray(q, { ax / al, ay / al, az / al }, al * 0.9f, t)) continue; // subject must be visible
            float j = al * 0.12f; ax += r.R(-j, j); ay += r.R(-j, j) * 0.5f; az += r.R(-j, j); al = sqrtf(ax * ax + ay * ay + az * az);
            float y = atan2f(ax, -az), pt = std::clamp(asinf(ay / al), -1.2f, 1.2f);
            if (!ViewOk(q, y, pt)) continue;
            p = q; yaw = y; pitch = pt; return true;
        }
        if (ua < 1.0f) for (int tries = 0; tries < 400; ++tries) {
            float sh = tries < 200 ? 1.0f : 0.3f;
            // offsets point inwards on axes where the authored camera sits at/outside the scene bounds
            auto off = [&](float a, float lo, float hi, float rr) {
                float o = rr * r.R(-1, 1), m = 0.02f * (hi - lo);
                if (a > hi - m) o = -fabsf(o); else if (a < lo + m) o = fabsf(o);
                return a + o;
            };
            XMFLOAT3 q = { off(auth.x, s->bmin.x, s->bmax.x, authR * sh), off(auth.y, s->bmin.y, s->bmax.y, authR * sh * 0.5f), off(auth.z, s->bmin.z, s->bmax.z, authR * sh) };
            if (tries == 399) q = { auth.x, auth.y, auth.z };
            float y = auth.yaw + r.R(-0.6f, 0.6f) * sh, pt = std::clamp(auth.pitch + r.R(-0.25f, 0.25f) * sh, -1.2f, 1.2f);
            if (tries < 399) {
                XMFLOAT3 ap = { auth.x, auth.y, auth.z }, f = Fwd(y, pt);
                float sx = authT.x - q.x, sy = authT.y - q.y, sz = authT.z - q.z, sl = sqrtf(sx * sx + sy * sy + sz * sz);
                if (sl > 1e-3f && (f.x * sx + f.y * sy + f.z * sz) / sl < 0.92f) continue; // keep the subject in view
                if (!Reach(q, &ap) || !Free(q, authClr, nullptr, authBack) || !ViewOk(q, y, pt)) continue;
            }
            p = q; yaw = y; pitch = pt; return true;
        }
        if (focusR > 0) for (int tries = 0; tries < 2000; ++tries) {
            float th = r.R(0, 6.2831853f), dist = focusR * r.R(1.4f, 4.0f), el = r.R(-0.05f, 0.7f);
            XMFLOAT3 q = { fc.x + dist * cosf(el) * cosf(th), std::max(fc.y + dist * sinf(el), 0.25f), fc.z + dist * cosf(el) * sinf(th) };
            if (!Free(q, 0.15f)) continue;
            float j = focusR * 0.3f, ax = fc.x + r.R(-j, j) - q.x, ay = fc.y + r.R(-j, j) - q.y, az = fc.z + r.R(-j, j) - q.z, al = sqrtf(ax * ax + ay * ay + az * az);
            p = q; yaw = atan2f(ax, -az); pitch = asinf(std::clamp(ay / al, -1.f, 1.f)); return true;
        }
        for (int tries = 0; tries < 4000; ++tries) {
            XMFLOAT3 q;
            if (!walk.empty() && tries < 3000) {
                float u = r.F(); size_t k = std::lower_bound(wcdf.begin(), wcdf.end(), u) - wcdf.begin(); uint32_t t = walk[std::min(k, walk.size() - 1)];
                float a = r.F(), b = r.F(); if (a + b > 1) { a = 1 - a; b = 1 - b; }
                const XMFLOAT3 &p0 = bvh->tp[3 * t], &p1 = bvh->tp[3 * t + 1], &p2 = bvh->tp[3 * t + 2];
                float h = r.R(0.9f, 2.0f);
                q = { p0.x + a * (p1.x - p0.x) + b * (p2.x - p0.x), p0.y + a * (p1.y - p0.y) + b * (p2.y - p0.y) + 0.02f, p0.z + a * (p1.z - p0.z) + b * (p2.z - p0.z) };
                float tu; if (bvh->Ray(q, { 0, 1, 0 }, h, tu)) continue;
                q.y += h;
            } else q = { s->bmin.x + r.F() * dx, s->bmin.y + r.F() * dy, s->bmin.z + r.F() * dz };
            float enc; if (!Free(q, 0.35f, &enc) || enc < g_minEnclosed) continue;
            // look direction: prefer views with a few metres of free space
            float by = 0, bp = 0, bd = -1;
            for (int k = 0; k < 16; ++k) {
                float y = r.R(0, 6.2831853f), pt = r.R(-0.35f, 0.15f), t; XMFLOAT3 f = Fwd(y, pt);
                float d = bvh->Ray(q, f, 30.f, t) ? t : 30.f; float sc = std::min(d, 8.f) + r.F();
                if (sc > bd) { bd = sc; by = y; bp = pt; }
            }
            if (bd < 1.2f) continue;
            p = q; yaw = by; pitch = bp; return true;
        }
        if (hasAuth) { p = { auth.x, auth.y, auth.z }; yaw = auth.yaw; pitch = auth.pitch; return true; }
        p = { (s->bmin.x + s->bmax.x) * 0.5f, (s->bmin.y + s->bmax.y) * 0.5f, (s->bmin.z + s->bmax.z) * 0.5f }; yaw = 0; pitch = 0; return false;
    }
    // --dump-pan view score over a 16x9 ray grid spanning a 60-degree vertical, 16:9 frustum: fraction of neighbouring rays across a
    // depth step (thin objects / silhouettes in front of walls), plus mirrorW x the fraction hitting planar PSR mirrors (triInfo bit 31).
    // Negative when most rays miss or the view is a blank wall.
    float ViewInterest(XMFLOAT3 q, float yaw, float pitch, float mirrorW) const {
        XMFLOAT3 f = Fwd(yaw, pitch), rt = { cosf(yaw), 0, sinf(yaw) };
        XMFLOAT3 up = { rt.y * f.z - rt.z * f.y, rt.z * f.x - rt.x * f.z, rt.x * f.y - rt.y * f.x };
        const int GX = 16, GY = 9; float dep[GY][GX]; int hits = 0, mir = 0; XMFLOAT3 ns[GX * GY];
        for (int j = 0; j < GY; ++j) for (int i = 0; i < GX; ++i) {
            float sx = ((i + 0.5f) / GX * 2 - 1) * 1.026f, sy = ((j + 0.5f) / GY * 2 - 1) * 0.577f;
            XMFLOAT3 d = { f.x + rt.x * sx + up.x * sy, f.y + rt.y * sx + up.y * sy, f.z + rt.z * sx + up.z * sy };
            float l = sqrtf(d.x * d.x + d.y * d.y + d.z * d.z); d = { d.x / l, d.y / l, d.z / l };
            float t; uint32_t tri;
            if (bvh->Ray(q, d, 1e4f, t, nullptr, &tri)) { dep[j][i] = t; ns[hits++] = bvh->tn[tri]; if (2 * tri < s->triInfo.size() && (s->triInfo[2 * tri] & 0x80000000u)) ++mir; }
            else dep[j][i] = 1e4f;
        }
        if (hits < GX * GY * 0.7f) return -1;
        int edges = 0, pairs = 0, dom = 0;
        auto step = [](float a, float b) { return std::max(a, b) > 1.3f * std::min(a, b); };
        for (int j = 0; j < GY; ++j) for (int i = 0; i < GX; ++i) {
            if (i + 1 < GX) { edges += step(dep[j][i], dep[j][i + 1]); ++pairs; }
            if (j + 1 < GY) { edges += step(dep[j][i], dep[j + 1][i]); ++pairs; }
        }
        for (int a = 0; a < hits; a += 3) { int c = 0; for (int b = 0; b < hits; ++b) c += ns[a].x * ns[b].x + ns[a].y * ns[b].y + ns[a].z * ns[b].z > 0.95f; dom = std::max(dom, c); }
        const float ef = edges / (float)pairs, df = dom / (float)(GX * GY);
        return ef < 0.02f ? -0.5f : ef + mirrorW * std::min(mir / (float)(GX * GY), 0.3f) - 0.5f * std::max(0.f, df - 0.4f);
    }
    // moves p by delta unless the segment (plus a safety margin) is blocked
    bool Move(XMFLOAT3& p, XMFLOAT3 dlt, float margin = 0.3f, float clear = 0.2f, float backFrac = 0.2f) const {
        float l = sqrtf(dlt.x * dlt.x + dlt.y * dlt.y + dlt.z * dlt.z); if (l < 1e-7f) return true;
        XMFLOAT3 d = { dlt.x / l, dlt.y / l, dlt.z / l }; float t;
        if (bvh->Ray(p, d, l + margin, t)) return false;
        XMFLOAT3 np = { p.x + dlt.x, p.y + dlt.y, p.z + dlt.z };
        if (!Free(np, clear, nullptr, backFrac)) return false;
        p = np; return true;
    }
};

// Collision-aware random camera paths for arbitrary scenes. Classes: 0 static, 1 slow, 2 medium, 3 fast, 4 mouse-look fast (30 FPS); orbit = look at a surface point while circling it.
// slow: long, gentle walks / orbits (classes 1-2, targets re-drawn every 48 frames) for long-horizon temporal-stability training
// pan > 0 (--dump-pan, class 5): interactive-control-like motion at 60 FPS - held-key strafes / vertical moves / dollies along the camera
// axes at the walk speed pan (units/s, x0.5-1.4, sometimes x1.6-2.7 like Shift), near-instant starts and stops, short pauses with the
// keys released, and mouse-like yaw / pitch pans; the start view is picked for silhouettes (thin objects in front of walls) and mirrors
static float g_panMirrorW = -1.f;  // --dump-mirror: fixed mirror weight of the pan start-view score (default: 2 in 60% of the sequences, else 0)
static std::vector<Pose> GenTrajScene(const Placer& pl, int seed, int seq, int frames, bool forceFast, int orbitMode, int& cls, bool& orbit, bool slow = false, float pan = 0) {
    SRng r((uint32_t)(seed * 7919 + seq * 104729 + 12345));
    if (pan > 0) {
        cls = 5; orbit = false;
        float mirrorW = r.F() < 0.6f ? 2.0f : 0.0f;
        if (g_panMirrorW >= 0) mirrorW = g_panMirrorW;
        XMFLOAT3 p = {}; float yaw = 0, pitch = 0, best = -2;
        for (int c = 0; c < 8; ++c) {
            XMFLOAT3 q; float y, pt; if (!pl.Spot(r, q, y, pt) && c < 7) continue;
            for (int k = 0; k < 12; ++k) {
                float yy = k ? y + r.R(-3.1f, 3.1f) : y, pp = k ? r.R(-0.45f, 0.2f) : pt;
                float sc = pl.ViewInterest(q, yy, pp, mirrorW) + r.R(0, 0.03f);
                if (sc > best) { best = sc; p = q; yaw = yy; pitch = pp; }
            }
        }
        std::vector<Pose> out; const float dt = 1.0f / 60.0f, k = r.R(0.5f, 1.0f);
        XMFLOAT3 v = {}; float yr = 0, pr = 0, tv[3] = {}, tyr = 0, tpr = 0; int left = 0, blocked = 0, stuck = 0;
        for (int fr = 0; fr < frames; ++fr) {
            out.push_back({ p.x, p.y, p.z, yaw, pitch });
            if (--left <= 0) {
                tv[0] = tv[1] = tv[2] = 0; tyr = tpr = 0; left = 12 + r.I(29);
                const float u = r.F();
                if (fr > 0 && u < 0.15f) left = 4 + r.I(9);  // keys released
                else {
                    const XMFLOAT3 f = Fwd(yaw, pitch), rt = { cosf(yaw), 0, sinf(yaw) };
                    const float sp = pan * (r.F() < 0.15f ? r.R(1.0f, 1.8f) : r.R(0.15f, 0.8f)), sg = r.F() < 0.5f ? -1.f : 1.f;
                    const float a = r.F(); XMFLOAT3 d;
                    if (a < 0.45f) d = rt;                                         // A / D
                    else if (a < 0.65f) d = { 0, 1, 0 };                           // Q / E
                    else if (a < 0.85f) d = f;                                     // W / S
                    else { const float b = r.F() < 0.5f ? -1.f : 1.f; d = { rt.x + b * f.x, b * f.y, rt.z + b * f.z }; } // two keys
                    const float dl = sqrtf(d.x * d.x + d.y * d.y + d.z * d.z);
                    tv[0] = sg * sp * d.x / dl; tv[1] = sg * sp * d.y / dl; tv[2] = sg * sp * d.z / dl;
                    if (r.F() < 0.4f) {  // mouse pan, alone in half of these segments
                        tyr = r.R(0.2f, 1.0f) * (r.F() < 0.5f ? -1.f : 1.f); tpr = r.R(-0.2f, 0.2f);
                        if (r.F() < 0.5f) tv[0] = tv[1] = tv[2] = 0;
                    }
                }
            }
            v.x += (tv[0] - v.x) * k; v.y += (tv[1] - v.y) * k; v.z += (tv[2] - v.z) * k; yr += (tyr - yr) * k; pr += (tpr - pr) * k;
            const float clr = pl.hasAuth ? std::min(0.2f, pl.authClr) : 0.2f, bk = pl.hasAuth ? pl.authBack : 0.2f;
            if (!pl.Move(p, { v.x * dt, v.y * dt, v.z * dt }, 0.15f, clr, bk)) {  // blocked: press the opposite key, or another one
                v = {}; tv[0] = -tv[0]; tv[1] = -tv[1]; tv[2] = -tv[2];
                if (++blocked, ++stuck >= 2) { left = 0; stuck = 0; }
            } else stuck = 0;
            yaw += yr * dt; pitch = std::clamp(pitch + pr * dt, -0.8f, 0.6f);
            if (pitch <= -0.8f || pitch >= 0.6f) tpr = -tpr;
        }
        printf("  pan: speed %.2f, view score %.3f (mirror w %.0f), blocked %d / %d frames\n", pan, best, mirrorW, blocked, frames);
        return out;
    }
    float u = r.F(); cls = u < 0.2f ? 0 : u < 0.45f ? 1 : u < 0.8f ? 2 : 3;
    if (forceFast || r.F() < 0.15f) cls = 4;
    if (slow) cls = r.F() < 0.6f ? 1 : 2;
    orbit = orbitMode == 1 || (orbitMode < 0 && cls > 0 && r.F() < (pl.focusR > 0 ? 0.8f : 0.3f));
    const bool fast = cls == 4;
    const float lin[5] = { 0, 0.3f, 1.2f, 3.0f, 2.5f }, ang[5] = { 0, 0.1f, 0.4f, 1.0f, 3.0f };
    XMFLOAT3 p; float yaw, pitch; pl.Spot(r, p, yaw, pitch);
    std::vector<Pose> out; const float dt = fast ? 1.0f / 30.0f : 1.0f / 60.0f, k = fast ? 0.35f : 0.1f;
    if (orbit) {
        XMFLOAT3 f = Fwd(yaw, pitch); float t; float d = pl.bvh->Ray(p, f, 30.f, t) ? t : 6.f; d = std::clamp(d * r.R(0.6f, 1.0f), 0.6f, 8.f);
        XMFLOAT3 T = { p.x + f.x * d, p.y + f.y * d, p.z + f.z * d };
        if (pl.focusR > 0) { T = pl.fc; d = sqrtf((p.x - T.x) * (p.x - T.x) + (p.y - T.y) * (p.y - T.y) + (p.z - T.z) * (p.z - T.z)); }
        float rad = d, th = atan2f(p.z - T.z, p.x - T.x), el = asinf(std::clamp((p.y - T.y) / rad, -1.f, 1.f));
        const float orb[5] = { 0, 0.15f, 0.5f, 1.2f, 2.5f };
        float thr = 0, elr = 0, rdr = 0, tthr = 0, telr = 0, trdr = 0, ox = 0, oy = 0, oz = 0, tox = 0, toy = 0, toz = 0;
        for (int fr = 0; fr < frames; ++fr) {
            if (fr % (fast ? 12 : slow ? 48 : 24) == 0) {
                tthr = orb[cls] * r.R(-1, 1); telr = orb[cls] * r.R(-0.3f, 0.3f); trdr = orb[cls] * r.R(-0.5f, 0.5f) * rad * 0.5f;
                if (fast && r.F() < 0.3f) tthr = telr = trdr = 0;
                float w = cls ? std::min(0.5f, rad * 0.15f) : 0.f; tox = r.R(-w, w); toy = r.R(-w, w); toz = r.R(-w, w);
            }
            thr += (tthr - thr) * k; elr += (telr - elr) * k; rdr += (trdr - rdr) * k;
            ox += (tox - ox) * k * 0.5f; oy += (toy - oy) * k * 0.5f; oz += (toz - oz) * k * 0.5f;
            if (fr) {
                float nth = th + thr * dt, nel = std::clamp(el + elr * dt, -0.6f, 1.2f), nrad = std::clamp(rad + rdr * dt, 0.4f, 10.f);
                XMFLOAT3 np = { T.x + nrad * cosf(nel) * cosf(nth), T.y + nrad * sinf(nel), T.z + nrad * cosf(nel) * sinf(nth) };
                if (pl.Move(p, { np.x - p.x, np.y - p.y, np.z - p.z }, 0.25f)) { th = nth; el = nel; rad = nrad; } else { thr = -thr; elr = -elr; rdr = -rdr; tthr = -tthr; telr = -telr; trdr = -trdr; }
            }
            float dx = T.x + ox - p.x, dy = T.y + oy - p.y, dz = T.z + oz - p.z, dl = sqrtf(dx * dx + dy * dy + dz * dz);
            out.push_back({ p.x, p.y, p.z, atan2f(dx, -dz), std::clamp(asinf(dy / std::max(dl, 1e-4f)), -1.2f, 1.2f) });
        }
        return out;
    }
    XMFLOAT3 v = {}; float yawRate = 0, pitchRate = 0, tv[3] = {}, tyr = 0, tpr = 0;
    for (int fr = 0; fr < frames; ++fr) {
        out.push_back({ p.x, p.y, p.z, yaw, pitch });
        if (fr % (fast ? 12 : slow ? 48 : 24) == 0) {
            float sp = lin[cls] * (fast ? r.R(0.0f, 1.0f) : r.R(0.5f, 1.3f)), th = r.R(0, 6.283f), ph = r.R(-0.4f, 0.4f);
            if (cls && r.F() < 0.6f) th = yaw - XM_PIDIV2 + r.R(-0.8f, 0.8f); // mostly walk roughly forward
            tv[0] = sp * cosf(th) * cosf(ph); tv[1] = sp * sinf(ph) * 0.5f; tv[2] = sp * sinf(th) * cosf(ph);
            tyr = ang[cls] * r.R(-1, 1); tpr = ang[cls] * r.R(-0.4f, 0.4f);
            if (fast && r.F() < 0.3f) tyr = tpr = 0;
        }
        v.x += (tv[0] - v.x) * k; v.y += (tv[1] - v.y) * k; v.z += (tv[2] - v.z) * k; yawRate += (tyr - yawRate) * k; pitchRate += (tpr - pitchRate) * k;
        if (!pl.Move(p, { v.x * dt, v.y * dt, v.z * dt })) { v = { -v.x * 0.3f, -v.y * 0.3f, -v.z * 0.3f }; tv[0] = -tv[0]; tv[1] = -tv[1]; tv[2] = -tv[2]; }
        yaw += yawRate * dt; pitch = std::clamp(pitch + pitchRate * dt, -0.8f, 0.6f);
    }
    return out;
}

// ---------------------------------------------------------------- procedural scenes
static std::vector<std::string> ListFiles(const std::string& dir, std::function<bool(const fs::path&)> keep, bool recursive = true) {
    std::vector<std::string> r; std::error_code ec;
    if (!fs::exists(dir, ec)) return r;
    if (recursive) { for (auto it = fs::recursive_directory_iterator(dir, fs::directory_options::skip_permission_denied, ec); it != fs::recursive_directory_iterator(); it.increment(ec)) if (!ec && it->is_regular_file(ec) && keep(it->path())) r.push_back(it->path().string()); }
    else for (auto& e : fs::directory_iterator(dir, ec)) if (e.is_regular_file() && keep(e.path())) r.push_back(e.path().string());
    std::sort(r.begin(), r.end()); return r;
}
static std::vector<std::string> SurfaceTextures(const std::string& assets) {
    static const char* bad[] = { "normal", "nrm", "_n.", "_ddn", "bump", "spec", "rough", "metal", "mask", "alpha", "_a.", "height", "disp", "_ao", "gloss", "opacity", "emiss", "_h.", "_s.", "leaf", "leaves", "fol", "chain", "plant", "flower", "sky", "env" };
    return ListFiles(assets + "/scenes", [](const fs::path& p) {
        std::string e = Lower(p.extension().string()), n = Lower(p.filename().string());
        if (e != ".jpg" && e != ".png" && e != ".tga" && e != ".jpeg") return false;
        for (auto b : bad) if (n.find(b) != std::string::npos) return false;
        std::error_code ec; return fs::file_size(p, ec) > 40000;
    });
}
static std::vector<std::string> ModelPool(const std::string& assets) {
    auto g = ListFiles(assets + "/glb", [](const fs::path& p) { std::string n = Lower(p.filename().string()); return Lower(p.extension().string()) == ".glb" && n.find("dragon") == std::string::npos && n.find("mosquito") == std::string::npos; }, false);
    auto o = ListFiles(assets + "/obj", [](const fs::path& p) { return Lower(p.extension().string()) == ".obj"; });
    g.insert(g.end(), o.begin(), o.end()); return g;
}
static std::vector<std::string> HdriPool(const std::string& assets) { return ListFiles(assets + "/hdri", [](const fs::path& p) { return Lower(p.extension().string()) == ".hdr"; }, false); }

static void HsvToRgb(float h, float s, float v, float* o) {
    float c = v * s, x = c * (1 - fabsf(fmodf(h * 6, 2) - 1)), m = v - c; float r = 0, g = 0, b = 0; int k = (int)(h * 6) % 6;
    if (k == 0) { r = c; g = x; } else if (k == 1) { r = x; g = c; } else if (k == 2) { g = c; b = x; } else if (k == 3) { g = x; b = c; } else if (k == 4) { r = x; b = c; } else { r = c; b = x; }
    o[0] = r + m; o[1] = g + m; o[2] = b + m;
}
static void Blackbody(float K, float* o) { // rough fit, normalised to luminance 1
    float t = std::clamp((K - 1800.f) / (10000.f - 1800.f), 0.f, 1.f);
    o[0] = 1.0f; o[1] = 0.45f + 0.5f * powf(t, 0.5f); o[2] = 0.1f + 0.95f * powf(t, 0.6f);
    if (K > 6600) { o[0] = 1.0f - 0.25f * t; }
    float l = Lum(o); for (int c = 0; c < 3; ++c) o[c] /= l;
}

// Loads a model into a temporary scene, normalises it to `size` (largest extent), places it on the floor at (x, y0, z) with a yaw and appends it.
static bool AppendModel(SceneData& s, const std::string& path, float size, float x, float y0, float z, float yaw, XMFLOAT3* extOut = nullptr) {
    SceneData t; if (!LoadModel(t, path, XMMatrixIdentity()) || t.v.empty()) return false;
    XMFLOAT3 mn, mx; Bounds(t, 0, mn, mx); float ext = std::max({ mx.x - mn.x, mx.y - mn.y, mx.z - mn.z }); if (ext <= 0) return false;
    float sc = size / ext;
    XMMATRIX M = XMMatrixTranslation(-(mn.x + mx.x) * 0.5f, -mn.y, -(mn.z + mx.z) * 0.5f) * XMMatrixScaling(sc, sc, sc) * XMMatrixRotationY(yaw) * XMMatrixTranslation(x, y0, z);
    XMMATRIX NM = XMMatrixTranspose(XMMatrixInverse(nullptr, M));
    uint32_t vb = (uint32_t)s.v.size(), mb = (uint32_t)s.mats.size(), tb = (uint32_t)s.tex.size();
    for (auto& v : t.v) {
        XMFLOAT3 p, n; XMStoreFloat3(&p, XMVector3Transform(XMVectorSet(v.p[0], v.p[1], v.p[2], 1), M)); XMStoreFloat3(&n, XMVector3Normalize(XMVector3TransformNormal(XMVectorSet(v.n[0], v.n[1], v.n[2], 0), NM)));
        s.v.push_back({ { p.x, p.y, p.z }, { n.x, n.y, n.z }, { v.uv[0], v.uv[1] } });
    }
    for (auto i : t.i) s.i.push_back(vb + i);
    for (auto m : t.tm) s.tm.push_back(mb + m);
    for (auto m : t.mats) { for (int32_t* ti : { &m.texBase, &m.texMR, &m.texNrm, &m.texEmis }) if (*ti >= 0) *ti += tb; s.mats.push_back(m); }
    for (auto& tx : t.tex) s.tex.push_back(std::move(tx));
    if (extOut) *extOut = { (mx.x - mn.x) * sc, (mx.y - mn.y) * sc, (mx.z - mn.z) * sc };
    return true;
}

static void BuildProcScene(SceneData& s, uint32_t seed, const std::string& assets) {
    SRng r(seed * 31 + 7); s.name = "proc" + std::to_string(seed);
    auto texLib = SurfaceTextures(assets); auto models = ModelPool(assets); auto hdris = HdriPool(assets);
    auto randMat = [&](bool allowTex, float texProb, float metalProb) {
        Mat m = DefaultMat(); float u = r.F();
        HsvToRgb(r.F(), r.F() < 0.3f ? r.R(0, 0.15f) : r.R(0.2f, 0.9f), r.R(0.08f, 0.9f), m.base);
        if (u < metalProb) { m.metal = 1; HsvToRgb(r.F(), r.R(0, 0.5f), r.R(0.6f, 1.0f), m.base); m.rough = r.F() < 0.4f ? r.R(0.02f, 0.12f) : r.R(0.12f, 0.6f); }
        else if (u < metalProb + 0.3f) m.rough = r.F() < 0.5f ? r.R(0.02f, 0.15f) : r.R(0.15f, 0.4f);
        else m.rough = r.R(0.4f, 1.0f);
        if (allowTex && !texLib.empty() && r.F() < texProb) { m.texBase = AddTextureFile(s, texLib[r.I((int)texLib.size())], kTexBase); if (m.texBase >= 0) { float g = r.R(0.7f, 1.0f); m.base[0] = m.base[1] = m.base[2] = g; } }
        else if (r.F() < 0.05f) m.checker = 1;
        s.mats.push_back(m); return (uint32_t)s.mats.size() - 1;
    };
    auto emisMat = [&](float power) { Mat m = DefaultMat(); m.base[0] = m.base[1] = m.base[2] = 0; float c[3]; Blackbody(r.R(2200, 9000), c); if (r.F() < 0.1f) HsvToRgb(r.F(), r.R(0.5f, 1.0f), 1, c); for (int k = 0; k < 3; ++k) m.emis[k] = c[k] * power; s.mats.push_back(m); return (uint32_t)s.mats.size() - 1; };
    const bool outdoor = r.F() < 0.25f;
    bool windows = outdoor;
    float W = r.R(3.0f, 10.0f), D = r.R(3.0f, 10.0f), H = r.R(2.5f, 4.5f);
    if (outdoor) {
        W = D = r.R(25.f, 60.f);
        uint32_t g = randMat(true, 0.8f, 0.0f); s.mats[g].rough = std::max(s.mats[g].rough, 0.5f);
        float tile = r.R(1.0f, 4.0f); AddQuad(s, { -W, 0, D }, { W, 0, D }, { W, 0, -D }, { -W, 0, -D }, { 0, 1, 0 }, g, tile);
        int nb = r.I(8) + 2; // "buildings" / walls
        for (int k = 0; k < nb; ++k) { uint32_t m = randMat(true, 0.7f, 0.1f); float bx = r.R(-W * 0.6f, W * 0.6f), bz = r.R(-D * 0.6f, D * 0.6f); if (fabsf(bx) < 4 && fabsf(bz) < 4) bx += 8; XMFLOAT3 h = { r.R(1, 6), r.R(1.5f, 8), r.R(0.2f, 6) }; AddBox(s, { bx, h.y, bz }, h, r.R(0, 3.14f), m, r.R(1, 3)); }
    } else {
        uint32_t fl = randMat(true, 0.7f, 0.0f), cl = randMat(true, 0.3f, 0.0f), wl = randMat(true, 0.5f, 0.0f), wl2 = r.F() < 0.5f ? wl : randMat(true, 0.5f, 0.0f);
        s.mats[cl].rough = std::max(s.mats[cl].rough, 0.6f); s.mats[wl].rough = std::max(s.mats[wl].rough, 0.3f);
        AddQuad(s, { -W / 2, 0, D / 2 }, { W / 2, 0, D / 2 }, { W / 2, 0, -D / 2 }, { -W / 2, 0, -D / 2 }, { 0, 1, 0 }, fl, r.R(0.5f, 2.0f));
        AddQuad(s, { -W / 2, H, -D / 2 }, { W / 2, H, -D / 2 }, { W / 2, H, D / 2 }, { -W / 2, H, D / 2 }, { 0, -1, 0 }, cl, r.R(0.5f, 2.0f));
        // walls: 4 sides, each optionally with a window (3x3 grid of cells, the middle one left open)
        int nwin = r.F() < 0.55f ? r.I(3) + 1 : 0; windows = nwin > 0;
        std::vector<int> winWall = { 0, 1, 2, 3 }; for (int k = 3; k > 0; --k) std::swap(winWall[k], winWall[r.I(k + 1)]);
        float wtile = r.R(0.8f, 2.5f);
        for (int w = 0; w < 4; ++w) {
            bool win = std::find(winWall.begin(), winWall.begin() + nwin, w) != winWall.begin() + nwin;
            float L = (w % 2 == 0) ? W : D;
            // wall frame: origin o, along a (unit), inward normal n
            XMFLOAT3 o, a, n;
            if (w == 0) { o = { -W / 2, 0, -D / 2 }; a = { 1, 0, 0 }; n = { 0, 0, 1 }; }
            else if (w == 1) { o = { W / 2, 0, -D / 2 }; a = { 0, 0, 1 }; n = { -1, 0, 0 }; }
            else if (w == 2) { o = { W / 2, 0, D / 2 }; a = { -1, 0, 0 }; n = { 0, 0, -1 }; }
            else { o = { -W / 2, 0, D / 2 }; a = { 0, 0, -1 }; n = { 1, 0, 0 }; }
            float us[4] = { 0, L, L, L }, vs[4] = { 0, H, H, H }; int nu = 1, nv = 1;
            if (win) { float ww = r.R(0.25f, 0.7f) * L, c = r.R(ww / 2, L - ww / 2); us[1] = c - ww / 2; us[2] = c + ww / 2; us[3] = L; nu = 3; float wh = r.R(0.3f, 0.7f) * H, b = r.R(0.0f, H - wh - 0.1f); vs[1] = b; vs[2] = b + wh; vs[3] = H; nv = 3; }
            uint32_t wm = (w % 2) ? wl2 : wl;
            for (int iu = 0; iu < nu; ++iu) for (int iv = 0; iv < nv; ++iv) {
                if (win && iu == 1 && iv == 1) continue;
                float u0 = us[iu], u1 = us[iu + 1], v0 = vs[iv], v1 = vs[iv + 1]; if (u1 - u0 < 1e-3f || v1 - v0 < 1e-3f) continue;
                auto P = [&](float u, float v) { return XMFLOAT3{ o.x + a.x * u, v, o.z + a.z * u }; };
                AddQuad(s, P(u0, v0), P(u1, v0), P(u1, v1), P(u0, v1), n, wm, wtile);
            }
        }
        // ceiling / wall lights
        int nl = windows ? r.I(3) : 1 + r.I(3);
        for (int k = 0; k < nl; ++k) {
            float t = r.F(), lx = r.R(-W / 2 + 0.5f, W / 2 - 0.5f), lz = r.R(-D / 2 + 0.5f, D / 2 - 0.5f);
            if (t < 0.5f) { float hx = r.R(0.1f, 0.8f), hz = r.R(0.1f, 0.8f), pw = r.R(4, 40) / (hx * hz * 4) * 0.5f; uint32_t m = emisMat(std::min(pw, 80.f)); AddQuad(s, { lx - hx, H - 0.01f, lz + hz }, { lx + hx, H - 0.01f, lz + hz }, { lx + hx, H - 0.01f, lz - hz }, { lx - hx, H - 0.01f, lz - hz }, { 0, -1, 0 }, m); }
            else if (t < 0.8f) { float rr = r.R(0.04f, 0.2f); uint32_t m = emisMat(r.R(5, 60) * 0.05f / (rr * rr)); AddSphere(s, { lx, r.R(H * 0.5f, H - 0.3f), lz }, rr, m, 12, 24); }
            else { float rr = r.R(0.015f, 0.05f), hh = r.R(0.3f, 1.2f); uint32_t m = emisMat(r.R(10, 60)); AddCylinder(s, { lx, H - 0.05f - rr, lz }, rr, hh, m, 12); }
        }
    }
    // furniture-like primitives
    struct Foot { float x, z, r; }; std::vector<Foot> feet;
    auto freeSpot = [&](float rad, float& x, float& z) {
        for (int t = 0; t < 50; ++t) {
            x = r.R(-W / 2 + rad + 0.2f, W / 2 - rad - 0.2f); z = r.R(-D / 2 + rad + 0.2f, D / 2 - rad - 0.2f); if (outdoor) { x *= 0.3f; z *= 0.3f; }
            bool ok = true; for (auto& f : feet) if ((f.x - x) * (f.x - x) + (f.z - z) * (f.z - z) < (f.r + rad) * (f.r + rad)) { ok = false; break; }
            if (ok) { feet.push_back({ x, z, rad }); return true; }
        }
        return false;
    };
    int np = 3 + r.I(outdoor ? 14 : 9);
    for (int k = 0; k < np; ++k) {
        uint32_t m = randMat(true, 0.35f, 0.25f); float t = r.F(), x, z;
        if (t < 0.4f) { float rad = r.R(0.1f, 0.8f); if (!freeSpot(rad, x, z)) continue; AddSphere(s, { x, rad + (r.F() < 0.2f ? r.R(0, 1.0f) : 0), z }, rad, m, 32, 64, r.R(0.3f, 1.5f)); }
        else if (t < 0.8f) { XMFLOAT3 h = { r.R(0.1f, 0.9f), r.R(0.1f, 1.2f), r.R(0.1f, 0.9f) }; if (!freeSpot(std::max(h.x, h.z) * 1.2f, x, z)) continue; AddBox(s, { x, h.y, z }, h, r.R(0, 3.14f), m, r.R(0.3f, 1.5f)); }
        else { float rad = r.R(0.05f, 0.5f), hh = r.R(0.2f, 1.2f); if (!freeSpot(rad, x, z)) continue; AddCylinder(s, { x, hh, z }, rad, hh, m, 48, r.R(0.3f, 1.5f)); }
    }
    // imported models
    int nm = models.empty() ? 0 : r.I(4) + (outdoor ? 1 : 0);
    for (int k = 0; k < nm; ++k) {
        const std::string& mp = models[r.I((int)models.size())]; std::string ln = Lower(mp);
        float size = (ln.find("car") != std::string::npos || ln.find("bmw") != std::string::npos) ? r.R(3.5f, 4.8f) : ln.find("bike") != std::string::npos ? r.R(1.6f, 1.9f) : r.R(0.3f, 1.6f);
        float x, z; if (!freeSpot(size * 0.5f, x, z)) continue;
        float y0 = 0; if (size < 0.8f && r.F() < 0.4f) { float th = r.R(0.4f, 0.9f), hx = size * 0.8f; AddBox(s, { x, th / 2, z }, { hx, th / 2, hx }, 0, randMat(true, 0.5f, 0.1f), 1.0f); y0 = th; } // on a plinth / table
        AppendModel(s, mp, size, x, y0, z, r.R(0, 6.2831853f));
    }
    if (windows && !hdris.empty()) { LoadEnv(s.env, hdris[r.I((int)hdris.size())]); s.envScale = r.R(0.5f, 2.0f) * (outdoor ? 1.0f : 3.0f); }
    if (s.env.w == 0 && !outdoor && windows) { // windows but no HDRI available: keep it lit
        uint32_t m = emisMat(20); AddQuad(s, { -0.5f, H - 0.01f, 0.5f }, { 0.5f, H - 0.01f, 0.5f }, { 0.5f, H - 0.01f, -0.5f }, { -0.5f, H - 0.01f, -0.5f }, { 0, -1, 0 }, m);
    }
}

// Single-object showcase: the model normalised to 1-2.5 m on a ground plane (optionally a backdrop corner), lit by a random HDRI.
static void BuildStudio(SceneData& s, const std::string& path, uint32_t seed, const std::string& assets) {
    SRng r(seed * 17 + 3); auto texLib = SurfaceTextures(assets); auto hdris = HdriPool(assets);
    s.name = "studio_" + fs::path(path).stem().string();
    std::string ln = Lower(path);
    float size = (ln.find("car") != std::string::npos || ln.find("bmw") != std::string::npos) ? r.R(3.5f, 4.8f) : r.R(1.0f, 2.5f);
    XMFLOAT3 ext; if (!AppendModel(s, path, size, 0, 0, 0, r.R(0, 6.2831853f), &ext)) return;
    Mat g = DefaultMat(); HsvToRgb(r.F(), r.R(0, 0.4f), r.R(0.1f, 0.8f), g.base); g.rough = r.R(0.2f, 1.0f);
    float tile = 0;
    if (!texLib.empty() && r.F() < 0.6f) { g.texBase = AddTextureFile(s, texLib[r.I((int)texLib.size())], kTexBase); if (g.texBase >= 0) { g.base[0] = g.base[1] = g.base[2] = r.R(0.7f, 1.0f); tile = r.R(0.5f, 2.0f); } }
    s.mats.push_back(g); uint32_t gm = (uint32_t)s.mats.size() - 1;
    const float G = 30.f; AddQuad(s, { -G, 0, G }, { G, 0, G }, { G, 0, -G }, { -G, 0, -G }, { 0, 1, 0 }, gm, tile);
    if (r.F() < 0.3f) { // backdrop corner behind the object
        Mat w = DefaultMat(); HsvToRgb(r.F(), r.R(0, 0.3f), r.R(0.2f, 0.9f), w.base); w.rough = r.R(0.5f, 1.0f); s.mats.push_back(w); uint32_t wm = (uint32_t)s.mats.size() - 1;
        float d = size * r.R(1.5f, 3.0f), H = size * 2.5f;
        AddQuad(s, { -G, 0, -d }, { G, 0, -d }, { G, H, -d }, { -G, H, -d }, { 0, 0, 1 }, wm);
        AddQuad(s, { -d, 0, G }, { -d, 0, -G }, { -d, H, -G }, { -d, H, G }, { 1, 0, 0 }, wm);
    }
    if (!hdris.empty()) { LoadEnv(s.env, hdris[r.I((int)hdris.size())]); s.envScale = r.R(0.6f, 1.6f); }
    s.focus = { 0, ext.y * 0.5f, 0 }; s.focusR = 0.5f * sqrtf(ext.x * ext.x + ext.y * ext.y + ext.z * ext.z);
}

// Scenes shipped without emitters that are closed to the sky (e.g. conference): hang a grid of ceiling panels.
// Call after Finalize + bvh build; returns true if lights were added (caller re-finalises and rebuilds).
static bool AddCeilingLights(SceneData& s, const CpuBvh& b, uint32_t seed) {
    if (!s.lights.empty()) return false;
    SRng r(seed * 13 + 5);
    // enclosure test: upward rays from random interior points must almost all hit a downward-facing surface
    int hits = 0, tot = 0;
    for (int k = 0; k < 256; ++k) {
        XMFLOAT3 o = { r.R(s.bmin.x, s.bmax.x), s.bmin.y + 1.5f, r.R(s.bmin.z, s.bmax.z) }; float t; bool back;
        float td; if (!b.Ray(o, { 0, -1, 0 }, 1.6f, td)) continue; // need a floor right below
        ++tot; if (b.Ray(o, { 0, 1, 0 }, 1e4f, t, &back) && !back) ++hits;
    }
    if (tot < 16 || hits < tot * 0.9f) return false;
    float c[3]; Blackbody(r.R(3000, 6500), c);
    Mat m = DefaultMat(); m.base[0] = m.base[1] = m.base[2] = 0; for (int k = 0; k < 3; ++k) m.emis[k] = c[k] * 15.f; s.mats.push_back(m); uint32_t lm = (uint32_t)s.mats.size() - 1;
    const float sp = 3.0f, hs = 0.3f; int n = 0;
    for (float x = s.bmin.x + sp * 0.5f; x < s.bmax.x; x += sp) for (float z = s.bmin.z + sp * 0.5f; z < s.bmax.z; z += sp) {
        XMFLOAT3 o = { x, s.bmin.y + 1.5f, z }; float t, td; bool back;
        if (!b.Ray(o, { 0, -1, 0 }, 1.6f, td) || !b.Ray(o, { 0, 1, 0 }, 1e4f, t, &back) || back) continue;
        float y = o.y + t - 0.02f;
        AddQuad(s, { x - hs, y, z + hs }, { x + hs, y, z + hs }, { x + hs, y, z - hs }, { x - hs, y, z - hs }, { 0, -1, 0 }, lm); ++n;
    }
    printf("  no emitters in an enclosed scene: added %d ceiling panels\n", n);
    return n > 0;
}
