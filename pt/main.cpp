// Real-time Vulkan (VK_KHR_ray_query) path tracer with DLSS 4 Ray Reconstruction (NGX).
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#define VK_USE_PLATFORM_WIN32_KHR
#include <windows.h>
#include <vulkan/vulkan.h>
#include <DirectXMath.h>
#include <DirectXPackedVector.h>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <map>
#include <immintrin.h>
#include <string>
#include <tuple>
#include <stdexcept>
#include <algorithm>
#include <chrono>
#include <set>

#include "nvsdk_ngx.h"
#include "nvsdk_ngx_defs.h"
#include "nvsdk_ngx_params.h"
#include "nvsdk_ngx_helpers.h"
#include "nvsdk_ngx_vk.h"
#include "nvsdk_ngx_helpers_vk.h"
#include "nvsdk_ngx_helpers_dlssd.h"
#include "nvsdk_ngx_helpers_dlssd_vk.h"

using namespace DirectX;

#pragma comment(lib, "vulkan-1.lib")
#pragma comment(lib, "nvsdk_ngx_d.lib")

static void Check(VkResult r, const char* what)
{
    if (r != VK_SUCCESS) {
        char b[256]; sprintf_s(b, "%s failed (VkResult %d)", what, (int)r);
        throw std::runtime_error(b);
    }
}
static void CheckNgx(NVSDK_NGX_Result r, const char* what)
{
    if (NVSDK_NGX_FAILED(r)) {
        char b[256]; sprintf_s(b, "%s failed: NGX result 0x%08X (%ls)", what, (unsigned)r, GetNGXResultAsString(r));
        throw std::runtime_error(b);
    }
}

#include "scene.h"
#include "bvh_compat.h"
#include "anim.h"

// ---------------------------------------------------------------- app state

struct alignas(16) Params {
    XMFLOAT4X4 viewProj, prevViewProj;
    XMFLOAT3 camPos; float tanHalfFov;
    XMFLOAT3 camRight; float aspect;
    XMFLOAT3 camUp; uint32_t frame;
    XMFLOAT3 camFwd; float exposure;
    float jitter[2]; uint32_t renderW, renderH;
    uint32_t dispW, dispH, maxBounces, tonemapSrc;
    uint32_t spp, ditherOn; float clampMax; uint32_t nOpaque;
    uint32_t numLights, envW, envH, envOn;
    float envCos, envSin, envScale, preExposure;
    float pEnv, pixelSpread, texBias; uint32_t skyFallback;
    uint32_t maskOn, nDynStart, dynV0, padM;
};
static_assert(sizeof(Params) == 304, "cbuffer layout");

static HWND g_hwnd;
static uint32_t g_dispW = 1600, g_dispH = 900;
static bool g_keys[256];
static bool g_rmb;
static POINT g_lastMouse;
static float g_dYaw, g_dPitch;
static std::vector<int> g_pressed;
static bool g_quit;
static bool g_liveCam = false;
static float g_clampMax = 60.f, g_refClamp = 60.f, g_tfsrClamp = 16.f; static uint32_t g_spp = 1; static bool g_dither = true;
static std::string g_tfsrModel = "denoiser_tfsr_v60a.bin"; // transformer-SR weight file picked by --denoiser (tfsr / tfsr10 / tfsr30 / tfsr60) or --tfsr-model; tfsr30 also restores its coarse stabilizer; v60a (fast history + change features) is the default
static float g_forceFrameMs = 0;
static float g_fixedDt = 0;        // --fixed-dt <sec>: force the per-frame animation step (deterministic headless captures)
static bool g_mirrorPsr = true, g_psrPlanar = true;    // --psr-any: PSR on all smooth metal (default: only large planar mirrors, scene.h MarkMirrors); guide buffers of smooth metal mirrors describe the reflected surface (--no-mirror-psr: the mirror plane itself)
static float g_camVel[4] = {}; static bool g_camVelOn = false;  // --cam-vel right,up,fwd,yaw: scripted camera motion (walk-speed units, rad/s)
static int g_camVelFrames = 0;                                   // --cam-vel-frames N: stop the --cam-vel motion after N moving frames (0 = never)
static int g_resetEvery = 0;                                     // --reset-every N: diagnostic, reset the denoiser history every N frames (1 = single-frame reconstruction)
static int g_seqFrom = 0;                                        // --seq-from N: --seq saves only frames >= N
static uint32_t g_guideAbl = 0;                                  // --guide-abl mask: diagnostic, replace guide channels by constants (pt.hlsl AblateGuides)
static float g_pose[5] = {}; static bool g_poseOn = false;      // --pose x,y,z,yaw,pitch: start camera
static float g_camOsc[2] = {}; static bool g_camOscOn = false;  // --cam-osc amp,hz: scripted back-and-forth yaw (yaw = yaw0 + amp*sin(2*pi*hz*t))
static float g_camJump[3] = {}; static bool g_camJumpOn = false; // --cam-jump dyaw,dpitch,period: mouse-flick test, a one-frame jump every period frames (alternating sign)
static std::string g_seqDir;                                     // --seq <dir>: save every frame of a --frames capture
static bool g_seqAux = false;                                    // --seq-aux: also save aux_%04d.bin (render-res depth, motion vectors, expected previous depth)
static bool g_seqRaw = false;                                    // --seq-raw: also save every frame's raw denoiser inputs (raw.bin, --dump format) and HDR output (raw_dn.bin) for offline replay
static float g_testPathScale = 1.0f; // fraction of the fly-through path covered; <1 gives realistic sub-pixel-to-few-pixel per-frame motion
static int g_denoiser = 5;          // 0 = conv U-Net, 1 = DLSS-RR, 2 = none (bilinear), 3 = transformer, 4 = SVGF + FSR1, 5 = transformer-SR (default)
static float g_scaleOverride = 0;   // >0: custom-denoiser upscale factor override
static bool g_ovJit = false; static float g_ovJx = 0, g_ovJy = 0; // forced jitter (dump reference accumulation)
// adaptive reference: per-pixel display-space standard error target (0 = fixed spp), batch spp, minimum spp; --dump-spp is the max
static bool g_noPresent = false;
static bool g_hidden = false;       // batch modes (dump / test / bench): hidden window, no swapchain presents, no error dialog (--show overrides)
static int g_maskOn = 0; static float g_refNoise = 0; static int g_refBatch = 256, g_refMinSpp = 4096;
static int g_bench = 0;             // --bench N: GPU timestamp benchmark of every denoiser over N flythrough frames
static bool g_int8 = true;         // int8 tensor-core convs for the layers where int8 is both lossless and faster (--fp16 disables) (calibrated by train/calib.py)
static bool g_mma = true;          // fp16 tensor-core (VK_KHR_cooperative_matrix) denoiser kernels; --fp32 selects the original fp32 kernels
static bool g_svTaa = true;        // SVGF + FSR1 only: jittered rendering + display-res temporal anti-aliasing (key Y, --no-svgf-taa)
static uint32_t g_dnFix = 0; static uint32_t g_srob = 0; static uint32_t g_hmed = 0;   // v18 A: robust raw candidates, 1 = 3x3 median, 2 = 3x3 trim-mean       // learned denoisers: bit0 = 4-tap same-surface history fetch, bit1 = speed-adaptive history clip (key G)
static uint32_t g_drop = 0;  // diagnostic candidate ablation for DnFinalSR10 (--drop): 1 raw9, 2 levels 0+1, 4 level 2, 8 current, 16 est, 32 median, 64 levels 3+4
static uint32_t g_abl = 0;   // diagnostic (--abl): 1 = no recurrent features, 2 = no temporal attention keys
static float g_mvDecay = 0.85f;  // --mv-decay d (0 = off): motion-magnitude input decays by d per frame after camera motion instead of dropping to 0
static float g_hBias = 0.0f;     // --hbias b: history-candidate logit bias under motion (DnFinalSR10)
static float g_cBias = 0.0f;     // --cbias b: coarse-level (3, 4) candidate logit penalty under motion (DnFinalSR10)
static float g_cta = 0.0f;       // --cta a: temporal accumulation of the coarse affinity levels 3 / 4, current-frame weight a (0 / 1 = off)
static uint32_t g_neut = 0;      // --neut m (diagnostic): candidate groups that carry the history value: 1 lv3+4, 2 lv0-2, 4 cur, 8 raw9, 16 est, 32 median
static float g_cAge = 0.0f;      // --cage N: phase the coarse clamp / gate in over the history age N/4 .. N frames (0 = no age test; v30 setting: 16)
static float g_cGate = 0.0f;     // --cgate t: coarse-level (3 / 4) stabilizer; 20 + t = clamp into the 3x3 history range +- t (0 = off, the v60 default; v30 setting: 20.001; see DnFinalSR10)
static float g_dScale = 20.0f;   // --dscale: history disocclusion depth test, dmis = |z_prev - z| / z * dscale (20 = full reject at 5%)
static float g_dSlope = 0.0f;    // --dslope: subtract this many render px of local depth slope from the relative depth difference first (0 = off)
static int g_dHist = 0;          // --dhist 0-3: drop the history candidates on disoccluded pixels (1 always, 2/3 only where history contradicts level 2 by >0.1/0.2); +4: fill from the nearest same-surface previous pixel instead (transformer-SR ghosting fix)
static float g_cStale = 0.0f;    // --cstale T: release the coarse clamp / gate where the history persistently lags the current frame (log gap > T)
static float g_cSpec = 0.0f;     // --cspec K.b: release the coarse clamp / gate on glossy surfaces under camera motion (specular fraction x K, partial b; 0 = off; v30 setting: 4.5)
static float g_cGateH = 0.0f;    // --cgateh t: additional coarse-level gate on the plain history deviation (log ratio > t), 0 = off (v30 setting: 0.10)
static uint32_t g_afA = 0;         // v15 specular-softness dial: 0 = off, 8 = alpha 0.7, 16 = alpha 0.4 (level-0 centre boost)
static bool g_dumpFast = false;     // dump mode: fast mouse-look-like trajectories at 30 FPS
static bool g_dumpSlow = false;     // dump mode: long, slow walks / orbits (classes 1-2)
static bool g_dumpPan = false;      // dump mode: interactive-control-like strafes / pans at the walk speed, aimed at silhouettes and mirrors (class 5)
static bool g_inDump = false;       // set by RunDump: PSR-mirror pixels are flagged in the diffuse alpha (padM bit 2, training loss mask)
static bool g_dumpFocus = false;    // dump mode: trajectories that orbit and look at the (glossy / mirror) spheres
static bool g_dumpStatic = false;   // dump mode: static camera (first pose held), one converged reference (1-frame ref file) shared by all frames
static bool g_dumpReuseRef = false; // dump mode: keep existing s*_ref.bin / s*_meta.txt, only render the noisy inputs (e.g. extra scales)
static bool g_dumpDn = false;       // dump mode: also record the GPU denoiser output (for shader/PyTorch parity checks)
static uint32_t g_refRng = 0;       // dump mode: RNG stream offset for the reference (independent re-renders measure reference noise)
static bool g_dumpPool = false;     // dump mode: also write the transformer-SR activation pool after frame 0 (layer-by-layer parity debugging)
static bool g_skipDn = false;       // dump mode: leave the raw noisy render untouched
static uint32_t g_jitterPhases = 0; // 0 = automatic (8 * scale^2, as recommended by the DLSS programming guide)
static float g_jsx = -1.0f, g_jsy = -1.0f; // sign applied to the jitter handed to DLSS (validated by the flythrough test)
static std::string g_sceneArg = "cornell"; // cornell | proc:<seed> | path or short name of an OBJ / glTF scene
static std::string g_envArg, g_assets;      // HDRI override; assets root
static float g_envScaleArg = -1, g_envRot = 0, g_sceneScale = 0, g_expArg = 0, g_fovY = 60.0f; static bool g_envRotFixed = false, g_measureExp = false;
static bool g_authoredCam = false; // scene_info.json supplied the camera: keep it, and expose for the lit pixels only
static int64_t g_animSeed = -1;     // --anim <seed>: dynamic scene content (anim.h); dump mode: --dump-anim generates one set per sequence
static bool g_dumpAnim = false;
static bool g_dumpAnimObjs = false;  // --dump-anim-objs: authored-scene backface tolerance + skip seeds that place no moving objects

static LRESULT CALLBACK WndProc(HWND h, UINT m, WPARAM w, LPARAM l);
// keeps the window responsive (no "Not Responding" ghosting) during long non-interactive loops such as reference rendering
static void PumpMessages() { MSG msg; while (PeekMessage(&msg, nullptr, 0, 0, PM_REMOVE)) { TranslateMessage(&msg); DispatchMessage(&msg); } }
static LRESULT CALLBACK WndProc(HWND h, UINT m, WPARAM w, LPARAM l)
{
    switch (m) {
    case WM_DESTROY: g_quit = true; PostQuitMessage(0); return 0;
    case WM_KEYDOWN: if (w < 256) { if (!g_keys[w]) g_pressed.push_back((int)w); g_keys[w] = true; } return 0;
    case WM_KEYUP: if (w < 256) g_keys[w] = false; return 0;
    case WM_RBUTTONDOWN: g_rmb = true; SetCapture(h); GetCursorPos(&g_lastMouse); return 0;
    case WM_RBUTTONUP: g_rmb = false; ReleaseCapture(); return 0;
    case WM_MOUSEMOVE:
        if (g_rmb) {
            POINT p; GetCursorPos(&p);
            g_dYaw += (p.x - g_lastMouse.x) * 0.0025f; g_dPitch -= (p.y - g_lastMouse.y) * 0.0025f;
            g_lastMouse = p;
        }
        return 0;
    }
    return DefWindowProc(h, m, w, l);
}

struct Buf { VkBuffer b = VK_NULL_HANDLE; VkDeviceMemory m = VK_NULL_HANDLE; VkDeviceAddress addr = 0; void* map = nullptr; VkDeviceSize size = 0; };
struct Tex { VkImage img = VK_NULL_HANDLE; VkDeviceMemory mem = VK_NULL_HANDLE; VkImageView view = VK_NULL_HANDLE; VkFormat fmt = VK_FORMAT_UNDEFINED; uint32_t w = 0, h = 0; };

class App {
public:
    // Vulkan core
    VkInstance inst = VK_NULL_HANDLE; VkPhysicalDevice pd = VK_NULL_HANDLE; VkDevice dev = VK_NULL_HANDLE; VkQueue queue = VK_NULL_HANDLE; uint32_t qfam = 0;
    VkPhysicalDeviceMemoryProperties memProps = {};
    VkSurfaceKHR surf = VK_NULL_HANDLE; VkSwapchainKHR swap = VK_NULL_HANDLE; std::vector<VkImage> swapImgs; std::vector<VkSemaphore> renderDone; VkSemaphore acquireSem = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE; VkCommandPool pool = VK_NULL_HANDLE; VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE; VkPipelineLayout pl = VK_NULL_HANDLE; VkPipeline psoPT = VK_NULL_HANDLE, psoTonemap = VK_NULL_HANDLE;
    VkDescriptorPool dpool = VK_NULL_HANDLE; VkDescriptorSet dset = VK_NULL_HANDLE;
    Buf cb, vbuf, ibuf, tmbuf, matbuf, blasBuf, tlasBuf, readback, lightBuf, envDistBuf, activeBuf, bvhNodeBuf, bvhIndexBuf;
    struct SceneTex { VkImage img = VK_NULL_HANDLE; VkDeviceMemory mem = VK_NULL_HANDLE; VkImageView view = VK_NULL_HANDLE; };
    std::vector<SceneTex> sceneTex; SceneTex envTex; VkSampler samp = VK_NULL_HANDLE;
    float preExp = 1.0f;     // scene exposure normalization (radiance scale applied in the path tracer)
    CpuBvh bvh; Placer placer; float moveScale = 1.0f;
    static constexpr uint32_t kMaxSceneTex = 2048;
    bool rayQueryHw = false;   // VK_KHR_ray_query + acceleration structures are usable
    bool coopMatrixHw = false; // the exact cooperative-matrix shape used by the MMA kernels is usable
    bool texUabSupported = false;
    uint32_t maxTexNormal = 1;  // bindless textures that fit a classic descriptor layout on this device
    uint32_t maxTexUab = 1;     // ...when descriptor-binding update-after-bind is available
    VkAccelerationStructureKHR blas = VK_NULL_HANDLE, tlas = VK_NULL_HANDLE;
    PFN_vkCreateAccelerationStructureKHR pfnCreateAS = nullptr; PFN_vkGetAccelerationStructureBuildSizesKHR pfnBuildSizes = nullptr;
    PFN_vkCmdBuildAccelerationStructuresKHR pfnBuildAS = nullptr; PFN_vkGetAccelerationStructureDeviceAddressKHR pfnASAddr = nullptr;
    std::vector<std::string> ngxInstExts, ngxDevExts;
    Tex color, diffuse, specular, normRgh, depth, motion, expZ, dlssOut, ldr;
    // SVGF + FSR1 (non-learned baseline)
    struct SvPC { uint32_t renderW, renderH, dispW, dispH, reset, cur, stepSize, src, writeHist, taaOn; float alphaColor, alphaMoments, rcasSharp, phiColor, phiNormal, pad1, jitterX, jitterY, taaAlpha, pad2; };
    VkDescriptorSetLayout svDsl = VK_NULL_HANDLE; VkPipelineLayout svPl = VK_NULL_HANDLE; VkDescriptorSet svSet = VK_NULL_HANDLE; VkPipeline psoSv[7] = {};
    Tex svPrevDepth, svPrevNrm, svHistI[2], svHistM[2], svTmp[2], svOut, svEasu, svTaa[2]; uint32_t svCur = 0; bool useSvgf = false;
    uint32_t renderW = 0, renderH = 0;

    // learned denoiser
    VkDescriptorSetLayout dnDsl = VK_NULL_HANDLE; VkPipelineLayout dnPl = VK_NULL_HANDLE; VkDescriptorSet dnSet = VK_NULL_HANDLE;
    VkPipeline psoDnPrep = VK_NULL_HANDLE, psoDnConv = VK_NULL_HANDLE, psoDnFinal = VK_NULL_HANDLE, psoTfQKV = VK_NULL_HANDLE, psoTfAttn = VK_NULL_HANDLE, psoTfMLP = VK_NULL_HANDLE;
    Buf dnWT; bool dnTfOk = false, useTf = false; uint32_t dnPar = 0;
    uint32_t dnTWOff[8] = {}, dnTBOff[8] = {}, dnTBlk[4] = {}, dnOffTk = 0, dnOffQKV = 0, dnOffAtt = 0, dnOffTT[5] = {}, dnOffFeat = 0, dnOffKV[2][4] = {}, dnOffTG[2] = {};
    // transformer-SR (v4): render-resolution network with a learned upsampling KPN head (dn.hlsl DnFinalSR)
    VkPipeline psoDnFinalSR = VK_NULL_HANDLE, psoDnAfLevel = VK_NULL_HANDLE, psoDnFinalSR10 = VK_NULL_HANDLE;
    VkPipeline psoDnAfNz = VK_NULL_HANDLE, psoDnAfDown = VK_NULL_HANDLE, psoDnAfLevelC = VK_NULL_HANDLE, psoDnAfUp = VK_NULL_HANDLE, psoDnCoarseTA = VK_NULL_HANDLE; Buf dnWS; bool dnSROk = false, useTfSR = false;
    uint32_t srCH[2] = {}, srCHp = 0; bool srCHv = false;  // coarse-level (3 / 4) temporal accumulation, render res, 2 planes each, ping-pong (DnCoarseTA)
    uint32_t srCS[2] = {}, srCSp = 0; bool srCSv = false;  // smoothed coarse-level mixture share, display res, ping-pong (DnFinalSR10 --wta)
    uint32_t srNL = 12; uint32_t dnSWOff[14] = {}, dnSBOff[14] = {}, dnSHOff[14] = {}, dnSBlk[4] = {}, dnSBlkH[4] = {};
    uint32_t srXR = 0, srTA = 0, srE0 = 0, srD1 = 0, srT0 = 0, srG4 = 0, srG = 0, srU1 = 0, srU0 = 0, srZ = 0, srZ2 = 0;
    uint32_t srPmW = 0;  // history-anomaly persistence, motion-compensated by DnPrep for DnFinalSR10 (display res, .x)
    bool srAfk = false, srAA = false, srV11 = false, srTrim = false; uint32_t srAH = 0, srAF = 0, srLv = 0; // v6 affinity levels / v10 learned 5x5 resampling kernel
    uint32_t srAfB = 0, srC2 = 0, srC4 = 0; bool srTP = false, srV60 = false; float srTPb = 0, srTPt = 0; // v11: affinity-head input B (X planes 1-4 + noisy radiance), 1/2- and 1/4-res pyramid buffers; v60 fast history
    Buf dnPool, dnW; bool dnWeightsOk = false; bool useCustom = false, noDn = false;
    struct DnPC { uint32_t v[28]; };
    struct DnLayer { uint32_t cinB, coutB; };
    static constexpr int kDnLayers = 8;
    uint32_t dnOffX = 0, dnOffHist = 0, dnOffGuide = 0, dnOffOut = 0, dnOffT[8] = {}; // pool offsets (float4 units)
    uint32_t dnWOff[8] = {}, dnBOff[8] = {};
    // fp16 tensor-core path: weights repacked to fp16 [tap*CinPad + cin][CoutPad] appended to the weight buffers (offsets in halves)
    std::map<uint64_t, VkPipeline> psoMmaConv, psoMmaConv8; std::vector<uint32_t> mmaConvSpv, mmaConv8Spv; // keyed by (Cout/16, shared input tile size)
    VkPipeline psoMmaQKV = VK_NULL_HANDLE, psoMmaAttn = VK_NULL_HANDLE, psoMmaMLP = VK_NULL_HANDLE;
    bool mmaOk = false, useMma = false, mma8Ok = false, useInt8 = false;
    uint32_t dn8W[8] = {}, dn8Q[8] = {}, dnT8W[8] = {}, dnT8Q[8] = {}; uint32_t dn8Mask = 0, dnT8Mask = 0; // int8 weights (16-byte units) / scales (float index)
    uint32_t dnHOff[8] = {}, dnTHOff[8] = {}, dnTBlkH[4] = {};
    SceneData scene;
    // dynamic content (anim.h): static counts, the animated set, its GPU state (separate BLAS, TLAS instance 1, prev-position buffer)
    StaticCounts stat; AnimSet anim; float animT = 0, animLastT = 0, animUploadedT = -1, animUploadedTp = -1; bool animPaused = false, animDirty = true;
    VkAccelerationStructureKHR dynBlas = VK_NULL_HANDLE; Buf dynBlasBuf, dynScratch, instBuf, tlasScratch, prevPosBuf, dynStage; VkDeviceSize tlasScratchSize = 0;
    PFN_vkDestroyAccelerationStructureKHR pfnDestroyAS = nullptr;
    std::vector<Vertex> animVerts; std::vector<XMFLOAT3> animPrev; std::vector<Mat> animMats;
    // compute fallback (no VK_KHR_ray_query): the flat SAH BVH is rebuilt on the CPU whenever the animated vertices change
    Buf bvhStage; VkDeviceSize bvhNodeBytes = 0, bvhIndexBytes = 0; bool bvhFlatDirty = false;
    bool ngxReady = false;
    NVSDK_NGX_Parameter* ngxCaps = nullptr;
    NVSDK_NGX_Parameter* ngxParams = nullptr;
    NVSDK_NGX_Handle* dlssd = nullptr;
    int mode = 1; // -1 = DLSS off, 0 = DLAA, 1 = Quality, 2 = Balanced, 3 = Performance, 4 = Ultra Performance
    bool resetHistory = true;

    // camera
    XMFLOAT3 camPos = { 0.0f, 1.5f, 2.6f };
    float yaw = 0, pitch = -0.05f;
    bool autoCam = false;
    float autoT = 0;

    // test instrumentation: aux-buffer readbacks and the exact camera state of the last rendered frame
    struct RB { Buf buf; UINT w = 0, h = 0, bpp = 0, pitch = 0; };
    struct Dbg { XMFLOAT4X4 vp, prevVp; XMFLOAT3 cam, fwd, right, up, prevCam, prevFwd; float jx, jy, tanH, aspect; } dbg = {};
    XMFLOAT3 prevCamPos = {}, prevCamFwd = {};
    float camMotPx = 0, prevCamMotPx = 0, mvFloor = 0;
    bool captureAux = false; float frameMs = 16.6f; bool havePrevT = false; std::chrono::steady_clock::time_point lastRenderT;
    RB rbDif, rbNrm, rbDepth, rbMv, rbCol, rbSpec, rbExpZ, rbDn;
    XMFLOAT4X4 prevVP;
    bool havePrev = false;
    uint32_t frameIdx = 0;
    int bounces = 3;
    float exposure = 1.0f;

    // ------------------------------------------------------------ GPU timestamps (only active in --bench)
    VkQueryPool tsPool = VK_NULL_HANDLE; float tsPeriodNs = 1; static const int kTs = 64; const char* tsName[kTs] = {}; int tsN = 0;
    std::vector<std::string> tsOrder; std::map<std::string, double> tsSum; int tsFrames = 0;
    void TS(const char* n) { if (!tsPool || tsN >= kTs) return; vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, tsPool, tsN); tsName[tsN++] = n; }
    void TsCollect() {
        if (!tsPool || tsN < 2) return;
        uint64_t t[kTs]; Check(vkGetQueryPoolResults(dev, tsPool, 0, tsN, sizeof(t), t, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT), "query results");
        for (int i = 1; i < tsN; ++i) { std::string n = tsName[i]; if (!tsSum.count(n)) tsOrder.push_back(n); tsSum[n] += (t[i] - t[i - 1]) * tsPeriodNs * 1e-6; }
        ++tsFrames;
    }

    // ------------------------------------------------------------ Vulkan plumbing
    void Flush() { if (dev) vkDeviceWaitIdle(dev); }
    void BeginCmd() {
        Check(vkResetCommandBuffer(cmd, 0), "reset cmd");
        VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO }; bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        Check(vkBeginCommandBuffer(cmd, &bi), "begin cmd");
    }
    void Submit(VkSemaphore wait = VK_NULL_HANDLE, VkSemaphore signal = VK_NULL_HANDLE) {
        Check(vkEndCommandBuffer(cmd), "end cmd");
        VkPipelineStageFlags ws = VK_PIPELINE_STAGE_TRANSFER_BIT;
        VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO }; si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
        if (wait) { si.waitSemaphoreCount = 1; si.pWaitSemaphores = &wait; si.pWaitDstStageMask = &ws; }
        if (signal) { si.signalSemaphoreCount = 1; si.pSignalSemaphores = &signal; }
        Check(vkQueueSubmit(queue, 1, &si, fence), "submit");
        Check(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX), "wait fence");
        Check(vkResetFences(dev, 1, &fence), "reset fence");
    }
    void EndCmd() { Submit(); }
    // Conservative full barrier between passes (the workload is a handful of dependent dispatches per frame).
    void Barrier() {
        VkMemoryBarrier mb = { VK_STRUCTURE_TYPE_MEMORY_BARRIER }; mb.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT; mb.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    }
    void ImageBarrier(VkImage img, VkImageLayout from, VkImageLayout to) {
        VkImageMemoryBarrier b = { VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER }; b.oldLayout = from; b.newLayout = to; b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = img; b.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
        b.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT; b.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
    }

    uint32_t FindMem(uint32_t bits, VkMemoryPropertyFlags want) {
        for (uint32_t i = 0; i < memProps.memoryTypeCount; ++i)
            if ((bits & (1u << i)) && (memProps.memoryTypes[i].propertyFlags & want) == want) return i;
        return UINT32_MAX;
    }
    VkDeviceMemory Alloc(const VkMemoryRequirements& mr, VkMemoryPropertyFlags props, bool deviceAddress) {
        uint32_t t = FindMem(mr.memoryTypeBits, props); if (t == UINT32_MAX) throw std::runtime_error("no suitable memory type");
        VkMemoryAllocateFlagsInfo fi = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO }; fi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
        VkMemoryAllocateInfo ai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO }; ai.allocationSize = mr.size; ai.memoryTypeIndex = t; if (deviceAddress) ai.pNext = &fi;
        VkDeviceMemory m; Check(vkAllocateMemory(dev, &ai, nullptr, &m), "vkAllocateMemory"); return m;
    }
    Buf MakeBuffer(VkDeviceSize size, VkBufferUsageFlags usage, bool hostVisible) {
        Buf r; r.size = std::max<VkDeviceSize>(size, 16);
        VkBufferCreateInfo bi = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO }; bi.size = r.size; bi.usage = usage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT; bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        Check(vkCreateBuffer(dev, &bi, nullptr, &r.b), "vkCreateBuffer");
        VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev, r.b, &mr);
        // Host buffers prefer cached memory so test readbacks are fast.
        if (hostVisible && FindMem(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != UINT32_MAX)
            r.m = Alloc(mr, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, true);
        else r.m = Alloc(mr, hostVisible ? (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, true);
        Check(vkBindBufferMemory(dev, r.b, r.m, 0), "bind buffer");
        VkBufferDeviceAddressInfo ai = { VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO }; ai.buffer = r.b; r.addr = vkGetBufferDeviceAddress(dev, &ai);
        if (hostVisible) Check(vkMapMemory(dev, r.m, 0, VK_WHOLE_SIZE, 0, &r.map), "map");
        return r;
    }
    void FreeBuf(Buf& b) { if (b.map) vkUnmapMemory(dev, b.m); if (b.b) vkDestroyBuffer(dev, b.b, nullptr); if (b.m) vkFreeMemory(dev, b.m, nullptr); b = Buf(); }
    template <class T> Buf Upload(const std::vector<T>& v, VkBufferUsageFlags usage) {
        Buf r = MakeBuffer(v.size() * sizeof(T), usage, true); memcpy(r.map, v.data(), v.size() * sizeof(T)); return r;
    }
    Tex MakeTex(uint32_t w, uint32_t h, VkFormat f) {
        Tex t; t.w = w; t.h = h; t.fmt = f;
        VkImageCreateInfo ci = { VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO }; ci.imageType = VK_IMAGE_TYPE_2D; ci.format = f; ci.extent = { w, h, 1 }; ci.mipLevels = 1; ci.arrayLayers = 1;
        ci.samples = VK_SAMPLE_COUNT_1_BIT; ci.tiling = VK_IMAGE_TILING_OPTIMAL; ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED; ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ci.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        Check(vkCreateImage(dev, &ci, nullptr, &t.img), "vkCreateImage");
        VkMemoryRequirements mr; vkGetImageMemoryRequirements(dev, t.img, &mr); t.mem = Alloc(mr, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, false);
        Check(vkBindImageMemory(dev, t.img, t.mem, 0), "bind image");
        VkImageViewCreateInfo vi = { VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO }; vi.image = t.img; vi.viewType = VK_IMAGE_VIEW_TYPE_2D; vi.format = f; vi.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
        Check(vkCreateImageView(dev, &vi, nullptr, &t.view), "vkCreateImageView");
        BeginCmd(); ImageBarrier(t.img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL); EndCmd(); // every image lives in GENERAL for its whole life
        return t;
    }
    void FreeTex(Tex& t) { if (t.view) vkDestroyImageView(dev, t.view, nullptr); if (t.img) vkDestroyImage(dev, t.img, nullptr); if (t.mem) vkFreeMemory(dev, t.mem, nullptr); t = Tex(); }

    static bool HasExt(const std::vector<VkExtensionProperties>& v, const char* n) { for (auto& e : v) if (!strcmp(e.extensionName, n)) return true; return false; }

    static bool RayFeaturesSupported(VkPhysicalDevice p) {
        VkPhysicalDeviceRayQueryFeaturesKHR rq = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR };
        VkPhysicalDeviceAccelerationStructureFeaturesKHR asf = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR };
        VkPhysicalDeviceVulkan12Features v12 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES };
        VkPhysicalDeviceFeatures2 f2 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 };
        rq.rayQuery = VK_TRUE;
        asf.accelerationStructure = VK_TRUE;
        v12.bufferDeviceAddress = VK_TRUE;
        asf.pNext = &rq;
        v12.pNext = &asf;
        f2.pNext = &v12;
        vkGetPhysicalDeviceFeatures2(p, &f2);
        return rq.rayQuery == VK_TRUE && asf.accelerationStructure == VK_TRUE && v12.bufferDeviceAddress == VK_TRUE;
    }

    VkExtent2D swapExt = {};  // may be smaller than the display size when the OS clamps the window to the screen
    void CreateSwapchain() {
        VkSurfaceCapabilitiesKHR caps; Check(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(pd, surf, &caps), "surface caps");
        VkExtent2D ext = caps.currentExtent;
        if (ext.width == 0xFFFFFFFFu) ext = { g_dispW, g_dispH };
        if (ext.width == 0 || ext.height == 0) { printf("Window has zero-size surface (minimized); presentation disabled.\n"); return; }
        uint32_t n = 0; vkGetPhysicalDeviceSurfaceFormatsKHR(pd, surf, &n, nullptr); std::vector<VkSurfaceFormatKHR> fm(n); vkGetPhysicalDeviceSurfaceFormatsKHR(pd, surf, &n, fm.data());
        VkSurfaceFormatKHR sf = fm[0]; for (auto& f : fm) if (f.format == VK_FORMAT_B8G8R8A8_UNORM && f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) sf = f;
        vkGetPhysicalDeviceSurfacePresentModesKHR(pd, surf, &n, nullptr); std::vector<VkPresentModeKHR> pm(n); vkGetPhysicalDeviceSurfacePresentModesKHR(pd, surf, &n, pm.data());
        VkPresentModeKHR mode = VK_PRESENT_MODE_FIFO_KHR; for (auto m : pm) if (m == VK_PRESENT_MODE_IMMEDIATE_KHR) mode = m;
        VkSwapchainCreateInfoKHR ci = { VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR }; ci.surface = surf; ci.minImageCount = std::max(3u, caps.minImageCount);
        if (caps.maxImageCount) ci.minImageCount = std::min(ci.minImageCount, caps.maxImageCount);
        ci.imageFormat = sf.format; ci.imageColorSpace = sf.colorSpace; ci.imageExtent = ext; ci.imageArrayLayers = 1; ci.imageUsage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
        ci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE; ci.preTransform = caps.currentTransform; ci.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR; ci.presentMode = mode; ci.clipped = VK_TRUE;
        Check(vkCreateSwapchainKHR(dev, &ci, nullptr, &swap), "vkCreateSwapchainKHR"); swapExt = ext;
        vkGetSwapchainImagesKHR(dev, swap, &n, nullptr); swapImgs.resize(n); vkGetSwapchainImagesKHR(dev, swap, &n, swapImgs.data());
        VkSemaphoreCreateInfo si = { VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO }; renderDone.resize(n);
        for (auto& s : renderDone) Check(vkCreateSemaphore(dev, &si, nullptr, &s), "semaphore");
    }

    void InitVulkan(HWND hwnd, bool debug, bool wantNgx) {
        if (wantNgx) { // extensions NGX needs on the instance/device
            unsigned ic = 0, dc = 0; const char** ie = nullptr; const char** de = nullptr;
            if (!NVSDK_NGX_FAILED(NVSDK_NGX_VULKAN_RequiredExtensions(&ic, &ie, &dc, &de))) { for (unsigned i = 0; i < ic; ++i) ngxInstExts.push_back(ie[i]); for (unsigned i = 0; i < dc; ++i) ngxDevExts.push_back(de[i]); }
        }
        uint32_t n = 0; vkEnumerateInstanceExtensionProperties(nullptr, &n, nullptr); std::vector<VkExtensionProperties> iex(n); vkEnumerateInstanceExtensionProperties(nullptr, &n, iex.data());
        std::set<std::string> ie = { VK_KHR_SURFACE_EXTENSION_NAME, VK_KHR_WIN32_SURFACE_EXTENSION_NAME };
        for (auto& e : ngxInstExts) if (HasExt(iex, e.c_str())) ie.insert(e); else printf("Instance extension required by NGX is missing: %s\n", e.c_str());
        std::vector<const char*> iev; for (auto& e : ie) iev.push_back(e.c_str());
        std::vector<const char*> layers; if (debug) layers.push_back("VK_LAYER_KHRONOS_validation");
        VkApplicationInfo ai = { VK_STRUCTURE_TYPE_APPLICATION_INFO }; ai.pApplicationName = "PathTracer"; ai.apiVersion = VK_API_VERSION_1_3;
        VkInstanceCreateInfo ici = { VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO }; ici.pApplicationInfo = &ai; ici.enabledExtensionCount = (uint32_t)iev.size(); ici.ppEnabledExtensionNames = iev.data();
        ici.enabledLayerCount = (uint32_t)layers.size(); ici.ppEnabledLayerNames = layers.data();
        Check(vkCreateInstance(&ici, nullptr, &inst), "vkCreateInstance");

        // Prefer a discrete GPU with hardware ray query support, but still accept
        // a compute-only device: pt.hlsl has a flat-BVH traversal fallback.
        vkEnumeratePhysicalDevices(inst, &n, nullptr); std::vector<VkPhysicalDevice> pds(n); vkEnumeratePhysicalDevices(inst, &n, pds.data());
        int bestScore = -1; std::vector<VkExtensionProperties> bestExt; bool bestRay = false;
        for (auto p : pds) {
            uint32_t en = 0; vkEnumerateDeviceExtensionProperties(p, nullptr, &en, nullptr); std::vector<VkExtensionProperties> ex(en); vkEnumerateDeviceExtensionProperties(p, nullptr, &en, ex.data());
            if (!HasExt(ex, VK_KHR_SWAPCHAIN_EXTENSION_NAME)) continue;
            VkPhysicalDeviceProperties pr; vkGetPhysicalDeviceProperties(p, &pr);
            const bool ray = HasExt(ex, VK_KHR_RAY_QUERY_EXTENSION_NAME) &&
                             HasExt(ex, VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME) &&
                             HasExt(ex, VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME) &&
                             RayFeaturesSupported(p);
            int s = (ray ? 10 : 0) + (pr.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? 2 : 1);
            if (s > bestScore) { bestScore = s; pd = p; bestExt = ex; bestRay = ray; }
        }
        if (!pd) throw std::runtime_error("No Vulkan 1.3 device with compute + swapchain support found");
        rayQueryHw = bestRay;
        VkPhysicalDeviceProperties pr; vkGetPhysicalDeviceProperties(pd, &pr);
        printf("Adapter: %s (Vulkan %u.%u.%u), ray path: %s\n", pr.deviceName, VK_VERSION_MAJOR(pr.apiVersion), VK_VERSION_MINOR(pr.apiVersion), VK_VERSION_PATCH(pr.apiVersion),
               rayQueryHw ? "VK_KHR_ray_query" : "pure compute BVH fallback");
        vkGetPhysicalDeviceMemoryProperties(pd, &memProps);

        VkPhysicalDeviceDescriptorIndexingFeatures diFeatures = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES };
        VkPhysicalDeviceVulkan12Features supported12 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES };
        supported12.pNext = &diFeatures;
        VkPhysicalDeviceFeatures2 supported2 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 };
        supported2.pNext = &supported12;
        vkGetPhysicalDeviceFeatures2(pd, &supported2);
        texUabSupported = diFeatures.descriptorBindingSampledImageUpdateAfterBind == VK_TRUE &&
                          diFeatures.descriptorBindingPartiallyBound == VK_TRUE;

        VkPhysicalDeviceDescriptorIndexingProperties diProps = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_PROPERTIES };
        VkPhysicalDeviceProperties2 props2 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2 };
        props2.pNext = &diProps;
        vkGetPhysicalDeviceProperties2(pd, &props2);
        const VkPhysicalDeviceLimits& lim = pr.limits;
        // The path-tracer set has roughly two dozen non-texture descriptors; reserve a conservative margin.
        maxTexNormal = std::max(1u, std::min({ lim.maxPerStageDescriptorSampledImages - 4,
                                              lim.maxDescriptorSetSampledImages - 4,
                                              lim.maxPerStageResources - 32 }));
        maxTexUab = std::max(1u, std::min({ diProps.maxPerStageDescriptorUpdateAfterBindSampledImages - 4,
                                            diProps.maxDescriptorSetUpdateAfterBindSampledImages - 4,
                                            diProps.maxPerStageUpdateAfterBindResources - 32 }));
        printf("Descriptor texture capacity: %u classic, %u update-after-bind (%s)\n", maxTexNormal, maxTexUab,
               texUabSupported ? "supported" : "unsupported");

        VkWin32SurfaceCreateInfoKHR sci = { VK_STRUCTURE_TYPE_WIN32_SURFACE_CREATE_INFO_KHR }; sci.hinstance = GetModuleHandle(nullptr); sci.hwnd = hwnd;
        Check(vkCreateWin32SurfaceKHR(inst, &sci, nullptr, &surf), "vkCreateWin32SurfaceKHR");
        vkGetPhysicalDeviceQueueFamilyProperties(pd, &n, nullptr); std::vector<VkQueueFamilyProperties> qf(n); vkGetPhysicalDeviceQueueFamilyProperties(pd, &n, qf.data());
        qfam = UINT32_MAX;
        for (uint32_t i = 0; i < n; ++i) { VkBool32 ok = VK_FALSE; vkGetPhysicalDeviceSurfaceSupportKHR(pd, i, surf, &ok); if (ok && (qf[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) && (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT)) { qfam = i; break; } }
        if (qfam == UINT32_MAX) throw std::runtime_error("no graphics+compute+present queue family");

        std::set<std::string> de = { VK_KHR_SWAPCHAIN_EXTENSION_NAME };
        if (rayQueryHw) {
            de.insert(VK_KHR_RAY_QUERY_EXTENSION_NAME);
            de.insert(VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME);
            de.insert(VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME);
        }
        for (auto& e : ngxDevExts) if (HasExt(bestExt, e.c_str())) de.insert(e); else printf("Device extension required by NGX is missing: %s\n", e.c_str());
        // tensor cores: need 16x16x16 fp16 x fp16 -> fp32 subgroup-scope cooperative matrices + fp16 arithmetic / 16-bit storage
        VkPhysicalDeviceCooperativeMatrixFeaturesKHR cmf = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR };
        VkPhysicalDeviceVulkan11Features q11 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES }; q11.pNext = &cmf;
        VkPhysicalDeviceVulkan12Features q12 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES }; q12.pNext = &q11;
        VkPhysicalDeviceFeatures2 qf2 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 }; qf2.pNext = &q12;
        if (HasExt(bestExt, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME)) {
            vkGetPhysicalDeviceFeatures2(pd, &qf2);
            auto getProps = (PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR)vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");
            bool shape = false;
            if (getProps) {
                uint32_t pn = 0; getProps(pd, &pn, nullptr); std::vector<VkCooperativeMatrixPropertiesKHR> cp(pn, { VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR }); getProps(pd, &pn, cp.data());
                if (g_bench) for (auto& c : cp) printf("coopmat M%u N%u K%u A%d B%d C%d R%d scope%d sat%d\n", c.MSize, c.NSize, c.KSize, c.AType, c.BType, c.CType, c.ResultType, c.scope, c.saturatingAccumulation);
                for (auto& c : cp) mma8Ok |= c.MSize == 16 && c.NSize == 16 && c.KSize == 32 && c.AType == VK_COMPONENT_TYPE_SINT8_KHR && c.BType == VK_COMPONENT_TYPE_SINT8_KHR &&
                                             c.CType == VK_COMPONENT_TYPE_SINT32_KHR && c.ResultType == VK_COMPONENT_TYPE_SINT32_KHR && c.scope == VK_SCOPE_SUBGROUP_KHR;
                for (auto& c : cp) shape |= c.MSize == 16 && c.NSize == 16 && c.KSize == 16 && c.AType == VK_COMPONENT_TYPE_FLOAT16_KHR && c.BType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                                            c.CType == VK_COMPONENT_TYPE_FLOAT32_KHR && c.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR && c.scope == VK_SCOPE_SUBGROUP_KHR;
            }
            VkPhysicalDeviceSubgroupProperties sp = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES }; VkPhysicalDeviceProperties2 pp2 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2 }; pp2.pNext = &sp;
            vkGetPhysicalDeviceProperties2(pd, &pp2);
            mmaOk = shape && cmf.cooperativeMatrix && q12.shaderFloat16 && q11.storageBuffer16BitAccess && q12.vulkanMemoryModel && sp.subgroupSize == 32;
            mma8Ok = mma8Ok && mmaOk && q12.shaderInt8;
        }
        coopMatrixHw = mmaOk;
        printf("Tensor-core fp16 denoiser kernels: %s\n", mmaOk ? (g_mma ? "enabled" : "supported, disabled by --fp32") : "not supported - using fp32 kernels");
        if (g_int8) printf("Tensor-core int8 conv kernels: %s\n", mma8Ok && g_mma ? "enabled" : "not supported");
        if (mmaOk) de.insert(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
        std::vector<const char*> dev_ext; for (auto& e : de) dev_ext.push_back(e.c_str());

        VkPhysicalDeviceRayQueryFeaturesKHR rq = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR };
        VkPhysicalDeviceAccelerationStructureFeaturesKHR asf = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR };
        VkPhysicalDeviceVulkan11Features f11 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES };
        VkPhysicalDeviceVulkan12Features f12 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES };
        VkPhysicalDeviceCooperativeMatrixFeaturesKHR cmEn = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR };

        rq.rayQuery = rayQueryHw ? VK_TRUE : VK_FALSE;
        asf.accelerationStructure = rayQueryHw ? VK_TRUE : VK_FALSE;
        f12.bufferDeviceAddress = VK_TRUE;
        f12.runtimeDescriptorArray = VK_TRUE;
        f12.shaderSampledImageArrayNonUniformIndexing = VK_TRUE;
        f12.descriptorBindingPartiallyBound = VK_TRUE; // bindless scene textures
        f12.descriptorBindingSampledImageUpdateAfterBind = texUabSupported ? VK_TRUE : VK_FALSE;

        void* featureNext = nullptr;
        if (rayQueryHw) {
            rq.pNext = featureNext;
            asf.pNext = &rq;
            featureNext = &asf;
        }
        if (mmaOk) {
            f12.shaderFloat16 = VK_TRUE;
            f12.shaderInt8 = mma8Ok ? VK_TRUE : VK_FALSE;
            f12.vulkanMemoryModel = VK_TRUE;
            f11.storageBuffer16BitAccess = VK_TRUE;
            cmEn.cooperativeMatrix = VK_TRUE;
            cmEn.pNext = featureNext;
            f11.pNext = &cmEn;
            featureNext = &f11;
        }
        f12.pNext = featureNext;

        VkPhysicalDeviceFeatures2 f2 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 };
        f2.features.shaderStorageImageExtendedFormats = VK_TRUE;
        f2.features.shaderInt64 = VK_FALSE;
        f2.pNext = &f12;
        float prio = 1; VkDeviceQueueCreateInfo qci = { VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO }; qci.queueFamilyIndex = qfam; qci.queueCount = 1; qci.pQueuePriorities = &prio;
        VkDeviceCreateInfo dci = { VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO }; dci.pNext = &f2; dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci; dci.enabledExtensionCount = (uint32_t)dev_ext.size(); dci.ppEnabledExtensionNames = dev_ext.data();
        Check(vkCreateDevice(pd, &dci, nullptr, &dev), "vkCreateDevice");
        vkGetDeviceQueue(dev, qfam, 0, &queue);
        pfnCreateAS = (PFN_vkCreateAccelerationStructureKHR)vkGetDeviceProcAddr(dev, "vkCreateAccelerationStructureKHR");
        pfnBuildSizes = (PFN_vkGetAccelerationStructureBuildSizesKHR)vkGetDeviceProcAddr(dev, "vkGetAccelerationStructureBuildSizesKHR");
        pfnBuildAS = (PFN_vkCmdBuildAccelerationStructuresKHR)vkGetDeviceProcAddr(dev, "vkCmdBuildAccelerationStructuresKHR");
        pfnASAddr = (PFN_vkGetAccelerationStructureDeviceAddressKHR)vkGetDeviceProcAddr(dev, "vkGetAccelerationStructureDeviceAddressKHR");
        pfnDestroyAS = (PFN_vkDestroyAccelerationStructureKHR)vkGetDeviceProcAddr(dev, "vkDestroyAccelerationStructureKHR");

        VkCommandPoolCreateInfo pci = { VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO }; pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT; pci.queueFamilyIndex = qfam;
        Check(vkCreateCommandPool(dev, &pci, nullptr, &pool), "command pool");
        VkCommandBufferAllocateInfo cai = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO }; cai.commandPool = pool; cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cai.commandBufferCount = 1;
        Check(vkAllocateCommandBuffers(dev, &cai, &cmd), "command buffer");
        VkFenceCreateInfo fci = { VK_STRUCTURE_TYPE_FENCE_CREATE_INFO }; Check(vkCreateFence(dev, &fci, nullptr, &fence), "fence");
        VkSemaphoreCreateInfo semi = { VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO }; Check(vkCreateSemaphore(dev, &semi, nullptr, &acquireSem), "semaphore");
        CreateSwapchain();
    }

    std::vector<uint32_t> ReadSpv(const std::string& path) {
        FILE* f = nullptr; fopen_s(&f, path.c_str(), "rb"); if (!f) throw std::runtime_error("missing file: " + path);
        fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET); std::vector<uint32_t> d(n / 4); fread(d.data(), 1, n, f); fclose(f); return d;
    }

    void InitPipelines(const std::string& dir) {
        const uint32_t actualTexCount = (uint32_t)scene.tex.size();
        const uint32_t texArrayCount = std::max(1u, actualTexCount);
        const bool useTexUab = actualTexCount > maxTexNormal;
        if (actualTexCount > kMaxSceneTex ||
            (useTexUab && (!texUabSupported || actualTexCount > maxTexUab))) {
            throw std::runtime_error("scene uses more textures than this Vulkan device can bind");
        }
        if (useTexUab)
            printf("Using update-after-bind descriptors for %u scene textures (classic capacity %u).\n", actualTexCount, maxTexNormal);

        std::vector<VkDescriptorSetLayoutBinding> b;
        auto add = [&](uint32_t i, VkDescriptorType t) { VkDescriptorSetLayoutBinding x = {}; x.binding = i; x.descriptorType = t; x.descriptorCount = 1; x.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT; b.push_back(x); };
        add(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
        add(1, rayQueryHw ? VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
        for (uint32_t i = 2; i <= 5; ++i) add(i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
        for (uint32_t i = 6; i <= 7; ++i) add(i, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE);
        for (uint32_t i = 8; i <= 15; ++i) add(i, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        add(16, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER); add(17, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER); add(18, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE); add(19, VK_DESCRIPTOR_TYPE_SAMPLER);
        add(21, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
        add(22, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER); add(23, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER); add(24, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
        add(20, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE); b.back().descriptorCount = texArrayCount;
        std::vector<VkDescriptorBindingFlags> bf(b.size(), 0);
        bf.back() = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT |
                    (useTexUab ? VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT : 0);
        VkDescriptorSetLayoutBindingFlagsCreateInfo bfi = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO }; bfi.bindingCount = (uint32_t)bf.size(); bfi.pBindingFlags = bf.data();
        VkDescriptorSetLayoutCreateInfo li = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
        li.flags = useTexUab ? VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT : 0;
        li.bindingCount = (uint32_t)b.size(); li.pBindings = b.data(); li.pNext = &bfi;
        Check(vkCreateDescriptorSetLayout(dev, &li, nullptr, &dsl), "descriptor set layout");
        VkPipelineLayoutCreateInfo pli = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO }; pli.setLayoutCount = 1; pli.pSetLayouts = &dsl;
        Check(vkCreatePipelineLayout(dev, &pli, nullptr, &pl), "pipeline layout");
        auto mk = [&](const char* file, const char* entry, VkPipeline& pso) {
            auto code = ReadSpv(dir + file);
            VkShaderModuleCreateInfo mi = { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO }; mi.codeSize = code.size() * 4; mi.pCode = code.data();
            VkShaderModule sm; Check(vkCreateShaderModule(dev, &mi, nullptr, &sm), file);
            VkComputePipelineCreateInfo ci = { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO }; ci.layout = pl;
            ci.stage = { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, entry, nullptr };
            Check(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &ci, nullptr, &pso), file); vkDestroyShaderModule(dev, sm, nullptr);
        };
        mk(rayQueryHw ? "PT.spv" : "PT_sw.spv", "PT", psoPT);
        mk(rayQueryHw ? "Tonemap.spv" : "Tonemap_sw.spv", "Tonemap", psoTonemap);

        // learned denoiser: own layout (pool, weights, 7 sampled guide images, output image) + push constants
        {
            std::vector<VkDescriptorSetLayoutBinding> d; auto addd = [&](uint32_t i, VkDescriptorType t) { VkDescriptorSetLayoutBinding x = {}; x.binding = i; x.descriptorType = t; x.descriptorCount = 1; x.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT; d.push_back(x); };
            addd(0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER); addd(1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
            for (uint32_t i = 2; i <= 8; ++i) addd(i, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE);
            addd(9, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
            VkDescriptorSetLayoutCreateInfo dli = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO }; dli.bindingCount = (uint32_t)d.size(); dli.pBindings = d.data();
            Check(vkCreateDescriptorSetLayout(dev, &dli, nullptr, &dnDsl), "dn set layout");
            VkPushConstantRange pcr = { VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(DnPC) };
            VkPipelineLayoutCreateInfo dpli = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO }; dpli.setLayoutCount = 1; dpli.pSetLayouts = &dnDsl; dpli.pushConstantRangeCount = 1; dpli.pPushConstantRanges = &pcr;
            Check(vkCreatePipelineLayout(dev, &dpli, nullptr, &dnPl), "dn pipeline layout");
            auto mkd = [&](const char* file, const char* entry, VkPipeline& pso) {
                auto code = ReadSpv(dir + file);
                VkShaderModuleCreateInfo mi = { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO }; mi.codeSize = code.size() * 4; mi.pCode = code.data();
                VkShaderModule sm; Check(vkCreateShaderModule(dev, &mi, nullptr, &sm), file);
                VkComputePipelineCreateInfo ci = { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO }; ci.layout = dnPl;
                ci.stage = { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, entry, nullptr };
                Check(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &ci, nullptr, &pso), file); vkDestroyShaderModule(dev, sm, nullptr);
            };
            mkd("DnPrep.spv", "DnPrep", psoDnPrep); mkd("DnConv.spv", "DnConv", psoDnConv); mkd("DnFinal.spv", "DnFinal", psoDnFinal); mkd("DnFinalSR.spv", "DnFinalSR", psoDnFinalSR);
            mkd("DnFinalSR10.spv", "DnFinalSR10", psoDnFinalSR10); mkd("DnAfLevel.spv", "DnAfLevel", psoDnAfLevel);
            mkd("DnAfNz.spv", "DnAfNz", psoDnAfNz); mkd("DnAfDown.spv", "DnAfDown", psoDnAfDown); mkd("DnAfLevelC.spv", "DnAfLevelC", psoDnAfLevelC); mkd("DnAfUp.spv", "DnAfUp", psoDnAfUp);
            mkd("DnCoarseTA.spv", "DnCoarseTA", psoDnCoarseTA);
            mkd("DnTfQKV.spv", "DnTfQKV", psoTfQKV); mkd("DnTfAttn.spv", "DnTfAttn", psoTfAttn); mkd("DnTfMLP.spv", "DnTfMLP", psoTfMLP);
            if (mmaOk) {
                auto mkm = [&](const char* file, VkPipeline& pso, uint32_t nt) {
                    auto code = ReadSpv(dir + file);
                    VkShaderModuleCreateInfo mi = { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO }; mi.codeSize = code.size() * 4; mi.pCode = code.data();
                    VkShaderModule sm; Check(vkCreateShaderModule(dev, &mi, nullptr, &sm), file);
                    VkSpecializationMapEntry me[2] = { { 0, 0, 4 }, { 1, 4, 4 } }; uint32_t sv[2] = { nt, 2304 }; VkSpecializationInfo si = { 2, me, 8, sv };
                    VkComputePipelineCreateInfo ci = { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO }; ci.layout = dnPl;
                    ci.stage = { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, "main", &si };
                    Check(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &ci, nullptr, &pso), file); vkDestroyShaderModule(dev, sm, nullptr);
                };
                mmaConvSpv = ReadSpv(dir + "DnMmaCONV.spv"); if (mma8Ok) mmaConv8Spv = ReadSpv(dir + "DnMmaCONV8.spv");
                mkm("DnMmaQKV.spv", psoMmaQKV, 1); mkm("DnMmaATTN.spv", psoMmaAttn, 1); mkm("DnMmaMLP.spv", psoMmaMLP, 1);
            }
            useMma = mmaOk && g_mma; useInt8 = useMma && mma8Ok && g_int8;
        }
        // SVGF + FSR1 (+ TAA): 16 storage-image bindings (9..11 and 15 are ping-pong pairs) + push constants
        {
            std::vector<VkDescriptorSetLayoutBinding> d;
            for (uint32_t i = 0; i <= 15; ++i) { VkDescriptorSetLayoutBinding x = {}; x.binding = i; x.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE; x.descriptorCount = ((i >= 9 && i <= 11) || i == 15) ? 2 : 1; x.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT; d.push_back(x); }
            VkDescriptorSetLayoutCreateInfo sli = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO }; sli.bindingCount = (uint32_t)d.size(); sli.pBindings = d.data();
            Check(vkCreateDescriptorSetLayout(dev, &sli, nullptr, &svDsl), "svgf set layout");
            VkPushConstantRange pcr = { VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(SvPC) };
            VkPipelineLayoutCreateInfo spli = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO }; spli.setLayoutCount = 1; spli.pSetLayouts = &svDsl; spli.pushConstantRangeCount = 1; spli.pPushConstantRanges = &pcr;
            Check(vkCreatePipelineLayout(dev, &spli, nullptr, &svPl), "svgf pipeline layout");
            const char* names[7] = { "SvTemporal", "SvVariance", "SvAtrous", "SvModulate", "FsrEasu", "FsrRcas", "SvTaa" };
            for (int k = 0; k < 7; ++k) {
                auto code = ReadSpv(dir + names[k] + ".spv");
                VkShaderModuleCreateInfo mi = { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO }; mi.codeSize = code.size() * 4; mi.pCode = code.data();
                VkShaderModule sm; Check(vkCreateShaderModule(dev, &mi, nullptr, &sm), names[k]);
                VkComputePipelineCreateInfo ci = { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO }; ci.layout = svPl;
                ci.stage = { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, names[k], nullptr };
                Check(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &ci, nullptr, &psoSv[k]), names[k]); vkDestroyShaderModule(dev, sm, nullptr);
            }
        }
        VkDescriptorPoolSize ps[] = { { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1 }, { VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1 },         { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 16 }, { VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 10 + texArrayCount }, { VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 64 }, { VK_DESCRIPTOR_TYPE_SAMPLER, 1 } };
                VkDescriptorPoolCreateInfo dpi = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
                dpi.flags = useTexUab ? VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT : 0;
                dpi.maxSets = 3; dpi.poolSizeCount = 6; dpi.pPoolSizes = ps;
        Check(vkCreateDescriptorPool(dev, &dpi, nullptr, &dpool), "descriptor pool");
        VkDescriptorSetAllocateInfo dai = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO }; dai.descriptorPool = dpool; dai.descriptorSetCount = 1; dai.pSetLayouts = &dsl;
        Check(vkAllocateDescriptorSets(dev, &dai, &dset), "descriptor set");
        dai.pSetLayouts = &dnDsl; Check(vkAllocateDescriptorSets(dev, &dai, &dnSet), "dn descriptor set");
        dai.pSetLayouts = &svDsl; Check(vkAllocateDescriptorSets(dev, &dai, &svSet), "svgf descriptor set");
        cb = MakeBuffer(512, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, true);
    }

    // device-local buffer filled through a staging copy
    template <class T> Buf UploadDL(const std::vector<T>& v, VkBufferUsageFlags usage) {
        VkDeviceSize sz = std::max<VkDeviceSize>(v.size() * sizeof(T), 16);
        Buf st = MakeBuffer(sz, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true); if (!v.empty()) memcpy(st.map, v.data(), v.size() * sizeof(T));
        Buf r = MakeBuffer(sz, usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT, false);
        BeginCmd(); VkBufferCopy c = { 0, 0, sz }; vkCmdCopyBuffer(cmd, st.b, r.b, 1, &c); EndCmd();
        FreeBuf(st); return r;
    }
    // sampled image with a full mip chain (mips[k] holds level k, tightly packed, bpp bytes per texel)
    SceneTex MakeSampled(uint32_t w, uint32_t h, VkFormat f, const std::vector<const void*>& mips, uint32_t bpp) {
        SceneTex t; uint32_t nm = (uint32_t)mips.size();
        VkImageCreateInfo ci = { VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO }; ci.imageType = VK_IMAGE_TYPE_2D; ci.format = f; ci.extent = { w, h, 1 }; ci.mipLevels = nm; ci.arrayLayers = 1;
        ci.samples = VK_SAMPLE_COUNT_1_BIT; ci.tiling = VK_IMAGE_TILING_OPTIMAL; ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED; ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ci.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        Check(vkCreateImage(dev, &ci, nullptr, &t.img), "vkCreateImage (scene texture)");
        VkMemoryRequirements mr; vkGetImageMemoryRequirements(dev, t.img, &mr); t.mem = Alloc(mr, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, false);
        Check(vkBindImageMemory(dev, t.img, t.mem, 0), "bind image");
        VkImageViewCreateInfo vi = { VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO }; vi.image = t.img; vi.viewType = VK_IMAGE_VIEW_TYPE_2D; vi.format = f; vi.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, nm, 0, 1 };
        Check(vkCreateImageView(dev, &vi, nullptr, &t.view), "vkCreateImageView");
        VkDeviceSize total = 0; std::vector<VkDeviceSize> offs(nm);
        for (uint32_t k = 0; k < nm; ++k) { offs[k] = total; total += (VkDeviceSize)std::max(1u, w >> k) * std::max(1u, h >> k) * bpp; total = (total + 15) & ~15ull; }
        Buf st = MakeBuffer(total, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true);
        std::vector<VkBufferImageCopy> cp(nm);
        for (uint32_t k = 0; k < nm; ++k) {
            uint32_t mw = std::max(1u, w >> k), mh = std::max(1u, h >> k);
            memcpy((uint8_t*)st.map + offs[k], mips[k], (size_t)mw * mh * bpp);
            cp[k] = {}; cp[k].bufferOffset = offs[k]; cp[k].imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, k, 0, 1 }; cp[k].imageExtent = { mw, mh, 1 };
        }
        BeginCmd();
        VkImageMemoryBarrier b = { VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER }; b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED; b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED; b.image = t.img; b.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, nm, 0, 1 }; b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
        vkCmdCopyBufferToImage(cmd, st.b, t.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, nm, cp.data());
        b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL; b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL; b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT; b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
        EndCmd(); FreeBuf(st);
        return t;
    }

    void InitScene() {
        const std::string& sa = g_sceneArg;
        bool authoredCam = false; Pose authoredStart = {};
        auto resolve = [&](const std::string& name) {
            std::string path = name;
            if (!fs::exists(path)) { // short names: a folder in assets/scenes, or a file in assets/glb / assets/obj
                for (auto& c : ListFiles(g_assets, [&](const fs::path& p) {
                        std::string e = Lower(p.extension().string()); if (e != ".obj" && e != ".glb" && e != ".gltf") return false;
                        return Lower(p.stem().string()) == Lower(name) || Lower(p.parent_path().filename().string()) == Lower(name); })) { path = c; break; }
            }
            return path;
        };
        if (sa == "cornell") BuildCornell(scene);
        else if (sa.rfind("proc:", 0) == 0) BuildProcScene(scene, (uint32_t)atoi(sa.c_str() + 5), g_assets);
        else {
            // "studio:<model>[:seed]", or any single object from assets/glb or assets/obj, becomes a showcase scene
            std::string name = sa; uint32_t seed = 1; bool studio = false;
            if (sa.rfind("studio:", 0) == 0) { studio = true; name = sa.substr(7); size_t c = name.rfind(':'); if (c != std::string::npos && c > 1) { seed = (uint32_t)atoi(name.c_str() + c + 1); name = name.substr(0, c); } }
            std::string path = resolve(name);
            for (auto& part : fs::path(path).parent_path()) { std::string q = Lower(part.string()); if (q == "glb" || q == "obj") studio = true; }
            if (studio) {
                BuildStudio(scene, path, seed, g_assets);
                if (scene.v.empty()) throw std::runtime_error("failed to load model: " + name);
            } else {
                if (!LoadModel(scene, path, XMMatrixIdentity()) || scene.v.empty()) throw std::runtime_error("failed to load scene: " + sa);
                XMFLOAT3 mn, mx; Bounds(scene, 0, mn, mx);
                float diag = sqrtf((mx.x - mn.x) * (mx.x - mn.x) + (mx.y - mn.y) * (mx.y - mn.y) + (mx.z - mn.z) * (mx.z - mn.z));
                float sc = g_sceneScale > 0 ? g_sceneScale : diag > 500 ? 0.01f : 1.0f; // most centimetre-unit scenes are hundreds of units across
                if (sc != 1.0f) { for (auto& v : scene.v) for (int k = 0; k < 3; ++k) v.p[k] *= sc; for (auto& m : scene.mats) for (float& sg : m.sigma) sg /= sc; }
                scene.name = fs::path(path).stem().string();
                // converted scenes (tools/*2gltf.py) ship scene_info.json with the authored camera, plus an optional env.hdr
                fs::path dir = fs::path(path).parent_path();
                if (FILE* f = fopen((dir / "scene_info.json").string().c_str(), "rb")) {
                    std::string t; char b[4096]; size_t n; while ((n = fread(b, 1, sizeof b, f)) > 0) t.append(b, n); fclose(f);
                    auto vecAfter = [&](const char* key, size_t from, float* o) {
                        size_t k = t.find(key, from); if (k == std::string::npos || (k = t.find('[', k)) == std::string::npos) return false;
                        return sscanf(t.c_str() + k, "[ %f , %f , %f", o, o + 1, o + 2) == 3; };
                    size_t es = t.find("\"env_scale\""); float esv = 0;
                    if (es != std::string::npos && sscanf(t.c_str() + t.find(':', es) + 1, " %f", &esv) == 1 && esv > 0) scene.envScale = esv;
                    size_t cam = t.find("\"camera\""); float p[3], la[3];
                    if (cam != std::string::npos && vecAfter("\"position\"", cam, p) && vecAfter("\"look_at\"", cam, la)) {
                        float d[3] = { la[0] - p[0], la[1] - p[1], la[2] - p[2] }, len = sqrtf(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
                        if (len > 0) { authoredCam = true; authoredStart = { p[0] * sc, p[1] * sc, p[2] * sc, atan2f(d[0], -d[2]), asinf(std::clamp(d[1] / len, -1.f, 1.f)) }; }
                        // Tungsten fov is horizontal w.r.t. its authored resolution; keep the authored vertical fov
                        size_t fk = t.find("\"fov\"", cam); float fovH = 0, res[2] = { 1, 1 };
                        if (fk != std::string::npos && sscanf(t.c_str() + t.find(':', fk) + 1, " %f", &fovH) == 1 && fovH > 1 && fovH < 170) {
                            size_t rk = t.find("\"resolution\"", cam);
                            if (rk != std::string::npos) { const char* q = t.c_str() + t.find(':', rk) + 1; while (*q == ' ' || *q == '\n' || *q == '\r') ++q;
                                if (*q == '[') { if (sscanf(q, "[ %f , %f", res, res + 1) != 2) res[1] = res[0]; } else { sscanf(q, "%f", res); res[1] = res[0]; } }
                            g_fovY = XMConvertToDegrees(2 * atanf(tanf(XMConvertToRadians(fovH) * 0.5f) * res[1] / res[0]));
                        }
                    }
                }
                if (g_envArg.empty() && fs::exists(dir / "env.hdr")) LoadEnv(scene.env, (dir / "env.hdr").string());
            }
        }
        if (!g_envArg.empty()) { std::string e = g_envArg; if (!fs::exists(e)) e = g_assets + "/hdri/" + e + (e.find('.') == std::string::npos ? ".hdr" : ""); LoadEnv(scene.env, e); }
        else if (!scene.cornell && scene.env.w == 0 && sa.rfind("proc:", 0) != 0) { auto h = HdriPool(g_assets); if (!h.empty()) LoadEnv(scene.env, h[0]); }
        if (g_envScaleArg > 0) scene.envScale = g_envScaleArg;
        Finalize(scene);
        if (!scene.cornell) {
            bvh.Build(scene);
            if (scene.focusR <= 0 && AddCeilingLights(scene, bvh, 1)) { Finalize(scene); bvh.Build(scene); }
            placer.Init(scene, bvh);
            SRng r(1234); XMFLOAT3 p; float y, pt; placer.Spot(r, p, y, pt);
            scene.start = { p.x, p.y, p.z, y, pt };
            if (authoredCam) { scene.start = authoredStart; g_authoredCam = true; placer.SetAuthored(authoredStart); }
            float ext = std::max({ scene.bmax.x - scene.bmin.x, scene.bmax.y - scene.bmin.y, scene.bmax.z - scene.bmin.z });
            moveScale = std::clamp(ext / 8.0f, 0.5f, 6.0f);
        }
        camPos = { scene.start.x, scene.start.y, scene.start.z }; yaw = scene.start.yaw; pitch = scene.start.pitch;
        stat = { scene.v.size(), scene.i.size(), scene.tm.size(), scene.mats.size(), scene.nOpaque };
        if (g_animSeed >= 0) {
            if (scene.cornell) { bvh.Build(scene); placer.Init(scene, bvh); }
            const float bf = placer.hasAuth ? std::max(0.2f, placer.authBack) : 0.2f;
            for (int k = 0; k < 32; ++k, ++g_animSeed) {  // interactive: skip seeds that place no objects
                anim = GenAnim(scene, stat, bvh, placer, { scene.start }, 1 / 60.f, (uint32_t)g_animSeed, 12.f, bf);
                if (!anim.objs.empty()) break;
            }
            AppendAnim(scene, stat, anim);
            printf("Animation seed %lld: %zu objects (%u tris), %zu material anims:%s\n", g_animSeed, anim.objs.size(), anim.nDynT, anim.mats.size(), anim.desc.c_str());
        }

        const VkBufferUsageFlags sb = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        vbuf = UploadDL(scene.v, sb | VK_BUFFER_USAGE_TRANSFER_DST_BIT); ibuf = UploadDL(scene.i, sb); tmbuf = UploadDL(scene.triInfo, sb); matbuf = UploadDL(scene.mats, sb | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        lightBuf = UploadDL(scene.lights, sb); envDistBuf = UploadDL(scene.env.dist, sb);

        ComputeBvhData cpuBvh = BuildComputeBvh(scene.v, scene.i);
        const VkBufferUsageFlags bvhUsage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        bvhNodeBuf = UploadDL(cpuBvh.nodes, bvhUsage);
        bvhIndexBuf = UploadDL(cpuBvh.primIndices, bvhUsage);
        bvhNodeBytes = (VkDeviceSize)cpuBvh.nodes.size() * sizeof(ComputeBvhNode); bvhIndexBytes = (VkDeviceSize)cpuBvh.primIndices.size() * 4;
        bvhStage = MakeBuffer(bvhNodeBytes + bvhIndexBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true);
        printf("Compute BVH: %u nodes, %u triangles (SAH build for %s)\n", (uint32_t)cpuBvh.nodes.size(), (uint32_t)cpuBvh.primIndices.size(),
               rayQueryHw ? "descriptor fallback" : "Vulkan compute traversal");
        // textures (RGBA8 with mips) and the HDRI (RGBA16F)
        {
            const uint32_t texCount = (uint32_t)scene.tex.size();
            const bool needUab = texCount > maxTexNormal;
            if (texCount > kMaxSceneTex || (needUab && (!texUabSupported || texCount > maxTexUab)))
                throw std::runtime_error("too many scene textures for this Vulkan device");
        }
        for (auto& t : scene.tex) {
            std::vector<const void*> m; for (auto& l : t.mips) m.push_back(l.data());
            sceneTex.push_back(MakeSampled(t.w, t.h, t.srgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM, m, 4));
        }
        {
            uint32_t ew = scene.env.w ? scene.env.w : 1, eh = scene.env.w ? scene.env.h : 1;
            std::vector<uint16_t> half((size_t)ew * eh * 4, 0);
            for (size_t k = 0; k < scene.env.rgba.size(); ++k) half[k] = DirectX::PackedVector::XMConvertFloatToHalf(scene.env.rgba[k]);
            envTex = MakeSampled(ew, eh, VK_FORMAT_R16G16B16A16_SFLOAT, { half.data() }, 8);
        }
        if (!samp) {
            VkSamplerCreateInfo si = { VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO }; si.magFilter = si.minFilter = VK_FILTER_LINEAR; si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
            si.addressModeU = si.addressModeV = si.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT; si.maxLod = VK_LOD_CLAMP_NONE; si.anisotropyEnable = VK_FALSE;
            Check(vkCreateSampler(dev, &si, nullptr, &samp), "sampler");
        }
        size_t texBytes = 0; for (auto& t : scene.tex) for (auto& l : t.mips) texBytes += l.size();
        printf("Scene '%s': %zu verts, %zu tris (%u alpha-tested), %zu materials, %zu textures (%.0f MB), %zu emissive tris, env %s\n", scene.name.c_str(), scene.v.size(), scene.i.size() / 3,
               (uint32_t)(stat.i / 3) - scene.nOpaque, scene.mats.size(), scene.tex.size(), texBytes / 1048576.0, scene.lights.size(), scene.env.w ? fs::path(scene.env.path).filename().string().c_str() : "none");

        if (rayQueryHw) {
            BuildStaticAS();
        } else {
            printf("Ray-tracing acceleration structures unavailable; using compute BVH traversal.\n");
        }
        ApplyAnimGpu();
    }

    // static BLAS (geometry 0 = opaque triangles, geometry 1 = alpha-tested triangles, any-hit via ray-query candidates) and the
    // persistent TLAS: instance 0 = static geometry, instance 1 (custom index 1) = animated geometry, rebuilt every animated frame
    void BuildStaticAS() {
        uint32_t nTri = (uint32_t)stat.tm, nMask = nTri - stat.nOpaque;
        VkAccelerationStructureGeometryKHR geo[2] = {};
        for (int k = 0; k < 2; ++k) {
            VkAccelerationStructureGeometryKHR& g = geo[k]; g.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR; g.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR; g.flags = k == 0 ? VK_GEOMETRY_OPAQUE_BIT_KHR : VK_GEOMETRY_NO_DUPLICATE_ANY_HIT_INVOCATION_BIT_KHR;
            g.geometry.triangles = { VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR };
            g.geometry.triangles.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT; g.geometry.triangles.vertexData.deviceAddress = vbuf.addr; g.geometry.triangles.vertexStride = sizeof(Vertex);
            g.geometry.triangles.maxVertex = (uint32_t)stat.v - 1; g.geometry.triangles.indexType = VK_INDEX_TYPE_UINT32;
            g.geometry.triangles.indexData.deviceAddress = ibuf.addr + (k == 0 ? 0 : (VkDeviceAddress)stat.nOpaque * 12);
        }
        VkAccelerationStructureBuildGeometryInfoKHR bgi = { VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR }; bgi.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
        bgi.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR; bgi.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR; bgi.geometryCount = nMask ? 2 : 1; bgi.pGeometries = geo;
        uint32_t primsArr[2] = { stat.nOpaque, nMask };
        VkAccelerationStructureBuildSizesInfoKHR bs = { VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR };
        pfnBuildSizes(dev, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &bgi, primsArr, &bs);
        blasBuf = MakeBuffer(bs.accelerationStructureSize, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR, false);
        VkAccelerationStructureCreateInfoKHR aci = { VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR }; aci.buffer = blasBuf.b; aci.size = bs.accelerationStructureSize; aci.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
        Check(pfnCreateAS(dev, &aci, nullptr, &blas), "create BLAS");
        Buf scratch = MakeBuffer(bs.buildScratchSize + 1024, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
        bgi.dstAccelerationStructure = blas; bgi.scratchData.deviceAddress = (scratch.addr + 255) & ~255ull;
        VkAccelerationStructureBuildRangeInfoKHR range[2] = { { stat.nOpaque, 0, 0, 0 }, { nMask, 0, 0, 0 } }; const VkAccelerationStructureBuildRangeInfoKHR* pr = range;
        BeginCmd(); pfnBuildAS(cmd, 1, &bgi, &pr); EndCmd();
        FreeBuf(scratch);

        instBuf = MakeBuffer(2 * sizeof(VkAccelerationStructureInstanceKHR), VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR, true);
        VkAccelerationStructureBuildGeometryInfoKHR tgi; VkAccelerationStructureGeometryKHR tg; TlasInfo(tgi, tg);
        uint32_t two = 2; VkAccelerationStructureBuildSizesInfoKHR ts = { VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR };
        pfnBuildSizes(dev, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &tgi, &two, &ts);
        tlasBuf = MakeBuffer(ts.accelerationStructureSize, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR, false);
        VkAccelerationStructureCreateInfoKHR tci = { VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR }; tci.buffer = tlasBuf.b; tci.size = ts.accelerationStructureSize; tci.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
        Check(pfnCreateAS(dev, &tci, nullptr, &tlas), "create TLAS");
        tlasScratch = MakeBuffer(ts.buildScratchSize + 1024, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    }
    void TlasInfo(VkAccelerationStructureBuildGeometryInfoKHR& tgi, VkAccelerationStructureGeometryKHR& tg) {
        tg = { VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR }; tg.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR; tg.flags = 0;
        tg.geometry.instances = { VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR }; tg.geometry.instances.data.deviceAddress = instBuf.addr;
        tgi = { VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR }; tgi.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
        tgi.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR; tgi.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR; tgi.geometryCount = 1; tgi.pGeometries = &tg;
    }
    void RecordTlas() {
        VkAccelerationStructureBuildGeometryInfoKHR tgi; VkAccelerationStructureGeometryKHR tg; TlasInfo(tgi, tg);
        tgi.dstAccelerationStructure = tlas; tgi.scratchData.deviceAddress = (tlasScratch.addr + 255) & ~255ull;
        VkAccelerationStructureBuildRangeInfoKHR trange = { dynBlas ? 2u : 1u, 0, 0, 0 }; const VkAccelerationStructureBuildRangeInfoKHR* tpr = &trange;
        pfnBuildAS(cmd, 1, &tgi, &tpr);
    }
    void DynGeo(VkAccelerationStructureBuildGeometryInfoKHR& bgi, VkAccelerationStructureGeometryKHR& g) {
        g = { VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR }; g.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR; g.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
        g.geometry.triangles = { VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR };
        g.geometry.triangles.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT; g.geometry.triangles.vertexData.deviceAddress = vbuf.addr; g.geometry.triangles.vertexStride = sizeof(Vertex);
        g.geometry.triangles.maxVertex = (uint32_t)scene.v.size() - 1; g.geometry.triangles.indexType = VK_INDEX_TYPE_UINT32;
        g.geometry.triangles.indexData.deviceAddress = ibuf.addr + (VkDeviceAddress)stat.i * 4;
        bgi = { VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR }; bgi.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
        bgi.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR; bgi.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR; bgi.geometryCount = 1; bgi.pGeometries = &g;
    }
    // points the BVH bindings of the compute fallback at the current node/index buffers
    void WriteFlatBvhDescriptors() {
        VkDescriptorBufferInfo ni = { bvhNodeBuf.b, 0, VK_WHOLE_SIZE }, ii = { bvhIndexBuf.b, 0, VK_WHOLE_SIZE };
        const uint32_t bind[3] = { 1, 22, 23 }; VkWriteDescriptorSet w[3] = {};
        for (int i = 0; i < 3; ++i) {
            w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; w[i].dstSet = dset; w[i].dstBinding = bind[i]; w[i].descriptorCount = 1;
            w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w[i].pBufferInfo = i < 2 ? &ni : &ii;
        }
        vkUpdateDescriptorSets(dev, 3, w, 0, nullptr);
    }
    // compute fallback: rebuild the flat SAH BVH over the current (animated) vertices and stage it. The node count changes with the pose, so
    // the node buffer only grows, and growing it in the middle of an animation needs the descriptors rewritten. That is safe here: Submit
    // waits for the previous frame, and Render binds the set after RecordAnim.
    void StageFlatBvh() {
        ComputeBvhData cb = BuildComputeBvh(scene.v, scene.i);
        const VkDeviceSize nb = (VkDeviceSize)cb.nodes.size() * sizeof(ComputeBvhNode), ib = (VkDeviceSize)cb.primIndices.size() * 4;
        if (nb > bvhNodeBuf.size || ib != bvhIndexBytes) {
            FreeBuf(bvhNodeBuf); FreeBuf(bvhIndexBuf); FreeBuf(bvhStage);
            const VkBufferUsageFlags u = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
            bvhNodeBuf = MakeBuffer(nb, u, false); bvhIndexBuf = MakeBuffer(ib, u, false);
            bvhStage = MakeBuffer(nb + ib, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true);
            if (dset) WriteFlatBvhDescriptors();
        }
        bvhNodeBytes = nb; bvhIndexBytes = ib;
        memcpy(bvhStage.map, cb.nodes.data(), (size_t)nb);
        memcpy((uint8_t*)bvhStage.map + nb, cb.primIndices.data(), (size_t)ib);
        bvhFlatDirty = true;
    }
    // copies a staged flat BVH into the storage buffers; must be called inside a recording command buffer
    void RecordFlatBvh() {
        if (!bvhFlatDirty) return;
        VkBufferCopy cn = { 0, 0, bvhNodeBytes }, ci = { bvhNodeBytes, 0, bvhIndexBytes };
        vkCmdCopyBuffer(cmd, bvhStage.b, bvhNodeBuf.b, 1, &cn);
        vkCmdCopyBuffer(cmd, bvhStage.b, bvhIndexBuf.b, 1, &ci);
        Barrier(); bvhFlatDirty = false;
    }
    // (re)creates the GPU state of the current animation set (scene buffers already hold AppendAnim's layout) and records its state at animT
    void ApplyAnimGpu() {
        FreeBuf(prevPosBuf); FreeBuf(dynStage);
        prevPosBuf = MakeBuffer((VkDeviceSize)anim.nDynV * 12, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, false);
        dynStage = MakeBuffer((VkDeviceSize)anim.nDynV * 44 + scene.mats.size() * sizeof(Mat) + 256, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true);
        if (!rayQueryHw) { StageFlatBvh(); animDirty = true; BeginCmd(); if (!RecordAnim(animT, animT)) RecordFlatBvh(); EndCmd(); return; }
        if (dynBlas) { pfnDestroyAS(dev, dynBlas, nullptr); dynBlas = VK_NULL_HANDLE; }
        FreeBuf(dynBlasBuf); FreeBuf(dynScratch);
        VkAccelerationStructureInstanceKHR in[2] = {};
        VkAccelerationStructureDeviceAddressInfoKHR bai = { VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR }; bai.accelerationStructure = blas;
        in[0].transform.matrix[0][0] = in[0].transform.matrix[1][1] = in[0].transform.matrix[2][2] = 1; in[0].mask = 0xFF;
        in[0].flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR; in[0].accelerationStructureReference = pfnASAddr(dev, &bai);
        if (anim.nDynT) {
            VkAccelerationStructureBuildGeometryInfoKHR bgi; VkAccelerationStructureGeometryKHR g; DynGeo(bgi, g);
            VkAccelerationStructureBuildSizesInfoKHR bs = { VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR };
            pfnBuildSizes(dev, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &bgi, &anim.nDynT, &bs);
            dynBlasBuf = MakeBuffer(bs.accelerationStructureSize, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR, false);
            VkAccelerationStructureCreateInfoKHR aci = { VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR }; aci.buffer = dynBlasBuf.b; aci.size = bs.accelerationStructureSize; aci.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
            Check(pfnCreateAS(dev, &aci, nullptr, &dynBlas), "create dynamic BLAS");
            dynScratch = MakeBuffer(bs.buildScratchSize + 1024, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
            bai.accelerationStructure = dynBlas;
            in[1] = in[0]; in[1].instanceCustomIndex = 1; in[1].flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR | VK_GEOMETRY_INSTANCE_FORCE_OPAQUE_BIT_KHR;
            in[1].accelerationStructureReference = pfnASAddr(dev, &bai);
        }
        memcpy(instBuf.map, in, sizeof(in));
        animDirty = true;
        BeginCmd(); if (!RecordAnim(animT, animT)) { RecordTlas(); } EndCmd();
    }
    // uploads the animated vertices (t), previous positions (tp) and materials (t), then rebuilds the dynamic BLAS and the TLAS;
    // returns true when the TLAS was rebuilt
    bool RecordAnim(float t, float tp) {
        if (!anim.on || (!animDirty && t == animUploadedT && tp == animUploadedTp)) return false;
        animDirty = false; animUploadedT = t; animUploadedTp = tp;
        uint8_t* st = (uint8_t*)dynStage.map; VkDeviceSize o = 0;
        EvalMats(anim, t, animMats);
        memcpy(st, animMats.data(), animMats.size() * sizeof(Mat)); { VkBufferCopy c = { 0, 0, animMats.size() * sizeof(Mat) }; vkCmdCopyBuffer(cmd, dynStage.b, matbuf.b, 1, &c); }
        o = (animMats.size() * sizeof(Mat) + 15) & ~15ull;
        if (anim.nDynV) {
            EvalVerts(anim, t, animVerts); EvalPos(anim, tp, animPrev);
            memcpy(st + o, animVerts.data(), (size_t)anim.nDynV * 32); { VkBufferCopy c = { o, (VkDeviceSize)stat.v * 32, (VkDeviceSize)anim.nDynV * 32 }; vkCmdCopyBuffer(cmd, dynStage.b, vbuf.b, 1, &c); }
            o += (VkDeviceSize)anim.nDynV * 32;
            memcpy(st + o, animPrev.data(), (size_t)anim.nDynV * 12); { VkBufferCopy c = { o, 0, (VkDeviceSize)anim.nDynV * 12 }; vkCmdCopyBuffer(cmd, dynStage.b, prevPosBuf.b, 1, &c); }
        }
        Barrier();
        if (!rayQueryHw) {  // compute fallback: no acceleration structure to rebuild, the flat BVH is rebuilt instead
            if (anim.nDynV) memcpy((uint8_t*)scene.v.data() + (size_t)stat.v * sizeof(Vertex), animVerts.data(), (size_t)anim.nDynV * sizeof(Vertex));
            if (!bvhFlatDirty) StageFlatBvh();
            RecordFlatBvh();
            return true;
        }
        if (!dynBlas) return false;
        VkAccelerationStructureBuildGeometryInfoKHR bgi; VkAccelerationStructureGeometryKHR g; DynGeo(bgi, g);
        bgi.dstAccelerationStructure = dynBlas; bgi.scratchData.deviceAddress = (dynScratch.addr + 255) & ~255ull;
        VkAccelerationStructureBuildRangeInfoKHR range = { anim.nDynT, 0, 0, 0 }; const VkAccelerationStructureBuildRangeInfoKHR* pr = &range;
        pfnBuildAS(cmd, 1, &bgi, &pr); Barrier();
        RecordTlas(); Barrier();
        return true;
    }
    // replaces the animation set: rebuilds the scene arrays (static part + animated objects) and every buffer that depends on them
    void ApplyAnim(AnimSet a) {
        Flush(); anim = std::move(a); AppendAnim(scene, stat, anim);
        const VkBufferUsageFlags sb = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        FreeBuf(vbuf); FreeBuf(ibuf); FreeBuf(tmbuf); FreeBuf(matbuf); FreeBuf(lightBuf);
        vbuf = UploadDL(scene.v, sb | VK_BUFFER_USAGE_TRANSFER_DST_BIT); ibuf = UploadDL(scene.i, sb); tmbuf = UploadDL(scene.triInfo, sb);
        matbuf = UploadDL(scene.mats, sb | VK_BUFFER_USAGE_TRANSFER_DST_BIT); lightBuf = UploadDL(scene.lights, sb);
        ApplyAnimGpu(); WriteDescriptors(); resetHistory = true; havePrev = false;
    }

    void WriteDescriptors() {
        std::vector<VkWriteDescriptorSet> w; VkDescriptorBufferInfo bi[5] = {}; VkDescriptorImageInfo ii[10] = {};
        VkDescriptorBufferInfo bvhDummyInfo = { bvhNodeBuf.b, 0, VK_WHOLE_SIZE };
        VkDescriptorBufferInfo bvhNodeInfo = { bvhNodeBuf.b, 0, VK_WHOLE_SIZE };
        VkDescriptorBufferInfo bvhIndexInfo = { bvhIndexBuf.b, 0, VK_WHOLE_SIZE };
        VkWriteDescriptorSetAccelerationStructureKHR asw = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR }; asw.accelerationStructureCount = 1; asw.pAccelerationStructures = &tlas;
        auto base = [&](uint32_t b, VkDescriptorType t) { VkWriteDescriptorSet x = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET }; x.dstSet = dset; x.dstBinding = b; x.descriptorCount = 1; x.descriptorType = t; return x; };
        bi[0] = { cb.b, 0, sizeof(Params) }; { auto x = base(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER); x.pBufferInfo = &bi[0]; w.push_back(x); }
        if (rayQueryHw) {
            auto x = base(1, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR); x.pNext = &asw; w.push_back(x);
        } else {
            auto x = base(1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER); x.pBufferInfo = &bvhDummyInfo; w.push_back(x);
        }
        Buf* sbufs[4] = { &vbuf, &ibuf, &tmbuf, &matbuf };
        for (int i = 0; i < 4; ++i) { bi[1 + i] = { sbufs[i]->b, 0, VK_WHOLE_SIZE }; auto x = base(2 + i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER); x.pBufferInfo = &bi[1 + i]; w.push_back(x); }
        Tex* sampled[2] = { &color, &dlssOut }; Tex* storage[8] = { &color, &diffuse, &specular, &normRgh, &depth, &motion, &ldr, &expZ };
        for (int i = 0; i < 2; ++i) { ii[i] = { VK_NULL_HANDLE, sampled[i]->view, VK_IMAGE_LAYOUT_GENERAL }; auto x = base(6 + i, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE); x.pImageInfo = &ii[i]; w.push_back(x); }
        for (int i = 0; i < 8; ++i) { ii[2 + i] = { VK_NULL_HANDLE, storage[i]->view, VK_IMAGE_LAYOUT_GENERAL }; auto x = base(8 + i, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE); x.pImageInfo = &ii[2 + i]; w.push_back(x); }
        VkDescriptorBufferInfo bi2[2] = { { lightBuf.b, 0, VK_WHOLE_SIZE }, { envDistBuf.b, 0, VK_WHOLE_SIZE } };
        for (int i = 0; i < 2; ++i) { auto x = base(16 + i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER); x.pBufferInfo = &bi2[i]; w.push_back(x); }
        if (activeBuf.size < (VkDeviceSize)renderW * renderH * 4) {
            FreeBuf(activeBuf); activeBuf = MakeBuffer((VkDeviceSize)renderW * renderH * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true);
            memset(activeBuf.map, 0xff, (size_t)activeBuf.size);
        }
        VkDescriptorBufferInfo biA = { activeBuf.b, 0, VK_WHOLE_SIZE };
        { auto x = base(21, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER); x.pBufferInfo = &biA; w.push_back(x); }
        { auto x = base(22, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER); x.pBufferInfo = &bvhNodeInfo; w.push_back(x); }
        { auto x = base(23, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER); x.pBufferInfo = &bvhIndexInfo; w.push_back(x); }
        VkDescriptorBufferInfo biP = { prevPosBuf.b, 0, VK_WHOLE_SIZE };
        { auto x = base(24, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER); x.pBufferInfo = &biP; w.push_back(x); }
        VkDescriptorImageInfo envI = { VK_NULL_HANDLE, envTex.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL }, sampI = { samp, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED };
        { auto x = base(18, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE); x.pImageInfo = &envI; w.push_back(x); }
        { auto x = base(19, VK_DESCRIPTOR_TYPE_SAMPLER); x.pImageInfo = &sampI; w.push_back(x); }
        std::vector<VkDescriptorImageInfo> texI; for (auto& t : sceneTex) texI.push_back({ VK_NULL_HANDLE, t.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL });
        if (!texI.empty()) { auto x = base(20, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE); x.descriptorCount = (uint32_t)texI.size(); x.pImageInfo = texI.data(); w.push_back(x); }
        vkUpdateDescriptorSets(dev, (uint32_t)w.size(), w.data(), 0, nullptr);

        // learned-denoiser set
        std::vector<VkWriteDescriptorSet> d; VkDescriptorBufferInfo dbi[2] = {}; VkDescriptorImageInfo di[8] = {};
        auto dbase = [&](uint32_t b, VkDescriptorType t) { VkWriteDescriptorSet x = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET }; x.dstSet = dnSet; x.dstBinding = b; x.descriptorCount = 1; x.descriptorType = t; return x; };
        dbi[0] = { dnPool.b, 0, VK_WHOLE_SIZE }; dbi[1] = { (useTfSR ? dnWS.b : useTf ? dnWT.b : dnW.b), 0, VK_WHOLE_SIZE };
        for (int i = 0; i < 2; ++i) { auto x = dbase(i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER); x.pBufferInfo = &dbi[i]; d.push_back(x); }
        Tex* dsamp[7] = { &color, &diffuse, &specular, &normRgh, &depth, &motion, &expZ };
        for (int i = 0; i < 7; ++i) { di[i] = { VK_NULL_HANDLE, dsamp[i]->view, VK_IMAGE_LAYOUT_GENERAL }; auto x = dbase(2 + i, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE); x.pImageInfo = &di[i]; d.push_back(x); }
        di[7] = { VK_NULL_HANDLE, dlssOut.view, VK_IMAGE_LAYOUT_GENERAL }; { auto x = dbase(9, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE); x.pImageInfo = &di[7]; d.push_back(x); }
        vkUpdateDescriptorSets(dev, (uint32_t)d.size(), d.data(), 0, nullptr);

        // SVGF set
        Tex* st[20] = { &color, &diffuse, &specular, &normRgh, &depth, &motion, &expZ, &svPrevDepth, &svPrevNrm, &svHistI[0], &svHistI[1], &svHistM[0], &svHistM[1], &svTmp[0], &svTmp[1], &svOut, &svEasu, &dlssOut, &svTaa[0], &svTaa[1] };
        VkDescriptorImageInfo si[20]; std::vector<VkWriteDescriptorSet> sw;
        for (int i = 0; i < 20; ++i) si[i] = { VK_NULL_HANDLE, st[i]->view, VK_IMAGE_LAYOUT_GENERAL };
        for (uint32_t b = 0, k = 0; b <= 15; ++b) {
            VkWriteDescriptorSet x = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET }; x.dstSet = svSet; x.dstBinding = b; x.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            x.descriptorCount = ((b >= 9 && b <= 11) || b == 15) ? 2 : 1; x.pImageInfo = &si[k]; k += x.descriptorCount; sw.push_back(x);
        }
        vkUpdateDescriptorSets(dev, (uint32_t)sw.size(), sw.data(), 0, nullptr);
    }

    void RunSvgf(float jx, float jy) {
        SvPC p = {}; p.renderW = renderW; p.renderH = renderH; p.dispW = g_dispW; p.dispH = g_dispH; p.reset = resetHistory ? 1 : 0; p.cur = svCur;
        p.taaOn = g_svTaa ? 1 : 0; p.jitterX = jx; p.jitterY = jy; p.taaAlpha = 0.1f;
        p.alphaColor = 0.2f; p.alphaMoments = 0.2f; p.rcasSharp = 0.2f; p.phiColor = 4.0f; p.phiNormal = 128.0f;
        auto run = [&](int k, uint32_t w, uint32_t h, const char* name) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, psoSv[k]); vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, svPl, 0, 1, &svSet, 0, nullptr);
            vkCmdPushConstants(cmd, svPl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(p), &p);
            vkCmdDispatch(cmd, (w + 7) / 8, (h + 7) / 8, 1); Barrier(); TS(name);
        };
        run(0, renderW, renderH, "svgf temporal"); run(1, renderW, renderH, "svgf variance");
        static const char* an[5] = { "svgf atrous 1", "svgf atrous 2", "svgf atrous 3", "svgf atrous 4", "svgf atrous 5" };
        for (uint32_t i = 0; i < 5; ++i) { p.stepSize = 1u << i; p.src = (i & 1) ? 0 : 1; p.writeHist = i == 0; run(2, renderW, renderH, an[i]); }
        p.src = 0; p.writeHist = 0; run(3, renderW, renderH, "svgf modulate");
        run(4, g_dispW, g_dispH, "fsr1 easu");
        if (g_svTaa) run(6, g_dispW, g_dispH, "svgf taa");
        run(5, g_dispW, g_dispH, "fsr1 rcas");
        svCur ^= 1;
    }

    // ------------------------------------------------------------ learned denoiser
    static constexpr uint32_t kCin[8] = { 6, 4, 8, 8, 12, 20, 12, 4 }, kCout[8] = { 4, 8, 8, 12, 12, 8, 4, 1 };

    static uint16_t F2H(float f) { return (uint16_t)_mm_extract_epi16(_mm_cvtps_ph(_mm_set_ss(f), 0), 0); }
    static uint32_t Pad16(uint32_t c) { return (c + 15) / 16 * 16; }
    // Repacks a dn.hlsl conv layer (float4-unit offset wOff, nIn = pA + pB input planes, nOut output planes) into fp16 K x N for the tensor-core kernel.
    static void PackConv(const float* F, uint32_t wOff, uint32_t pA, uint32_t pB, uint32_t nOut, std::vector<uint16_t>& h) {
        const uint32_t nIn = pA + pB, CA = Pad16(pA * 4), CT = CA + Pad16(pB * 4), CO = Pad16(nOut * 4);
        std::vector<uint16_t> m((size_t)9 * CT * CO, 0);
        for (uint32_t co = 0; co < nOut * 4; ++co) for (uint32_t t = 0; t < 9; ++t) for (uint32_t c = 0; c < nIn * 4; ++c) {
            float v = F[(size_t)(wOff + ((co / 4) * 9 + t) * nIn * 4 + (c / 4) * 4 + co % 4) * 4 + c % 4];
            uint32_t k = t * CT + (c < pA * 4 ? c : CA + c - pA * 4);
            m[(size_t)k * CO + co] = F2H(v);
        }
        h.insert(h.end(), m.begin(), m.end());
    }
    static void PackT(const float* F, uint32_t base, uint32_t nOut, uint32_t nIn, std::vector<uint16_t>& h) { // W[o][i] -> fp16 [i][o]
        for (uint32_t i = 0; i < nIn; ++i) for (uint32_t o = 0; o < nOut; ++o) h.push_back(F2H(F[base + o * nIn + i]));
    }
    static void AppendHalves(std::vector<uint8_t>& data, const std::vector<uint16_t>& h) { size_t o = data.size(); data.resize(o + h.size() * 2); memcpy(data.data() + o, h.data(), h.size() * 2); }
    // int8 variant: K rows padded to CT32, activation scale clip[c]/127 folded into the weights, per-output-channel weight scale.
    // Appends { int8 [9*CT32][CO] } (16-byte aligned) and { float wScale[CO], invActScale[CT32] }; returns offsets via w8 / q.
    static void PackConv8(const float* F, uint32_t wOff, uint32_t pA, uint32_t pB, uint32_t nOut, const float* clip, std::vector<uint8_t>& data, uint32_t& w8, uint32_t& q) {
        const uint32_t nIn = pA + pB, CA = Pad16(pA * 4), CT = (CA + Pad16(pB * 4) + 31) / 32 * 32, CO = Pad16(nOut * 4);
        auto kOf = [&](uint32_t c) { return c < pA * 4 ? c : CA + c - pA * 4; };
        std::vector<float> ws(CO, 1.0f), inv(CT, 0.0f);
        for (uint32_t c = 0; c < nIn * 4; ++c) inv[kOf(c)] = 127.0f / clip[c];
        auto W = [&](uint32_t co, uint32_t t, uint32_t c) { return F[(size_t)(wOff + ((co / 4) * 9 + t) * nIn * 4 + (c / 4) * 4 + co % 4) * 4 + c % 4] * clip[c] / 127.0f; };
        for (uint32_t co = 0; co < nOut * 4; ++co) {
            float mx = 0; for (uint32_t t = 0; t < 9; ++t) for (uint32_t c = 0; c < nIn * 4; ++c) mx = std::max(mx, fabsf(W(co, t, c)));
            ws[co] = mx > 0 ? mx / 127.0f : 1.0f;
        }
        data.resize((data.size() + 15) / 16 * 16); w8 = (uint32_t)(data.size() / 16);
        std::vector<int8_t> m((size_t)9 * CT * CO, 0);
        for (uint32_t co = 0; co < nOut * 4; ++co) for (uint32_t t = 0; t < 9; ++t) for (uint32_t c = 0; c < nIn * 4; ++c)
            m[(size_t)(t * CT + kOf(c)) * CO + co] = (int8_t)std::clamp((int)lrintf(W(co, t, c) / ws[co]), -127, 127);
        size_t o = data.size(); data.resize(o + m.size()); memcpy(data.data() + o, m.data(), m.size());
        q = (uint32_t)(data.size() / 4);
        o = data.size(); data.resize(o + (CO + CT) * 4); memcpy(data.data() + o, ws.data(), CO * 4); memcpy(data.data() + o + CO * 4, inv.data(), CT * 4);
    }
    // Per-conv-layer input-channel clip ranges from train/calib.py; returns false if missing / wrong size.
    static bool LoadClips(const std::string& path, const uint32_t* pA, const uint32_t* pB, std::vector<float>& clips, uint32_t* clipOff) {
        size_t n = 0; for (int l = 0; l < 8; ++l) { clipOff[l] = (uint32_t)n; n += (pA[l] + pB[l]) * 4; }
        FILE* f = nullptr; fopen_s(&f, path.c_str(), "rb"); if (!f) return false;
        clips.resize(n); size_t r = fread(clips.data(), 4, n + 1, f); fclose(f);
        return r == n;
    }
    static constexpr uint32_t kPA[8] = { 6, 4, 8, 8, 12, 12, 8, 4 }, kPB[8] = { 0, 0, 0, 0, 0, 8, 4, 0 };
    static constexpr uint32_t kTPA[8] = { 8, 4, 4, 8, 16, 8, 4, 4 }, kTPB[8] = { 0, 0, 0, 0, 8, 4, 8, 0 };

    void LoadDnWeights(const std::string& path) {
        uint32_t off = 0; size_t total = 0;
        for (int l = 0; l < kDnLayers; ++l) { dnWOff[l] = off; off += kCout[l] * 9 * kCin[l] * 4; dnBOff[l] = off; off += kCout[l]; }
        total = (size_t)off * 16;
        srTrim = path.find("v13") != std::string::npos;  // v13: trimmed (anti-outlier) coarse downsample, same weight layout as v11b
        std::vector<uint8_t> data; FILE* f = nullptr; fopen_s(&f, path.c_str(), "rb");
        if (f) { fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET); data.resize(n); fread(data.data(), 1, n, f); fclose(f); }
        dnWeightsOk = data.size() == total;
        if (f && !dnWeightsOk) printf("WARNING: %s has size %zu, expected %zu - ignoring.\n", path.c_str(), data.size(), total);
        if (!dnWeightsOk) data.assign(total, 0);
        {
            std::vector<uint16_t> h; const float* F = (const float*)data.data(); const uint32_t base = (uint32_t)(data.size() / 2);
            for (int l = 0; l < kDnLayers; ++l) { dnHOff[l] = base + (uint32_t)h.size(); PackConv(F, dnWOff[l], kPA[l], kPB[l], kCout[l], h); }
            AppendHalves(data, h);
            std::vector<float> cl; uint32_t co[8]; dn8Mask = 0;
            if (useInt8 && dnWeightsOk && LoadClips(path.substr(0, path.size() - 4) + "_q8.bin", kPA, kPB, cl, co))
                for (int l : { 3 }) { PackConv8((const float*)data.data(), dnWOff[l], kPA[l], kPB[l], kCout[l], cl.data() + co[l], data, dn8W[l], dn8Q[l]); dn8Mask |= 1u << l; }
        }
        FreeBuf(dnW); dnW = Upload(data, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        if (dnWeightsOk) printf("Loaded learned denoiser weights (%zu KB)\n", total / 1024);
    }

    // transformer variant (v4): 8 conv layers followed by 4 blocks of 34444 floats
    static constexpr uint32_t kTCin[8] = { 8, 4, 4, 8, 24, 12, 12, 4 }, kTCout[8] = { 4, 4, 8, 16, 8, 4, 4, 3 }, kTBlockF4 = 34444 / 4;
    void LoadDnTfWeights(const std::string& path) {
        uint32_t off = 0;
        for (int l = 0; l < 8; ++l) { dnTWOff[l] = off; off += kTCout[l] * 9 * kTCin[l] * 4; dnTBOff[l] = off; off += kTCout[l]; }
        for (int b = 0; b < 4; ++b) { dnTBlk[b] = off; off += kTBlockF4; }
        size_t total = (size_t)off * 16;
        srTrim = path.find("v13") != std::string::npos;  // v13: trimmed (anti-outlier) coarse downsample, same weight layout as v11b
        std::vector<uint8_t> data; FILE* f = nullptr; fopen_s(&f, path.c_str(), "rb");
        if (f) { fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET); data.resize(n); fread(data.data(), 1, n, f); fclose(f); }
        dnTfOk = data.size() == total;
        if (f && !dnTfOk) printf("WARNING: %s has size %zu, expected %zu - ignoring.\n", path.c_str(), data.size(), total);
        if (!dnTfOk) data.assign(total, 0);
        {
            std::vector<uint16_t> h; const float* F = (const float*)data.data(); const uint32_t base = (uint32_t)(data.size() / 2);
            for (int l = 0; l < 8; ++l) { dnTHOff[l] = base + (uint32_t)h.size(); PackConv(F, dnTWOff[l], kTPA[l], kTPB[l], kTCout[l], h); }
            for (int b = 0; b < 4; ++b) {
                const uint32_t bf = dnTBlk[b] * 4; dnTBlkH[b] = base + (uint32_t)h.size();
                PackT(F, bf + 128, 192, 64, h); PackT(F, bf + 13520, 64, 64, h); PackT(F, bf + 17808, 128, 64, h); PackT(F, bf + 26128, 64, 128, h);
            }
            AppendHalves(data, h);
            std::vector<float> cl; uint32_t co[8]; dnT8Mask = 0;
            if (useInt8 && dnTfOk && LoadClips(path.substr(0, path.size() - 4) + "_q8.bin", kTPA, kTPB, cl, co))
                for (int l : { 3, 4 }) { PackConv8((const float*)data.data(), dnTWOff[l], kTPA[l], kTPB[l], kTCout[l], cl.data() + co[l], data, dnT8W[l], dnT8Q[l]); dnT8Mask |= 1u << l; }
        }
        if (useInt8) printf("int8 conv layers: unet mask 0x%02x, transformer mask 0x%02x\n", dn8Mask, dnT8Mask);
        FreeBuf(dnWT); dnWT = Upload(data, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        if (dnTfOk) printf("Loaded transformer denoiser weights (%zu KB)\n", total / 1024);
    }

    // transformer-SR (train/denoiser.py TNetSR): 12 conv layers (wide display-res head, plane counts below) or 11 (narrow head) + 4 blocks,
    // same blob format as LoadDnTfWeights; the variant is picked from the weight file size
    static constexpr uint32_t kSPAw[12] = { 8, 4, 4, 8, 16, 16, 16, 16, 8, 4, 8, 8 }, kSPBw[12] = { 0, 0, 0, 0, 0, 0, 16, 8, 4, 8, 0, 0 };
    static constexpr uint32_t kSCoutw[12] = { 4, 4, 8, 16, 16, 16, 16, 8, 4, 8, 8, 6 };
    static constexpr uint32_t kSPAn[11] = { 8, 4, 4, 8, 16, 16, 16, 16, 8, 4, 4 }, kSPBn[11] = { 0, 0, 0, 0, 0, 0, 16, 8, 4, 8, 0 };
    static constexpr uint32_t kSCoutn[11] = { 4, 4, 8, 16, 16, 16, 16, 8, 4, 4, 6 };
    // v6 "afk": wide head with 7 output planes (24 KPN channels + the affinity-head offsets/logits) and two more conv layers
    // (12/13) that predict the learned-affinity filter (dn.hlsl DnAfLevel). Bands / centre logits follow the transformer blocks.
    static constexpr uint32_t kSPAa[14] = { 8, 4, 4, 8, 16, 16, 16, 16, 8, 4, 8, 8, 4, 6 }, kSPBa[14] = { 0, 0, 0, 0, 0, 0, 16, 8, 4, 8, 0, 0, 4, 0 };
    static constexpr uint32_t kSCouta[14] = { 4, 4, 8, 16, 16, 16, 16, 8, 4, 8, 8, 7, 6, 5 };
    // v10 "afk + est + aa": 61-channel display head (28 afk/est-logit channels + 8 est + 25 kernel logits, zero-padded to 64 = 16 float4
    // planes). Adds the est candidates and the 5x5 edge-directed resampling kernel of dn.hlsl DnFinalSR10 (train/denoiser.py --est --aa --aa-r 2)
    static constexpr uint32_t kSCouta10[14] = { 4, 4, 8, 16, 16, 16, 16, 8, 4, 8, 8, 16, 6, 5 };
    // v11: the affinity head (layer 12) also sees the noisy radiance (B = X planes 1-4 + 1 plane from dn.hlsl DnAfNz); level-0 tap trust and the
    // levels 3 / 4 pyramid (DnAfDown / DnAfLevelC / DnAfUp) use the same weights layout otherwise
    static constexpr uint32_t kSPBv11[14] = { 0, 0, 0, 0, 0, 0, 16, 8, 4, 8, 0, 0, 5, 0 };
    // v60 (train/denoiser.py --v60): both network inputs gain the change-feature plane (X plane 8: 36 channels), and the head gains
    // the fast-history / rectified-history logit offsets and the fast-history blend (65 channels, zero-padded to 17 planes)
    static constexpr uint32_t kSPAv60[14] = { 9, 4, 4, 8, 16, 16, 16, 16, 8, 4, 8, 8, 4, 6 }, kSPBv60[14] = { 0, 0, 0, 0, 0, 0, 16, 8, 4, 9, 0, 0, 5, 0 };
    static constexpr uint32_t kSCoutv60[14] = { 4, 4, 8, 16, 16, 16, 16, 8, 4, 8, 8, 17, 6, 5 };
    const uint32_t* kSPA = kSPAw; const uint32_t* kSPB = kSPBw; const uint32_t* kSCout = kSCoutw;
    void LoadDnTfSRWeights(const std::string& path) {
        srTrim = path.find("v13") != std::string::npos;  // v13: trimmed (anti-outlier) coarse downsample, same weight layout as v11b
        std::vector<uint8_t> data; FILE* f = nullptr; fopen_s(&f, path.c_str(), "rb");
        if (f) { fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET); data.resize(n); fread(data.data(), 1, n, f); fclose(f); }
        auto layout = [&](int mode) {  // 0 narrow, 1 wide, 2 wide + affinity filter (v6), 3 v10 (afk + est + aa), 4 v11 (v10 + noisy-radiance affinity, trust, pyramid), 5 v11b (v11 + trust outlier prior), 6 v60
            const bool wide = mode > 0; srAfk = mode >= 2; srAA = mode >= 3; srV11 = mode >= 4; srTP = mode >= 5; srV60 = mode >= 6;
            srNL = wide ? 12 : 11; kSPA = srV60 ? kSPAv60 : srAfk ? kSPAa : wide ? kSPAw : kSPAn; kSPB = srV60 ? kSPBv60 : srV11 ? kSPBv11 : srAfk ? kSPBa : wide ? kSPBw : kSPBn;
            kSCout = srV60 ? kSCoutv60 : srAA ? kSCouta10 : srAfk ? kSCouta : wide ? kSCoutw : kSCoutn;
            uint32_t off = 0;
            auto cv = [&](uint32_t l) { dnSWOff[l] = off; off += kSCout[l] * 9 * (kSPA[l] + kSPB[l]) * 4; dnSBOff[l] = off; off += kSCout[l]; };
            for (uint32_t l = 0; l < srNL; ++l) cv(l);
            for (int b = 0; b < 4; ++b) { dnSBlk[b] = off; off += kTBlockF4; }
            if (srAfk) { cv(12); cv(13); }
            if (srTP) off += 1;  // float4 (beta, tau, 0, 0)
            return (size_t)off * 16;
        };
        size_t total = layout(0);
        if (data.size() != total) total = layout(1);
        if (data.size() != total) total = layout(2);
        if (data.size() != total) total = layout(3);
        if (data.size() != total) total = layout(4);
        if (data.size() != total) total = layout(5);
        if (data.size() != total) total = layout(6);
        dnSROk = data.size() == total;
        if (f && !dnSROk) printf("WARNING: %s has size %zu, expected %zu - ignoring.\n", path.c_str(), data.size(), total);
        if (!dnSROk) { total = layout(5); data.assign(total, 0); }
        if (srTP) { const size_t tp = total / 4 - 4; srTPb = ((const float*)data.data())[tp]; srTPt = ((const float*)data.data())[tp + 1]; }
        std::vector<uint16_t> h; const float* F = (const float*)data.data(); const uint32_t base = (uint32_t)(data.size() / 2);
        for (uint32_t l = 0; l < srNL; ++l) {
            dnSHOff[l] = base + (uint32_t)h.size();
            // the tensor-core kernel writes at most 16 output planes (NT <= 4): a wider head is packed as consecutive 16-plane chunks
            const uint32_t nIn = kSPA[l] + kSPB[l];
            for (uint32_t c0 = 0; c0 < kSCout[l]; c0 += 16) PackConv(F, dnSWOff[l] + c0 * 9 * nIn * 4, kSPA[l], kSPB[l], std::min(16u, kSCout[l] - c0), h);
        }
        for (int b = 0; b < 4; ++b) {
            const uint32_t bf = dnSBlk[b] * 4; dnSBlkH[b] = base + (uint32_t)h.size();
            PackT(F, bf + 128, 192, 64, h); PackT(F, bf + 13520, 64, 64, h); PackT(F, bf + 17808, 128, 64, h); PackT(F, bf + 26128, 64, 128, h);
        }
        if (srAfk) for (uint32_t l = 12; l < 14; ++l) { dnSHOff[l] = base + (uint32_t)h.size(); PackConv(F, dnSWOff[l], kSPA[l], kSPB[l], kSCout[l], h); }
        AppendHalves(data, h);
        FreeBuf(dnWS); dnWS = Upload(data, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        if (dnSROk) printf("Loaded transformer-SR denoiser weights (%zu KB, %s)\n", total / 1024,
                           srV60 ? "v60: fast history + change features + rectified history" : srTrim ? "v11b layout + anti-outlier coarse downsample (v13)" : srTP ? "v11b layout, shipped default v30" : srV11 ? "v10 + noisy-radiance affinity / trust / pyramid (v11)" : srAA ? "wide head + affinity filter + est + 5x5 aa kernel (v10)" : srAfk ? "wide head + affinity filter (v6)" : srNL == 12 ? "wide display-res head" : "narrow display-res head");
    }

    void LayoutDenoiser() {
        FreeBuf(dnPool);
        if (useTfSR) {
            // render-res network: fp32 planar (4 ch / float4) or fp16 NHWC (8 ch / uvec4) activations; XR / XD / output / history stay fp32 planar
            const uint32_t W = g_dispW, H = g_dispH, rw = renderW, rh = renderH, r1w = (rw + 1) / 2, r1h = (rh + 1) / 2, r2w = (r1w + 1) / 2, r2h = (r1h + 1) / 2;
            const uint32_t r3w = (r2w + 1) / 2, r3h = (r2h + 1) / 2, A0 = W * H, AR = rw * rh, AR1 = r1w * r1h, AR2 = r2w * r2h, AR3 = r3w * r3h, cpu = useMma ? 8 : 4;
            uint32_t o = 0;
            auto take = [&](uint32_t n) { uint32_t r = o; o += (n + 3) / 4 * 4; return r; };
            auto act = [&](uint32_t ch, uint32_t area) { return take(ch / cpu * area); };
            srXR = take((srV60 ? 9 : 8) * AR); dnOffX = take((srV60 ? 10 : 8) * A0);  // v60: + change features (plane 8), display res + reprojected fast history (plane 9)
            srTA = act(16, AR); srE0 = act(16, AR); srD1 = act(32, AR1); srT0 = act(64, AR2); srG4 = act(64, AR3); srG = act(64, AR3);
            dnOffTk = act(64, AR2); dnOffQKV = act(64, AR2); dnOffAtt = act(64, AR2);
            for (int pp = 0; pp < 2; ++pp) for (int b = 0; b < 4; ++b) dnOffKV[pp][b] = act(128, AR2);
            for (int pp = 0; pp < 2; ++pp) dnOffTG[pp] = take(AR2);
            srU1 = act(32, AR1); srU0 = act(16, AR); srZ = srNL == 12 ? act(32, A0) : act(16, A0); srZ2 = srNL == 12 ? act(32, A0) : 0;
            if (srAfk) { srAH = act(32, AR); srAF = take(5 * AR); srLv = take(5 * AR); }  // affinity hidden / head output (fp32 planar), 5 filter levels
            if (srV11) { srAfB = take(5 * AR); srC2 = take(5 * AR1); srC4 = take(5 * AR2); srCH[0] = take(2 * AR); srCH[1] = take(2 * AR); srCS[0] = take(A0); srCS[1] = take(A0); }  // fp32 planar
            dnOffOut = take((srV60 ? 17 : srAA ? 16 : srAfk ? 7 : 6) * A0); dnOffHist = take((srV60 ? 2 : 1) * A0); dnOffGuide = take(A0); dnOffFeat = take(2 * A0);  // v60: fast history right after the history
            srPmW = take(A0);
            dnPool = MakeBuffer((VkDeviceSize)o * 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, false);
            BeginCmd(); vkCmdFillBuffer(cmd, dnPool.b, 0, VK_WHOLE_SIZE, 0); EndCmd();
            return;
        }
        if (useMma) {
            // fp16 NHWC tensors: n channels x area take area*n/8 16-byte units. X / output / history / guide / features stay fp32 planar.
            uint32_t W = g_dispW, H = g_dispH, w1 = (W + 1) / 2, h1 = (H + 1) / 2, w2 = (w1 + 1) / 2, h2 = (h1 + 1) / 2;
            uint32_t A0 = W * H, A1 = w1 * h1, A2 = w2 * h2, o = 0;
            auto take = [&](uint32_t n) { uint32_t r = o; o += (n + 3) / 4 * 4; return r; };
            if (useTf) {
                dnOffX = take(8 * A0); dnOffTT[0] = take(2 * A0); dnOffTT[4] = take(2 * A0); dnOffTT[1] = take(4 * A1); dnOffTk = take(8 * A2); dnOffQKV = take(8 * A2); dnOffAtt = take(8 * A2);
                dnOffTT[2] = take(4 * A1); dnOffTT[3] = take(2 * A0); dnOffOut = take(3 * A0); dnOffHist = take(A0); dnOffGuide = take(A0); dnOffFeat = take(2 * A0);
                for (int pp = 0; pp < 2; ++pp) for (int b = 0; b < 4; ++b) dnOffKV[pp][b] = take(16 * A2);
                for (int pp = 0; pp < 2; ++pp) dnOffTG[pp] = take(A2);  // per-token (depth, normal) fp32, kept for the next frame
            } else {
                dnOffX = take(6 * A0); dnOffT[0] = take(2 * A0); dnOffT[1] = take(4 * A1); dnOffT[2] = take(4 * A1); dnOffT[3] = take(6 * A2); dnOffT[4] = take(6 * A2);
                dnOffT[5] = take(4 * A1); dnOffT[6] = take(2 * A0); dnOffOut = take(A0); dnOffHist = take(A0); dnOffGuide = take(A0);
            }
            dnPool = MakeBuffer((VkDeviceSize)o * 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, false);
            BeginCmd(); vkCmdFillBuffer(cmd, dnPool.b, 0, VK_WHOLE_SIZE, 0); EndCmd();
            return;
        }
        if (useTf) {
            uint32_t W = g_dispW, H = g_dispH, w1 = (W + 1) / 2, h1 = (H + 1) / 2, w2 = (w1 + 1) / 2, h2 = (h1 + 1) / 2;
            uint32_t A0 = W * H, A1 = w1 * h1, A2 = w2 * h2, o = 0;
            auto take = [&](uint32_t n) { uint32_t r = o; o += n; return r; };
            // TT[0] c0/c6 out, TT[4] e0 (c1), TT[1] d1, Tk tokens, QKV = q only, KV[parity][block] = k,v kept for the next frame
            dnOffX = take(8 * A0); dnOffTT[0] = take(4 * A0); dnOffTT[4] = take(4 * A0); dnOffTT[1] = take(8 * A1); dnOffTk = take(16 * A2); dnOffQKV = take(16 * A2); dnOffAtt = take(16 * A2);
            dnOffTT[2] = take(8 * A1); dnOffTT[3] = take(4 * A0); dnOffOut = take(3 * A0); dnOffHist = take(A0); dnOffGuide = take(A0); dnOffFeat = take(2 * A0);
            for (int pp = 0; pp < 2; ++pp) for (int b = 0; b < 4; ++b) dnOffKV[pp][b] = take(32 * A2);
            for (int pp = 0; pp < 2; ++pp) dnOffTG[pp] = take(A2);
            dnPool = MakeBuffer((VkDeviceSize)o * 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, false);
            BeginCmd(); vkCmdFillBuffer(cmd, dnPool.b, 0, VK_WHOLE_SIZE, 0); EndCmd();
            return;
        }
        uint32_t W = g_dispW, H = g_dispH, w1 = (W + 1) / 2, h1 = (H + 1) / 2, w2 = (w1 + 1) / 2, h2 = (h1 + 1) / 2;
        uint32_t A0 = W * H, A1 = w1 * h1, A2 = w2 * h2, o = 0;
        auto take = [&](uint32_t n) { uint32_t r = o; o += n; return r; };
        dnOffX = take(6 * A0); dnOffT[0] = take(4 * A0); dnOffT[1] = take(8 * A1); dnOffT[2] = take(8 * A1); dnOffT[3] = take(12 * A2); dnOffT[4] = take(12 * A2);
        dnOffT[5] = take(8 * A1); dnOffT[6] = take(4 * A0); dnOffOut = take(A0); dnOffHist = take(A0); dnOffGuide = take(A0);
        dnPool = MakeBuffer((VkDeviceSize)o * 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, false);
        BeginCmd(); vkCmdFillBuffer(cmd, dnPool.b, 0, VK_WHOLE_SIZE, 0); EndCmd();
    }

    // Tensor-core conv: A / B are fp16 NHWC (or fp32 planar if aPlanar / bPlanar), output fp16 NHWC or fp32 planar (last layer).
    struct MmaL { uint32_t hOff, bOff, pA, pB, nOut, offA, offB, inW, inH, outW, outH, stride, up, act, outOff; bool aPlanar, bPlanar, outPlanar; uint32_t w8 = 0, q8 = 0; bool i8 = false; };
    DnPC dnBase = {};  // render / display size + jitter of the current frame (v[0..5]), needed by the up = 3 (render -> display) resample
    void MmaConv(const MmaL& l) {
        if (l.nOut > 16) {  // planar output only (the display head): one dispatch per 16-plane chunk packed by LoadDnTfSRWeights
            const uint32_t CT = Pad16(l.pA * 4) + Pad16(l.pB * 4);
            MmaL c = l; uint32_t hOff = l.hOff;
            for (uint32_t c0 = 0; c0 < l.nOut; c0 += 16) {
                c.nOut = std::min(16u, l.nOut - c0); c.hOff = hOff; c.bOff = l.bOff + c0; c.outOff = l.outOff + c0 * l.outW * l.outH;
                MmaConv(c); hOff += 9 * CT * Pad16(c.nOut * 4);
            }
            return;
        }
        auto push = [&](DnPC& p) { vkCmdPushConstants(cmd, dnPl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(p), &p); };
        DnPC c = {}; const uint32_t CO = Pad16(l.nOut * 4);
        if (!l.i8) memcpy(c.v, dnBase.v, 6 * sizeof(uint32_t));
        c.v[11] = l.hOff; c.v[12] = l.inW; c.v[13] = l.inH; c.v[14] = Pad16(l.pA * 4); c.v[15] = Pad16(l.pB * 4); c.v[16] = l.offA; c.v[17] = l.offB; c.v[18] = l.outW; c.v[19] = l.outH;
        c.v[20] = CO; c.v[21] = l.stride; c.v[22] = l.up; c.v[23] = l.act; c.v[24] = l.bOff; c.v[10] = l.outOff; c.v[25] = l.outPlanar ? 1 : 0; c.v[26] = l.nOut * 4;
        c.v[27] = (l.aPlanar ? 1 : 0) | (l.bPlanar ? 2 : 0) | (l.pA << 8) | (l.pB << 16);
        if (l.i8) { c.v[0] = l.w8; c.v[1] = l.q8; }
        const uint32_t S = l.stride, px = (7 * S + 3) * (15 * S + 3), CT = c.v[14] + c.v[15];
        // fp16: stage the input channels in chunks so the tile (px * kc halves) + accumulator scratch fits in 48 KB of shared memory
        uint32_t kc = CT;
        if (!l.i8) { const uint32_t kmax = std::max(16u, (45056 / (px * 2)) / 16 * 16), nch = (CT + kmax - 1) / kmax; kc = Pad16((CT + nch - 1) / nch); }
        const uint32_t CTk = l.i8 ? (CT + 31) / 32 * 32 / 2 : kc;  // fp16: 8 ch / uvec4, int8: 16 ch / uvec4
        const uint32_t sin = (px * CTk / 8 + 63) / 64 * 64, nt = CO / 16;
        VkPipeline& pso = (l.i8 ? psoMmaConv8 : psoMmaConv)[(uint64_t)nt << 32 | (uint64_t)kc << 20 | sin];
        if (!pso) {
            const auto& spv = l.i8 ? mmaConv8Spv : mmaConvSpv;
            VkShaderModuleCreateInfo mi = { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO }; mi.codeSize = spv.size() * 4; mi.pCode = spv.data();
            VkShaderModule sm; Check(vkCreateShaderModule(dev, &mi, nullptr, &sm), "DnMmaCONV");
            VkSpecializationMapEntry me[3] = { { 0, 0, 4 }, { 1, 4, 4 }, { 2, 8, 4 } }; uint32_t sv[3] = { nt, sin, kc }; VkSpecializationInfo si = { l.i8 ? 2u : 3u, me, l.i8 ? 8u : 12u, sv };
            VkComputePipelineCreateInfo ci = { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO }; ci.layout = dnPl;
            ci.stage = { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, "main", &si };
            Check(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &ci, nullptr, &pso), "DnMmaCONV"); vkDestroyShaderModule(dev, sm, nullptr);
        }
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pso);
        push(c); vkCmdDispatch(cmd, (l.outW + 15) / 16, (l.outH + 7) / 8, 1); Barrier();
    }

    void RunDenoiser(float jx, float jy) {
        if (useTfSR) { RunDenoiserTfSR(jx, jy); return; }
        if (useTf) { RunDenoiserTf(jx, jy); return; }
        uint32_t W = g_dispW, H = g_dispH, w1 = (W + 1) / 2, h1 = (H + 1) / 2, w2 = (w1 + 1) / 2, h2 = (h1 + 1) / 2;
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, dnPl, 0, 1, &dnSet, 0, nullptr);
        auto push = [&](DnPC& p) { vkCmdPushConstants(cmd, dnPl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(p), &p); };
        DnPC p = {}; float fj[2] = { jx, jy };
        p.v[0] = renderW; p.v[1] = renderH; p.v[2] = W; p.v[3] = H; memcpy(&p.v[4], fj, 8); p.v[6] = resetHistory ? 1 : 0; p.v[7] = dnOffX;
        p.v[8] = dnOffHist; p.v[9] = dnOffGuide; p.v[10] = dnOffOut; p.v[27] = g_dnFix;
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, psoDnPrep); push(p); vkCmdDispatch(cmd, (W + 7) / 8, (H + 7) / 8, 1); Barrier(); TS("dn prep (warp/features)");

        struct L { int l; uint32_t offA, offB, inW, inH, pA, pB, outW, outH, stride, up, act; };
        const L ls[8] = {
            { 0, dnOffX, 0, W, H, 6, 0, W, H, 1, 0, 1 },
            { 1, dnOffT[0], 0, W, H, 4, 0, w1, h1, 2, 0, 1 },
            { 2, dnOffT[1], 0, w1, h1, 8, 0, w1, h1, 1, 0, 1 },
            { 3, dnOffT[2], 0, w1, h1, 8, 0, w2, h2, 2, 0, 1 },
            { 4, dnOffT[3], 0, w2, h2, 12, 0, w2, h2, 1, 0, 1 },
            { 5, dnOffT[4], dnOffT[2], w1, h1, 12, 8, w1, h1, 1, 1, 1 },
            { 6, dnOffT[5], dnOffT[0], W, H, 8, 4, W, H, 1, 1, 1 },
            { 7, dnOffT[6], 0, W, H, 4, 0, W, H, 1, 0, 0 },
        };
        const uint32_t outOff[8] = { dnOffT[0], dnOffT[1], dnOffT[2], dnOffT[3], dnOffT[4], dnOffT[5], dnOffT[6], dnOffOut };
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, psoDnConv);
        for (int i = 0; i < 8 && useMma; ++i) {
            const L& l = ls[i];
            MmaConv({ dnHOff[i], dnBOff[i], kPA[i], kPB[i], kCout[i], l.offA, l.offB, l.inW, l.inH, l.outW, l.outH, l.stride, l.up, l.act, outOff[i], i == 0, false, i == 7, dn8W[i], dn8Q[i], (dn8Mask >> i & 1) != 0 });
            static const char* nm[8] = { "unet c0 enc full", "unet c1 down 1/2", "unet c2 enc 1/2", "unet c3 down 1/4", "unet c4 bottleneck 1/4", "unet c5 up 1/2", "unet c6 up full", "unet c7 out full" };
            TS(nm[i]);
        }
        for (int i = 0; i < 8 && !useMma; ++i) {
            const L& l = ls[i]; DnPC c = {};
            c.v[11] = dnWOff[l.l]; c.v[12] = l.inW; c.v[13] = l.inH; c.v[14] = l.pA; c.v[15] = l.pB; c.v[16] = l.offA; c.v[17] = l.offB; c.v[18] = l.outW; c.v[19] = l.outH;
            c.v[20] = kCout[l.l]; c.v[21] = l.stride; c.v[22] = l.up; c.v[23] = l.act; c.v[24] = dnBOff[l.l]; c.v[10] = outOff[i];
            push(c); vkCmdDispatch(cmd, (l.outW + 7) / 8, (l.outH + 7) / 8, kCout[l.l]); Barrier();
            static const char* nm[8] = { "unet c0 enc full", "unet c1 down 1/2", "unet c2 enc 1/2", "unet c3 down 1/4", "unet c4 bottleneck 1/4", "unet c5 up 1/2", "unet c6 up full", "unet c7 out full" };
            TS(nm[i]);
        }
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, psoDnFinal); push(p); vkCmdDispatch(cmd, (W + 7) / 8, (H + 7) / 8, 1);
    }

    void RunDenoiserTf(float jx, float jy) {
        uint32_t W = g_dispW, H = g_dispH, w1 = (W + 1) / 2, h1 = (H + 1) / 2, w2 = (w1 + 1) / 2, h2 = (h1 + 1) / 2;
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, dnPl, 0, 1, &dnSet, 0, nullptr);
        auto push = [&](DnPC& p) { vkCmdPushConstants(cmd, dnPl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(p), &p); };
        DnPC p = {}; float fj[2] = { jx, jy };
        p.v[0] = renderW; p.v[1] = renderH; p.v[2] = W; p.v[3] = H; memcpy(&p.v[4], fj, 8); p.v[6] = resetHistory ? 1 : 0; p.v[7] = dnOffX;
        p.v[8] = dnOffHist; p.v[9] = dnOffGuide; p.v[10] = dnOffOut; p.v[25] = dnOffFeat; p.v[26] = 1; p.v[27] = g_dnFix;
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, psoDnPrep); push(p); vkCmdDispatch(cmd, (W + 7) / 8, (H + 7) / 8, 1); Barrier(); TS("dn prep (warp/features)");

        struct L { int l; uint32_t offA, offB, inW, inH, pA, pB, outW, outH, stride, up, act, outOff; };
        auto conv = [&](const L& l) {
            static const char* nm[8] = { "tf c0 stem full", "tf c1 enc full", "tf c2 down 1/2", "tf c3 tokens 1/4", "tf c4 up 1/2", "tf c5 up full", "tf c6 refine full (+X skip)", "tf c7 out full" };
            if (useMma) {
                MmaConv({ dnTHOff[l.l], dnTBOff[l.l], kTPA[l.l], kTPB[l.l], kTCout[l.l], l.offA, l.offB, l.inW, l.inH, l.outW, l.outH, l.stride, l.up, l.act, l.outOff,
                          l.l == 0, l.l == 6, l.l == 7, dnT8W[l.l], dnT8Q[l.l], (dnT8Mask >> l.l & 1) != 0 });
                TS(nm[l.l]); return;
            }
            DnPC c = {};
            c.v[11] = dnTWOff[l.l]; c.v[12] = l.inW; c.v[13] = l.inH; c.v[14] = l.pA; c.v[15] = l.pB; c.v[16] = l.offA; c.v[17] = l.offB; c.v[18] = l.outW; c.v[19] = l.outH;
            c.v[20] = kTCout[l.l]; c.v[21] = l.stride; c.v[22] = l.up; c.v[23] = l.act; c.v[24] = dnTBOff[l.l]; c.v[10] = l.outOff;
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, psoDnConv);
            push(c); vkCmdDispatch(cmd, (l.outW + 7) / 8, (l.outH + 7) / 8, kTCout[l.l]); Barrier();
            TS(nm[l.l]);
        };
        conv({ 0, dnOffX, 0, W, H, 8, 0, W, H, 1, 0, 1, dnOffTT[0] });
        conv({ 1, dnOffTT[0], 0, W, H, 4, 0, W, H, 1, 0, 1, dnOffTT[4] });
        conv({ 2, dnOffTT[4], 0, W, H, 4, 0, w1, h1, 2, 0, 1, dnOffTT[1] });
        conv({ 3, dnOffTT[1], 0, w1, h1, 8, 0, w2, h2, 2, 0, 0, dnOffTk });
        for (int b = 0; b < 4; ++b) {
            DnPC c = {}; memcpy(c.v, p.v, 7 * sizeof(uint32_t)); // render/display size, jitter, reset (for the temporal-key reprojection)
            c.v[7] = dnOffX; c.v[11] = dnTBlk[b]; c.v[18] = w2; c.v[19] = h2; c.v[21] = (b & 1) ? 4 : 0;
            c.v[8] = dnOffKV[dnPar][b]; c.v[9] = dnOffKV[dnPar ^ 1][b];
            c.v[12] = dnOffTG[dnPar]; c.v[13] = dnOffTG[dnPar ^ 1];  // token geometry: current (written) / previous frame
            c.v[16] = dnOffTk; c.v[10] = dnOffQKV;
            if (useMma) {
                const uint32_t tg = (w2 * h2 + 63) / 64; c.v[25] = dnTBlkH[b];
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, psoMmaQKV); push(c); vkCmdDispatch(cmd, tg, 1, 1); Barrier(); TS("tf attn: qkv (4 blocks)");
                c.v[10] = dnOffAtt; c.v[17] = dnOffQKV;
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, psoMmaAttn); push(c); vkCmdDispatch(cmd, (w2 + c.v[21] + 7) / 8, (h2 + c.v[21] + 7) / 8, 1); Barrier(); TS("tf attn: window+temporal attn (4 blocks)");
                c.v[17] = dnOffAtt;
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, psoMmaMLP); push(c); vkCmdDispatch(cmd, tg, 1, 1); Barrier(); TS("tf attn: mlp (4 blocks)");
                continue;
            }
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, psoTfQKV); push(c); vkCmdDispatch(cmd, (w2 + 7) / 8, (h2 + 7) / 8, 1); Barrier(); TS("tf attn: qkv (4 blocks)");
            c.v[10] = dnOffAtt; c.v[17] = dnOffQKV;
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, psoTfAttn); push(c); vkCmdDispatch(cmd, (w2 + c.v[21] + 7) / 8, (h2 + c.v[21] + 7) / 8, 1); Barrier(); TS("tf attn: window+temporal attn (4 blocks)");
            c.v[17] = dnOffAtt;
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, psoTfMLP); push(c); vkCmdDispatch(cmd, (w2 + 7) / 8, (h2 + 7) / 8, 1); Barrier(); TS("tf attn: mlp (4 blocks)");
        }
        dnPar ^= 1;
        conv({ 4, dnOffTk, dnOffTT[1], w1, h1, 16, 8, w1, h1, 1, 1, 1, dnOffTT[2] });
        conv({ 5, dnOffTT[2], dnOffTT[4], W, H, 8, 4, W, H, 1, 1, 1, dnOffTT[3] });
        conv({ 6, dnOffTT[3], dnOffX, W, H, 4, 8, W, H, 1, 0, 1, dnOffTT[0] });
        conv({ 7, dnOffTT[0], 0, W, H, 4, 0, W, H, 1, 0, 0, dnOffOut });
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, psoDnFinal); push(p); vkCmdDispatch(cmd, (W + 7) / 8, (H + 7) / 8, 1);
    }

    // Transformer-SR: render-res prep / stem / tokens / decoder, learned features resampled to display res (up = 3), display-res head + KPN
    void RunDenoiserTfSR(float jx, float jy) {
        const uint32_t W = g_dispW, H = g_dispH, rw = renderW, rh = renderH, r1w = (rw + 1) / 2, r1h = (rh + 1) / 2, r2w = (r1w + 1) / 2, r2h = (r1h + 1) / 2;
        const uint32_t r3w = (r2w + 1) / 2, r3h = (r2h + 1) / 2;
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, dnPl, 0, 1, &dnSet, 0, nullptr);
        auto push = [&](DnPC& p) { vkCmdPushConstants(cmd, dnPl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(p), &p); };
        DnPC p = {}; float fj[2] = { jx, jy };
        p.v[0] = rw; p.v[1] = rh; p.v[2] = W; p.v[3] = H; memcpy(&p.v[4], fj, 8); p.v[6] = resetHistory ? 1 : 0;
        p.v[8] = dnOffHist; p.v[9] = dnOffGuide; p.v[10] = dnOffOut; p.v[25] = dnOffFeat; p.v[26] = 1 | ((g_abl & 1) ? 256u : 0u) | ((g_dHist & 4) ? 4194304u : 0u) | (srV60 ? 8388608u : 0u);  // bit22: --dhist 4 same-surface history fill, bit23: v60 fast history + change features
        dnBase = p;
        if (g_abl & 4) { const float mf = std::min(prevCamMotPx / 8.0f, 1.0f); memcpy(&p.v[24], &mf, 4); }  // --abl 4: previous-frame motion floor for mvm
        else if (mvFloor > 0.001f) memcpy(&p.v[24], &mvFloor, 4);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, psoDnPrep);
        memcpy(&p.v[11], &g_dScale, 4); memcpy(&p.v[12], &g_dSlope, 4);  // DnPrep only; overwritten before DnFinalSR
        p.v[7] = srXR; p.v[27] = g_dnFix | 256; push(p); vkCmdDispatch(cmd, (rw + 7) / 8, (rh + 7) / 8, 1);
        p.v[7] = dnOffX; p.v[27] = g_dnFix; p.v[17] = srPmW; push(p); vkCmdDispatch(cmd, (W + 7) / 8, (H + 7) / 8, 1); Barrier(); TS("dn prep render+display (warp/features)");
        p.v[11] = 0; p.v[12] = 0;  // --dscale / --dslope slots are read as other fields by the later kernels (DnFinalSR10 tests inW == 0)

        struct L { int l; uint32_t offA, offB, inW, inH, outW, outH, stride, up, act, outOff; };
        auto conv = [&](const L& l) {
            static const char* nm[14] = { "tf sr c0 stem render", "tf sr c1 enc render", "tf sr c2 down 1/2", "tf sr c3 tokens 1/4", "tf sr c4 global 1/8",
                                          "tf sr c5 global 1/8", "tf sr c6 token merge 1/4", "tf sr c7 dec 1/2", "tf sr c8 dec render", "tf sr c9 head display (up)", "tf sr c10 display", "tf sr c11 out display",
                                          "tf sr c12 affinity head", "tf sr c13 affinity head" };
            if (useMma) {
                MmaConv({ dnSHOff[l.l], dnSBOff[l.l], kSPA[l.l], kSPB[l.l], kSCout[l.l], l.offA, l.offB, l.inW, l.inH, l.outW, l.outH, l.stride, l.up, l.act, l.outOff,
                          l.l == 0, l.l == 9 || l.l == 12, l.l == (int)srNL - 1 || l.l == 13 });
                TS(nm[l.l]); return;
            }
            DnPC c = {}; memcpy(c.v, p.v, 6 * sizeof(uint32_t));
            c.v[11] = dnSWOff[l.l]; c.v[12] = l.inW; c.v[13] = l.inH; c.v[14] = kSPA[l.l]; c.v[15] = kSPB[l.l]; c.v[16] = l.offA; c.v[17] = l.offB; c.v[18] = l.outW; c.v[19] = l.outH;
            c.v[20] = kSCout[l.l]; c.v[21] = l.stride; c.v[22] = l.up; c.v[23] = l.act; c.v[24] = dnSBOff[l.l]; c.v[10] = l.outOff;
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, psoDnConv);
            push(c); vkCmdDispatch(cmd, (l.outW + 7) / 8, (l.outH + 7) / 8, kSCout[l.l]); Barrier();
            TS(nm[l.l]);
        };
        conv({ 0, srXR, 0, rw, rh, rw, rh, 1, 0, 1, srTA });
        conv({ 1, srTA, 0, rw, rh, rw, rh, 1, 0, 1, srE0 });
        conv({ 2, srE0, 0, rw, rh, r1w, r1h, 2, 0, 1, srD1 });
        conv({ 3, srD1, 0, r1w, r1h, r2w, r2h, 2, 0, 0, srT0 });
        conv({ 4, srT0, 0, r2w, r2h, r3w, r3h, 2, 0, 1, srG4 });
        conv({ 5, srG4, 0, r3w, r3h, r3w, r3h, 1, 0, 1, srG });
        conv({ 6, srG, srT0, r2w, r2h, r2w, r2h, 1, 2, 0, dnOffTk });
        static const uint32_t shift[4] = { 0, 4, 2, 6 };
        for (int b = 0; b < 4; ++b) {
            DnPC c = {}; memcpy(c.v, p.v, 7 * sizeof(uint32_t));
            c.v[7] = srXR; c.v[11] = dnSBlk[b]; c.v[18] = r2w; c.v[19] = r2h; c.v[21] = shift[b]; c.v[26] = 1;  // p26: tokens / X at render resolution
            if (g_abl & 2) c.v[6] = 1;  // --abl 2 diagnostic: no temporal attention keys
            c.v[8] = dnOffKV[dnPar][b]; c.v[9] = dnOffKV[dnPar ^ 1][b];
            c.v[12] = dnOffTG[dnPar]; c.v[13] = dnOffTG[dnPar ^ 1];
            c.v[16] = dnOffTk; c.v[10] = dnOffQKV;
            const uint32_t gx = (r2w + c.v[21] + 7) / 8, gy = (r2h + c.v[21] + 7) / 8;
            if (useMma) {
                const uint32_t tg = (r2w * r2h + 63) / 64; c.v[25] = dnSBlkH[b];
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, psoMmaQKV); push(c); vkCmdDispatch(cmd, tg, 1, 1); Barrier(); TS("tf sr attn: qkv (4 blocks)");
                c.v[10] = dnOffAtt; c.v[17] = dnOffQKV;
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, psoMmaAttn); push(c); vkCmdDispatch(cmd, gx, gy, 1); Barrier(); TS("tf sr attn: window+temporal attn (4 blocks)");
                c.v[17] = dnOffAtt;
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, psoMmaMLP); push(c); vkCmdDispatch(cmd, tg, 1, 1); Barrier(); TS("tf sr attn: mlp (4 blocks)");
                continue;
            }
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, psoTfQKV); push(c); vkCmdDispatch(cmd, (r2w + 7) / 8, (r2h + 7) / 8, 1); Barrier(); TS("tf sr attn: qkv (4 blocks)");
            c.v[10] = dnOffAtt; c.v[17] = dnOffQKV;
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, psoTfAttn); push(c); vkCmdDispatch(cmd, gx, gy, 1); Barrier(); TS("tf sr attn: window+temporal attn (4 blocks)");
            c.v[17] = dnOffAtt;
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, psoTfMLP); push(c); vkCmdDispatch(cmd, (r2w + 7) / 8, (r2h + 7) / 8, 1); Barrier(); TS("tf sr attn: mlp (4 blocks)");
        }
        dnPar ^= 1;
        conv({ 7, dnOffTk, srD1, r1w, r1h, r1w, r1h, 1, 2, 1, srU1 });
        conv({ 8, srU1, srE0, rw, rh, rw, rh, 1, 2, 1, srU0 });
        conv({ 9, srU0, dnOffX, W, H, W, H, 1, 3, 1, srZ });
        if (srNL == 12) { conv({ 10, srZ, 0, W, H, W, H, 1, 0, 1, srZ2 }); conv({ 11, srZ2, 0, W, H, W, H, 1, 0, 0, dnOffOut }); }
        else conv({ 10, srZ, 0, W, H, W, H, 1, 0, 0, dnOffOut });
        if (srAfk) {
            const uint32_t AR = rw * rh;
            if (srV11) {  // head input B = X planes 1-4 + noisy-radiance features
                DnPC c = {}; memcpy(c.v, p.v, 6 * sizeof(uint32_t)); c.v[16] = srXR; c.v[10] = srAfB;
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, psoDnAfNz); push(c); vkCmdDispatch(cmd, (rw + 7) / 8, (rh + 7) / 8, 1); Barrier();
            }
            conv({ 12, srU0, srV11 ? srAfB : srXR + AR, rw, rh, rw, rh, 1, 0, 1, srAH });
            conv({ 13, srAH, 0, rw, rh, rw, rh, 1, 0, 0, srAF });
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, psoDnAfLevel);
            for (uint32_t l = 0; l < (srV11 ? 3u : 5u); ++l) {
                DnPC c = {}; memcpy(c.v, p.v, 6 * sizeof(uint32_t));
                c.v[11] = srAF; c.v[16] = srLv + (l == 0 ? 0 : l - 1) * AR; c.v[10] = srLv + l * AR; c.v[25] = l; c.v[26] = (srV11 ? (srTP ? 3 : 1) : 0) | g_afA;
                if (srTP) { c.v[17] = srAfB; memcpy(&c.v[24], &srTPb, 4); memcpy(&c.v[27], &srTPt, 4); }
                push(c); vkCmdDispatch(cmd, (rw + 7) / 8, (rh + 7) / 8, 1); Barrier();
            }
            if (srV11) {  // levels 3 / 4: dilation-4 filters at 1/2 and 1/4 res, joint-bilateral upsampled and mixed with the previous level
                auto disp = [&](VkPipeline pso, DnPC& c, uint32_t w, uint32_t h) { vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pso); push(c); vkCmdDispatch(cmd, (w + 7) / 8, (h + 7) / 8, 1); Barrier(); };
                for (uint32_t k = 0; k < 2; ++k) {
                    const uint32_t cb = k ? srC4 : srC2, cw = k ? r2w : r1w, ch = k ? r2h : r1h;
                    DnPC c = {}; memcpy(c.v, p.v, 6 * sizeof(uint32_t));
                    c.v[11] = srAF; c.v[17] = srLv + 2 * AR; c.v[16] = srC2; c.v[12] = k ? r1w : rw; c.v[13] = k ? r1h : rh; c.v[18] = cw; c.v[19] = ch; c.v[10] = cb; c.v[25] = k; c.v[27] = srTrim ? 4 : 0;
                    disp(psoDnAfDown, c, cw, ch);
                    c.v[16] = cb; disp(psoDnAfLevelC, c, cw, ch);
                    c.v[16] = cb; c.v[12] = cw; c.v[13] = ch; c.v[26] = k ? 4 : 2; c.v[25] = 3 + k; c.v[17] = srLv + (2 + k) * AR; c.v[10] = srLv + (3 + k) * AR;
                    disp(psoDnAfUp, c, rw, rh);
                }
                if (g_cta > 0.0f && g_cta < 1.0f) {  // temporal accumulation of levels 3 / 4 along the motion vectors (see DnCoarseTA)
                    DnPC c = {}; memcpy(c.v, p.v, 7 * sizeof(uint32_t));
                    c.v[7] = srXR; c.v[16] = srLv; c.v[17] = srCH[srCHp]; c.v[10] = srCH[srCHp ^ 1]; memcpy(&c.v[25], &g_cta, 4);
                    if (!srCHv) c.v[6] = 1;
                    disp(psoDnCoarseTA, c, rw, rh); srCHp ^= 1; srCHv = true;
                } else srCHv = false;
            }
            TS("tf sr affinity filter (5 levels)");
        }
        p.v[7] = dnOffX; p.v[27] = g_dnFix; p.v[11] = srAfk ? srLv : 0; p.v[16] = srAfk ? srAF : 0; p.v[26] = 1 | ((g_srob == 1 || g_srob == 3) ? 32u : 0u) | ((g_srob == 2 || g_srob == 4) ? 64u : 0u) | (g_srob >= 3 ? 128u : 0u) | (g_drop << 8) | ((uint32_t)(g_dHist & 3) << 20) | (srV60 ? 8388608u : 0u);
        memcpy(&p.v[20], &g_hBias, 4); memcpy(&p.v[21], &g_cBias, 4); p.v[22] = g_neut;
        if (srV11) { memcpy(&p.v[13], &g_cGate, 4); memcpy(&p.v[23], &g_cGateH, 4); } else { p.v[13] = 0; p.v[23] = 0; }  // coarse levels 3 / 4 exist only in v11+ models
        if (srV11 && g_cAge > 0.0f) {  // history-age ping-pong for the coarse clamp / gate (DnFinalSR10 --cage)
            p.v[14] = srCS[srCSp]; p.v[15] = srCS[srCSp ^ 1]; memcpy(&p.v[18], &g_cAge, 4); memcpy(&p.v[19], &g_cStale, 4); memcpy(&p.v[24], &g_cSpec, 4); p.v[12] = srCSv ? 0 : 1;
            srCSp ^= 1; srCSv = true;
        } else { srCSv = false; p.v[15] = 0; }
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, srAA ? psoDnFinalSR10 : psoDnFinalSR); push(p); vkCmdDispatch(cmd, (W + 7) / 8, (H + 7) / 8, 1);
    }

    // ------------------------------------------------------------ NGX
    static void NVSDK_CONV NgxLog(const char* msg, NVSDK_NGX_Logging_Level, NVSDK_NGX_Feature) { printf("[NGX] %s", msg); }

    void InitNGX(const std::string& dir) {
        std::wstring wdir(dir.begin(), dir.end());
        const wchar_t* paths[] = { wdir.c_str() };
        NVSDK_NGX_FeatureCommonInfo info = {};
        info.PathListInfo.Path = paths; info.PathListInfo.Length = 1;
        info.LoggingInfo.LoggingCallback = NgxLog; info.LoggingInfo.MinimumLoggingLevel = NVSDK_NGX_LOGGING_LEVEL_ON; info.LoggingInfo.DisableOtherLoggingSinks = false;
        CheckNgx(NVSDK_NGX_VULKAN_Init_with_ProjectID("b8e1c7a2-4d3f-4a6b-9c5e-1f2a3b4c5d6e", NVSDK_NGX_ENGINE_TYPE_CUSTOM, "1.0", wdir.c_str(), inst, pd, dev, vkGetInstanceProcAddr, vkGetDeviceProcAddr, &info), "NVSDK_NGX_VULKAN_Init");
        CheckNgx(NVSDK_NGX_VULKAN_GetCapabilityParameters(&ngxCaps), "GetCapabilityParameters");
        int avail = 0, needDrv = 0;
        NVSDK_NGX_Parameter_GetI(ngxCaps, NVSDK_NGX_Parameter_SuperSamplingDenoising_Available, &avail);
        NVSDK_NGX_Parameter_GetI(ngxCaps, NVSDK_NGX_Parameter_SuperSamplingDenoising_NeedsUpdatedDriver, &needDrv);
        printf("DLSS Ray Reconstruction available: %d, needs updated driver: %d\n", avail, needDrv);
        if (!avail) throw std::runtime_error("DLSS Ray Reconstruction is not available on this system");
        ngxReady = true;
    }
    void ReleaseDlss() {
        if (dlssd) { Flush(); NVSDK_NGX_VULKAN_ReleaseFeature(dlssd); dlssd = nullptr; }
        if (ngxParams) { NVSDK_NGX_VULKAN_DestroyParameters(ngxParams); ngxParams = nullptr; }
    }
    static NVSDK_NGX_PerfQuality_Value Perf(int m) {
        switch (m) { case 0: return NVSDK_NGX_PerfQuality_Value_DLAA; case 1: return NVSDK_NGX_PerfQuality_Value_MaxQuality; case 2: return NVSDK_NGX_PerfQuality_Value_Balanced;
        case 3: return NVSDK_NGX_PerfQuality_Value_MaxPerf; default: return NVSDK_NGX_PerfQuality_Value_UltraPerformance; }
    }
    static const char* ModeName(int m) {
        static const char* n[] = { "DLAA", "Quality", "Balanced", "Performance", "Ultra Performance" }; return m < 0 ? "Off" : n[m];
    }

    // (Re)creates all render-resolution resources and the DLSS-RR feature for the current mode.
    void Configure() {
        ReleaseDlss();
        Flush();
        for (Tex* t : { &color, &diffuse, &specular, &normRgh, &depth, &motion, &expZ, &dlssOut, &ldr, &svPrevDepth, &svPrevNrm, &svHistI[0], &svHistI[1], &svHistM[0], &svHistM[1], &svTmp[0], &svTmp[1], &svOut, &svEasu, &svTaa[0], &svTaa[1] }) FreeTex(*t);
        noDn = mode >= 0 && g_denoiser == 2;
        useSvgf = mode >= 0 && g_denoiser == 4;
        useCustom = mode >= 0 && !noDn && !useSvgf && (g_denoiser == 0 || g_denoiser == 3 || g_denoiser == 5 || !ngxReady);
        useTfSR = useCustom && g_denoiser == 5 && dnSROk;
        useTf = useCustom && ((g_denoiser == 3 && dnTfOk) || useTfSR);
        if (useCustom && !useTf && !dnWeightsOk && ngxReady && !g_skipDn && mode >= 0) { printf("denoiser.bin not found - using DLSS instead.\n"); useCustom = false; }
        if (mode < 0) { renderW = g_dispW; renderH = g_dispH; }
        else if (useCustom || noDn || useSvgf) {
            static const float s[] = { 1.0f, 1.5f, 1.72f, 2.0f, 3.0f };
            float sc = g_scaleOverride > 0 ? g_scaleOverride : s[mode];
            renderW = std::max(1u, (uint32_t)(g_dispW / sc + 0.5f)); renderH = std::max(1u, (uint32_t)(g_dispH / sc + 0.5f));
        }
        else {
            unsigned ow = 0, oh = 0, maxw, maxh, minw, minh; float sharp;
            NVSDK_NGX_Result r = NGX_DLSSD_GET_OPTIMAL_SETTINGS(ngxCaps, g_dispW, g_dispH, Perf(mode), &ow, &oh, &maxw, &maxh, &minw, &minh, &sharp);
            if (NVSDK_NGX_FAILED(r) || !ow || !oh) {
                static const float s[] = { 1.0f, 0.667f, 0.58f, 0.5f, 0.333f };
                ow = (unsigned)(g_dispW * s[mode]); oh = (unsigned)(g_dispH * s[mode]);
            }
            renderW = ow; renderH = oh;
        }
        printf("Mode: %s, denoiser %s, render %ux%u -> display %ux%u\n", ModeName(mode), (mode < 0 || noDn) ? "none (bilinear)" : (useSvgf && g_svTaa) ? "SVGF + FSR1 + TAA" : useSvgf ? "SVGF + FSR1" : useTfSR ? "transformer-SR (native learned upscaling)" : useTf ? "transformer" : useCustom ? "custom" : "DLSS-RR", renderW, renderH, g_dispW, g_dispH);

        color = MakeTex(renderW, renderH, VK_FORMAT_R16G16B16A16_SFLOAT);
        diffuse = MakeTex(renderW, renderH, VK_FORMAT_R8G8B8A8_UNORM);
        specular = MakeTex(renderW, renderH, VK_FORMAT_R8G8B8A8_UNORM);
        normRgh = MakeTex(renderW, renderH, VK_FORMAT_R16G16B16A16_SFLOAT);
        depth = MakeTex(renderW, renderH, VK_FORMAT_R32_SFLOAT);
        motion = MakeTex(renderW, renderH, VK_FORMAT_R16G16_SFLOAT);
        expZ = MakeTex(renderW, renderH, VK_FORMAT_R32_SFLOAT);
        dlssOut = MakeTex(g_dispW, g_dispH, VK_FORMAT_R16G16B16A16_SFLOAT);
        ldr = MakeTex(g_dispW, g_dispH, VK_FORMAT_R8G8B8A8_UNORM);
        {   // SVGF resources are tiny at 1x1 when the mode is inactive (the descriptor set still needs valid views)
            uint32_t sw = useSvgf ? renderW : 1, sh = useSvgf ? renderH : 1;
            svPrevDepth = MakeTex(sw, sh, VK_FORMAT_R32_SFLOAT); svPrevNrm = MakeTex(sw, sh, VK_FORMAT_R16G16B16A16_SFLOAT);
            for (int i = 0; i < 2; ++i) { svHistI[i] = MakeTex(sw, sh, VK_FORMAT_R16G16B16A16_SFLOAT); svHistM[i] = MakeTex(sw, sh, VK_FORMAT_R32G32B32A32_SFLOAT); svTmp[i] = MakeTex(sw, sh, VK_FORMAT_R16G16B16A16_SFLOAT); }
            svOut = MakeTex(sw, sh, VK_FORMAT_R16G16B16A16_SFLOAT); svEasu = MakeTex(useSvgf ? g_dispW : 1, useSvgf ? g_dispH : 1, VK_FORMAT_R16G16B16A16_SFLOAT);
            for (int i = 0; i < 2; ++i) svTaa[i] = MakeTex(useSvgf ? g_dispW : 1, useSvgf ? g_dispH : 1, VK_FORMAT_R16G16B16A16_SFLOAT);
        }
        LayoutDenoiser();
        WriteDescriptors();

        if (mode >= 0 && !useCustom && !noDn && !useSvgf) {
            CheckNgx(NVSDK_NGX_VULKAN_AllocateParameters(&ngxParams), "AllocateParameters");
            NVSDK_NGX_DLSSD_Create_Params cp = {};
            cp.InDenoiseMode = NVSDK_NGX_DLSS_Denoise_Mode_DLUnified;
            cp.InRoughnessMode = NVSDK_NGX_DLSS_Roughness_Mode_Packed;
            cp.InUseHWDepth = NVSDK_NGX_DLSS_Depth_Type_Linear;
            cp.InWidth = renderW; cp.InHeight = renderH; cp.InTargetWidth = g_dispW; cp.InTargetHeight = g_dispH;
            cp.InPerfQualityValue = Perf(mode);
            cp.InFeatureCreateFlags = NVSDK_NGX_DLSS_Feature_Flags_IsHDR | NVSDK_NGX_DLSS_Feature_Flags_MVLowRes;
            // Transformer (DLSS 4) ray reconstruction model.
            for (const char* key : { NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_DLAA, NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_Quality,
                NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_Balanced, NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_Performance,
                NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_UltraPerformance })
                NVSDK_NGX_Parameter_SetUI(ngxParams, key, NVSDK_NGX_RayReconstruction_Hint_Render_Preset_D);
            BeginCmd();
            NVSDK_NGX_Result r = NGX_VULKAN_CREATE_DLSSD_EXT1(dev, cmd, 1, 1, &dlssd, ngxParams, &cp);
            EndCmd();
            CheckNgx(r, "Create DLSS-RR feature");
        }
        resetHistory = true; havePrev = false;
        UpdateReadback();
    }

    void UpdateReadback() {
        FreeBuf(readback); readback = MakeBuffer((VkDeviceSize)g_dispW * g_dispH * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true);
        if (captureAux) {
            for (RB* r : { &rbDif, &rbNrm, &rbDepth, &rbMv, &rbCol, &rbSpec, &rbExpZ, &rbDn }) FreeBuf(r->buf);
            rbDn = MakeRB(g_dispW, g_dispH, 8);
            rbDif = MakeRB(renderW, renderH, 4); rbNrm = MakeRB(renderW, renderH, 8);
            rbDepth = MakeRB(renderW, renderH, 4); rbMv = MakeRB(renderW, renderH, 4);
            rbCol = MakeRB(renderW, renderH, 8); rbSpec = MakeRB(renderW, renderH, 4); rbExpZ = MakeRB(renderW, renderH, 4);
        }
    }
    RB MakeRB(UINT w, UINT h, UINT bpp) {
        RB r; r.w = w; r.h = h; r.bpp = bpp; r.pitch = w * bpp;
        r.buf = MakeBuffer((VkDeviceSize)r.pitch * h, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true); return r;
    }
    void CopyToRB(RB& r, Tex& t) {
        VkBufferImageCopy c = {}; c.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 }; c.imageExtent = { r.w, r.h, 1 };
        vkCmdCopyImageToBuffer(cmd, t.img, VK_IMAGE_LAYOUT_GENERAL, r.buf.b, 1, &c);
    }
    static std::vector<uint8_t> ReadRB(const RB& r) {
        std::vector<uint8_t> o((size_t)r.w * r.h * r.bpp); const uint8_t* d = (const uint8_t*)r.buf.map;
        for (UINT y = 0; y < r.h; ++y) memcpy(&o[(size_t)y * r.w * r.bpp], d + (size_t)y * r.pitch, (size_t)r.w * r.bpp);
        return o;
    }

    static float Halton(uint32_t i, uint32_t b) { float f = 1, r = 0; while (i > 0) { f /= b; r += f * (i % b); i /= b; } return r; }

    void Update(float dt) {
        if (anim.on && !animPaused) animT += dt;
        float speed = (g_keys[VK_SHIFT] ? 4.0f : 1.5f) * dt * moveScale;
        yaw += g_dYaw; pitch = std::clamp(pitch + g_dPitch, -1.5f, 1.5f); g_dYaw = g_dPitch = 0;
        XMFLOAT3 fwd = { sinf(yaw) * cosf(pitch), sinf(pitch), -cosf(yaw) * cosf(pitch) };
        XMVECTOR f = XMLoadFloat3(&fwd), up = XMVectorSet(0, 1, 0, 0), r = XMVector3Normalize(XMVector3Cross(f, up));
        XMVECTOR p = XMLoadFloat3(&camPos);
        if (autoCam && scene.cornell) {
            autoT += dt;
            yaw = sinf(autoT * 0.5f) * 0.35f; pitch = -0.05f;
            camPos = { sinf(autoT * 0.7f) * 0.9f, 1.5f, 2.4f };
        } else {
            if (g_keys['W']) p += f * speed; if (g_keys['S']) p -= f * speed;
            if (g_keys['D']) p += r * speed; if (g_keys['A']) p -= r * speed;
            if (g_keys['E']) p += up * speed; if (g_keys['Q']) p -= up * speed;
            XMStoreFloat3(&camPos, p);
        }
        if (scene.cornell) { camPos.x = std::clamp(camPos.x, -kRoomX + 0.3f, kRoomX - 0.3f); camPos.y = std::clamp(camPos.y, 0.3f, kRoomH - 0.3f); camPos.z = std::clamp(camPos.z, -kRoomZ + 0.3f, kRoomZ - 0.3f); }
    }

    void HandleKeys() {
        bool reconf = false;
        for (int k : g_pressed) {
            if (k == VK_ESCAPE) g_quit = true;
            else if (k == '0') { mode = -1; reconf = true; }
            else if (k >= '1' && k <= '5') { mode = k - '1'; reconf = true; }
            else if (k == 'T') {
                // cycle conv -> transformer -> transformer-SR -> DLSS -> SVGF+FSR1 -> none (bilinear upscale), skipping unavailable ones
                static const int order[6] = { 0, 3, 5, 1, 4, 2 };
                int cur = 0; for (int i = 0; i < 6; ++i) if (order[i] == g_denoiser) cur = i;
                for (int i = 1; i <= 6; ++i) { int n = order[(cur + i) % 6]; if ((n == 0 && dnWeightsOk) || (n == 3 && dnTfOk) || (n == 5 && dnSROk) || (n == 1 && ngxReady) || n == 2 || n == 4) { g_denoiser = n; break; } }
                reconf = true; if (mode < 0) mode = 1;
            }
            else if (k == 'G') { g_dnFix = (g_dnFix + 1) & 3; printf("learned-denoiser history fix: 4-tap %s, fast clip %s\n", g_dnFix & 1 ? "on" : "off", g_dnFix & 2 ? "on" : "off"); }
            else if (k == 'C') {  // A/B the motion-flicker fix: coarse-level (3 / 4) clamp + gate of the v30 transformer-SR denoiser
                static float sv[3] = { 20.001f, 0.10f, 16.0f };
                if (g_cGate != 0.0f) { sv[0] = g_cGate; sv[1] = g_cGateH; sv[2] = g_cAge; g_cGate = g_cGateH = 0.0f; }
                else { g_cGate = sv[0]; g_cGateH = sv[1]; g_cAge = sv[2]; }
                printf("coarse-level stabilizer (motion flicker fix): %s\n", g_cGate != 0.0f ? "on" : "off");
            }
            else if (k == 'R') {  // cycle the glossy-surface release of the coarse stabilizer (anti-smear): partial 0.5 -> full -> off
                g_cSpec = g_cSpec == 0.0f ? 4.5f : (g_cSpec == 4.5f ? 4.0f : 0.0f);
                printf("glossy anti-smear release of the stabilizer: %s\n", g_cSpec == 0.0f ? "off" : (g_cSpec == 4.5f ? "partial (0.5)" : "full"));
            }
            else if (k == 'Y') { g_svTaa = !g_svTaa; resetHistory = true; printf("SVGF + FSR1 temporal anti-aliasing: %s\n", g_svTaa ? "on" : "off"); }
            else if (k == 'P') autoCam = !autoCam;
            else if (k == 'M') { animPaused = !animPaused; printf("animation %s\n", animPaused ? "paused" : "running"); }
            else if (k == 'N') {  // new random animation set around the current view
                g_animSeed = g_animSeed < 0 ? 1 : g_animSeed + 1;
                if (scene.cornell && bvh.nodes.empty()) { bvh.Build(scene); placer.Init(scene, bvh); }  // no animation yet: scene is static-only
                const float bf = placer.hasAuth ? std::max(0.2f, placer.authBack) : 0.2f;
                AnimSet a;
                for (int t = 0; t < 32; ++t, ++g_animSeed) {  // skip seeds that place no objects
                    a = GenAnim(scene, stat, bvh, placer, { { camPos.x, camPos.y, camPos.z, yaw, pitch } }, 1 / 60.f, (uint32_t)g_animSeed, 12.f, bf);
                    if (!a.objs.empty()) break;
                }
                printf("Animation seed %lld: %zu objects, %zu material anims:%s\n", g_animSeed, a.objs.size(), a.mats.size(), a.desc.c_str());
                animT = animLastT = 0; ApplyAnim(std::move(a));
            }
            else if (k == VK_OEM_PLUS || k == VK_ADD) exposure *= 1.25f;
            else if (k == VK_OEM_MINUS || k == VK_SUBTRACT) exposure /= 1.25f;
            else if (k == 'B') bounces = (bounces % 6) + 1;
            else if (k == VK_F12) shotRequested = true;
        }
        g_pressed.clear();
        if (reconf) Configure();
    }
    bool shotRequested = false;
    std::string shotPath;

    void SaveShot(const std::string& path) {
        UINT pitch = g_dispW * 4; const uint8_t* d = (const uint8_t*)readback.map;
        std::vector<uint8_t> bgra((size_t)g_dispW * g_dispH * 4);
        for (UINT y = 0; y < g_dispH; ++y) for (UINT x = 0; x < g_dispW; ++x) {
            const uint8_t* s = d + (size_t)y * pitch + x * 4; uint8_t* o = &bgra[((size_t)(g_dispH - 1 - y) * g_dispW + x) * 4];
            o[0] = s[2]; o[1] = s[1]; o[2] = s[0]; o[3] = 255;
        }
        BITMAPFILEHEADER fh = { 0x4D42, (DWORD)(54 + bgra.size()), 0, 0, 54 };
        BITMAPINFOHEADER ih = { sizeof(ih), (LONG)g_dispW, (LONG)g_dispH, 1, 32, BI_RGB, (DWORD)bgra.size(), 0, 0, 0, 0 };
        FILE* f = nullptr; fopen_s(&f, path.c_str(), "wb"); fwrite(&fh, sizeof(fh), 1, f); fwrite(&ih, sizeof(ih), 1, f); fwrite(bgra.data(), 1, bgra.size(), f); fclose(f);
        printf("Saved screenshot: %s\n", path.c_str());
    }

    void Render(bool wantReadback) {
        XMFLOAT3 fwd = { sinf(yaw) * cosf(pitch), sinf(pitch), -cosf(yaw) * cosf(pitch) };
        XMVECTOR f = XMLoadFloat3(&fwd), up = XMVectorSet(0, 1, 0, 0), r = XMVector3Normalize(XMVector3Cross(f, up)), u = XMVector3Cross(r, f);
        float aspect = (float)g_dispW / g_dispH, fovY = XMConvertToRadians(g_fovY);
        XMMATRIX view = XMMatrixLookToRH(XMLoadFloat3(&camPos), f, up), proj = XMMatrixPerspectiveFovRH(fovY, aspect, 0.05f, 100.0f);
        XMFLOAT4X4 vp, viewM, projM; XMStoreFloat4x4(&vp, view * proj); XMStoreFloat4x4(&viewM, view); XMStoreFloat4x4(&projM, proj);

        { auto now = std::chrono::steady_clock::now(); if (havePrevT) frameMs = std::clamp(std::chrono::duration<float, std::milli>(now - lastRenderT).count(), 0.5f, 100.f); lastRenderT = now; havePrevT = true; }
        float jx = 0, jy = 0;
        if (mode >= 0 && !noDn && (!useSvgf || g_svTaa)) {  // plain SVGF + FSR1 is a spatial upscaler: jitter only when its TAA is on
            float scale = (float)g_dispW / renderW;             uint32_t phases = g_jitterPhases ? g_jitterPhases : (uint32_t)(8 * ceilf(scale * scale));
            uint32_t idx = frameIdx % phases + 1; jx = Halton(idx, 2) - 0.5f; jy = Halton(idx, 3) - 0.5f;
        }
        if (g_ovJit) { jx = g_ovJx; jy = g_ovJy; }

        Params P = {};
        P.viewProj = vp; P.prevViewProj = havePrev ? prevVP : vp;
        P.camPos = camPos; P.tanHalfFov = tanf(fovY * 0.5f); XMStoreFloat3(&P.camRight, r); P.aspect = aspect; XMStoreFloat3(&P.camUp, u); P.frame = frameIdx; P.camFwd = fwd; P.exposure = exposure;
        // The tonemap may read the denoiser output only on frames that actually ran the denoiser. A raw dump (g_skipDn, the 1-spp pass of
        // the dump loop and the shot/test helpers) leaves `dlssOut` untouched, so presenting it showed uninitialized memory as large
        // saturated colour blocks. Those frames tonemap the raw render-resolution colour instead (bilinear upscale).
        P.jitter[0] = jx; P.jitter[1] = jy; P.renderW = renderW; P.renderH = renderH; P.dispW = g_dispW; P.dispH = g_dispH; P.maxBounces = bounces; P.tonemapSrc = (mode >= 0 && !noDn && !g_skipDn) ? 1 : 0;
        P.spp = g_spp; P.ditherOn = g_dither ? 1 : 0; P.clampMax = (useTfSR && !g_skipDn) ? std::min(g_clampMax, g_tfsrClamp) : g_clampMax; P.nOpaque = scene.nOpaque;
        P.numLights = (uint32_t)scene.lights.size(); P.envOn = scene.env.w ? 1 : 0; P.envW = scene.env.w; P.envH = scene.env.h;
        P.envCos = cosf(XMConvertToRadians(g_envRot + AnimEnvRot(anim, animT))); P.envSin = sinf(XMConvertToRadians(g_envRot + AnimEnvRot(anim, animT))); P.envScale = scene.envScale * AnimEnvScale(anim, animT); P.preExposure = preExp;
        P.pEnv = !P.envOn ? 0.0f : P.numLights ? 0.5f : 1.0f;
        P.pixelSpread = 2 * P.tanHalfFov / renderH; P.texBias = log2f((float)renderW / g_dispW); P.skyFallback = scene.cornell ? 1 : 0; P.maskOn = (uint32_t)g_maskOn;
        P.nDynStart = anim.nDynT ? (uint32_t)stat.tm : 0xFFFFFFFFu; P.dynV0 = (uint32_t)stat.v; P.padM = (g_mirrorPsr ? 1u : 0u) | (g_psrPlanar ? 2u : 0u) | (g_inDump ? 4u : 0u) | (g_guideAbl << 3);
        memcpy(cb.map, &P, sizeof(P));
        dbg.vp = vp; dbg.prevVp = P.prevViewProj; dbg.cam = camPos; dbg.fwd = fwd; XMStoreFloat3(&dbg.right, r); XMStoreFloat3(&dbg.up, u);
        dbg.prevCam = havePrev ? prevCamPos : camPos; dbg.prevFwd = havePrev ? prevCamFwd : fwd; dbg.jx = jx; dbg.jy = jy; dbg.tanH = P.tanHalfFov; dbg.aspect = aspect;
        {   // camera rotation of this frame in display pixels (and of the previous frame), for the denoiser's motion-history input
            const float cd = havePrev ? std::clamp(fwd.x * prevCamFwd.x + fwd.y * prevCamFwd.y + fwd.z * prevCamFwd.z, -1.0f, 1.0f) : 1.0f;
            prevCamMotPx = camMotPx; camMotPx = acosf(cd) * g_dispH / (2 * P.tanHalfFov);
            mvFloor = g_mvDecay > 0 ? g_mvDecay * std::max(std::min(prevCamMotPx / 8.0f, 1.0f), mvFloor) : 0.0f;
        }
        prevCamPos = camPos; prevCamFwd = fwd;

        uint32_t imgIdx = 0; bool canPresent = false;
        // reference batches are not presented (list-mode batches hold packed per-replica slots, not an image); the dump loop shows the
        // running per-pixel mean with ShowRefPreview instead
        if (swap && !g_noPresent && !g_hidden) { VkResult ar = vkAcquireNextImageKHR(dev, swap, UINT64_MAX, acquireSem, VK_NULL_HANDLE, &imgIdx); canPresent = ar == VK_SUCCESS || ar == VK_SUBOPTIMAL_KHR; }

        BeginCmd();
        if (tsPool) { vkCmdResetQueryPool(cmd, tsPool, 0, kTs); tsN = 0; TS("start"); }
        RecordAnim(animT, havePrev ? animLastT : animT); TS("animation");
        // NGX records its own pipelines/descriptors into the command buffer, so everything is rebound after the evaluation.
        auto bindAll = [&](VkPipeline pso) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pso); vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &dset, 0, nullptr);
        };
        bindAll(psoPT);
        vkCmdDispatch(cmd, (renderW + 7) / 8, (renderH + 7) / 8, 1);
        Barrier(); TS("path trace");

        if (mode >= 0 && useCustom && !g_skipDn) {
            RunDenoiser(jx, jy); resetHistory = false; Barrier(); TS("dn final blend");
        }
        else if (mode >= 0 && useSvgf) {
            RunSvgf(jx, jy); resetHistory = false;
        }
        else if (mode >= 0 && !useCustom && !noDn) {
            auto res =  [&](Tex& t, bool rw) { return NVSDK_NGX_Create_ImageView_Resource_VK(t.view, t.img, { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 }, t.fmt, t.w, t.h, rw); };
            NVSDK_NGX_Resource_VK rColor = res(color, false), rDif = res(diffuse, false), rSpec = res(specular, false), rNrm = res(normRgh, false), rDepth = res(depth, false), rMv = res(motion, false), rOut = res(dlssOut, true);
            NVSDK_NGX_VK_DLSSD_Eval_Params e = {};
            e.pInColor = &rColor; e.pInDiffuseAlbedo = &rDif; e.pInSpecularAlbedo = &rSpec;
            e.pInNormals = &rNrm; e.pInRoughness = nullptr; e.pInDepth = &rDepth; e.pInMotionVectors = &rMv; e.pInOutput = &rOut;
            e.InJitterOffsetX = g_jsx * jx; e.InJitterOffsetY = g_jsy * jy; e.InRenderSubrectDimensions = { renderW, renderH };
            e.InReset = resetHistory ? 1 : 0; e.InMVScaleX = 1.0f; e.InMVScaleY = 1.0f;
            e.pInWorldToViewMatrix = &viewM.m[0][0]; e.pInViewToClipMatrix = &projM.m[0][0];
            e.InPreExposure = 1.0f; e.InExposureScale = 1.0f; e.InFrameTimeDeltaInMsec = g_forceFrameMs > 0 ? g_forceFrameMs : frameMs;
            CheckNgx(NGX_VULKAN_EVALUATE_DLSSD_EXT(cmd, dlssd, ngxParams, &e), "Evaluate DLSS-RR");
            resetHistory = false;
            Barrier(); TS("dlss-rr evaluate");
        }

        bindAll(psoTonemap);
        vkCmdDispatch(cmd, (g_dispW + 7) / 8, (g_dispH + 7) / 8, 1);
        Barrier(); TS("tonemap (+bilinear upscale)");

        if (canPresent) {
            VkImage bb = swapImgs[imgIdx];
            ImageBarrier(bb, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
            VkImageBlit bl = {}; bl.srcSubresource = bl.dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
            bl.srcOffsets[1] = { (int32_t)std::min(g_dispW, swapExt.width), (int32_t)std::min(g_dispH, swapExt.height), 1 }; bl.dstOffsets[1] = bl.srcOffsets[1];
            vkCmdBlitImage(cmd, ldr.img, VK_IMAGE_LAYOUT_GENERAL, bb, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bl, VK_FILTER_NEAREST);
            ImageBarrier(bb, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);
        }
        if (wantReadback) {
            VkBufferImageCopy c = {}; c.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 }; c.imageExtent = { g_dispW, g_dispH, 1 };
            vkCmdCopyImageToBuffer(cmd, ldr.img, VK_IMAGE_LAYOUT_GENERAL, readback.b, 1, &c);
            if (captureAux) { CopyToRB(rbDif, diffuse); CopyToRB(rbNrm, normRgh); CopyToRB(rbDepth, depth); CopyToRB(rbMv, motion); CopyToRB(rbCol, color); CopyToRB(rbSpec, specular); CopyToRB(rbExpZ, expZ); CopyToRB(rbDn, dlssOut); }
        }
        TS("blit/present copy");
        Submit(canPresent ? acquireSem : VK_NULL_HANDLE, canPresent ? renderDone[imgIdx] : VK_NULL_HANDLE);
        TsCollect();
        if (canPresent) {
            VkPresentInfoKHR pi = { VK_STRUCTURE_TYPE_PRESENT_INFO_KHR }; pi.waitSemaphoreCount = 1; pi.pWaitSemaphores = &renderDone[imgIdx]; pi.swapchainCount = 1; pi.pSwapchains = &swap; pi.pImageIndices = &imgIdx;
            vkQueuePresentKHR(queue, &pi); // out-of-date / minimized windows are not fatal
        }

        prevVP = vp; havePrev = true; frameIdx++; animLastT = animT;
        if (swap) PumpMessages();
    }

    // Presents an HDR image (display resolution, linear RGB) through the tonemap pass: uploads it into `color` (the tonemap source when
    // mode < 0) and reuses the constants of the last Render.
    Buf previewBuf;
    void ShowRefPreview(const std::vector<float>& rgb) {
        PumpMessages();
        if (!swap || mode >= 0 || g_quit || g_hidden) return;
        const size_t np = (size_t)g_dispW * g_dispH;
        if (previewBuf.size < np * 8) { FreeBuf(previewBuf); previewBuf = MakeBuffer(np * 8, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true); }
        uint16_t* d = (uint16_t*)previewBuf.map;
        for (size_t i = 0; i < np; ++i) { for (int c = 0; c < 3; ++c) d[i * 4 + c] = F2H(rgb[i * 3 + c]); d[i * 4 + 3] = 0x3c00; }
        uint32_t imgIdx = 0; VkResult ar = vkAcquireNextImageKHR(dev, swap, UINT64_MAX, acquireSem, VK_NULL_HANDLE, &imgIdx);
        if (ar != VK_SUCCESS && ar != VK_SUBOPTIMAL_KHR) return;
        BeginCmd();
        VkBufferImageCopy c = {}; c.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 }; c.imageExtent = { g_dispW, g_dispH, 1 };
        vkCmdCopyBufferToImage(cmd, previewBuf.b, color.img, VK_IMAGE_LAYOUT_GENERAL, 1, &c);
        Barrier();
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, psoTonemap); vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &dset, 0, nullptr);
        vkCmdDispatch(cmd, (g_dispW + 7) / 8, (g_dispH + 7) / 8, 1);
        Barrier();
        VkImage bb = swapImgs[imgIdx];
        ImageBarrier(bb, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        VkImageBlit bl = {}; bl.srcSubresource = bl.dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
        bl.srcOffsets[1] = { (int32_t)std::min(g_dispW, swapExt.width), (int32_t)std::min(g_dispH, swapExt.height), 1 }; bl.dstOffsets[1] = bl.srcOffsets[1];
        vkCmdBlitImage(cmd, ldr.img, VK_IMAGE_LAYOUT_GENERAL, bb, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bl, VK_FILTER_NEAREST);
        ImageBarrier(bb, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);
        Submit(acquireSem, renderDone[imgIdx]);
        VkPresentInfoKHR pi = { VK_STRUCTURE_TYPE_PRESENT_INFO_KHR }; pi.waitSemaphoreCount = 1; pi.pWaitSemaphores = &renderDone[imgIdx]; pi.swapchainCount = 1; pi.pSwapchains = &swap; pi.pImageIndices = &imgIdx;
        vkQueuePresentKHR(queue, &pi);
    }

    // ------------------------------------------------------------ automated flythrough test
    struct FrameData {
        uint32_t rw, rh, dw, dh;
        std::vector<float> depth, mv, luma; // luma: display resolution
        std::vector<uint8_t> dif, ldr;
        std::vector<float> nrm;
        Dbg cam;
    };
    static float H2F(uint16_t h) {
        uint32_t s = h >> 15, e = (h >> 10) & 31, m = h & 1023; float v;
        if (e == 0) v = ldexpf((float)m, -24); else if (e == 31) v = m ? NAN : INFINITY; else v = ldexpf((float)(m + 1024), (int)e - 25);
        return s ? -v : v;
    }
    static void SaveBmp24(const std::string& path, const std::vector<uint8_t>& rgba, UINT w, UINT h) {
        UINT stride = (w * 3 + 3) & ~3u; std::vector<uint8_t> o((size_t)stride * h, 0);
        for (UINT y = 0; y < h; ++y) for (UINT x = 0; x < w; ++x) {
            const uint8_t* s = &rgba[((size_t)y * w + x) * 4]; uint8_t* d = &o[(size_t)(h - 1 - y) * stride + x * 3]; d[0] = s[2]; d[1] = s[1]; d[2] = s[0];
        }
        BITMAPFILEHEADER fh = { 0x4D42, (DWORD)(54 + o.size()), 0, 0, 54 };
        BITMAPINFOHEADER ih = { sizeof(ih), (LONG)w, (LONG)h, 1, 24, BI_RGB, (DWORD)o.size(), 0, 0, 0, 0 };
        FILE* f = nullptr; fopen_s(&f, path.c_str(), "wb"); if (!f) return; fwrite(&fh, sizeof(fh), 1, f); fwrite(&ih, sizeof(ih), 1, f); fwrite(o.data(), 1, o.size(), f); fclose(f);
    }

    // static hold, fly-through (translation + rotation), static hold
    std::vector<Pose> testTraj;  // non-Cornell scenes: placer-generated fly-through (the analytic path below is Cornell-specific)
    void SetTestCamera(int f, int hold, int total) {
        if (!testTraj.empty()) { SetPose(testTraj[std::clamp(f - hold, 0, (int)testTraj.size() - 1)]); return; }
        if (g_liveCam) { // same Update() path as the interactive app (auto-camera) at a fixed 200 FPS time step
            const float dt = 1.0f / 200.0f; // the app runs at several hundred FPS; readbacks here would otherwise inflate wall-clock dt
            if (f == 0) { camPos = { 0.0f, 1.5f, 2.6f }; yaw = 0; pitch = -0.05f; autoT = 0; }
            autoCam = f >= hold && f < total - hold; if (autoCam) Update(std::min(dt, 0.1f));
            return;
        }
        int flyN = total - 2 * hold; float s = (f < hold ? 0.f : f >= hold + flyN ? 1.f : (f - hold) / (float)(flyN - 1)) * g_testPathScale;
        const float tp = 6.2831853f;
        camPos = { 1.6f * sinf(tp * s), 1.4f + 0.35f * sinf(2 * tp * s), 2.5f - 1.5f * s };
        yaw = 0.5f * sinf(tp * s); pitch = -0.1f + 0.1f * sinf(tp * s);
    }

    void Grab(FrameData& d) {
        d.rw = renderW; d.rh = renderH; d.dw = g_dispW; d.dh = g_dispH; d.cam = dbg;
        RB l; l.buf = readback; l.w = g_dispW; l.h = g_dispH; l.bpp = 4; l.pitch = g_dispW * 4;
        d.ldr = ReadRB(l); d.dif = ReadRB(rbDif);
        auto dp = ReadRB(rbDepth); d.depth.assign((float*)dp.data(), (float*)dp.data() + (size_t)d.rw * d.rh);
        auto mv = ReadRB(rbMv); const uint16_t* m16 = (const uint16_t*)mv.data(); d.mv.resize((size_t)d.rw * d.rh * 2);
        for (size_t i = 0; i < d.mv.size(); ++i) d.mv[i] = H2F(m16[i]);
        auto nm = ReadRB(rbNrm); const uint16_t* n16 = (const uint16_t*)nm.data(); d.nrm.resize((size_t)d.rw * d.rh * 4);
        for (size_t i = 0; i < d.nrm.size(); ++i) d.nrm[i] = H2F(n16[i]);
        d.luma.resize((size_t)d.dw * d.dh);
        for (size_t i = 0; i < d.luma.size(); ++i) d.luma[i] = (0.2126f * d.ldr[i * 4] + 0.7152f * d.ldr[i * 4 + 1] + 0.0722f * d.ldr[i * 4 + 2]) / 255.f;
    }

    static XMFLOAT2 Project(const XMFLOAT4X4& vp, XMVECTOR P, float w, float h) {
        XMFLOAT4 c; XMStoreFloat4(&c, XMVector4Transform(XMVectorSetW(P, 1.f), XMLoadFloat4x4(&vp)));
        return { (c.x / c.w * 0.5f + 0.5f) * w, (0.5f - c.y / c.w * 0.5f) * h };
    }
    // world position of render pixel (x,y) reconstructed from its linear depth and the jittered primary ray
    static XMVECTOR Unproject(const FrameData& d, int x, int y) {
        const Dbg& c = d.cam; float nx = (x + 0.5f + c.jx) / d.rw * 2 - 1, ny = 1 - (y + 0.5f + c.jy) / d.rh * 2;
        XMVECTOR dir = XMLoadFloat3(&c.fwd) + XMLoadFloat3(&c.right) * (nx * c.tanH * c.aspect) + XMLoadFloat3(&c.up) * (ny * c.tanH);
        return XMLoadFloat3(&c.cam) + dir * d.depth[(size_t)y * d.rw + x];
    }
    static float Pct(std::vector<float>& v, float p) { if (v.empty()) return 0; size_t k = (size_t)(p * (v.size() - 1)); std::nth_element(v.begin(), v.begin() + k, v.end()); return v[k]; }
    // --seq-aux: uint32 rw, rh, then float planes [rw*rh]: depth, mv.x, mv.y (render px, history at centre + mv), expected previous-frame linear depth
    void WriteRaw(FILE* f, FILE* fd) {
        float j[2] = { dbg.jx, dbg.jy }; fwrite(j, 4, 2, f);
        for (RB* r : { &rbCol, &rbDif, &rbSpec, &rbNrm, &rbDepth, &rbMv, &rbExpZ }) { auto d = ReadRB(*r); fwrite(d.data(), 1, d.size(), f); }
        if (fd) { auto d = ReadRB(rbDn); fwrite(d.data(), 1, d.size(), fd); }
    }
    void SaveAux(const std::string& path) {
        FrameData d; Grab(d); const size_t N = (size_t)d.rw * d.rh; std::vector<float> o(4 * N);
        for (uint32_t y = 0; y < d.rh; ++y) for (uint32_t x = 0; x < d.rw; ++x) {
            const size_t i = (size_t)y * d.rw + x; o[i] = d.depth[i]; o[N + i] = d.mv[2 * i]; o[2 * N + i] = d.mv[2 * i + 1];
            o[3 * N + i] = d.depth[i] > 1e4f ? 1e9f : XMVectorGetX(XMVector3Dot(Unproject(d, x, y) - XMLoadFloat3(&d.cam.prevCam), XMLoadFloat3(&d.cam.prevFwd)));
        }
        FILE* f = nullptr; fopen_s(&f, path.c_str(), "wb"); if (!f) return;
        fwrite(&d.rw, 4, 1, f); fwrite(&d.rh, 4, 1, f); fwrite(o.data(), 4, o.size(), f); fclose(f);
    }

    int RunTest(int total, int hold, const std::string& outDir, bool saveFrames) {
        CreateDirectoryA(outDir.c_str(), nullptr);
        FILE* csv = nullptr; fopen_s(&csv, (outDir + "\\report.csv").c_str(), "w");
        fprintf(csv, "frame,mv_geom_mean,mv_geom_p99,mv_mean_px,warp_err,zero_err,neg_err,mc_luma_err,nomc_luma_err,luma_diff,mean_luma\n");
        FrameData prev, cur; int failures = 0; auto fail = [&](const char* fmt, auto... a) { char b[256]; sprintf_s(b, fmt, a...); printf("  FAIL: %s\n", b); ++failures; };
        std::vector<float> ratioZero, ratioNeg, mcOverNo, staticDiff, lumaJump, lumaHist, geomMean, geomP99; std::vector<float> ratioZeroBig, ratioNegBig; const bool isCornell = g_sceneArg == "cornell";
        if (!scene.cornell && !g_liveCam) { int cls; bool orb = false; testTraj = GenTrajScene(placer, 4242, 0, std::max(2, total - 2 * hold), false, -1, cls, orb); }
        if (anim.on && !g_liveCam) {  // place the animated objects along the test path
            std::vector<Pose> poses; for (int f = 0; f < total; ++f) { SetTestCamera(f, hold, total); poses.push_back({ camPos.x, camPos.y, camPos.z, yaw, pitch }); }
            const float bf = placer.hasAuth ? std::max(0.2f, placer.authBack) : 0.2f;
            AnimSet a = GenAnim(scene, stat, bvh, placer, poses, 1 / 60.f, anim.seed, total / 60.f, bf);
            printf("Test animation (seed %u): %zu objects (%u tris), %zu material anims:%s\n", a.seed, a.objs.size(), a.nDynT, a.mats.size(), a.desc.c_str());
            animT = animLastT = 0; ApplyAnim(std::move(a));
        }
        double flyMc = 0, flyNo = 0; int flyN = 0; std::vector<float> dynMean, dynP99; size_t dynPixTot = 0;
        for (int f = 0; f < total; ++f) {
            SetTestCamera(f, hold, total);
            if (anim.on) animT = f / 60.0f;
            Render(true);
            Grab(cur);
            if (saveFrames) { char n[64]; sprintf_s(n, "\\frame_%04d.bmp", f); SaveBmp24(outDir + n, cur.ldr, cur.dw, cur.dh); }
            const uint32_t rw = cur.rw, rh = cur.rh; const size_t N = (size_t)rw * rh;

            // T1: buffer sanity
            size_t bad = 0, badN = 0, hits = 0; double mvSum = 0;
            for (size_t i = 0; i < N; ++i) {
                float d = cur.depth[i], mx = cur.mv[2 * i], my = cur.mv[2 * i + 1];
                if (!std::isfinite(d) || d <= 0 || !std::isfinite(mx) || !std::isfinite(my) || fabsf(mx) > rw || fabsf(my) > rh) { if (!bad && getenv("PT_DIAG")) printf("  bad px %zu,%zu: depth %g mv %g %g\n", i % rw, i / rw, d, mx, my); ++bad; }
                const float* n = &cur.nrm[4 * i]; if (d < 1e4f) {
                    ++hits; float l = sqrtf(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
                    if (!std::isfinite(l) || fabsf(l - 1) > 0.03f || n[3] < 0 || n[3] > 1) ++badN;
                    mvSum += sqrtf(mx * mx + my * my);
                }
            }
            if (bad) fail("frame %d: %zu pixels with invalid depth/motion", f, bad);
            if (badN) fail("frame %d: %zu pixels with non-unit normal / roughness out of [0,1]", f, badN);
            if (isCornell && hits < N * 99 / 100) fail("frame %d: only %zu of %zu pixels hit geometry", f, hits, N);
            float mvMean = hits ? (float)(mvSum / hits) : 0;

            double lumaSum = 0; for (float l : cur.luma) lumaSum += l; float meanLuma = (float)(lumaSum / cur.luma.size());
            // previous-frame world position of every pixel's surface point: the point itself for static geometry; for animated objects
            // an independent CPU ray cast against the animated triangles at this frame's time, moved with its barycentrics to the previous time
            std::vector<XMFLOAT3> prevW(N); std::vector<uint8_t> isDyn(N); size_t dynPix = 0;
            {
                CpuBvh db; std::vector<XMFLOAT3> pp; std::vector<uint32_t> di;
                if (anim.nDynT) {
                    SceneData ds; EvalVerts(anim, animT, ds.v); di.assign(scene.i.begin() + stat.i, scene.i.end()); for (auto& x : di) x -= (uint32_t)stat.v;
                    ds.i = di; ds.tm.resize(anim.nDynT); db.Build(ds); EvalPos(anim, f > 0 ? (f - 1) / 60.0f : animT, pp);
                }
                const Dbg& c = cur.cam;
                for (uint32_t y = 0; y < rh; ++y) for (uint32_t x = 0; x < rw; ++x) {
                    size_t i = (size_t)y * rw + x; if (cur.depth[i] > 1e4f) continue;
                    XMVECTOR P = Unproject(cur, x, y); XMStoreFloat3(&prevW[i], P);
                    if (!anim.nDynT) continue;
                    float nx = (x + 0.5f + c.jx) / rw * 2 - 1, ny = 1 - (y + 0.5f + c.jy) / rh * 2; XMFLOAT3 d;
                    XMStoreFloat3(&d, XMLoadFloat3(&c.fwd) + XMLoadFloat3(&c.right) * (nx * c.tanH * c.aspect) + XMLoadFloat3(&c.up) * (ny * c.tanH));
                    float th; uint32_t tri;
                    if (!db.Ray(c.cam, d, cur.depth[i] * 1.01f + 1e-3f, th, nullptr, &tri) || fabsf(th - cur.depth[i]) > 2e-3f * cur.depth[i] + 1e-4f) continue;
                    XMVECTOR a = XMLoadFloat3(&db.tp[3 * tri]), e1 = XMLoadFloat3(&db.tp[3 * tri + 1]) - a, e2 = XMLoadFloat3(&db.tp[3 * tri + 2]) - a, q = P - a;
                    float d11 = XMVectorGetX(XMVector3Dot(e1, e1)), d12 = XMVectorGetX(XMVector3Dot(e1, e2)), d22 = XMVectorGetX(XMVector3Dot(e2, e2));
                    float q1 = XMVectorGetX(XMVector3Dot(q, e1)), q2 = XMVectorGetX(XMVector3Dot(q, e2)), den = d11 * d22 - d12 * d12; if (fabsf(den) < 1e-20f) continue;
                    float v = (d22 * q1 - d12 * q2) / den, w = (d11 * q2 - d12 * q1) / den;
                    XMVECTOR pv = XMLoadFloat3(&pp[di[3 * tri]]) * (1 - v - w) + XMLoadFloat3(&pp[di[3 * tri + 1]]) * v + XMLoadFloat3(&pp[di[3 * tri + 2]]) * w;
                    XMStoreFloat3(&prevW[i], pv); isDyn[i] = 1; ++dynPix;
                }
            }
            float geomM = 0, geomP = 0, warpE = 0, zeroE = 0, negE = 0, mcE = 0, noE = 0, lumaD = 0;
            if (f > 0) {
                // T2: motion vectors against an independent CPU reprojection of the depth-reconstructed world position
                std::vector<float> errs, dynErrs; errs.reserve(N / 2);
                double ew = 0, ez = 0, en = 0; size_t cnt = 0;
                for (uint32_t y = 0; y < rh; ++y) for (uint32_t x = 0; x < rw; ++x) {
                    size_t i = (size_t)y * rw + x; if (cur.depth[i] > 1e4f) continue;
                    XMVECTOR P = Unproject(cur, x, y), PP = XMLoadFloat3(&prevW[i]);
                    XMFLOAT2 a = Project(cur.cam.vp, P, (float)rw, (float)rh), b = Project(cur.cam.prevVp, PP, (float)rw, (float)rh);
                    float ex = b.x - a.x, ey = b.y - a.y;
                    errs.push_back(hypotf(ex - cur.mv[2 * i], ey - cur.mv[2 * i + 1]));
                    if (isDyn[i]) dynErrs.push_back(errs.back());
                    // T3: sign convention - history must be fetched at pixel_center + mv
                    float expPrevZ = XMVectorGetX(XMVector3Dot(PP - XMLoadFloat3(&cur.cam.prevCam), XMLoadFloat3(&cur.cam.prevFwd)));
                    auto cost = [&](float sx, float sy) {
                        int px = (int)floorf(sx), py = (int)floorf(sy); if (px < 0 || py < 0 || px >= (int)rw || py >= (int)rh) return -1.0;
                        size_t j = (size_t)py * rw + px; double a3 = 0; for (int c = 0; c < 3; ++c) a3 += fabs((int)cur.dif[i * 4 + c] - (int)prev.dif[j * 4 + c]) / 255.0;
                        double dz = fabs(prev.depth[j] - expPrevZ) / std::max(expPrevZ, 1e-3f);
                        return a3 / 3 + 5 * std::min(dz, 0.2);
                    };
                    float cx = x + 0.5f, cy = y + 0.5f, mx = cur.mv[2 * i], my = cur.mv[2 * i + 1];
                    double w = cost(cx + mx, cy + my), z = cost(cx, cy), n = cost(cx - mx, cy - my);
                    if (w < 0 || z < 0 || n < 0) continue;
                    ew += w; ez += z; en += n; ++cnt;
                }
                if (!errs.empty()) { double s = 0; for (float e : errs) s += e; geomM = (float)(s / errs.size()); geomP = Pct(errs, 0.99f); }
                if (cnt) { warpE = (float)(ew / cnt); zeroE = (float)(ez / cnt); negE = (float)(en / cnt); }
                if (mvMean > 3.0f && cnt) { /* below ~3 px the jitter difference between frames dominates the albedo comparison; T2 covers small motion */ ratioZero.push_back(warpE / std::max(zeroE, 1e-9f)); ratioNeg.push_back(warpE / std::max(negE, 1e-9f)); if (mvMean > 6.0f) { ratioZeroBig.push_back(ratioZero.back()); ratioNegBig.push_back(ratioNeg.back()); } }
                geomMean.push_back(geomM); geomP99.push_back(geomP);
                if (dynErrs.size() > 50) { double s = 0; for (float e : dynErrs) s += e; dynMean.push_back((float)(s / dynErrs.size())); dynP99.push_back(Pct(dynErrs, 0.99f)); dynPixTot += dynErrs.size(); }

                // T4/T5: temporal stability of the DLSS output, plain and motion-compensated
                double dsum = 0, msum = 0, nsum = 0; size_t mc = 0;
                const float sc = (float)cur.dw / rw;
                for (uint32_t y = 0; y < cur.dh; ++y) for (uint32_t x = 0; x < cur.dw; ++x) {
                    size_t i = (size_t)y * cur.dw + x; float c = cur.luma[i], p = prev.luma[i];
                    dsum += fabsf(c - p);
                    uint32_t rx = std::min((uint32_t)((x + 0.5f) / sc), rw - 1), ry = std::min((uint32_t)((y + 0.5f) / sc), rh - 1); size_t ri = (size_t)ry * rw + rx;
                    if (cur.depth[ri] > 1e4f) continue;
                    float fx = x + cur.mv[2 * ri] * sc, fy = y + cur.mv[2 * ri + 1] * sc; // pixel-center-relative: (x+.5 + mv*sc) - .5
                    int x0 = (int)floorf(fx), y0 = (int)floorf(fy); if (x0 < 1 || y0 < 1 || x0 >= (int)cur.dw - 2 || y0 >= (int)cur.dh - 2) continue;
                    // reject disocclusions by depth consistency
                    XMVECTOR P = XMLoadFloat3(&prevW[ri]);
                    float expPrevZ = XMVectorGetX(XMVector3Dot(P - XMLoadFloat3(&cur.cam.prevCam), XMLoadFloat3(&cur.cam.prevFwd)));
                    float pmx = (x0 + 0.5f) / sc, pmy = (y0 + 0.5f) / sc; size_t pj = (size_t)std::min((int)pmy, (int)rh - 1) * rw + std::min((int)pmx, (int)rw - 1);
                    if (fabsf(prev.depth[pj] - expPrevZ) > 0.03f * expPrevZ) continue;
                    float tx = fx - x0, ty = fy - y0; auto L = [&](int xx, int yy) { return prev.luma[(size_t)yy * cur.dw + xx]; };
                    float w = (L(x0, y0) * (1 - tx) + L(x0 + 1, y0) * tx) * (1 - ty) + (L(x0, y0 + 1) * (1 - tx) + L(x0 + 1, y0 + 1) * tx) * ty;
                    msum += fabsf(c - w); nsum += fabsf(c - p); ++mc;
                }
                lumaD = (float)(dsum / cur.luma.size()); if (mc) { mcE = (float)(msum / mc); noE = (float)(nsum / mc); }
                bool staticMeasure = (f >= hold - 12 && f < hold) || (f >= total - hold + 8);
                if (staticMeasure) staticDiff.push_back(lumaD);
                if (f >= hold && f < total - hold && mc) { flyMc += mcE; flyNo += noE; ++flyN; }
            }
            prevMeanLuma = meanLuma;
            lumaHist.push_back(meanLuma);
            fprintf(csv, "%d,%.4f,%.4f,%.3f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.4f\n", f, geomM, geomP, mvMean, warpE, zeroE, negE, mcE, noE, lumaD, meanLuma);
            prev = std::move(cur);
        }
        fclose(csv);

        // Camera motion legitimately changes brightness smoothly; flicker shows as a deviation from the local trend.
        for (size_t i = 1; i + 1 < lumaHist.size(); ++i)
            lumaJump.push_back(fabsf(lumaHist[i] - 0.5f * (lumaHist[i - 1] + lumaHist[i + 1])) / std::max(lumaHist[i], 1e-3f));
        auto median = [](std::vector<float> v) { return v.empty() ? 0.f : Pct(v, 0.5f); };
        auto maxOf = [](const std::vector<float>& v) { float m = 0; for (float x : v) m = std::max(m, x); return m; };
        float mvGeomMean = median(geomMean), mvGeomP99 = maxOf(geomP99), rz = median(ratioZero), rn = median(ratioNeg);
        float rzMax = maxOf(ratioZeroBig), rnMax = maxOf(ratioNegBig), sd = 0; for (float x : staticDiff) sd += x; sd = staticDiff.empty() ? 0 : sd / staticDiff.size();
        float flyRatio = flyN ? (float)(flyMc / std::max(flyNo, 1e-9)) : 0, jump = maxOf(lumaJump);
        printf("\n== Flythrough test: %d frames (%d hold + fly + %d hold), mode %s %ux%u -> %ux%u ==\n", total, hold, hold, ModeName(mode), renderW, renderH, g_dispW, g_dispH);
        printf("  MV vs geometry reprojection : median mean-err %.4f px, worst p99 %.3f px   (limit 0.05 / 0.5)\n", mvGeomMean, mvGeomP99);
        printf("  MV sign (warp/zero, warp/neg): median %.3f / %.3f, worst %.3f / %.3f           (limit median < 0.6, worst(>6px) < 0.9)\n", rz, rn, rzMax, rnMax);
        printf("  static-camera frame diff    : %.5f mean luma delta                          (limit 0.004)\n", sd);
        printf("  moving: MC / no-MC luma err : %.3f                                           (limit < 0.85)\n", flyRatio);
        printf("  mean-luma deviation from trend: %.3f%% (limit 2.0%%)\n", jump * 100);
        if (mvGeomMean > 0.05f || mvGeomP99 > 0.5f) fail("motion vectors disagree with geometric reprojection");
        if (anim.nDynT) {
            const float dm = Pct(dynMean, 0.5f), dp = Pct(dynP99, 0.5f);
            printf("  animated objects: %zu frames, %.0f px/frame, MV median mean-err %.4f px, median p99 %.3f px   (limit 0.05 / 0.5)\n", dynMean.size(), dynMean.empty() ? 0.0 : (double)dynPixTot / dynMean.size(), dm, dp);
            if (dynMean.empty()) fail("animated objects never visible");
            else if (dm > 0.05f || dp > 0.5f) fail("animated-object motion vectors disagree with the CPU object motion");
        }
        if (!ratioZero.empty() && (rz > 0.6f || rn > 0.6f || rzMax > 0.9f || rnMax > 0.9f)) fail("motion vector sign/convention: warping history with +mv does not beat zero/negated mv");
        // with animation the held-camera phases contain moving objects and animated lights/materials: these two are informational only
        if (anim.on && (sd > 0.004f || jump > 0.02f)) printf("  (static-camera / brightness-trend limits not applied: scene is animated)\n");
        if (!anim.on && sd > 0.004f) fail("static camera output flickers (%.5f)", sd);
        if (flyN && flyRatio > 0.85f) fail("motion-compensated temporal error not lower than uncompensated (%.3f)", flyRatio);
        if (!anim.on && jump > 0.02f) fail("brightness flicker vs local trend (%.3f%%)", jump * 100);
        printf(failures ? "RESULT: FAIL (%d)\n" : "RESULT: PASS\n", failures);
        return failures ? 1 : 0;
    }
    // Static-camera test: checks the jitter sequence actually used, and the temporal stability of the DLSS output,
    // for the automatic phase count and a sweep of alternatives (to show whether more jitter would help).
    struct StaticStats { float p99Std, p999Std, maxTileStd; int hotX, hotY; float pixStd, tileStd, absDiff, edgeStd, flatStd, meanJx, meanJy, minDist; int distinct, cells; uint32_t phases; bool inRange; };
    StaticStats RunStaticConfig(uint32_t phasesOverride, int warm, int meas, const std::string& outDir, bool save) {
        g_jitterPhases = phasesOverride;
        std::vector<std::vector<float>> L; std::vector<XMFLOAT2> J; FrameData d;
        for (int f = 0; f < warm + meas; ++f) {
            SetTestCamera(0, 1 << 30, 1 << 30); Render(true);
            if (f < warm) continue;
            Grab(d); L.push_back(d.luma); J.push_back({ d.cam.jx, d.cam.jy });
            if (save && f >= warm + meas - 8) { char n[64]; sprintf_s(n, "\\static_%04d.bmp", f); SaveBmp24(outDir + n, d.ldr, d.dw, d.dh); }
        }
        StaticStats s = {}; const size_t N = L[0].size(); const int M = (int)L.size(); const int W = (int)g_dispW, H = (int)g_dispH;
        std::vector<double> mean(N, 0), sq(N, 0);
        for (auto& l : L) for (size_t i = 0; i < N; ++i) { mean[i] += l[i]; sq[i] += (double)l[i] * l[i]; }
        // pixels on strong edges of the mean image vs flat pixels
        double sumStd = 0, sumEdge = 0, sumFlat = 0; size_t nEdge = 0, nFlat = 0;
        for (int y = 1; y < H - 1; ++y) for (int x = 1; x < W - 1; ++x) {
            size_t i = (size_t)y * W + x; double m = mean[i] / M, v = std::max(0.0, sq[i] / M - m * m), sd = sqrt(v);
            double gx = (mean[i + 1] - mean[i - 1]) / M, gy = (mean[i + W] - mean[i - W]) / M; bool edge = sqrt(gx * gx + gy * gy) > 0.05;
            sumStd += sd; if (edge) { sumEdge += sd; ++nEdge; } else { sumFlat += sd; ++nFlat; }
        }
        {
            std::vector<float> sds(N); for (size_t i = 0; i < N; ++i) sds[i] = (float)sqrt(std::max(0.0, sq[i] / M - (mean[i] / M) * (mean[i] / M)));
            if (save) { std::vector<uint8_t> img(N * 4); for (size_t i = 0; i < N; ++i) { uint8_t v = (uint8_t)std::min(255.f, sds[i] * 20.f * 255.f); img[i * 4] = img[i * 4 + 1] = img[i * 4 + 2] = v; img[i * 4 + 3] = 255; } SaveBmp24(outDir + "\\static_stdev_x20.bmp", img, W, H); }
            std::vector<float> c = sds; s.p99Std = Pct(c, 0.99f); s.p999Std = Pct(c, 0.999f);
        }
        s.pixStd = (float)(sumStd / ((size_t)(W - 2) * (H - 2))); s.edgeStd = nEdge ? (float)(sumEdge / nEdge) : 0; s.flatStd = nFlat ? (float)(sumFlat / nFlat) : 0;
        double ad = 0; for (int t = 1; t < M; ++t) { double a = 0; for (size_t i = 0; i < N; ++i) a += fabsf(L[t][i] - L[t - 1][i]); ad += a / N; } s.absDiff = (float)(ad / (M - 1));
        // 16x16 tile means: low-frequency shimmer that is visible even when per-pixel noise averages out
        const int T = 16, tw = W / T, th = H / T; double ts = 0;
        for (int ty = 0; ty < th; ++ty) for (int tx = 0; tx < tw; ++tx) {
            double a = 0, b = 0; for (int t = 0; t < M; ++t) { double m = 0; for (int y = 0; y < T; ++y) for (int x = 0; x < T; ++x) m += L[t][(size_t)(ty * T + y) * W + tx * T + x]; m /= T * T; a += m; b += m * m; }
            a /= M; double tsd = sqrt(std::max(0.0, b / M - a * a)); ts += tsd; if (tsd > s.maxTileStd) { s.maxTileStd = (float)tsd; s.hotX = tx * T; s.hotY = ty * T; }
        }
        s.tileStd = (float)(ts / (tw * th));
        // jitter sequence actually used
        s.phases = phasesOverride ? phasesOverride : (uint32_t)(8 * ceilf((float)g_dispW / renderW * ((float)g_dispW / renderW))); s.inRange = true;
        std::set<std::pair<int, int>> distinct, cells; s.minDist = 1e9f;
        for (size_t i = 0; i < J.size(); ++i) {
            s.meanJx += J[i].x / J.size(); s.meanJy += J[i].y / J.size();
            if (fabsf(J[i].x) > 0.5f || fabsf(J[i].y) > 0.5f) s.inRange = false;
            distinct.insert({ (int)lroundf(J[i].x * 1e4f), (int)lroundf(J[i].y * 1e4f) });
            cells.insert({ std::min(3, (int)((J[i].x + 0.5f) * 4)), std::min(3, (int)((J[i].y + 0.5f) * 4)) });
        }
        for (size_t i = 0; i < J.size() && i < 128; ++i) for (size_t j = i + 1; j < J.size() && j < 128; ++j) {
            float dd = hypotf(J[i].x - J[j].x, J[i].y - J[j].y); if (dd > 1e-4f) s.minDist = std::min(s.minDist, dd);
        }
        s.distinct = (int)distinct.size(); s.cells = (int)cells.size();
        return s;
    }

    int RunStaticTest(int warm, int meas, const std::string& outDir, bool save) {
        CreateDirectoryA(outDir.c_str(), nullptr);
        int failures = 0; auto fail = [&](const char* fmt, auto... a) { char b[256]; sprintf_s(b, fmt, a...); printf("  FAIL: %s\n", b); ++failures; };
        float scale = (float)g_dispW / renderW; uint32_t autoPh = (uint32_t)(8 * ceilf(scale * scale));
        printf("\n== Static-camera test: %d warm-up + %d measured frames, mode %s %ux%u -> %ux%u, auto jitter phases %u (min recommended %.1f) ==\n",
            warm, meas, ModeName(mode), renderW, renderH, g_dispW, g_dispH, autoPh, 8 * scale * scale);
        const uint32_t cfg[] = { 0, 1, 8, 16, 64 };
        StaticStats res[5];
        printf("  %-10s %8s %8s %8s %8s %8s | %8s %6s %6s %8s\n", "phases", "pixStd", "tileStd", "absDiff", "edgeStd", "flatStd", "distinct", "cells", "range", "minDist");
        for (int c = 0; c < 5; ++c) {
            res[c] = RunStaticConfig(cfg[c], warm, meas, outDir, save && c == 0);
            auto& s = res[c]; char nm[16]; if (cfg[c]) sprintf_s(nm, "%u", cfg[c]); else sprintf_s(nm, "auto(%u)", autoPh);
            printf("  %-10s %8.5f %8.5f %8.5f %8.5f %8.5f | %8d %6d %6s %8.4f\n", nm, s.pixStd, s.tileStd, s.absDiff, s.edgeStd, s.flatStd, s.distinct, s.cells, s.inRange ? "ok" : "BAD", s.minDist);
            printf("             p99 %.5f  p99.9 %.5f  worst 16x16 tile std %.5f at (%d,%d)\n", s.p99Std, s.p999Std, s.maxTileStd, s.hotX, s.hotY);
        }
        g_jitterPhases = 0;
        const StaticStats& a = res[0];
        // jitter sequence checks
        if (!a.inRange) fail("jitter offsets leave the [-0.5, 0.5] pixel range");
        if (autoPh < 8 * scale * scale) fail("jitter phase count %u below 8*scale^2 = %.1f", autoPh, 8 * scale * scale);
        if (a.distinct < (int)std::min<uint32_t>(autoPh, (uint32_t)meas)) fail("only %d distinct jitter offsets over %d frames (expected %u)", a.distinct, meas, std::min<uint32_t>(autoPh, (uint32_t)meas));
        if (a.cells < (int)(0.75f * std::min(16, a.distinct))) fail("jitter covers only %d/16 sub-pixel cells", a.cells);
        if (fabsf(a.meanJx) > 0.02f + 0.5f / a.distinct || fabsf(a.meanJy) > 0.02f + 0.5f / a.distinct) fail("jitter sequence is biased (mean %.3f, %.3f)", a.meanJx, a.meanJy);
        // flicker checks
        if (a.pixStd > 0.012f) fail("static output flickers: per-pixel temporal std %.5f", a.pixStd);
        if (a.tileStd > 0.003f) fail("static output shimmers at low frequency: tile-mean temporal std %.5f", a.tileStd);
        if (a.absDiff > 0.004f) fail("static frame-to-frame luma delta %.5f", a.absDiff);
        // would more jitter help? if a different phase count is clearly better, the default is not enough
        float best = 1e9f; uint32_t bestPh = 0; for (int c = 2; c < 5; ++c) if (res[c].pixStd < best) { best = res[c].pixStd; bestPh = cfg[c]; }
        printf("  best alternative phase count %u: pixStd %.5f vs auto %.5f (ratio %.2f)\n", bestPh, best, a.pixStd, best / std::max(a.pixStd, 1e-9f));
        if (best < 0.75f * a.pixStd) fail("jitter insufficient: %u phases reduces flicker to %.0f%% of the default", bestPh, 100 * best / a.pixStd);
        if (res[1].pixStd < 0.75f * a.pixStd) fail("fixed (no-variation) jitter flickers less than the jitter sequence");
        printf(failures ? "RESULT: FAIL (%d)\n" : "RESULT: PASS\n", failures);
        return failures ? 1 : 0;
    }
    // Long static run: low-frequency (slow) temporal variation of coarse tile means, which per-pixel metrics over a short window miss.
    // GPU-timestamped benchmark: every available denoiser over the same flythrough, per-pass and per-layer times.
    int RunBench(int frames) {
        VkPhysicalDeviceProperties pr; vkGetPhysicalDeviceProperties(pd, &pr); tsPeriodNs = pr.limits.timestampPeriod;
        VkQueryPoolCreateInfo qi = { VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO }; qi.queryType = VK_QUERY_TYPE_TIMESTAMP; qi.queryCount = kTs;
        Check(vkCreateQueryPool(dev, &qi, nullptr, &tsPool), "query pool");
        struct D { int id; const char* name; bool ok; } ds[6] = { { 0, "U-Net (conv)", dnWeightsOk }, { 3, "Transformer", dnTfOk }, { 5, "Transformer-SR", dnSROk }, { 1, "DLSS-RR", ngxReady }, { 4, "SVGF+FSR1", true }, { 2, "None (bilinear)", true } };
        printf("\n== Bench: %s, display %ux%u, %d flythrough frames per denoiser (+60 warm-up) ==\n", pr.deviceName, g_dispW, g_dispH, frames);
        for (auto& d : ds) {
            if (!d.ok) continue;
            g_denoiser = d.id; Configure(); resetHistory = true;
            for (int f = 0; f < 60; ++f) { SetTestCamera(f, 0, 60); Render(false); }
            tsSum.clear(); tsOrder.clear(); tsFrames = 0;
            auto t0 = std::chrono::steady_clock::now();
            for (int f = 0; f < frames; ++f) { SetTestCamera(f, 0, frames); Render(false); }
            double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            double total = 0, dn = 0; for (auto& n : tsOrder) { double v = tsSum[n] / tsFrames; total += v; if (n.rfind("dn ", 0) == 0 || n.rfind("unet", 0) == 0 || n.rfind("tf ", 0) == 0 || n.rfind("dlss", 0) == 0 || n.rfind("svgf", 0) == 0 || n.rfind("fsr1", 0) == 0) dn += v; }
            printf("\n-- %s | %s render %ux%u -> %ux%u | wall %.1f fps (%.2f ms) | GPU frame %.3f ms | denoise/upscale %.3f ms\n", d.name, ModeName(mode), renderW, renderH, g_dispW, g_dispH, frames / secs, 1000 * secs / frames, total, dn);
            for (auto& n : tsOrder) printf("   %-42s %8.3f ms\n", n.c_str(), tsSum[n] / tsFrames);
            printf("BENCH,%s,%s,%u,%u,%u,%u,%.2f,%.3f,%.3f\n", d.name, ModeName(mode), renderW, renderH, g_dispW, g_dispH, frames / secs, total, dn);
        }
        vkDestroyQueryPool(dev, tsPool, nullptr); tsPool = VK_NULL_HANDLE;
        return 0;
    }

    int RunLongStatic(int frames, const std::string& outDir) {
        CreateDirectoryA(outDir.c_str(), nullptr);
        const int GX = 16, GY = 9, LP = 16; const int W = (int)g_dispW, H = (int)g_dispH, tw = W / GX, th = H / GY;
        std::vector<std::vector<float>> tiles; std::vector<float> glob; FrameData d;
        auto t0 = std::chrono::steady_clock::now();
        for (int f = 0; f < frames; ++f) {
            SetTestCamera(0, 1 << 30, 1 << 30); Render(true);
            RB l; l.buf = readback; l.w = g_dispW; l.h = g_dispH; l.bpp = 4; l.pitch = g_dispW * 4; auto px = ReadRB(l);
            std::vector<float> tm(GX * GY, 0.f); double g = 0;
            for (int y = 0; y < th * GY; ++y) for (int x = 0; x < tw * GX; ++x) {
                const uint8_t* s = &px[((size_t)y * W + x) * 4]; float v = (0.2126f * s[0] + 0.7152f * s[1] + 0.0722f * s[2]) / 255.f; tm[(y / th) * GX + x / tw] += v;
            }
            for (auto& v : tm) { v /= (float)(tw * th); g += v; } glob.push_back((float)(g / (GX * GY))); tiles.push_back(std::move(tm));
        }
        double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        // Band-pass (8-frame boxcar minus 128-frame centred moving average) isolates slow wobble from both per-frame noise and one-off settling.
        const int LPW = 8, MAW = 128; const int N = (int)tiles.size(); const int lo = MAW / 2 + 32, hi = N - MAW / 2; if (hi - lo < 64) return 1;
        auto bandpass = [&](const std::vector<float>& s) {
            std::vector<double> pre(N + 1, 0); for (int i = 0; i < N; ++i) pre[i + 1] = pre[i] + s[i];
            std::vector<float> o; for (int i = lo; i < hi; ++i) { double lp = (pre[i + LPW / 2] - pre[i - LPW / 2]) / LPW, ma = (pre[i + MAW / 2] - pre[i - MAW / 2]) / MAW; o.push_back((float)(lp - ma)); } return o;
        };
        auto sdOf = [](const std::vector<float>& v) { double m = 0, q = 0; for (float x : v) { m += x; q += (double)x * x; } m /= v.size(); return (float)sqrt(std::max(0.0, q / v.size() - m * m)); };
        float gsd = sdOf(bandpass(glob)); float worst = 0, sum = 0, settle = 0; int wt = 0;
        for (int t = 0; t < GX * GY; ++t) {
            std::vector<float> s(N); for (int i = 0; i < N; ++i) s[i] = tiles[i][t];
            float sd = sdOf(bandpass(s)); sum += sd; if (sd > worst) { worst = sd; wt = t; }
            double e = 0, l = 0; for (int i = 0; i < 128; ++i) { e += s[256 + i]; l += s[N - 1 - i]; } settle = std::max(settle, (float)fabs(e - l) / 128.f);
        }        FILE* csv = nullptr; fopen_s(&csv, (outDir + "\\longstatic.csv").c_str(), "w"); fprintf(csv, "frame,global,worst_tile\n");
        for (size_t i = 0; i < tiles.size(); ++i) fprintf(csv, "%zu,%.5f,%.5f\n", i, glob[i], tiles[i][wt]); fclose(csv);
        printf("\n== Long static test: %d frames in %.1f s (%.0f fps), mode %s %ux%u -> %ux%u, no camera movement ==\n", frames, secs, frames / secs, ModeName(mode), renderW, renderH, g_dispW, g_dispH);
        printf("  band-pass (periods ~8-128 frames) luma std: global %.5f | tile mean %.5f worst %.5f (tile %d,%d) | slow settling after frame 256: worst tile %.5f\n", gsd, sum / (GX * GY), worst, wt % GX, wt / GX, settle);
        int failures = 0; auto fail = [&](const char* fmt, auto... a) { char b[256]; sprintf_s(b, fmt, a...); printf("  FAIL: %s\n", b); ++failures; };
        if (gsd > 0.0002f) fail("global brightness breathes (band-pass std %.5f)", gsd);
        if (worst > 0.0020f) fail("low-frequency tile flicker (worst tile band-pass std %.5f)", worst);
        if (settle > 0.004f) fail("image still settling after 256 frames (%.5f)", settle);
        printf(failures ? "RESULT: FAIL (%d)\n" : "RESULT: PASS\n", failures);
        return failures ? 1 : 0;
    }

    // ------------------------------------------------------------ training-data dump
    // Scene exposure normalization: log-average luminance of an 8-spp render at the current pose, mapped so the Cornell start view gives ~1.
    float MeasureExposure() {
        int sm = mode; uint32_t ss = g_spp; float sp = preExp; bool sk = g_skipDn; float cm = g_clampMax; bool ca = captureAux;
        captureAux = true; mode = -1; g_skipDn = true; Configure(); g_spp = 8; preExp = 1; g_clampMax = 1e4f; havePrev = false; frameIdx = 777;
        Render(true);
        auto c = ReadRB(rbCol); const uint16_t* h = (const uint16_t*)c.data();
        // 8x8 box filter first: at 8 spp many pixels are zero-noise, which would drag a per-pixel log-average far down
        const int B = 8; int bw = renderW / B, bh = renderH / B; double sl = 0; int nb = 0;
        // authored views often frame an object against a black backdrop: average only the lit blocks there
        const double floorL = g_authoredCam ? 1e-3 : 0.0;
        for (int by = 0; by < bh; ++by) for (int bx = 0; bx < bw; ++bx) {
            double s = 0;
            for (int y = by * B; y < by * B + B; ++y) for (int x = bx * B; x < bx * B + B; ++x) { size_t i = (size_t)y * renderW + x; s += 0.2126f * H2F(h[i * 4]) + 0.7152f * H2F(h[i * 4 + 1]) + 0.0722f * H2F(h[i * 4 + 2]); }
            s /= B * B; if (s < floorL) continue;
            sl += log(std::max(s, 1e-4)); ++nb;
        }
        if (nb < bw * bh / 20) { sl += log(1e-4) * (bw * bh - nb); nb = bw * bh; } // (nearly) all black: fall back to the plain average
        float avg = (float)exp(sl / std::max(1, nb));
        g_lastLogAvg = avg;
        mode = sm; g_spp = ss; preExp = sp; g_skipDn = sk; g_clampMax = cm; captureAux = ca; Configure();
        return std::clamp(kExpKey / std::max(avg, 1e-6f), 1.0f / 64, 64.0f);
    }
    static constexpr float kExpKey = 0.12f; // Cornell start view measures 0.121 -> pre-exposure ~1
    static constexpr float kDarkView = 0.002f; // log-avg luminance below this: the camera sits somewhere essentially unlit
    inline static float g_lastLogAvg = 0;
    static std::vector<Pose> GenTraj(int seed, int seq, int frames, int& cls) {
        uint32_t s = (uint32_t)(seed * 7919 + seq * 104729 + 12345);
        auto rnd = [&]() { s = s * 1664525u + 1013904223u; s ^= s >> 15; s *= 2246822519u; s ^= s >> 13; return (s >> 8) / 16777216.0f; };
        auto rr = [&](float a, float b) { return a + (b - a) * rnd(); };
        float u = rnd(); cls = u < 0.25f ? 0 : u < 0.5f ? 1 : u < 0.8f ? 2 : 3;
        // class 4 (--dump-fast): mouse-look-like fast turns with abrupt starts/stops at 30 FPS (~5-30 display px/frame)
        if (g_dumpFast) cls = 4;
        const float lin[5] = { 0, 0.3f, 1.2f, 3.0f, 2.5f }, ang[5] = { 0, 0.1f, 0.4f, 1.0f, 3.0f };
        const bool fast = cls == 4;
        const float spheres[3][4] = { { -1.1f, 0.7f, -0.9f, 0.7f }, { 1.2f, 0.5f, 0.3f, 0.5f }, { -0.2f, 0.35f, 0.8f, 0.35f } };
        auto push = [&](XMFLOAT3& p) {
            p.x = std::clamp(p.x, -kRoomX + 0.3f, kRoomX - 0.3f); p.y = std::clamp(p.y, 0.3f, kRoomH - 0.3f); p.z = std::clamp(p.z, -kRoomZ + 0.3f, kRoomZ - 0.3f);
            for (auto& sp : spheres) { float dx = p.x - sp[0], dy = p.y - sp[1], dz = p.z - sp[2], d = sqrtf(dx * dx + dy * dy + dz * dz), R = sp[3] + 0.3f; if (d < R && d > 1e-4f) { float k = R / d; p.x = sp[0] + dx * k; p.y = sp[1] + dy * k; p.z = sp[2] + dz * k; } }
            if (p.y < 2.3f) { float dx = p.x - 1.0f, dz = p.z + 1.8f, d = sqrtf(dx * dx + dz * dz); if (d < 0.9f && d > 1e-4f) { p.x = 1.0f + dx * 0.9f / d; p.z = -1.8f + dz * 0.9f / d; } }
        };
        XMFLOAT3 p = { rr(-2.0f, 2.0f), rr(0.6f, 2.5f), rr(-2.4f, 2.4f) }; push(p);
        float yaw = rr(0, 6.283f), pitch = rr(-0.4f, 0.2f);
        XMFLOAT3 v = {}; float yawRate = 0, pitchRate = 0, tv[3] = {}, tyr = 0, tpr = 0;
        std::vector<Pose> out;
        if (g_dumpFocus) {
            // orbit / dolly around one sphere (silver 50%, gold 30%, plastic 20%) while looking at a wandering point near it
            float us = rnd(); const float* sp = spheres[us < 0.5f ? 2 : us < 0.8f ? 0 : 1];
            const float orb[5] = { 0, 0.15f, 0.5f, 1.2f, 2.5f };
            float th = rr(0, 6.283f), el = rr(-0.1f, 0.7f), rad = sp[3] + rr(0.5f, 2.0f), thr = 0, elr = 0, rdr = 0, tthr = 0, telr = 0, trdr = 0;
            float ox = 0, oy = 0, oz = 0, tox = 0, toy = 0, toz = 0;
            for (int f = 0; f < frames; ++f) {
                if (f % (fast ? 12 : 24) == 0) {
                    tthr = orb[cls] * rr(-1, 1); telr = orb[cls] * rr(-0.3f, 0.3f); trdr = orb[cls] * rr(-0.5f, 0.5f);
                    if (fast && rnd() < 0.3f) tthr = telr = trdr = 0;
                    const float w = cls ? sp[3] * 0.8f : 0.0f; tox = rr(-w, w); toy = rr(-w, w); toz = rr(-w, w);
                }
                const float dt = fast ? 1.0f / 30.0f : 1.0f / 60.0f, k = fast ? 0.35f : 0.1f;
                thr += (tthr - thr) * k; elr += (telr - elr) * k; rdr += (trdr - rdr) * k;
                ox += (tox - ox) * k * 0.5f; oy += (toy - oy) * k * 0.5f; oz += (toz - oz) * k * 0.5f;
                if (f) { th += thr * dt; el = std::clamp(el + elr * dt, -0.1f, 1.2f); rad = std::clamp(rad + rdr * dt, sp[3] + 0.4f, sp[3] + 2.5f); }
                p = { sp[0] + rad * cosf(el) * cosf(th), sp[1] + rad * sinf(el), sp[2] + rad * cosf(el) * sinf(th) }; push(p);
                float dx = sp[0] + ox - p.x, dy = sp[1] + oy - p.y, dz = sp[2] + oz - p.z, dl = sqrtf(dx * dx + dy * dy + dz * dz);
                out.push_back({ p.x, p.y, p.z, atan2f(dx, -dz), std::clamp(asinf(dy / dl), -0.8f, 0.6f) });
            }
            return out;
        }
        for (int f = 0; f < frames; ++f) {
            out.push_back({ p.x, p.y, p.z, yaw, pitch });
            if (f % (fast ? 12 : 24) == 0) {
                float sp = lin[cls] * (fast ? rr(0.0f, 1.0f) : rr(0.5f, 1.3f)), th = rr(0, 6.283f), ph = rr(-0.4f, 0.4f);
                tv[0] = sp * cosf(th) * cosf(ph); tv[1] = sp * sinf(ph) * 0.5f; tv[2] = sp * sinf(th) * cosf(ph);
                tyr = ang[cls] * rr(-1, 1); tpr = ang[cls] * rr(-0.4f, 0.4f);
                if (fast && rnd() < 0.3f) tyr = tpr = 0;
            }
            const float dt = fast ? 1.0f / 30.0f : 1.0f / 60.0f, k = fast ? 0.35f : 0.1f;
            v.x += (tv[0] - v.x) * k; v.y += (tv[1] - v.y) * k; v.z += (tv[2] - v.z) * k; yawRate += (tyr - yawRate) * k; pitchRate += (tpr - pitchRate) * k;
            p.x += v.x * dt; p.y += v.y * dt; p.z += v.z * dt; yaw += yawRate * dt; pitch = std::clamp(pitch + pitchRate * dt, -0.8f, 0.6f);
            push(p);
        }
        return out;
    }
    static void WriteHdr(FILE* f, uint32_t frames, uint32_t rw, uint32_t rh, uint32_t dw, uint32_t dh) { uint32_t h[6] = { 0x53444E44u, frames, rw, rh, dw, dh }; fwrite(h, 4, 6, f); }
    void SetPose(const Pose& q) { camPos = { q.x, q.y, q.z }; yaw = q.yaw; pitch = q.pitch; }
    void CamVel(float dt) {
        XMFLOAT3 fwd = { sinf(yaw) * cosf(pitch), sinf(pitch), -cosf(yaw) * cosf(pitch) };
        XMVECTOR f = XMLoadFloat3(&fwd), up = XMVectorSet(0, 1, 0, 0), r = XMVector3Normalize(XMVector3Cross(f, up));
        XMStoreFloat3(&camPos, XMLoadFloat3(&camPos) + (r * g_camVel[0] + up * g_camVel[1] + f * g_camVel[2]) * (1.5f * moveScale * dt));
        yaw += g_camVel[3] * dt;
    }

    int RunDump(const std::string& dir, int seqs, int seed, int frames, std::vector<float> scales, int refSpp) {
        { std::error_code ec; fs::create_directories(dir, ec); if (!fs::is_directory(dir)) { printf("Cannot create dump dir %s\n", dir.c_str()); return 2; } }
        if (scales.empty()) scales = { 1.0f, 1.5f, 2.0f };
        if (!g_dumpDn) g_denoiser = 0; autoCam = false; g_inDump = true;
        const int K = 16;
        // --dump-anim: one deterministic random animation set per sequence, placed along its trajectory (time = frame * animDt)
        const float animDt = g_dumpFast ? 1 / 30.f : 1 / 60.f;
        auto dumpAnimSetup = [&](int sq, const std::vector<Pose>& traj) {
            if (!g_dumpAnim) return;
            const uint32_t as = (uint32_t)seed * 2654435761u + (uint32_t)sq * 40503u + 977u;
            AnimSet a = GenAnim(scene, stat, bvh, placer, traj, animDt, as, traj.size() * animDt);
            if (g_dumpAnimObjs) {  // deterministic, so --dump-reuse-ref regenerates the same set
                const float bf = placer.hasAuth ? std::max(0.2f, placer.authBack) : 0.2f;
                for (uint32_t k = 0; k < 32; ++k) {
                    a = GenAnim(scene, stat, bvh, placer, traj, animDt, as + k * 7919u, traj.size() * animDt, bf);
                    if (!a.objs.empty()) break;
                }
            }
            printf("  anim seed %u: %zu objects (%u tris), %zu material anims:%s\n", as, a.objs.size(), a.nDynT, a.mats.size(), a.desc.c_str());
            animT = animLastT = 0; ApplyAnim(std::move(a));
        };
        if (g_dumpAnim && scene.cornell && bvh.nodes.empty()) { bvh.Build(scene); placer.Init(scene, bvh); }
        for (int sq = 0; sq < seqs; ++sq) {
            if (anim.on) { animT = animLastT = 0; ApplyAnim(AnimSet{}); }  // static scene for trajectory selection and exposure
            int cls; bool orbit = g_dumpFocus;
            char name[512]; FILE* f = nullptr;
            std::vector<Pose> traj;
            if (g_dumpReuseRef) {
                // regenerate the trajectory the reference was rendered with: the dump tried seed + 7919 * tr (tr < 6) and kept one,
                // identified by its first pose in the meta file; exposure and environment rotation are taken from the meta file
                sprintf_s(name, "%s\\s%d_meta.txt", dir.c_str(), sq); FILE* mf = nullptr; fopen_s(&mf, name, "r");
                if (!mf) { printf("reuse-ref: missing %s\n", name); return 4; }
                float mp[5] = {}, mExp = 0, mRot = 0; int got = 0; char line[256];
                while (fgets(line, sizeof line, mf)) {
                    if (sscanf_s(line, "pose %f %f %f %f %f", &mp[0], &mp[1], &mp[2], &mp[3], &mp[4]) == 5) got |= 1;
                    else if (sscanf_s(line, "preExp %f", &mExp) == 1) got |= 2;
                    else if (sscanf_s(line, "envRot %f", &mRot) == 1) got |= 4;
                }
                fclose(mf);
                sprintf_s(name, "%s\\s%d_ref.bin", dir.c_str(), sq);
                std::error_code ec; const auto rsz = fs::file_size(name, ec);
                if (got != 7 || ec || rsz != 24 + (uintmax_t)(g_dumpStatic && !g_dumpAnim ? 1 : frames) * g_dispW * g_dispH * 12) { printf("reuse-ref: bad meta/ref for seq %d\n", sq); return 4; }
                for (int tr = 0; tr < (scene.cornell ? 1 : 6) && traj.empty(); ++tr) {
                    int c2; bool o2 = g_dumpFocus;
                    auto t2 = scene.cornell ? GenTraj(seed, sq, frames, c2) : GenTrajScene(placer, seed + 7919 * tr, sq, frames, g_dumpFast, g_dumpFocus ? 1 : -1, c2, o2, g_dumpSlow, g_dumpPan ? 1.5f * moveScale : 0.f);
                    const float q[5] = { t2[0].x, t2[0].y, t2[0].z, t2[0].yaw, t2[0].pitch };
                    bool ok = true; for (int k = 0; k < 5; ++k) ok &= fabsf(q[k] - mp[k]) < 2e-4f;
                    if (ok) { traj = std::move(t2); cls = c2; orbit = o2; }
                }
                if (traj.empty()) { printf("reuse-ref: no trajectory matches the meta pose of seq %d\n", sq); return 4; }
                if (g_dumpStatic) std::fill(traj.begin() + 1, traj.end(), traj[0]);
                dumpAnimSetup(sq, traj);
                preExp = mExp; if (scene.env.w && !g_envRotFixed) g_envRot = mRot;
                printf("seq %d class %d%s exposure %.3f (reusing reference)\n", sq, cls, orbit ? " orbit" : "", preExp);
            } else {
            traj = scene.cornell ? GenTraj(seed, sq, frames, cls) : GenTrajScene(placer, seed, sq, frames, g_dumpFast, g_dumpFocus ? 1 : -1, cls, orbit, g_dumpSlow, g_dumpPan ? 1.5f * moveScale : 0.f);
            SRng er((uint32_t)(seed * 977 + sq * 131 + 5));
            if (scene.env.w && !g_envRotFixed) g_envRot = er.R(0, 360);
            float expJ = exp2f(er.R(-0.7f, 0.7f)), me = 1;
            if (!scene.cornell) {
                // reject trajectories that start in unlit pockets (caves, closets): retry with other seeds, keep the brightest
                SetPose(traj[0]); me = MeasureExposure(); float bestL = g_lastLogAvg;
                for (int tr = 1; tr < 6 && bestL < kDarkView; ++tr) {
                    int c2; bool o2 = g_dumpFocus;
                    auto t2 = GenTrajScene(placer, seed + 7919 * tr, sq, frames, g_dumpFast, g_dumpFocus ? 1 : -1, c2, o2, g_dumpSlow, g_dumpPan ? 1.5f * moveScale : 0.f);
                    SetPose(t2[0]); float e2 = MeasureExposure();
                    if (g_lastLogAvg > bestL) { bestL = g_lastLogAvg; traj = std::move(t2); cls = c2; orbit = o2; me = e2; }
                }
            }
            preExp = scene.cornell ? expJ : me * expJ;
            if (g_dumpStatic) std::fill(traj.begin() + 1, traj.end(), traj[0]);
            dumpAnimSetup(sq, traj);
            printf("seq %d class %d%s%s exposure %.3f\n", sq, cls, orbit ? " orbit" : "", g_dumpStatic ? " static" : "", preExp);
            {
                char mn[512]; sprintf_s(mn, "%s\\s%d_meta.txt", dir.c_str(), sq); FILE* mf = nullptr; fopen_s(&mf, mn, "w");
                if (mf) { fprintf(mf, "scene %s\nclass %d\norbit %d\npreExp %g\nenv %s\nenvScale %g\nenvRot %g\nseed %d\npose %.4f %.4f %.4f %.4f %.4f\nanim %d %u\nanimDt %g\n", scene.name.c_str(), cls, orbit ? 1 : 0, preExp,
                                  scene.env.w ? fs::path(scene.env.path).filename().string().c_str() : "none", scene.envScale, g_envRot, seed, traj[0].x, traj[0].y, traj[0].z, traj[0].yaw, traj[0].pitch, anim.on ? 1 : 0, anim.seed, animDt);
                          if (anim.on) fprintf(mf, "animObjs %zu\n", anim.objs.size());
                          fclose(mf); }
            }
            // reference: jittered accumulation of batches of `batch` spp. Adaptive mode (g_refNoise > 0): per-pixel batch-mean statistics give
            // the standard error of the mean, propagated into display space (x/(1+x), gamma 2.2); pixels whose error (or a neighbour's) is
            // above g_refNoise keep sampling until refSpp (max) is reached, converged pixels are masked off in the path tracer.
            mode = -1; g_skipDn = false; Configure();
            sprintf_s(name, "%s\\s%d_ref.bin", dir.c_str(), sq);
            const int refFrames = g_dumpStatic && !anim.on ? 1 : frames;  // static camera and scene: one reference for every frame
            fopen_s(&f, name, "wb"); if (!f) { printf("Cannot write %s\n", name); return 2; } WriteHdr(f, refFrames, g_dispW, g_dispH, g_dispW, g_dispH);
            const bool adapt = g_refNoise > 0;
            // batches start at `batch` spp; once the active set shrinks the batch spp grows (up to 64x) so the long tail of a few hard pixels
            // does not cost hundreds of nearly empty dispatches. Batch means are weighted by their sample counts (unequal batches).
            const int batch = adapt ? std::max(1, std::min(g_refBatch, refSpp)) : std::max(1, refSpp / K);
            const int minB = adapt ? std::max(8, (g_refMinSpp + batch - 1) / batch) : std::max(1, refSpp / batch);
            const size_t np = (size_t)g_dispW * g_dispH; const int W = (int)g_dispW, H = (int)g_dispH;
            std::vector<double> s1(np * 3), s2(np * 3); std::vector<int> nb(np), ns(np); std::vector<uint8_t> need(np);
            std::vector<float> rgb(np * 3); uint32_t* act = (uint32_t*)activeBuf.map;
            double sppSum = 0, capSum = 0, errMax = 0; int sppMax = 0, batchesTot = 0; const auto tRef = std::chrono::steady_clock::now();
            auto pixErr = [&](size_t i) {
                double e = 0; const int b = nb[i], n = ns[i]; if (b < 2) return 1e9;
                for (int ch = 0; ch < 3; ++ch) {
                    // per-sample variance from batch means m_j of n_j samples: sum n_j (m_j - mean)^2 / (b - 1); standard error = sqrt(var / n)
                    double m = s1[i * 3 + ch] / n, var = std::max(0.0, (s2[i * 3 + ch] - m * s1[i * 3 + ch]) / (b - 1)), se = sqrt(var / n);
                    double x = std::max(0.0, m), t = std::max(0.01, x / (1 + x)), d = (1 / 2.2) * pow(t, 1 / 2.2 - 1) / ((1 + x) * (1 + x));
                    e = std::max(e, se * d);
                }
                return e;
            };
            for (int fr = 0; fr < refFrames; ++fr) {
                SetPose(traj[fr]); animT = fr * animDt; g_ovJit = true; g_clampMax = g_refClamp; g_noPresent = true;
                auto tPrev = std::chrono::steady_clock::now();
                auto preview = [&]() {
                    for (size_t i = 0; i < np; ++i) for (int ch = 0; ch < 3; ++ch) rgb[i * 3 + ch] = ns[i] ? (float)(s1[i * 3 + ch] / ns[i]) : 0.f;
                    ShowRefPreview(rgb); tPrev = std::chrono::steady_clock::now();
                };
                std::fill(s1.begin(), s1.end(), 0.0); std::fill(s2.begin(), s2.end(), 0.0); std::fill(nb.begin(), nb.end(), 0); std::fill(ns.begin(), ns.end(), 0);
                for (size_t i = 0; i < np; ++i) act[i] = 1;
                size_t nActive = np; std::vector<uint32_t> list, slot;   // list mode: active pixels, and the pixel each output slot belongs to
                for (int k = 0; k < 4096 && nActive; ++k) {
                    const int bs = batch;
                    // tail: when few pixels remain, replicate each over R threads (R independent batches per dispatch) to keep the GPU busy
                    const bool tail = adapt && k >= minB && nActive * 4 <= np;
                    if (tail) {
                        list.clear(); for (size_t i = 0; i < np; ++i) if (act[i]) list.push_back((uint32_t)i);
                        const size_t R = std::min<size_t>(64, np / list.size());
                        slot.assign(np, 0xffffffffu);
                        for (size_t j = 0; j < list.size(); ++j) for (size_t r = 0; r < R; ++r) slot[j * R + r] = list[j];
                        for (size_t t = 0; t < np; ++t) act[t] = slot[t] == 0xffffffffu ? 0xffffffffu : ((slot[t] / W) << 16) | (slot[t] % W);
                    }
                    g_maskOn = !adapt ? 0 : tail ? 2 : 1; g_spp = (uint32_t)bs; ++batchesTot;
                    g_ovJx = Halton(k + 1, 2) - 0.5f; g_ovJy = Halton(k + 1, 3) - 0.5f; frameIdx = (1u << 20) + g_refRng * (1u << 24) + fr * 4096 + k; havePrev = false;
                    Render(true);
                    auto c = ReadRB(rbCol); const uint16_t* h = (const uint16_t*)c.data();
                    auto addB = [&](size_t i, size_t t) {
                        ++nb[i]; ns[i] += bs;
                        for (int ch = 0; ch < 3; ++ch) {
                            // keep the running sums finite: one NaN / inf sample would otherwise poison the whole pixel's reference
                            double v = H2F(h[t * 4 + ch]); if (v != v) v = 0; else v = std::min(std::max(v, 0.0), 65504.0);
                            s1[i * 3 + ch] += bs * v; s2[i * 3 + ch] += bs * v * v;
                        }
                    };
                    if (tail) { for (size_t t = 0; t < np && slot[t] != 0xffffffffu; ++t) addB(slot[t], t); for (size_t i = 0; i < np; ++i) act[i] = 0; for (uint32_t i : list) act[i] = 1; }
                    else for (size_t i = 0; i < np; ++i) if (act[i]) addB(i, i);
                    if (std::chrono::steady_clock::now() - tPrev > std::chrono::milliseconds(100)) preview();
                    if (g_quit) { fclose(f); printf("window closed, dump aborted\n"); return 3; }
                    if (k + 1 < minB) continue;
                    if (!adapt) break;
                    // pixels above the noise target (and their 8-neighbours: the variance estimate itself is noisy) stay active until refSpp
                    for (size_t i = 0; i < np; ++i) need[i] = act[i] && ns[i] < refSpp && pixErr(i) > g_refNoise;
                    nActive = 0;
                    for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) {
                        uint32_t a = 0; const size_t i = (size_t)y * W + x;
                        if (ns[i] < refSpp)
                            for (int dy = -1; dy <= 1 && !a; ++dy) for (int dx = -1; dx <= 1; ++dx) {
                                int xx = x + dx, yy = y + dy; if (xx < 0 || yy < 0 || xx >= W || yy >= H) continue;
                                if (need[(size_t)yy * W + xx]) { a = 1; break; }
                            }
                        act[i] = a; nActive += a;
                    }
                }
                size_t cap = 0; double fe = 0;
                for (size_t i = 0; i < np; ++i) {
                    for (int ch = 0; ch < 3; ++ch) { double v = s1[i * 3 + ch] / std::max(1, ns[i]); rgb[i * 3 + ch] = (float)(v != v ? 0.0 : std::min(std::max(v, 0.0), 65504.0)); }  // finite, >= 0: mirrors the nan_to_num().clip(0) in train/denoiser.py
                    sppSum += ns[i]; sppMax = std::max(sppMax, ns[i]);
                    if (adapt) { double e = pixErr(i); if (e > g_refNoise) { ++cap; fe = std::max(fe, e); } }
                }
                capSum += (double)cap / np; errMax = std::max(errMax, fe);
                fwrite(rgb.data(), 4, rgb.size(), f);
                ShowRefPreview(rgb);
            }
            g_ovJit = false; g_maskOn = 0; g_clampMax = 60.f; g_noPresent = false; fclose(f);
            {
                const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - tRef).count();
                const double avgSpp = sppSum / ((double)np * refFrames), capFrac = capSum / refFrames;
                printf("  ref: avg %.0f spp, max %d, %.1f batches/frame, %.3f%% pixels capped above noise %.4f (worst %.4f), %.1f s\n", avgSpp, sppMax, (double)batchesTot / refFrames, capFrac * 100, g_refNoise, errMax, secs);
                char mn[512]; sprintf_s(mn, "%s\\s%d_meta.txt", dir.c_str(), sq); FILE* mf = nullptr; fopen_s(&mf, mn, "a");
                if (mf) { fprintf(mf, "refNoise %g\nrefSppAvg %.0f\nrefSppMax %d\nrefCapFrac %.6f\nrefSecs %.1f\n", g_refNoise, avgSpp, sppMax, capFrac, secs); fclose(mf); }
            }
            } // !g_dumpReuseRef
            // noisy 1-spp renders at each scale (raw path tracer outputs, no denoiser)
            for (float sc : scales) {
                mode = 1; g_scaleOverride = sc; g_skipDn = !g_dumpDn; g_spp = 1;
                if (g_dumpDn && g_denoiser == 1) {  // DLSS-RR ignores the scale override: use the preset closest to the requested scale
                    static const float ds[] = { 1.0f, 1.5f, 1.72f, 2.0f, 3.0f };
                    mode = 0; for (int m = 1; m < 5; ++m) if (fabsf(ds[m] - sc) < fabsf(ds[mode] - sc)) mode = m;
                }
                Configure();
                sprintf_s(name, "%s\\s%d_x%g.bin", dir.c_str(), sq, sc);
                fopen_s(&f, name, "wb"); if (!f) { printf("Cannot write %s\n", name); return 2; } WriteHdr(f, frames, renderW, renderH, g_dispW, g_dispH);
                FILE* fd = nullptr; if (g_dumpDn) { sprintf_s(name, "%s\\s%d_x%g_dn.bin", dir.c_str(), sq, sc); fopen_s(&fd, name, "wb"); }
                frameIdx = 0; havePrev = false;
                for (int fr = 0; fr < frames; ++fr) {
                    SetPose(traj[fr]); animT = fr * animDt; Render(true);
                    float j[2] = { dbg.jx, dbg.jy }; fwrite(j, 4, 2, f);
                    for (RB* r : { &rbCol, &rbDif, &rbSpec, &rbNrm, &rbDepth, &rbMv, &rbExpZ }) { auto d = ReadRB(*r); fwrite(d.data(), 1, d.size(), f); }
                    if (fd) { auto d = ReadRB(rbDn); fwrite(d.data(), 1, d.size(), fd); }
                    if (g_dumpPool && fr == 0 && useTfSR) {
                        // debug: whole denoiser activation pool after frame 0 + SR tensor offsets (float4 units)
                        VkDeviceSize sz = 0; { VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev, dnPool.b, &mr); sz = mr.size; }
                        Buf hb = MakeBuffer(sz, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true);
                        BeginCmd(); VkBufferCopy bc = { 0, 0, sz }; vkCmdCopyBuffer(cmd, dnPool.b, hb.b, 1, &bc); EndCmd();
                        sprintf_s(name, "%s\\s%d_x%g_pool.bin", dir.c_str(), sq, sc); FILE* fp; fopen_s(&fp, name, "wb");
                        uint32_t hdr[16] = { (uint32_t)useMma, srXR, srTA, srE0, srD1, srT0, srG4, srG, dnOffTk, srU1, srU0, srZ, dnOffX, dnOffOut, renderW, renderH };
                        fwrite(hdr, 4, 16, fp); fwrite(hb.map, 1, (size_t)sz, fp); fclose(fp); FreeBuf(hb);
                    }
                }
                fclose(f); if (fd) fclose(fd);
            }
            g_scaleOverride = 0;
        }
        printf("Dump complete: %s\n", dir.c_str());
        return 0;
    }

    float prevMeanLuma = 0;
    void Shutdown() {
        Flush();
        ReleaseDlss();
        if (ngxReady) { if (ngxCaps) NVSDK_NGX_VULKAN_DestroyParameters(ngxCaps); NVSDK_NGX_VULKAN_Shutdown1(dev); }
    }
};

static std::string ExeDir()
{
    char p[MAX_PATH]; GetModuleFileNameA(nullptr, p, MAX_PATH); std::string s = p; return s.substr(0, s.find_last_of("\\/") + 1);
}

int main(int argc, char** argv)
{
    setvbuf(stdout, nullptr, _IONBF, 0);
    bool debug = false, noDlss = false; int frames = -1; std::string shot; bool autoCamStart = false; int startMode = 1;
    int testLong = 0; bool test = false, testStatic = false, saveFrames = true, showBatch = false, forceHidden = false; uint32_t frame0 = 0; int testFrames = 120, testHold = 24; std::string outDir = "test_out";
    std::string dumpDir; int dumpSeqs = 8, dumpSeed = 1, dumpFrames = 32, dumpSpp = 32; std::vector<float> dumpScales;
    std::string batchFile;
    // argument parser, reused by --batch: every line of the batch file is one pass parsed on top of the command-line state
    auto parseArgs = [&](int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--debug") debug = true;
        else if (a == "--batch" && i + 1 < argc) batchFile = argv[++i];  // diagnostic: run one --frames/--seq capture per line in one process (avoids the scene load per run)
        else if (a == "--no-dlss") noDlss = true;
        else if (a == "--w" && i + 1 < argc) g_dispW = atoi(argv[++i]);
        else if (a == "--h" && i + 1 < argc) g_dispH = atoi(argv[++i]);
        else if (a == "--frames" && i + 1 < argc) frames = atoi(argv[++i]);
        else if (a == "--shot" && i + 1 < argc) shot = argv[++i];
        else if (a == "--mode" && i + 1 < argc) startMode = atoi(argv[++i]);
        else if (a == "--test") test = true;
        else if (a == "--test-static") testStatic = true;
        else if (a == "--show") showBatch = true;
        else if (a == "--hidden") forceHidden = true;  // --frames/--shot captures without a visible window
        else if (a == "--spp" && i + 1 < argc) g_spp = (uint32_t)std::max(1, atoi(argv[++i]));
        else if (a == "--no-dither") g_dither = false;
        else if (a == "--test-long" && i + 1 < argc) testLong = atoi(argv[++i]);
        else if (a == "--test-live") g_liveCam = true;
        else if (a == "--frame-ms" && i + 1 < argc) g_forceFrameMs = (float)atof(argv[++i]);
        else if (a == "--fixed-dt" && i + 1 < argc) g_fixedDt = (float)atof(argv[++i]);
        else if (a == "--frame0" && i + 1 < argc) frame0 = (uint32_t)atoi(argv[++i]);  // starting frame index (changes the sample RNG stream)
        else if (a == "--mirror-psr") g_mirrorPsr = true;
        else if (a == "--no-mirror-psr") g_mirrorPsr = false;
        else if (a == "--psr-any") g_psrPlanar = false;
        else if (a == "--cam-vel" && i + 1 < argc) g_camVelOn = sscanf_s(argv[++i], "%f,%f,%f,%f", &g_camVel[0], &g_camVel[1], &g_camVel[2], &g_camVel[3]) >= 3;
        else if (a == "--cam-vel-frames" && i + 1 < argc) g_camVelFrames = atoi(argv[++i]);
        else if (a == "--guide-abl" && i + 1 < argc) g_guideAbl = (uint32_t)atoi(argv[++i]);
        else if (a == "--reset-every" && i + 1 < argc) g_resetEvery = atoi(argv[++i]);
        else if (a == "--seq-from" && i + 1 < argc) g_seqFrom = atoi(argv[++i]);
        else if (a == "--clamp" && i + 1 < argc) g_clampMax = (float)atof(argv[++i]);  // path-tracer firefly clamp for non-tfsr denoisers (tfsr uses min(this, --tfsr-clamp))
        else if (a == "--cam-osc" && i + 1 < argc) g_camOscOn = sscanf_s(argv[++i], "%f,%f", &g_camOsc[0], &g_camOsc[1]) == 2;
        else if (a == "--cam-jump" && i + 1 < argc) g_camJumpOn = sscanf_s(argv[++i], "%f,%f,%f", &g_camJump[0], &g_camJump[1], &g_camJump[2]) == 3 && g_camJump[2] >= 1;
        else if (a == "--pose" && i + 1 < argc) g_poseOn = sscanf_s(argv[++i], "%f,%f,%f,%f,%f", &g_pose[0], &g_pose[1], &g_pose[2], &g_pose[3], &g_pose[4]) == 5;
        else if (a == "--seq" && i + 1 < argc) g_seqDir = argv[++i];
        else if (a == "--seq-aux") g_seqAux = true;
        else if (a == "--seq-raw") g_seqRaw = true;
        else if (a == "--hbias" && i + 1 < argc) g_hBias = (float)atof(argv[++i]);
        else if (a == "--cbias" && i + 1 < argc) g_cBias = (float)atof(argv[++i]);
        else if (a == "--cta" && i + 1 < argc) g_cta = (float)atof(argv[++i]);
        else if (a == "--neut" && i + 1 < argc) g_neut = (uint32_t)atoi(argv[++i]);
        else if (a == "--cage" && i + 1 < argc) g_cAge = (float)atof(argv[++i]);
        else if (a == "--dhist" && i + 1 < argc) g_dHist = atoi(argv[++i]);
        else if (a == "--dscale" && i + 1 < argc) g_dScale = (float)atof(argv[++i]);
        else if (a == "--dslope" && i + 1 < argc) g_dSlope = (float)atof(argv[++i]);
        else if (a == "--cstale" && i + 1 < argc) g_cStale = (float)atof(argv[++i]);
        else if (a == "--cspec" && i + 1 < argc) g_cSpec = (float)atof(argv[++i]);
        else if (a == "--cgate" && i + 1 < argc) g_cGate = (float)atof(argv[++i]);
        else if (a == "--cgateh" && i + 1 < argc) g_cGateH = (float)atof(argv[++i]);
        else if (a == "--test-path-scale" && i + 1 < argc) g_testPathScale = (float)atof(argv[++i]);
        else if (a == "--jitter-phases" && i + 1 < argc) g_jitterPhases = (uint32_t)atoi(argv[++i]);
        else if (a == "--test-frames" && i + 1 < argc) testFrames = atoi(argv[++i]);
        else if (a == "--test-hold" && i + 1 < argc) testHold = atoi(argv[++i]);
        else if (a == "--out" && i + 1 < argc) outDir = argv[++i];
        else if (a == "--no-save") saveFrames = false;
        else if (a == "--jitter-sign" && i + 2 < argc) { g_jsx = (float)atof(argv[++i]); g_jsy = (float)atof(argv[++i]); }
        else if (a == "--denoiser" && i + 1 < argc) { std::string v = argv[++i]; g_denoiser = v == "dlss" ? 1 : v == "none" ? 2 : (v == "transformer" || v == "tf") ? 3 : (v == "tfsr" || v == "tf-sr") ? 5 : v == "svgf" ? 4 : 0; if (v == "tfsr" || v == "tf-sr") g_tfsrModel = "denoiser_tfsr.bin"; if (v == "tfsr10" || v == "tf-sr10") { g_denoiser = 5; g_tfsrModel = "denoiser_tfsr_v10.bin"; } if (v == "tfsr11" || v == "tf-sr11") { g_denoiser = 5; g_tfsrModel = "denoiser_tfsr_v11.bin"; } if (v == "tfsr11b" || v == "tf-sr11b") { g_denoiser = 5; g_tfsrModel = "denoiser_tfsr_v11b.bin"; } if (v == "tfsr11c" || v == "tf-sr11c") { g_denoiser = 5; g_tfsrModel = "denoiser_tfsr_v11c.bin"; } if (v == "tfsr12" || v == "tf-sr12") { g_denoiser = 5; g_tfsrModel = "denoiser_tfsr_v12.bin"; } if (v == "tfsr13" || v == "tf-sr13") { g_denoiser = 5; g_tfsrModel = "denoiser_tfsr_v13.bin"; } if (v == "tfsr15" || v == "tf-sr15") { g_denoiser = 5; g_tfsrModel = "denoiser_tfsr_v15.bin"; } if (v == "tfsr16" || v == "tf-sr16") { g_denoiser = 5; g_tfsrModel = "denoiser_tfsr_v16.bin"; } if (v == "tfsr17" || v == "tf-sr17") { g_denoiser = 5; g_tfsrModel = "denoiser_tfsr_v17.bin"; } if (v == "tfsr30" || v == "tf-sr30") { g_denoiser = 5; g_tfsrModel = "denoiser_tfsr_v30.bin"; g_cGate = 20.001f; g_cGateH = 0.10f; g_cAge = 16.0f; g_cSpec = 4.5f; } if (v == "tfsr60" || v == "tf-sr60") { g_denoiser = 5; g_tfsrModel = "denoiser_tfsr_v60a.bin"; } }
        else if (a == "--scale" && i + 1 < argc) g_scaleOverride = (float)atof(argv[++i]);
        else if (a == "--dump" && i + 1 < argc) dumpDir = argv[++i];
        else if (a == "--dump-seqs" && i + 1 < argc) dumpSeqs = atoi(argv[++i]);
        else if (a == "--dump-seed" && i + 1 < argc) dumpSeed = atoi(argv[++i]);
        else if (a == "--dump-frames" && i + 1 < argc) dumpFrames = atoi(argv[++i]);
        else if (a == "--ref-clamp" && i + 1 < argc) g_refClamp = (float)atof(argv[++i]);
        else if (a == "--tfsr-model" && i + 1 < argc) g_tfsrModel = argv[++i];  // transformer-SR weight file (absolute, or relative to the exe dir)
        else if (a == "--tfsr-clamp" && i + 1 < argc) g_tfsrClamp = (float)atof(argv[++i]);
        else if (a == "--dump-spp" && i + 1 < argc) dumpSpp = atoi(argv[++i]);
        else if (a == "--ref-noise" && i + 1 < argc) g_refNoise = (float)atof(argv[++i]);
        else if (a == "--ref-batch" && i + 1 < argc) g_refBatch = std::max(1, atoi(argv[++i]));
        else if (a == "--ref-min-spp" && i + 1 < argc) g_refMinSpp = std::max(1, atoi(argv[++i]));
        else if (a == "--dump-scales" && i + 1 < argc) { std::string s = argv[++i]; size_t p = 0; while (p < s.size()) { size_t q = s.find(',', p); if (q == std::string::npos) q = s.size(); dumpScales.push_back((float)atof(s.substr(p, q - p).c_str())); p = q + 1; } }
        else if (a == "--dump-verify") g_dumpDn = true;
        else if (a == "--dump-reuse-ref") g_dumpReuseRef = true;
        else if (a == "--ref-rng" && i + 1 < argc) g_refRng = (uint32_t)atoi(argv[++i]);
        else if (a == "--dump-pool") g_dumpPool = true;
        else if (a == "--dump-fast") g_dumpFast = true;
        else if (a == "--dump-slow") g_dumpSlow = true;
        else if (a == "--dump-focus") g_dumpFocus = true;
        else if (a == "--dump-pan") g_dumpPan = true;
        else if (a == "--dump-mirror" && i + 1 < argc) g_panMirrorW = (float)atof(argv[++i]);
        else if (a == "--dump-static") g_dumpStatic = true;
        else if (a == "--dump-anim") g_dumpAnim = true;
        else if (a == "--dump-anim-objs") g_dumpAnim = g_dumpAnimObjs = true;
        else if (a == "--anim" && i + 1 < argc) g_animSeed = _atoi64(argv[++i]);
        else if (a == "--fp32") g_mma = false;
        else if (a == "--int8") g_int8 = true;
        else if (a == "--fp16") g_int8 = false;
        else if (a == "--no-svgf-taa") g_svTaa = false;
        else if (a == "--dnfix" && i + 1 < argc) g_dnFix = (g_dnFix & 0x38) | ((uint32_t)atoi(argv[++i]) & 3);
        else if (a == "--p0" && i + 1 < argc) g_dnFix = (g_dnFix & 0xC3) | ((uint32_t)atoi(argv[++i]) & 0x38);  // v15 P0 preview: 8 synth, 16 raw, 32 est
        else if (a == "--tcl" && i + 1 < argc) { const uint32_t tl = (uint32_t)atoi(argv[++i]) & 3; g_dnFix = (g_dnFix & ~0xC0u) | (tl == 0 ? 0u : tl == 1 ? 64u : 192u); }  // v15 A: temporal history-variance clamp, k 1.5 / 3.0
        else if (a == "--awa" && i + 1 < argc) { const uint32_t wa = (uint32_t)atoi(argv[++i]) & 3; g_afA = wa == 0 ? 0u : wa == 1 ? 8u : 16u; }  // v15 level-0 centre-boost alpha: 0 off, 1 = 0.7, 2 = 0.4
        else if (a == "--hgate" && i + 1 < argc) { g_dnFix = (g_dnFix & ~4u) | (atoi(argv[++i]) ? 4u : 0u); }  // v19: gated history-median (learned dead-zone ramp) in DnFinalSR10
        else if (a == "--drop" && i + 1 < argc) g_drop = (g_drop & ~127u) | ((uint32_t)atoi(argv[++i]) & 127);
        else if (a == "--abl" && i + 1 < argc) g_abl = (uint32_t)atoi(argv[++i]);
        else if (a == "--mv-decay" && i + 1 < argc) g_mvDecay = (float)atof(argv[++i]);
        else if (a == "--dshow" && i + 1 < argc) g_drop = (g_drop & 127u) | (((uint32_t)atoi(argv[++i]) & 15) << 8);
		else if (a == "--hmed" && i + 1 < argc) { g_hmed = (uint32_t)atoi(argv[++i]); g_dnFix = (g_dnFix & ~(16384u | 32768u | 65536u)) | (g_hmed >= 5 ? 32768u : (g_hmed == 2 ? 65536u : (g_hmed ? 16384u : 0u))); }  // v18 B history median
        else if (a == "--dbg" && i + 1 < argc) { const uint32_t db = (uint32_t)atoi(argv[++i]); g_dnFix = (g_dnFix & ~(131072u | 262144u | 524288u | 1048576u | 2097152u | 4194304u | 8388608u | 16777216u | 33554432u | 67108864u | 134217728u | 268435456u | 536870912u | 1073741824u)) | (db >= 1 && db <= 4 ? (131072u << (db - 1)) : (db == 5 ? 2097152u : (db == 6 ? 4194304u : (db == 7 ? 8388608u : (db == 8 ? 16777216u : (db == 9 ? 33554432u : (db == 10 ? 67108864u : (db == 11 ? 134217728u : (db == 12 ? 268435456u : (db == 13 ? 536870912u : (db == 14 ? 1073741824u : (db == 15 ? 201326592u : 0u)))))))))))); }  // v18 debug candidate dump
        else if (a == "--srob" && i + 1 < argc) g_srob = (uint32_t)atoi(argv[++i]) % 5;  // v18 A: 0 off, 1 median, 2 trim-mean
        else if (a == "--sf" && i + 1 < argc) { const uint32_t sf = (uint32_t)atoi(argv[++i]) & 31; g_dnFix = (g_dnFix & ~(512u | 1024u | 2048u | 4096u | 8192u)) | ((sf & 1) ? 512u : 0u) | ((sf & 2) ? 1024u : 0u) | ((sf & 4) ? 2048u : 0u) | ((sf & 8) ? 4096u : 0u) | ((sf & 16) ? 8192u : 0u); }  // v15 isolated-speck filter
        else if (a == "--bench" && i + 1 < argc) g_bench = atoi(argv[++i]);
        else if (a == "--auto") {}
        else if (a == "--autocam") autoCamStart = true;   // start with the auto-camera flythrough on (for --frames/--shot captures in motion)
        else if (a == "--scene" && i + 1 < argc) g_sceneArg = argv[++i];
        else if (a == "--env" && i + 1 < argc) g_envArg = argv[++i];
        else if (a == "--env-scale" && i + 1 < argc) g_envScaleArg = (float)atof(argv[++i]);
        else if (a == "--env-rot" && i + 1 < argc) { g_envRot = (float)atof(argv[++i]); g_envRotFixed = true; }
        else if (a == "--tex-max" && i + 1 < argc) g_texMax = atoi(argv[++i]);
        else if (a == "--scene-scale" && i + 1 < argc) g_sceneScale = (float)atof(argv[++i]);
        else if (a == "--pre-exposure" && i + 1 < argc) g_expArg = (float)atof(argv[++i]);
        else if (a == "--measure-exposure") g_measureExp = true;
        else if (a == "--assets" && i + 1 < argc) g_assets = argv[++i];
    }
    };
    parseArgs(argc, argv);
    if (g_assets.empty()) { g_assets = ExeDir() + "..\\assets"; }
    printf("Controls: WASD/QE move (Shift fast), hold RMB to look, P auto-camera, T = cycle denoiser (custom conv / transformer / transformer-SR / DLSS / SVGF+FSR1 / none = bilinear), 0 = off at full res, 1-5 = DLAA/Quality/Balanced/Perf/UltraPerf,\n          +/- exposure, G = cycle learned-denoiser history fix (4-tap/fast clip), Y = SVGF+FSR1 TAA on/off,\n          C = motion-flicker fix on/off (transformer-SR), R = glossy anti-smear release (partial/full/off), B bounces, F12 screenshot, Esc quit\n");
    try {
        HINSTANCE hi = GetModuleHandle(nullptr);
        WNDCLASSA wc = {}; wc.lpfnWndProc = WndProc; wc.hInstance = hi; wc.lpszClassName = "PTWnd"; wc.hCursor = LoadCursor(nullptr, IDC_ARROW); RegisterClassA(&wc);
        RECT rc = { 0, 0, (LONG)g_dispW, (LONG)g_dispH }; AdjustWindowRect(&rc, WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX, FALSE);
        g_hidden = forceHidden || !showBatch && (test || testStatic || testLong || g_bench || !dumpDir.empty());
        g_hwnd = CreateWindowA("PTWnd",         "Path Tracer", WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX | (g_hidden ? 0 : WS_VISIBLE), CW_USEDEFAULT, CW_USEDEFAULT, rc.right - rc.left, rc.bottom - rc.top, nullptr, nullptr, hi, nullptr);

        App app; std::string dir = ExeDir();
        app.InitVulkan(g_hwnd, debug, !noDlss); app.InitScene(); app.InitPipelines(dir);
        app.mode = startMode;
        app.LoadDnWeights(dir + "denoiser.bin"); app.LoadDnTfWeights(dir + "denoiser_tf.bin"); app.LoadDnTfSRWeights(dir + g_tfsrModel);
        if (g_denoiser == 5 && !app.dnSROk) { g_denoiser = app.dnTfOk ? 3 : 0; printf("%s not found - using the %s denoiser instead.\n", g_tfsrModel.c_str(), g_denoiser == 3 ? "transformer" : "conv U-Net"); }
        if (!noDlss && app.rayQueryHw) {
            try { app.InitNGX(dir); }
            catch (std::exception& e) { printf("DLSS unavailable: %s\n", e.what()); }
        } else if (!noDlss) {
            printf("DLSS-RR skipped: Vulkan ray-query/acceleration-structure support is unavailable.\n");
        }
        app.captureAux = test || testStatic || !dumpDir.empty() || g_seqAux || g_seqRaw;
        app.Configure(); app.autoCam = autoCamStart;
        if (g_expArg > 0) app.preExp = g_expArg;
        else if (!app.scene.cornell) {
            app.preExp = app.MeasureExposure(); float best = app.g_lastLogAvg, bestE = app.preExp; Pose bp = app.scene.start;
            SRng r(99);
            for (int k = 0; k < 12 && best < App::kDarkView && !g_authoredCam; ++k) { // start view is unlit: try other spots
                XMFLOAT3 p; float y, pt; if (!app.placer.Spot(r, p, y, pt)) break;
                app.SetPose({ p.x, p.y, p.z, y, pt }); float e = app.MeasureExposure();
                if (app.g_lastLogAvg > best) { best = app.g_lastLogAvg; bestE = e; bp = { p.x, p.y, p.z, y, pt }; }
            }
            app.SetPose(bp); app.scene.start = bp; app.preExp = bestE;
            printf("Auto pre-exposure: %.3f (log-avg luminance %.4f)\n", app.preExp, best);
        }
        else if (g_measureExp) { float e = app.MeasureExposure(); printf("Cornell measured pre-exposure %.3f (log-avg luminance %.4f), using 1\n", e, app.g_lastLogAvg); }
        if (!dumpDir.empty()) { int rc = app.RunDump(dumpDir, dumpSeqs, dumpSeed, dumpFrames, dumpScales, dumpSpp); app.Shutdown(); return rc; }
        if (g_bench) { int rc = app.RunBench(g_bench); app.Shutdown(); return rc; }
        if (testLong) { int rc = app.RunLongStatic(testLong, outDir); app.Shutdown(); return rc; }
        if (testStatic) { int rc = app.RunStaticTest(48, 64, outDir, saveFrames); app.Shutdown(); return rc; }
        if (test) { int rc = app.RunTest(testFrames, testHold, outDir, saveFrames); app.Shutdown(); return rc; }

        auto last = std::chrono::steady_clock::now(), titleT = last; int fcount = 0; int framesRun = 0;
        const uint32_t frameIdx0 = app.frameIdx;
        app.frameIdx += frame0;
        if (g_poseOn) app.SetPose({ g_pose[0], g_pose[1], g_pose[2], g_pose[3], g_pose[4] });
        if (!g_seqDir.empty()) CreateDirectoryA(g_seqDir.c_str(), nullptr);
        // --batch: per-pass state is restored to the command-line values, then the pass line is parsed on top
        std::vector<std::string> batch; size_t batchPos = 0;
        if (!batchFile.empty()) { FILE* bf = nullptr; fopen_s(&bf, batchFile.c_str(), "r"); char ln[4096]; while (bf && fgets(ln, sizeof(ln), bf)) { std::string s = ln; while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) s.pop_back(); if (!s.empty() && s[0] != '#') batch.push_back(s); } if (bf) fclose(bf); }
        const auto base = std::make_tuple(frames, frame0, g_seqDir, g_seqFrom, g_camVelOn, std::vector<float>(g_camVel, g_camVel + 4), g_camVelFrames, g_resetEvery, g_poseOn, std::vector<float>(g_pose, g_pose + 5), g_clampMax, g_tfsrClamp, g_denoiser, std::vector<float>{ g_cGate, g_cGateH, g_cAge, g_cSpec }, g_spp, g_abl, g_guideAbl, g_mirrorPsr, g_psrPlanar);
        const Pose startPose = { app.camPos.x, app.camPos.y, app.camPos.z, app.yaw, app.pitch };
        auto startPass = [&]() {
            std::vector<float> cv, ps, cs;
            std::tie(frames, frame0, g_seqDir, g_seqFrom, g_camVelOn, cv, g_camVelFrames, g_resetEvery, g_poseOn, ps, g_clampMax, g_tfsrClamp, g_denoiser, cs, g_spp, g_abl, g_guideAbl, g_mirrorPsr, g_psrPlanar) = base;
            memcpy(g_camVel, cv.data(), sizeof(g_camVel)); memcpy(g_pose, ps.data(), sizeof(g_pose)); g_cGate = cs[0]; g_cGateH = cs[1]; g_cAge = cs[2]; g_cSpec = cs[3];
            std::vector<std::string> tok = { "pass" }; { size_t p = 0; const std::string& s = batch[batchPos]; while (p < s.size()) { size_t q = s.find(' ', p); if (q == std::string::npos) q = s.size(); if (q > p) tok.push_back(s.substr(p, q - p)); p = q + 1; } }
            std::vector<char*> av; for (auto& t : tok) av.push_back(&t[0]);
            printf("batch pass %zu/%zu: %s\n", batchPos + 1, batch.size(), batch[batchPos].c_str()); ++batchPos;
            parseArgs((int)av.size(), av.data());
            app.Configure();
            app.frameIdx = frameIdx0 + frame0; app.resetHistory = true; app.havePrev = false; app.camMotPx = app.prevCamMotPx = app.mvFloor = 0; app.animT = app.animLastT = 0;
            app.SetPose(g_poseOn ? Pose{ g_pose[0], g_pose[1], g_pose[2], g_pose[3], g_pose[4] } : startPose);
            if (!g_seqDir.empty()) CreateDirectoryA(g_seqDir.c_str(), nullptr);
            framesRun = 0;
        };
        if (!batch.empty()) startPass();
        MSG msg;
        while (!g_quit) {
            while (PeekMessage(&msg, nullptr, 0, 0, PM_REMOVE)) { TranslateMessage(&msg); DispatchMessage(&msg); }
            if (g_quit) break;
            auto now = std::chrono::steady_clock::now(); float dt = std::chrono::duration<float>(now - last).count(); last = now;
            const float stepDt = g_fixedDt > 0 ? g_fixedDt : std::min(dt, 0.1f);
            app.HandleKeys(); app.Update(stepDt);
            if (g_camVelOn && framesRun > 0 && (g_camVelFrames <= 0 || framesRun <= g_camVelFrames)) app.CamVel(stepDt);
            if (g_resetEvery > 0 && framesRun % g_resetEvery == 0) app.resetHistory = true;
            if (g_camOscOn) {
                static float oscYaw0 = app.yaw, oscT = 0;
                if (framesRun > 0) oscT += stepDt;
                app.yaw = oscYaw0 + g_camOsc[0] * sinf(6.2831853f * g_camOsc[1] * oscT);
            }
            if (g_camJumpOn && framesRun > 0 && framesRun % (int)g_camJump[2] == 0) {
                const float sg = ((framesRun / (int)g_camJump[2]) & 1) ? 1.0f : -1.0f;
                app.yaw += sg * g_camJump[0]; app.pitch += sg * g_camJump[1];
            }
            bool lastFrame = frames > 0 && framesRun + 1 >= frames;
            app.Render(app.shotRequested || (lastFrame && !shot.empty()) || !g_seqDir.empty());
            if (app.shotRequested) { app.shotRequested = false; app.SaveShot("screenshot.bmp"); }
            if (!g_seqDir.empty() && framesRun >= g_seqFrom) { char n[64]; sprintf_s(n, "\\frame_%04d.bmp", framesRun); app.SaveShot(g_seqDir + n); if (g_seqAux) { sprintf_s(n, "\\aux_%04d.bin", framesRun); app.SaveAux(g_seqDir + n); } }
            if (g_seqRaw && !g_seqDir.empty()) {
                static FILE *rawF = nullptr, *rawD = nullptr;
                if (framesRun == 0) {
                    if (rawF) fclose(rawF); if (rawD) fclose(rawD); rawF = rawD = nullptr;
                    fopen_s(&rawF, (g_seqDir + "\\raw.bin").c_str(), "wb"); fopen_s(&rawD, (g_seqDir + "\\raw_dn.bin").c_str(), "wb");
                    if (rawF) App::WriteHdr(rawF, (uint32_t)frames, app.renderW, app.renderH, g_dispW, g_dispH);
                }
                if (rawF) app.WriteRaw(rawF, rawD);
                if (lastFrame) { if (rawF) fclose(rawF); if (rawD) fclose(rawD); rawF = rawD = nullptr; }
            }
            ++fcount; ++framesRun;
            if (lastFrame) { if (!shot.empty()) app.SaveShot(shot); printf("capture: animT=%.4f spp=%u framesRun=%d\npose: %.6f,%.6f,%.6f,%.6f,%.6f\n", (double)app.animT, g_spp, framesRun, app.camPos.x, app.camPos.y, app.camPos.z, app.yaw, app.pitch); if (batchPos < batch.size()) { startPass(); continue; } break; }
            double el = std::chrono::duration<double>(now - titleT).count();
            if (el > 0.5) {
                char t[256]; sprintf_s(t, "PT | %s | %s %ux%u -> %ux%u | %.1f FPS (%.2f ms) | bounces %d | fix %u | T: toggle denoiser", (app.mode < 0 || app.noDn) ? "No denoiser (bilinear)" : app.useSvgf ? (g_svTaa ? "SVGF + FSR1 + TAA" : "SVGF + FSR1") : app.useTfSR ? "Transformer-SR (learned upscaling)" : app.useTf ? "Transformer denoiser" : app.useCustom ? "Custom learned denoiser" : "DLSS-RR", App::ModeName(app.mode), app.renderW, app.renderH, g_dispW, g_dispH, fcount / el, 1000.0 * el / fcount, app.bounces, g_dnFix);
                SetWindowTextA(g_hwnd, t); fcount = 0; titleT = now;
            }
        }
        app.Shutdown();
    } catch (std::exception& e) {
        printf("ERROR: %s\n", e.what());
        if (!g_hidden) MessageBoxA(nullptr, e.what(), "Error", MB_ICONERROR);
        return 1;
    }
    return 0;
}


















