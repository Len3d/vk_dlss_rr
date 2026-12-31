// Learned recurrent temporal denoiser + upscaler (small 3-level U-Net) for the path tracer.
// Runs at display resolution. All feature maps live in one float4 pool (plane-major: [plane][y][x]), weights in a second buffer.
// The exact same arithmetic is mirrored by train/denoiser.py (training) - keep both in sync.

struct PC {
    uint renderW, renderH, dispW, dispH;
    float jx, jy; uint reset, offX;
    uint offHist, offGuide, offOut, wOff;
    uint inW, inH, planesA, planesB;
    uint offA, offB, outW, outH;
    uint outPlanes, stride, up, act;
    uint bOff, p25, p26, p27;
};
[[vk::push_constant]] PC pc;

[[vk::binding(0, 0)]] RWStructuredBuffer<float4> gPool;
[[vk::binding(1, 0)]] StructuredBuffer<float4> gW;
[[vk::binding(2, 0)]] Texture2D<float4> gColor;
[[vk::binding(3, 0)]] Texture2D<float4> gDif;
[[vk::binding(4, 0)]] Texture2D<float4> gSpec;
[[vk::binding(5, 0)]] Texture2D<float4> gNrm;
[[vk::binding(6, 0)]] Texture2D<float4> gDepth;
[[vk::binding(7, 0)]] Texture2D<float4> gMotion;
[[vk::binding(8, 0)]] Texture2D<float4> gExpZ;
[[vk::binding(9, 0)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> oOut;

// The 1-spp colour is stored as rgba16f: a firefly above 65504 saturates to inf and a degenerate hit can leave NaN.
// Mirrors the nan_to_num(nan=0, posinf=65504, neginf=0) applied to the noisy input by train/denoiser.py.
float3 LoadCol(int2 p)
{
    float3 c = gColor.Load(int3(p, 0)).rgb;
    if (any(isnan(c))) c = 0;
    return min(max(c, 0.0), 65504.0);
}

// Gathers the current-frame sample nearest to every display pixel, warps the previous output onto it and builds the 24 input features.
// v18 B: edge-preserving robust value of the HISTORY field itself (3x3 or 5x5 order statistic on luma; the winning tap's own colour
// is returned so no colour is invented). The fireflies of v17 are carried by the recurrent state, not by any 1 spp candidate, so the
// history candidate has to be robustified where the state lives. A median only replaces an isolated 1-2 px excursion and keeps a
// contour step intact, and unlike a clamp it cannot leave a pedestal / halo behind.
float3 HistMed3(int2 g, uint W, int2 dmx)
{
    float3 v[9]; float l[9];
    [unroll] for (int jy = -1; jy <= 1; ++jy) [unroll] for (int jx = -1; jx <= 1; ++jx)
    {
        const int k = (jy + 1) * 3 + jx + 1;
        v[k] = gPool[pc.offHist + (uint)clamp(g.y + jy, 0, dmx.y) * W + (uint)clamp(g.x + jx, 0, dmx.x)].rgb;
        l[k] = dot(v[k], float3(0.299, 0.587, 0.114));
    }
    float3 r = v[4];
    [unroll] for (int k = 0; k < 9; ++k)
    {
        int rk = 0;
        [unroll] for (int j = 0; j < 9; ++j) if (j != k && (l[j] < l[k] || (l[j] == l[k] && j < k))) ++rk;
        if (rk == 4) r = v[k];
    }
    return r;
}
// v18 B2: GATED history median. The unconditional median removes the spikes but also flattens every 1-2 px detail, so it is only
// applied where the history value is an ISOLATED excursion: (a) brighter than the lower median of its 8 neighbours by >= 0.05 in
// log luma (~5%), (b) at or above the brightest neighbour (log -0.04), (c) no neighbour within 0.10 log (~10%) of it, i.e. the
// point does not sit on a line / edge / textured surface where a real 1-2 px feature always has a bright neighbour along itself.
// The replacement value is the colour of the median neighbour: a real pixel value, no far-field pull, no pedestal.
float3 HistBil(float2 pp, uint W, int2 dmx)
{
    const float2 q = pp - 0.5, q0 = floor(q), fr = q - q0;
    const int2 a = clamp(int2(q0), int2(0, 0), dmx), b = clamp(int2(q0) + 1, int2(0, 0), dmx);
    const float3 h00 = gPool[pc.offHist + (uint)(a.y * W + a.x)].rgb, h10 = gPool[pc.offHist + (uint)(a.y * W + b.x)].rgb;
    const float3 h01 = gPool[pc.offHist + (uint)(b.y * W + a.x)].rgb, h11 = gPool[pc.offHist + (uint)(b.y * W + b.x)].rgb;
    return lerp(lerp(h00, h10, fr.x), lerp(h01, h11, fr.x), fr.y);
}
float3 HistRob3(float2 pp, uint W, int2 dmx, float3 hist)
{
    const float3 LW = float3(0.299, 0.587, 0.114);
    float3 v[8]; float l[8];
    int n = 0;
    [unroll] for (int jy = -1; jy <= 1; ++jy) [unroll] for (int jx = -1; jx <= 1; ++jx)
    {
        if (jx == 0 && jy == 0) continue;
        v[n] = HistBil(pp + float2(jx, jy), W, dmx);   // same subpixel phase as the centre sample
        l[n] = dot(v[n], LW); n++;
    }
    float3 med = v[3];
    [unroll] for (int k = 0; k < 8; ++k)
    {
        int rk = 0;
        [unroll] for (int j = 0; j < 8; ++j) if (j != k && (l[j] < l[k] || (l[j] == l[k] && j < k))) ++rk;
        if (rk == 3) med = v[k];
    }
    // neighbour order: 0(-1,-1) 1(-1,0) 2(-1,1) 3(0,-1) 4(0,1) 5(1,-1) 6(1,0) 7(1,1)
    const float lm = dot(med, LW), lc = dot(hist, LW), TL = 0.05, TM = 0.12;
    // line / ridge protection: a real 1-2 px wide feature always has a partner along its own axis at (almost) the same level, so any
    // of the 4 axes with both opposite neighbours within TL of the centre marks the point as structure, not as an isolated spike
    bool prot = (l[1] >= lc - TL && l[6] >= lc - TL) || (l[3] >= lc - TL && l[4] >= lc - TL) ||
                (l[0] >= lc - TL && l[7] >= lc - TL) || (l[2] >= lc - TL && l[5] >= lc - TL);
    float w = saturate((lc - lm - TM) / 0.06);
    if (prot) w = 0;
    if (w <= 0.002) return hist;
    // replacement value: 5x5 order statistic, so a 2-3 px bump (whose own 3x3 median still sits inside the bump) is covered too
    float3 v5[25]; float l5[25];
    [unroll] for (int jy5 = -2; jy5 <= 2; ++jy5) [unroll] for (int jx5 = -2; jx5 <= 2; ++jx5)
    {
        const int k5 = (jy5 + 2) * 5 + jx5 + 2;
        v5[k5] = HistBil(pp + float2(jx5, jy5), W, dmx); l5[k5] = dot(v5[k5], LW);
    }
    float3 r5 = v5[12];
    [unroll] for (int k6 = 0; k6 < 25; ++k6)
    {
        int rk6 = 0;
        [unroll] for (int j6 = 0; j6 < 25; ++j6) if (j6 != k6 && (l5[j6] < l5[k6] || (l5[j6] == l5[k6] && j6 < k6))) ++rk6;
        if (rk6 == 12) r5 = v5[k6];
    }
    return lerp(hist, r5, w);
}
float3 HistMed5(int2 g, uint W, int2 dmx)
{
    float3 v[25]; float l[25];
    [unroll] for (int jy = -2; jy <= 2; ++jy) [unroll] for (int jx = -2; jx <= 2; ++jx)
    {
        const int k = (jy + 2) * 5 + jx + 2;
        v[k] = gPool[pc.offHist + (uint)clamp(g.y + jy, 0, dmx.y) * W + (uint)clamp(g.x + jx, 0, dmx.x)].rgb;
        l[k] = dot(v[k], float3(0.299, 0.587, 0.114));
    }
    float3 r = v[12];
    [unroll] for (int k = 0; k < 25; ++k)
    {
        int rk = 0;
        [unroll] for (int j = 0; j < 25; ++j) if (j != k && (l[j] < l[k] || (l[j] == l[k] && j < k))) ++rk;
        if (rk == 12) r = v[k];
    }
    return r;
}

float3 Med25(float3 v[25])
{
    float l[25];
    [unroll] for (int k = 0; k < 25; ++k) l[k] = dot(v[k], float3(0.299, 0.587, 0.114));
    float3 r = v[12];
    [unroll] for (int k2 = 0; k2 < 25; ++k2)
    {
        int rk = 0;
        [unroll] for (int j = 0; j < 25; ++j) if (j != k2 && (l[j] < l[k2] || (l[j] == l[k2] && j < k2))) ++rk;
        if (rk == 12) r = v[k2];
    }
    return r;
}

// v19: learned-dead-zone history-median gate (train/denoiser.py, --hgate). f0 = log-luma of the history sample minus the median
// of its 8 display-res neighbours; q = a0 * f0 and g = saturate((q - 0.6) / 0.5), so a flat area gets EXACTLY 0 (the v17 function
// is untouched where nothing is wrong) and only an isolated excursion (>= 2.1x above its own neighbourhood median) is replaced by
// the median of the history field. The replacement takes the colour of the neighbour whose luma is the median - no new colour is
// invented - mixed by g. a0 is the learned slope (v19 run: 0.80).
static const float HG_A0 = 0.80;   // learned slope on f0
static const float HG_B = 0.35;    // fixed knee
static const float HG_W = 0.30;    // fixed ramp width
// v19 C: the baseline is the RENDER-res 3x3 sample level, not a display-res neighbourhood. Measured on bl_bathroom2:
// at a visible firefly the accumulated history is only ~5% (log 0.05) above its 5x5 display neighbourhood - the spike blob
// is 2x2 display pixels and the neighbours are the same bright render pixel - but 0.8..1.5 log units above the median of
// the 3x3 render samples around it, because those are 9 different scene samples (firefly detection is strong at render res).
// f0 = log-luma(history) - median(log-luma(3x3 render samples)); the replacement is still the 5x5 median of the history field.
float3 HistGate(float3 hist, int2 g, uint W, int2 dmx, out float gout, int2 s, int2 smax)
{
    // 5x5 display-res median of the history field: the colour that replaces the spike
    float3 v[25]; float l[25];
    [unroll] for (int jy = -2; jy <= 2; ++jy) [unroll] for (int jx = -2; jx <= 2; ++jx)
    {
        const int k = (jy + 2) * 5 + jx + 2;
        v[k] = gPool[pc.offHist + (uint)clamp(g.y + jy, 0, dmx.y) * W + (uint)clamp(g.x + jx, 0, dmx.x)].rgb;
        l[k] = dot(v[k], float3(0.299, 0.587, 0.114));
    }
    float3 mcol = v[12];
    [unroll] for (int k2 = 0; k2 < 25; ++k2)
    {
        int rk = 0;
        [unroll] for (int j2 = 0; j2 < 25; ++j2) if (j2 != k2 && (l[j2] < l[k2] || (l[j2] == l[k2] && j2 < k2))) ++rk;
        if (rk == 12) mcol = v[k2];
    }
    // render-res 3x3 sample level
    float sl[9];
    [unroll] for (int ry = -1; ry <= 1; ++ry) [unroll] for (int rx = -1; rx <= 1; ++rx)
    {
        const int k3 = (ry + 1) * 3 + rx + 1;
        sl[k3] = dot(log(1.0 + max(LoadCol(clamp(s + int2(rx, ry), int2(0, 0), smax)), 0)), float3(0.299, 0.587, 0.114));
    }
    float sm = sl[4];
    [unroll] for (int k4 = 0; k4 < 9; ++k4)
    {
        int rk2 = 0;
        [unroll] for (int j4 = 0; j4 < 9; ++j4) if (j4 != k4 && sl[j4] < sl[k4]) ++rk2;
        if (rk2 == 4) sm = sl[k4];
    }
    const float f0 = dot(hist, float3(0.299, 0.587, 0.114)) - sm;
    const float gg = saturate((HG_A0 * f0 - HG_B) / HG_W);
    gout = gg;
    if (gg <= 0.0) return hist;
    return lerp(hist, mcol, gg);
}

// A display-res log-radiance plane at the reprojected position (q0 = floor(pp - 0.5), fr = its fraction, a / b = the clamped bilinear
// taps): bilinear, or with cr the 16-tap Catmull-Rom clamped to the 4 bilinear taps (same arithmetic as the history in DnPrep)
float3 HistResample(uint off, float2 q0, float2 fr, int2 a, int2 b, int2 dmax, uint W, bool cr)
{
    const float3 h00 = gPool[off + a.y * W + a.x].rgb, h10 = gPool[off + a.y * W + b.x].rgb;
    const float3 h01 = gPool[off + b.y * W + a.x].rgb, h11 = gPool[off + b.y * W + b.x].rgb;
    if (!cr) return lerp(lerp(h00, h10, fr.x), lerp(h01, h11, fr.x), fr.y);
    float wx[4] = { fr.x * (-0.5 + fr.x * (1.0 - 0.5 * fr.x)), 1.0 + fr.x * fr.x * (-2.5 + 1.5 * fr.x), fr.x * (0.5 + fr.x * (2.0 - 1.5 * fr.x)), fr.x * fr.x * (-0.5 + 0.5 * fr.x) };
    float wy[4] = { fr.y * (-0.5 + fr.y * (1.0 - 0.5 * fr.y)), 1.0 + fr.y * fr.y * (-2.5 + 1.5 * fr.y), fr.y * (0.5 + fr.y * (2.0 - 1.5 * fr.y)), fr.y * fr.y * (-0.5 + 0.5 * fr.y) };
    float3 hc = 0;
    [unroll] for (int j = 0; j < 4; ++j)
    {
        uint ry = (uint)clamp((int)q0.y + j - 1, 0, dmax.y) * W; float3 row = 0;
        [unroll] for (int i = 0; i < 4; ++i) row += wx[i] * gPool[off + ry + (uint)clamp((int)q0.x + i - 1, 0, dmax.x)].rgb;
        hc += wy[j] * row;
    }
    return clamp(hc, min(min(h00, h10), min(h01, h11)), max(max(h00, h10), max(h01, h11)));
}

[numthreads(8, 8, 1)]
void DnPrep(uint3 tid : SV_DispatchThreadID)
{
    // p27 bit8 (transformer-SR): one output per RENDER pixel at its own jittered sample position (X has render-res planes)
    const bool rmode = (pc.p27 & 256) != 0;
    const uint oW = rmode ? pc.renderW : pc.dispW, oH = rmode ? pc.renderH : pc.dispH;
    if (tid.x >= oW || tid.y >= oH) return;
    const float DSC = pc.wOff != 0 ? asfloat(pc.wOff) : 20.0;  // --dscale: relative depth difference scale of the disocclusion test
    const float2 dsz = float2(pc.dispW, pc.dispH), rsz = float2(pc.renderW, pc.renderH);
    const int2 dmax = int2(pc.dispW - 1, pc.dispH - 1);
    float2 t, o; int2 s;
    if (rmode) { s = int2(tid.xy); t = float2(tid.xy) + 0.5 + float2(pc.jx, pc.jy); o = float2(pc.jx, pc.jy); }
    else
    {
        t = (float2(tid.xy) + 0.5) * rsz / dsz;
        float2 u = t - float2(pc.jx, pc.jy);
        s = clamp(int2(floor(u)), int2(0, 0), int2(pc.renderW - 1, pc.renderH - 1));
        o = (float2(s) + 0.5) - u;
    }

    float3 col = LoadCol(s);
    float3 dif = gDif.Load(int3(s, 0)).rgb;
    float3 spc = gSpec.Load(int3(s, 0)).rgb;
    float4 nr = gNrm.Load(int3(s, 0));
    float depth = gDepth.Load(int3(s, 0)).x;
    float2 mv = gMotion.Load(int3(s, 0)).xy;
    float ez = gExpZ.Load(int3(s, 0)).x;
    // --dslope (p12 as float): the previous depth is read at the nearest guide pixel, up to ~1 render px from the exact reprojected
    // point, so on a slanted surface |z_prev - ez| / ez reaches one pixel's depth step with no disocclusion. Subtract that slack, measured
    // as the SMALLER one-sided depth step per axis: equal on both sides of a plane, ~0 on the flat side of a silhouette, so a real depth
    // step (thin plate in front of a wall) is still caught while a tight --dscale no longer rejects grazing walls / floors.
    float dtol = 0.0;
    if (pc.inW != 0)
    {
        const int2 rmx = int2(pc.renderW - 1, pc.renderH - 1);
        const float zl = gDepth.Load(int3(clamp(s + int2(-1, 0), int2(0, 0), rmx), 0)).x, zr = gDepth.Load(int3(clamp(s + int2(1, 0), int2(0, 0), rmx), 0)).x;
        const float zu = gDepth.Load(int3(clamp(s + int2(0, -1), int2(0, 0), rmx), 0)).x, zd = gDepth.Load(int3(clamp(s + int2(0, 1), int2(0, 0), rmx), 0)).x;
        dtol = asfloat(pc.inW) * max(min(abs(depth - zl), abs(depth - zr)), min(abs(depth - zu), abs(depth - zd))) / max(depth, 0.05);
    }
    // radius-2 border ring (16 taps) of a 5x5 window, and radius-3 border ring (24 taps) of a 7x7 window.
    const int2 RING[16] = { int2(-2,-2),int2(-1,-2),int2(0,-2),int2(1,-2),int2(2,-2),
                            int2(2,-1),int2(2,0),int2(2,1),int2(2,2),
                            int2(1,2),int2(0,2),int2(-1,2),int2(-2,2),
                            int2(-2,1),int2(-2,0),int2(-2,-1) };
    const int2 C8[8] = { int2(-1,-1),int2(0,-1),int2(1,-1),int2(-1,0),int2(1,0),int2(-1,1),int2(0,1),int2(1,1) };
    float3 cur = log(1.0 + col);
    // v15 speck filter (p27 bit11, --sf 4): the same ring bound applied to the CURRENT sample, before it can reach any tap. The
    // history clamp alone still lets a fresh 1 spp spike in each frame, so the averaged result keeps a 3 px pedestal; bounding the
    // input sample itself stops that pedestal from ever forming. A line / wide highlight is present on its own ring and passes.
    if ((pc.p27 & 2048) != 0)
    {
        float3 cmx = -1e9;
        [unroll] for (int kc = 0; kc < 16; ++kc)
        {
            const int2 sp2 = clamp(s + RING[kc], int2(0, 0), int2(pc.renderW - 1, pc.renderH - 1));
            cmx = max(cmx, log(1.0 + LoadCol(sp2)));
        }
        cur = min(cur, cmx);
    }
    // v15 speck filter (p27 bit12, --sf 8): FILL, not clamp. Clamping to a near ring leaves a 2-3 px pedestal because the ring
    // itself sits on the blob; here an isolated sample is replaced by the FAR field (radius-4 ring, trimmed mean), so the pixel
    // takes the value of the wall around it and the blob is flattened instead of smeared. A wide highlight / thin line has a far
    // field close to its own value and passes the ratio test.
    if ((pc.p27 & 4096) != 0)
    {
        float3 sm = 0; float3 mx = -1e9, mn = 1e9;
        [unroll] for (int kf = 0; kf < 16; ++kf)
        {
            const int2 sf4 = clamp(s + 2 * RING[kf], int2(0, 0), int2(pc.renderW - 1, pc.renderH - 1));
            float3 v4 = log(1.0 + LoadCol(sf4));
            sm += v4; mx = max(mx, v4); mn = min(mn, v4);
        }
        float3 f4 = (sm - mx - mn) / 14.0;
        const float3 LW = float3(0.299, 0.587, 0.114);
        // Fill only where the far field is FLAT (spread < 10%): a smooth wall passes, anything sitting on or near a silhouette does
        // not, because its radius-4 ring straddles the edge. This is the gate that keeps object outlines intact.
        float uf = saturate((0.10 - dot(mx - mn, LW)) / 0.05) * saturate((0.10 - dot(mx - f4, LW)) / 0.05);
        float ls = dot(exp(cur) - 1.0, LW), lfs = max(dot(exp(f4) - 1.0, LW), 1e-3);
        float wf = uf * saturate((ls / lfs - 1.15) / 0.20);
        cur = lerp(cur, f4, wf);
    }

    float2 pp = (t + mv) * dsz / rsz;
    float inb = all(pp >= 0) && all(pp < dsz) ? 1.0 : 0.0;
    float2 q = pp - 0.5; float2 q0 = floor(q); float2 fr = q - q0;
    int2 a = clamp(int2(q0), int2(0, 0), dmax), b = clamp(int2(q0) + 1, int2(0, 0), dmax);
    uint W = pc.dispW;
    float3 h00 = gPool[pc.offHist + a.y * W + a.x].rgb, h10 = gPool[pc.offHist + a.y * W + b.x].rgb;
    float3 h01 = gPool[pc.offHist + b.y * W + a.x].rgb, h11 = gPool[pc.offHist + b.y * W + b.x].rgb;
    float3 hist = lerp(lerp(h00, h10, fr.x), lerp(h01, h11, fr.x), fr.y);
    if (pc.p26 != 0) // fix C (transformer): Catmull-Rom history resampling, clamped to the 4 bilinear taps
    {
        float wx[4] = { fr.x * (-0.5 + fr.x * (1.0 - 0.5 * fr.x)), 1.0 + fr.x * fr.x * (-2.5 + 1.5 * fr.x), fr.x * (0.5 + fr.x * (2.0 - 1.5 * fr.x)), fr.x * fr.x * (-0.5 + 0.5 * fr.x) };
        float wy[4] = { fr.y * (-0.5 + fr.y * (1.0 - 0.5 * fr.y)), 1.0 + fr.y * fr.y * (-2.5 + 1.5 * fr.y), fr.y * (0.5 + fr.y * (2.0 - 1.5 * fr.y)), fr.y * fr.y * (-0.5 + 0.5 * fr.y) };
        float3 hc = 0;
        [unroll] for (int j = 0; j < 4; ++j)
        {
            uint ry = (uint)clamp((int)q0.y + j - 1, 0, dmax.y) * W; float3 row = 0;
            [unroll] for (int i = 0; i < 4; ++i) row += wx[i] * gPool[pc.offHist + ry + (uint)clamp((int)q0.x + i - 1, 0, dmax.x)].rgb;
            hc += wy[j] * row;
        }
        hist = clamp(hc, min(min(h00, h10), min(h01, h11)), max(max(h00, h10), max(h01, h11)));
    }
    // v60 (p26 bit23): the fast history (display res, right after the history plane) follows the same motion and the same resampling,
    // and nothing else: no same-surface tap rebuild, fill or speck filter (train/denoiser.py prep hfr)
    const bool v60 = (pc.p26 & 8388608u) != 0;
    float3 hfr = 0;
    if (v60) hfr = HistResample(pc.offHist + pc.dispH * W, q0, fr, a, b, dmax, W, pc.p26 != 0);
    int2 g = clamp(int2(floor(pp)), int2(0, 0), dmax);
    float4 gv = gPool[pc.offGuide + g.y * W + g.x];
    float dmis = saturate(max(abs(gv.x - ez) / max(ez, 0.05) - dtol, 0.0) * DSC);
    float nmis = saturate((1.0 - dot(gv.yzw, nr.xyz)) * 4.0);
    // fix B (p27 bit0): test depth/normal on all 4 bilinear taps and rebuild history from the same-surface taps only
    const int2 tp[4] = { int2(a.x, a.y), int2(b.x, a.y), int2(a.x, b.y), int2(b.x, b.y) };
    const float tw[4] = { (1 - fr.x) * (1 - fr.y), fr.x * (1 - fr.y), (1 - fr.x) * fr.y, fr.x * fr.y };
    float tv[4] = { tw[0], tw[1], tw[2], tw[3] };
    bool fixTaps = (pc.p27 & 1) != 0;
    if (fixTaps)
    {
        const float3 hs[4] = { h00, h10, h01, h11 };
        float den = 0, ds = 0, ns = 0, dx = 0, nx = 0; float3 num = 0;
        [unroll] for (int k = 0; k < 4; ++k)
        {
            float4 gk = gPool[pc.offGuide + tp[k].y * W + tp[k].x];
            float dm = saturate(max(abs(gk.x - ez) / max(ez, 0.05) - dtol, 0.0) * DSC), nm = saturate((1.0 - dot(gk.yzw, nr.xyz)) * 4.0);
            tv[k] = tw[k] * (1 - dm) * (1 - nm);
            den += tv[k]; num += tv[k] * hs[k]; ds += tv[k] * dm; ns += tv[k] * nm; dx = max(dx, dm); nx = max(nx, nm);
        }
        if (den > 0.05) { hist = num / den; dmis = ds / den; nmis = ns / den; [unroll] for (int k = 0; k < 4; ++k) tv[k] /= den; }
        else { dmis = dx; nmis = nx; }
    }
    // --dhist 4 (p26 bit22): same-surface history fill. A revealed strip is only 1-2 px wide per frame, and its reprojected history
    // (bilinear taps) belongs to the occluder that just moved away: v30 still gives that history ~75-90% of the weight and the trail
    // then lives on in the history. Dropping the history instead exposes the raw 1 spp estimate, which pops on every silhouette rim
    // whose surface flips with the sub-pixel jitter. Fetch the history (and recurrent features) of the nearest previous-frame pixel
    // of the SAME surface within 5x5 instead: for a revealed strip that is the background pixel right next to it, already converged.
    bool filled = false; int2 gF = g;
    if ((pc.p26 & 4194304u) != 0 && pc.reset == 0 && inb > 0.5 && (dmis >= 0.5 || nmis >= 0.5))
    {
        float best = 1e9, bd = 1.0, bn = 1.0;
        [unroll] for (int jy2 = -2; jy2 <= 2; ++jy2) [unroll] for (int jx2 = -2; jx2 <= 2; ++jx2)
        {
            const int2 hp = clamp(g + int2(jx2, jy2), int2(0, 0), dmax);
            const float4 gk = gPool[pc.offGuide + hp.y * W + hp.x];
            const float dm = saturate(max(abs(gk.x - ez) / max(ez, 0.05) - dtol, 0.0) * DSC), nm = saturate((1.0 - dot(gk.yzw, nr.xyz)) * 4.0);
            const float2 dd = float2(hp) + 0.5 - pp;
            const float cst = dot(dd, dd) + 4.0 * (dm + nm);
            if (dm < 0.5 && nm < 0.5 && cst < best) { best = cst; gF = hp; bd = dm; bn = nm; }
        }
        if (best < 1e8) { hist = gPool[pc.offHist + gF.y * W + gF.x].rgb; dmis = bd; nmis = bn; filled = true; }
    }
    // fix B (p27 bit1): at high speed clamp history into the current 3x3 neighbourhood (mean +- k sigma, log space), k tightens with speed
    float spd = length(mv * dsz / rsz);
    if ((pc.p27 & 2) != 0 && spd > 2.0)
    {
        float3 m1 = 0, m2 = 0; float cnt = 0;
        [unroll] for (int dy = -1; dy <= 1; ++dy) [unroll] for (int dx2 = -1; dx2 <= 1; ++dx2)
        {
            int2 sp = s + int2(dx2, dy);
            if (any(sp < 0) || sp.x >= (int)pc.renderW || sp.y >= (int)pc.renderH) continue;
            float3 c = log(1.0 + LoadCol(sp)); m1 += c; m2 += c * c; cnt += 1;
        }
        m1 /= cnt; float3 sd = sqrt(max(m2 / cnt - m1 * m1, 0));
        float kk = 4.0 - 2.5 * saturate((spd - 2.0) / 6.0);
        hist = clamp(hist, m1 - kk * sd, m1 + kk * sd);
    }
    // v15 A (p27 bit6 / bit7): clamp the CURRENT sample into the reprojected-history 3x3 statistics (mean +- k sigma, log space).
    // A real specular edge raises the history sigma, so it passes untouched; an isolated per-frame spike sits far outside a tight
    // history distribution and is pulled back. The box is widened by the current-frame 3x3 sigma and by |current 3x3 mean - history
    // mean|, so genuinely changing / animated content (stale history) is never held back. Needs a valid same-surface history.
    if ((pc.p27 & 64) != 0 && inb > 0.5 && dmis < 0.5 && nmis < 0.5)
    {
        float3 m1 = 0, m2 = 0; float cnt = 0;
        [unroll] for (int jy = -1; jy <= 1; ++jy) [unroll] for (int jx = -1; jx <= 1; ++jx)
        {
            int2 hp = clamp(g + int2(jx, jy), int2(0, 0), dmax);
            float3 hv = gPool[pc.offHist + hp.y * W + hp.x].rgb;
            m1 += hv; m2 += hv * hv; cnt += 1;
        }
        m1 /= cnt; float3 hsd = sqrt(max(m2 / cnt - m1 * m1, 0));
        float3 c1 = 0, c2 = 0; float cc = 0;
        [unroll] for (int jy = -1; jy <= 1; ++jy) [unroll] for (int jx = -1; jx <= 1; ++jx)
        {
            int2 sp = clamp(s + int2(jx, jy), int2(0, 0), int2(pc.renderW - 1, pc.renderH - 1));
            float3 cv = log(1.0 + LoadCol(sp)); c1 += cv; c2 += cv * cv; cc += 1;
        }
        c1 /= cc; float3 csd = sqrt(max(c2 / cc - c1 * c1, 0));
        float3 wd = 1.5 * max(hsd, csd) + abs(c1 - m1);
        // bit7: bright side only. A firefly is an excursion upward; clamping the dark side can only cost detail.
        if ((pc.p27 & 128) != 0) cur = min(cur, m1 + wd);
        else cur = clamp(cur, m1 - wd, m1 + wd);
    }
    // v15 speck filter (p27 bit9, --sf 1): clamp the history value to the maximum of the 5x5 BORDER ring of history samples. Any bright
    // feature that is smaller than the 5x5 window (i.e. 1-3 px specks) sits above its ring and is cut back to the surrounding level,
    // while a line / edge / wide highlight is present on its own ring and passes. Applied to the accumulated history only, so the
    // current frame keeps its detail through the sample / affinity candidates.
    if ((pc.p27 & 512) != 0)
    {
        float3 rmx = -1e9;
        [unroll] for (int k = 0; k < 16; ++k)
        {
            const int2 hp = clamp(g + RING[k], int2(0, 0), dmax);
            rmx = max(rmx, gPool[pc.offHist + hp.y * W + hp.x].rgb);
        }
        hist = min(hist, rmx);
        // bit10 (--sf 2/3): also bound against the radius-3 ring and keep the tighter of the two, so a 3-4 px blob (whose
        // own radius-2 ring is still inside the blob) is cut as well, while a long line / wide highlight is present on both
        // rings and passes untouched.
        if ((pc.p27 & 1024) != 0)
        {
            const int2 RING3[24] = { int2(-3,-3),int2(-2,-3),int2(-1,-3),int2(0,-3),int2(1,-3),int2(2,-3),int2(3,-3),
                                     int2(3,-2),int2(3,-1),int2(3,0),int2(3,1),int2(3,2),
                                     int2(3,3),int2(2,3),int2(1,3),int2(0,3),int2(-1,3),int2(-2,3),int2(-3,3),
                                     int2(-3,2),int2(-3,1),int2(-3,0),int2(-3,-1),int2(-3,-2) };
            float3 rmx3 = -1e9;
            [unroll] for (int k3 = 0; k3 < 24; ++k3)
            {
                const int2 hp3 = clamp(g + RING3[k3], int2(0, 0), dmax);
                rmx3 = max(rmx3, gPool[pc.offHist + hp3.y * W + hp3.x].rgb);
            }
            hist = min(hist, rmx3);
        }
    }
    // bit13 (--sf 16): same fill for the accumulated history, computed on the far field so the pedestal cannot survive.
    if ((pc.p27 & 8192) != 0)
    {
        float3 shm = 0; float3 hmx = -1e9, hmn = 1e9;
        [unroll] for (int kh = 0; kh < 16; ++kh)
        {
            const int2 hp4 = clamp(g + 2 * RING[kh], int2(0, 0), dmax);
            float3 hv4 = gPool[pc.offHist + hp4.y * W + hp4.x].rgb;
            shm += hv4; hmx = max(hmx, hv4); hmn = min(hmn, hv4);
        }
        float3 hf4 = (shm - hmx - hmn) / 14.0;
        const float3 LW = float3(0.299, 0.587, 0.114);
        float uhf = saturate((0.10 - dot(hmx - hmn, LW)) / 0.05) * saturate((0.10 - dot(hmx - hf4, LW)) / 0.05);
        float lhs = dot(exp(hist) - 1.0, LW), lhfs = max(dot(exp(hf4) - 1.0, LW), 1e-3);
        // The history is temporally smoothed, so its own ring looks flat even on a silhouette. Gate on GEOMETRY instead: only fill
        // where all 8 neighbours sit on the same surface (same depth, same normal). A silhouette, a crease or a thin object always
        // breaks that test, so outlines are never touched, while a flat wall - however textured - always passes.
        float ung = 1.0;
        if (pc.p27 != 0)
        {
            float gm = 0.0;
            const float dz0 = max(depth, 1e-3);
            [unroll] for (int kg8 = 0; kg8 < 8; ++kg8)
            {
                const int2 gp8 = clamp(s + C8[kg8], int2(0, 0), int2(pc.renderW - 1, pc.renderH - 1));
                float dq = gDepth.Load(int3(gp8, 0)).x;
                float4 nq = gNrm.Load(int3(gp8, 0));
                gm = max(gm, abs(dq - depth) / dz0);
                gm = max(gm, 1.0 - dot(nq.xyz, nr.xyz));
            }
            ung = saturate((0.05 - gm) / 0.03);
        }
        hist = lerp(hist, hf4, uhf * ung * saturate((lhs / lhfs - 1.15) / 0.20));
    }
    // v18 B (p27 bit14 = 3x3 median, bit15 = 5x5 median): the history candidate is taken from the order statistic of the history
    // field, so a spiked state value can never be selected again. Nothing downstream is clamped; the value is replaced.
    if ((pc.p27 & 16384) != 0) hist = HistMed3(g, W, dmax);
    else if ((pc.p27 & 32768) != 0) hist = HistMed5(g, W, dmax);
    if ((pc.p27 & 65536) != 0) hist = HistRob3(pp, W, dmax, hist);   // gated variant (--hmed 2)
    float4 fA = 0, fB = 0;
    if (pc.p26 != 0)
    {
        uint P2 = pc.dispH * W;
        if (filled) { const uint tf = gF.y * W + gF.x; fA = gPool[pc.p25 + tf]; fB = gPool[pc.p25 + P2 + tf]; }
        else [unroll] for (int k = 0; k < 4; ++k) { uint ti = tp[k].y * W + tp[k].x; fA += tv[k] * gPool[pc.p25 + ti]; fB += tv[k] * gPool[pc.p25 + P2 + ti]; }
        float trust = inb * (1.0 - dmis) * (1.0 - nmis); // drop recurrent features warped from a different surface
        fA *= trust; fB *= trust;
    }
    if (pc.reset != 0) { hist = cur; inb = 0; dmis = 1; nmis = 1; fA = 0; fB = 0; }
    if ((pc.p26 & 256) != 0) { fA = 0; fB = 0; }  // --abl 1 diagnostic: no recurrent features
    // v60 change features, zero where the history is not from this surface: the lag of the slow history behind the fast one, and how
    // far the current sample sits from the fast history (persistent = real change, alternating = noise)
    float4 chg = 0;
    if (v60)
    {
        if (pc.reset != 0) hfr = cur;
        const float vm = inb * (1.0 - dmis) * (1.0 - nmis);
        chg = float4((hfr - hist) * vm, dot(cur - hfr, float3(0.299, 0.587, 0.114)) * vm);
    }

    float mvm = saturate(length(mv * dsz / rsz) / 8.0);
    if (pc.bOff != 0) mvm = max(mvm, asfloat(pc.bOff));
    uint base = pc.offX + tid.y * oW + tid.x; uint P = oH * oW;
    gPool[base + 0 * P] = float4(cur, hist.r);
    gPool[base + 1 * P] = float4(hist.g, hist.b, nr.x, nr.y);
    gPool[base + 2 * P] = float4(nr.z, nr.w, min(depth, 100.0) * 0.1, dif.r);
    gPool[base + 3 * P] = float4(dif.g, dif.b, spc.r, spc.g);
    gPool[base + 4 * P] = float4(spc.b, inb, dmis, nmis);
    gPool[base + 5 * P] = float4(o.x * 2.0, o.y * 2.0, mvm, rsz.x / dsz.x);
    if (pc.p26 != 0) { gPool[base + 6 * P] = fA; gPool[base + 7 * P] = fB; }
    // v60: plane 8 = change features (network input); display res also keeps the reprojected fast history in plane 9 for DnFinalSR10
    if (v60) { gPool[base + 8 * P] = chg; if (!rmode) gPool[base + 9 * P] = float4(hfr, 0); }
    // history-anomaly persistence (.w of the history buffer) carried along the motion (nearest tap, identity for a static camera),
    // so DnFinalSR10 compares this frame's deviation with the previous deviation of the SAME surface point, not of whatever was
    // at this screen position before a camera move. Separate buffer: DnFinalSR10 overwrites the history in place.
    // .y = --dhist 4 fill flag: the history is fresh for this surface point, DnFinalSR10 restarts its stabilizer age there.
    if (!rmode && pc.offB != 0) gPool[pc.offB + tid.y * W + tid.x] = float4(pc.reset != 0 ? 0.0 : gPool[pc.offHist + gF.y * W + gF.x].w, filled ? 1.0 : 0.0, 0, 0);
}

// A at (p.x, p.y) of the conv input grid. up: 0 = same res, 1 = nearest 2x, 2 = aligned bilinear 2x (fine j at coarse j/2, edge replicate),
// 3 = A at render res resampled to display res at the jitter-aware position (u = (x+0.5)*rw/dw - j - 0.5, border clamp)
float4 FetchA(uint cb, int2 p)
{
    if (pc.up == 0) return gPool[pc.offA + (cb * pc.inH + p.y) * pc.inW + p.x];
    if (pc.up == 1)
    {
        const uint aW = (pc.inW + 1) / 2, aH = (pc.inH + 1) / 2;
        return gPool[pc.offA + (cb * aH + (p.y >> 1)) * aW + (p.x >> 1)];
    }
    uint aW, aH; int x0, y0, x1, y1; float fx, fy;
    if (pc.up == 2)
    {
        aW = (pc.inW + 1) / 2; aH = (pc.inH + 1) / 2;
        x0 = p.x >> 1; y0 = p.y >> 1; x1 = min(x0 + (p.x & 1), (int)aW - 1); y1 = min(y0 + (p.y & 1), (int)aH - 1);
        fx = (p.x & 1) ? 0.5 : 0.0; fy = (p.y & 1) ? 0.5 : 0.0;
    }
    else
    {
        aW = pc.renderW; aH = pc.renderH;
        float2 u = (float2(p) + 0.5) * float2(pc.renderW, pc.renderH) / float2(pc.dispW, pc.dispH) - float2(pc.jx, pc.jy) - 0.5;
        u = clamp(u, 0, float2(aW - 1, aH - 1));
        x0 = (int)floor(u.x); y0 = (int)floor(u.y); fx = u.x - x0; fy = u.y - y0;
        x1 = min(x0 + 1, (int)aW - 1); y1 = min(y0 + 1, (int)aH - 1);
    }
    const uint pb = pc.offA + cb * aH * aW;
    const float4 a = gPool[pb + y0 * aW + x0], b = gPool[pb + y0 * aW + x1], c = gPool[pb + y1 * aW + x0], d = gPool[pb + y1 * aW + x1];
    return lerp(lerp(a, b, fx), lerp(c, d, fx), fy);
}

// 3x3 convolution (zero padding) over the concatenation [A (optionally upsampled, see FetchA), B], 4 output channels per thread (z = output plane).
[numthreads(8, 8, 1)]
void DnConv(uint3 tid : SV_DispatchThreadID)
{
    if (tid.x >= pc.outW || tid.y >= pc.outH) return;
    const uint ob = tid.z;
    const int2 base = int2(tid.xy) * (int)pc.stride - 1;
    const uint nA = pc.planesA, nIn = pc.planesA + pc.planesB;
    float4 acc = gW[pc.bOff + ob];
    for (uint tap = 0; tap < 9; ++tap)
    {
        int2 p = base + int2(tap % 3, tap / 3);
        if (p.x < 0 || p.y < 0 || p.x >= (int)pc.inW || p.y >= (int)pc.inH) continue;
        uint wi = pc.wOff + (ob * 9 + tap) * nIn * 4;
        for (uint cb = 0; cb < nIn; ++cb)
        {
            float4 v;
            if (cb < nA) v = FetchA(cb, p);
            else v = gPool[pc.offB + ((cb - nA) * pc.inH + p.y) * pc.inW + p.x];
            uint w = wi + cb * 4;
            acc.x += dot(v, gW[w + 0]); acc.y += dot(v, gW[w + 1]); acc.z += dot(v, gW[w + 2]); acc.w += dot(v, gW[w + 3]);
        }
    }
    if (pc.act != 0) acc = max(acc, 0);
    gPool[pc.offOut + (ob * pc.outH + tid.y) * pc.outW + tid.x] = acc;
}

// out = a*history + (1-a)*(current + residual); stores the new history / guide buffers and writes linear HDR color.
[numthreads(8, 8, 1)]
void DnFinal(uint3 tid : SV_DispatchThreadID)
{
    if (tid.x >= pc.dispW || tid.y >= pc.dispH) return;
    uint W = pc.dispW, P = pc.dispH * W, i = tid.y * W + tid.x;
    float4 x0 = gPool[pc.offX + i], x1 = gPool[pc.offX + P + i], x2 = gPool[pc.offX + 2 * P + i];
    float4 n = gPool[pc.offOut + i];
    float3 cur = x0.xyz, hist = float3(x0.w, x1.x, x1.y);
    float3 r = cur + n.xyz;
    float a = 1.0 / (1.0 + exp(-n.w));
    float3 y = a * hist + (1.0 - a) * r;
    gPool[pc.offHist + i] = float4(y, 0);
    gPool[pc.offGuide + i] = float4(x2.z * 10.0, x1.z, x1.w, x2.x);
    if (pc.p26 != 0) { gPool[pc.p25 + i] = tanh(gPool[pc.offOut + P + i]); gPool[pc.p25 + P + i] = tanh(gPool[pc.offOut + 2 * P + i]); }
    oOut[tid.xy] = float4(max(exp(y) - 1.0, 0), 1);
}

// Transformer-SR KPN head: y = softmax-weighted sum of {reprojected history, nearest sample + residual, 3x3 render samples around the nearest}
// (log space). out planes: 0 = (r.xyz, l_hist), 1-2 = recurrent features, 3 = (l_est, l_s0..2), 4 = l_s3..6, 5 = (l_s7, l_s8, -, -).
[numthreads(8, 8, 1)]
void DnFinalSR(uint3 tid : SV_DispatchThreadID)
{
    if (tid.x >= pc.dispW || tid.y >= pc.dispH) return;
    uint W = pc.dispW, P = pc.dispH * W, i = tid.y * W + tid.x;
    float4 x0 = gPool[pc.offX + i], x1 = gPool[pc.offX + P + i], x2 = gPool[pc.offX + 2 * P + i];
    float4 n0 = gPool[pc.offOut + i], n3 = gPool[pc.offOut + 3 * P + i], n4 = gPool[pc.offOut + 4 * P + i], n5 = gPool[pc.offOut + 5 * P + i];
    float lg[11] = { n0.w, n3.x, n3.y, n3.z, n3.w, n4.x, n4.y, n4.z, n4.w, n5.x, n5.y };
    float mx = lg[0]; [unroll] for (int k = 1; k < 11; ++k) mx = max(mx, lg[k]);
    float wsum = 0; [unroll] for (int k = 0; k < 11; ++k) { lg[k] = exp(lg[k] - mx); wsum += lg[k]; }
    float3 cur = x0.xyz, hist = float3(x0.w, x1.x, x1.y);
    float3 y = lg[0] * hist + lg[1] * (cur + n0.xyz);
    const float2 u = (float2(tid.xy) + 0.5) * float2(pc.renderW, pc.renderH) / float2(pc.dispW, pc.dispH) - float2(pc.jx, pc.jy);
    const int2 s = clamp(int2(floor(u)), int2(0, 0), int2(pc.renderW - 1, pc.renderH - 1)), smax = int2(pc.renderW - 1, pc.renderH - 1);
    [unroll] for (int dy = -1; dy <= 1; ++dy) [unroll] for (int dx = -1; dx <= 1; ++dx)
        y += lg[2 + (dy + 1) * 3 + dx + 1] * log(1.0 + max(gColor.Load(int3(clamp(s + int2(dx, dy), int2(0, 0), smax), 0)).rgb, 0));
    y /= wsum;
    gPool[pc.offHist + i] = float4(y, 0);
    gPool[pc.offGuide + i] = float4(x2.z * 10.0, x1.z, x1.w, x2.x);
    gPool[pc.p25 + i] = tanh(gPool[pc.offOut + P + i]); gPool[pc.p25 + P + i] = tanh(gPool[pc.offOut + 2 * P + i]);
    oOut[tid.xy] = float4(max(exp(y) - 1.0, 0), 1);
}

// v10 head: the candidate set of DnFinalSR is widened to 18 (history, current + residual, 9 raw render samples resampled with a learned
// 5x5 kernel, the 5 affinity-filter levels, the estimated radiance and estimated irradiance * albedo) and the 9 raw samples are
// resampled with a learned 5x5 kernel whose prior is a Gaussian elongated along the local image structure (aa_orient). Kernel logits are
// out channels 36..60; the kernel weights re-use the matched-filter softmax over the 18 candidates. Requires the afk levels.
// out planes: 0 = (r.xyz, l_hist), 3..5 = l_cur + l_s0..8 (ch 12..21), 5.z..6.z = l_af0..4 (ch 22..26), 7 = (est rgb, irr.x),
// 8 = (irr.y, irr.z, l_est0, l_est1), 9..15 = the 25 kernel logits (ch 36..60)
#define SR10_A0 36  // first kernel logit channel (= est_base(afk) + 8)
static const float SR10_SA = 0.4, SR10_SB = 1.2, SR10_KNEE = 0.01, SR10_ALB_MIN = 0.02;

float3 Sr10Alb(int2 q) { return max(gDif.Load(int3(q, 0)).rgb + gSpec.Load(int3(q, 0)).rgb, SR10_ALB_MIN); }

// (cos th, sin th, edge weight in [0,1]) at render pixel s: 3x3-smoothed structure tensor of log albedo / normal / 4 log depth,
// central differences with |grad| clamped to 1 (train/denoiser.py aa_orient)
float3 Sr10Orient(int2 s)
{
    const int2 smax = int2(pc.renderW - 1, pc.renderH - 1);
    float3 alb[25], nrm[25], dep[25];
    [unroll] for (int ty = 0; ty < 5; ++ty) [unroll] for (int tx = 0; tx < 5; ++tx)
    {
        const int2 q = clamp(s + int2(tx - 2, ty - 2), int2(0, 0), smax); const int k = ty * 5 + tx;
        alb[k] = log(Sr10Alb(q) + 0.02); nrm[k] = gNrm.Load(int3(q, 0)).xyz;
        dep[k] = 4.0 * log(clamp(gDepth.Load(int3(q, 0)).x, 1e-3, 1e4));
    }
    float a = 0, b = 0, c = 0;
    [unroll] for (int iy = 0; iy < 3; ++iy) [unroll] for (int ix = 0; ix < 3; ++ix)
    {
        const int k = (iy + 1) * 5 + ix + 1;
        const float3 gx3 = clamp((alb[k + 1] - alb[k - 1]) * 0.5, -1, 1), gy3 = clamp((alb[k + 5] - alb[k - 5]) * 0.5, -1, 1);
        const float3 gxn = clamp((nrm[k + 1] - nrm[k - 1]) * 0.5, -1, 1), gyn = clamp((nrm[k + 5] - nrm[k - 5]) * 0.5, -1, 1);
        const float gxd = clamp((dep[k + 1].x - dep[k - 1].x) * 0.5, -1, 1), gyd = clamp((dep[k + 5].x - dep[k - 5].x) * 0.5, -1, 1);
        a += dot(gx3, gx3) + dot(gxn, gxn) + gxd * gxd;
        b += dot(gx3, gy3) + dot(gxn, gyn) + gxd * gyd;
        c += dot(gy3, gy3) + dot(gyn, gyn) + gyd * gyd;
    }
    a /= 9.0; b /= 9.0; c /= 9.0;  // 3x3 average of the per-pixel tensor
    const float tr = a + c, disc = sqrt(((a - c) * 0.5) * ((a - c) * 0.5) + b * b + 1e-12);
    const float th = 0.5 * atan2(2 * b, a - c), l1 = tr * 0.5 + disc;
    const float ew = (2 * disc / (tr + 1e-6)) * (l1 / (l1 + SR10_KNEE));
    return float3(cos(th), sin(th), ew);
}

// v18 A: robust raw candidate value. Instead of feeding the single 1 spp sample, feed a 3x3 statistic around it:
//   mode 1 = median (order statistic on luma; the winning tap's own colour is returned, no colour is invented)
//   mode 2 = trim-mean on luma (drop the brightest and the darkest tap, mean of the remaining 7)
// Both are edge preserving, so an isolated 1-2 px spike is replaced by its neighbourhood while a real contour keeps its step.
float3 Sr10RobVal(int2 q, int mode)
{
    const int2 smx = int2(pc.renderW - 1, pc.renderH - 1);
    float3 c[9]; float l[9];
    [unroll] for (int dy = -1; dy <= 1; ++dy) [unroll] for (int dx = -1; dx <= 1; ++dx)
    {
        const int k = (dy + 1) * 3 + dx + 1;
        c[k] = max(LoadCol(clamp(q + int2(dx, dy), int2(0, 0), smx)), 0);
        l[k] = dot(c[k], float3(0.2126, 0.7152, 0.0722));
    }
    if (mode == 2)
    {
        float lmx = l[0], lmn = l[0];
        [unroll] for (int k = 1; k < 9; ++k) { lmx = max(lmx, l[k]); lmn = min(lmn, l[k]); }
        float3 s = 0; float n = 0;
        [unroll] for (int k = 0; k < 9; ++k) if (l[k] > lmn && l[k] < lmx) { s += c[k]; n += 1; }
        return n > 0.5 ? s / n : (s + c[4]) / (n + 1.0);
    }
    int bi = 4;
    [unroll] for (int k = 0; k < 9; ++k)
    {
        int r = 0;
        [unroll] for (int j = 0; j < 9; ++j) if (j != k && (l[j] < l[k] || (l[j] == l[k] && j < k))) ++r;
        if (r == 4) bi = k;
    }
    return c[bi];
}

// v22 persistence gate: a firefly that has entered the history (the history is written from the mixed output) sits at the same
// place for many frames, while grain and real structure do not. The running min of |hist - med5(hist)| therefore separates them,
// which no single-frame spatial test can do (a firefly is only ~5% above its neighbourhood, the same order as grain).
static const float PERS_DZ = 0.022;  // deadzone in log radiance
static const float PERS_S = 0.005;   // a 2% persistent deviation saturates the gate
static const float PERS_G = 4.6254;     // logit gain added to the median-of-history candidate (v20 ch 61 row)
static const float PERS_RISE = 0.010;// per-frame rise limit: a transient deviation cannot climb, a persistent one climbs in ~12 frames
static const float SUP_T = 0.1000;     // v23: how much current-frame support is needed before the median candidate is vetoed
static const float MED_MB = -5.1000;// v25: global operating point of the median candidate (frozen, mirrors train denoiser MED_MB)
static const int2 kISO8[8] = { int2(-1, -1), int2(0, -1), int2(1, -1), int2(-1, 0), int2(1, 0), int2(-1, 1), int2(0, 1), int2(1, 1) };

[numthreads(8, 8, 1)]
void DnFinalSR10(uint3 tid : SV_DispatchThreadID)
{
    if (tid.x >= pc.dispW || tid.y >= pc.dispH) return;
    const uint W = pc.dispW, H = pc.dispH, P = H * W, i = tid.y * W + tid.x;
    const uint rw = pc.renderW, rh = pc.renderH, AR = rw * rh;
    const int2 smax = int2(rw - 1, rh - 1);
    const float4 x0 = gPool[pc.offX + i], x1 = gPool[pc.offX + P + i], x2 = gPool[pc.offX + 2 * P + i];
    const float4 x3 = gPool[pc.offX + 3 * P + i], x4 = gPool[pc.offX + 4 * P + i];
    const float4 n0 = gPool[pc.offOut + i], n3 = gPool[pc.offOut + 3 * P + i], n4 = gPool[pc.offOut + 4 * P + i];
    const float4 n5 = gPool[pc.offOut + 5 * P + i], n6 = gPool[pc.offOut + 6 * P + i];
    const float4 n7 = gPool[pc.offOut + 7 * P + i], n8 = gPool[pc.offOut + 8 * P + i];
    const float4 n15 = gPool[pc.offOut + 15 * P + i];  // v20: n15.y (head ch 61) = weight logit of the median-of-history candidate
    float4 kp[7];
    [unroll] for (int b = 0; b < 7; ++b) kp[b] = gPool[pc.offOut + (9 + b) * P + i];  // 25 kernel logits, ch 36..60
    float3 hist = float3(x0.w, x1.x, x1.y), cur = x0.xyz, albD = float3(x2.w, x3.x, x3.y) + float3(x3.z, x3.w, x4.x);
    const float2 u = (float2(tid.xy) + 0.5) * float2(pc.renderW, pc.renderH) / float2(pc.dispW, pc.dispH) - float2(pc.jx, pc.jy);
    const int2 s = clamp(int2(floor(u)), int2(0, 0), smax);
    float hgv = 0;
    if ((pc.p27 & 4) != 0 || (pc.p27 & 2097152) != 0) hist = HistGate(hist, int2(tid.xy), W, int2((int)W - 1, (int)H - 1), hgv, s, smax);  // v19 history-median gate

    // v15 P0 preview: bound the synthesised candidates relative to the local 3x3 mean log radiance m. A single pixel may then sit at
    // most 1.5x (log +-0.405) above / below its own neighbourhood, so a 1-2 px solid highlight cannot be synthesised; a real highlight
    // at least 3 px wide raises m itself and passes. p27 bit3 = current+residual, bit4 = the 9 raw samples (2x), bit5 = est radiance.
    const bool p0syn = (pc.p27 & 8) != 0, p0raw = (pc.p27 & 16) != 0, p0est = (pc.p27 & 32) != 0;
    float3 mB = 0;
    if (p0syn || p0raw || p0est)
    {
        [unroll] for (int dy = -1; dy <= 1; ++dy) [unroll] for (int dx = -1; dx <= 1; ++dx)
            mB += log(1.0 + LoadCol(clamp(s + int2(dx, dy), int2(0, 0), smax)));
        mB *= (1.0 / 9.0);
    }
    const float P0K = 0.4055;  // ln 1.5
    const float P0KR = 0.6931;  // ln 2.0

    // ---- the learned 5x5 resampling kernel: anisotropic Gaussian prior (edge-directed) + out ch 36..60
    const float3 ori = Sr10Orient(s);
    const float sb = SR10_SA + (SR10_SB - SR10_SA) * ori.z;
    float lg[25], mx = -1e30;
    int2 tc[25];
    [unroll] for (int dy = -2; dy <= 2; ++dy) [unroll] for (int dx = -2; dx <= 2; ++dx)
    {
        const int k = (dy + 2) * 5 + dx + 2;
        const int2 q = clamp(s + int2(dx, dy), int2(0, 0), smax); tc[k] = q;
        const float ox = (float)q.x + 0.5 - u.x, oy = (float)q.y + 0.5 - u.y;
        const float aa = ox * ori.x + oy * ori.y, bb = -ox * ori.y + oy * ori.x;
        lg[k] = -aa * aa / (2 * SR10_SA * SR10_SA) - bb * bb / (2 * sb * sb) + (k < 4 ? (k == 0 ? kp[0].x : k == 1 ? kp[0].y : k == 2 ? kp[0].z : kp[0].w)
                                                                                           : k < 8 ? kp[1][k - 4] : k < 12 ? kp[2][k - 8] : k < 16 ? kp[3][k - 12]
                                                                                           : k < 20 ? kp[4][k - 16] : k < 24 ? kp[5][k - 20] : kp[6].x);
        mx = max(mx, lg[k]);
    }
    float K[25]; float ks = 0;
    [unroll] for (int k = 0; k < 25; ++k) { K[k] = exp(lg[k] - mx); ks += K[k]; }
    [unroll] for (int k = 0; k < 25; ++k) K[k] /= ks;

    // ---- resample the 5 affinity levels (render res, demodulated) with K, remodulating each sample's own albedo; keep the
    //      K-resampled albedo for the est irradiance candidate
    float3 lev[5], albK = 0;
    [unroll] for (int l = 0; l < 5; ++l) lev[l] = 0;
    [unroll] for (int k = 0; k < 25; ++k)
    {
        const float3 al = Sr10Alb(tc[k]); const uint o = tc[k].y * rw + tc[k].x;
        albK += K[k] * al;
        [unroll] for (int l = 0; l < 5; ++l) lev[l] += K[k] * al * gPool[pc.wOff + l * AR + o].xyz;
    }

    // ---- 19 candidates: history, current + residual, 9 raw render samples (off on pixels without same-surface history),
    //      5 affinity levels, est radiance, est irradiance * albedo, 5x5 median of the history field (v20, train/denoiser.py
    //      --med-cand: the network itself picks, per pixel, between the history and its median)
    // v22: the history's persistent deviation from its own 5x5 median, carried in the free .w of the history buffer
    // The 5x5 field is the MOTION-COMPENSATED history written by DnPrep (X planes 0/1), exactly what train/denoiser.py takes the
    // median of (med5c(XD[:, 3:6])). Reading the previous history buffer at this screen position instead is wrong as soon as the
    // camera moves (it describes a different scene point: after a mouse flick the median / isolation / extremum gates all fire
    // at random and the median candidate injects speckles into the history), and it races with the in-place history write below.
    float3 hv[25];
    [unroll] for (int hy = -2; hy <= 2; ++hy) [unroll] for (int hx = -2; hx <= 2; ++hx)
    {
        const int2 q = clamp(int2(tid.xy) + int2(hx, hy), int2(0, 0), int2((int)W - 1, (int)H - 1));
        const uint j = (uint)q.y * W + (uint)q.x;
        const float4 ha = gPool[pc.offX + j], hb = gPool[pc.offX + P + j];
        hv[(hy + 2) * 5 + hx + 2] = float3(ha.w, hb.x, hb.y);
    }
    const float3 medH = Med25(hv);
    // v29: signed deviation. dv itself is an absolute value, so the gate opens for a dark outlier exactly like for a bright one,
    // but the reproduction test used to look only at positive excess: a pixel whose history sits *below* its median (a 1px crease,
    // a seam, a dark under-sampled speck) could never earn a veto, and the bright median was then fed back into the history until
    // the structure was painted away. Keep the deviation signed and compare on the side the history actually deviates to.
    const float3 dH = hist - medH;
    const float dvp = max(max(dH.x, dH.y), dH.z);   // excess over the median (bright outlier)
    const float dvn = max(max(-dH.x, -dH.y), -dH.z); // deficit below the median (dark outlier)
    const float dv = max(dvp, dvn);
    const float dvr = max(dv - PERS_DZ, 0.0);
    float pmv = min((pc.offB != 0 ? gPool[pc.offB + i].x : gPool[pc.offHist + i].w) + PERS_RISE, dvr);  // rise-limited min: latches persistent deviation, never transient
    if (!(x4.y > 0.5 && x4.z < 0.5 && x4.w < 0.5)) pmv = dvr;  // cold pixel: restart the running min
    // v23 reproduction test: a real thin / bright structure is re-confirmed by the current frame, so the current-frame levels
    // reach (nearly) the same excess over the history median; a firefly frozen in the history is not re-confirmed by any of them.
    // Deliberately conservative: the gate only closes when the current frame *fully* supports the excess (max over 3 finest levels).
    const float3 e0 = log(1.0 + lev[0]) - medH, e1 = log(1.0 + lev[1]) - medH, e2 = log(1.0 + lev[2]) - medH;
    const float eeP = max(max(max(e0.x, max(e0.y, e0.z)), max(e1.x, max(e1.y, e1.z))), max(e2.x, max(e2.y, e2.z)));
    const float eeN = -min(min(min(e0.x, min(e0.y, e0.z)), min(e1.x, min(e1.y, e1.z))), min(e2.x, min(e2.y, e2.z)));
    const float ee = dvp >= dvn ? eeP : eeN;  // v29: only ask the current frame to confirm the side the history deviates to
    const float sup = saturate(saturate(ee / max(dv, 1e-4)) / SUP_T);  // 1 = the current frame reproduces the history excess
    // v26 structure test: a firefly is the only outlier in its 5x5 neighbourhood, while the extreme pixel of a bright corner
    // (window pane, mirror) or of a thin bright line deviates from its median just as strongly and just as persistently, but it
    // keeps company a few pixels away: the rest of the bright area agrees with it within a fraction of the deviation. Count that
    // company and veto the median candidate wherever it exists.
    int strc = 0;
    float nbMax = -1e9, nbMin = 1e9;  // v29: neighbourhood extremes, to keep the candidate off plain gradients
    [unroll] for (int b = -2; b <= 2; ++b) [unroll] for (int a = -2; a <= 2; ++a)
    {
        if (a == 0 && b == 0) continue;
        const float3 hn = hv[(b + 2) * 5 + a + 2];
        const float3 dd = hist - hn;
        const float ab = max(max(abs(dd.x), abs(dd.y)), abs(dd.z));
        const float dk = max(max(dd.x, dd.y), dd.z);
        // a structure witness must sit on the near side of a gentle plateau; a firefly's neighbour collapses far below it
        strc += (ab < 0.70 * dv) ? 1 : 0;
        nbMax = max(nbMax, max(max(hn.x, hn.y), hn.z));
        nbMin = min(nbMin, min(min(hn.x, hn.y), hn.z));
    }
    const float isoGate = saturate(1.0 - 1.0 * (float)strc);  // no company -> unchanged, 1 witness -> half, 2 or more -> off
    // v29: a firefly is an extremum of its neighbourhood; a pixel part way up a smooth ramp is not, even though it deviates from the
    // 5x5 median just as much. Keep the candidate off pixels that sit strictly between their neighbours.
    const float hs = max(max(hist.x, hist.y), hist.z), hm = min(min(hist.x, hist.y), hist.z);
    const float extGate = max(saturate(1.0 + (hs - nbMax) / 0.02), saturate(1.0 + (nbMin - hm) / 0.02));
    float cl[19] = { n0.w, n3.x, n3.y, n3.z, n3.w, n4.x, n4.y, n4.z, n4.w, n5.x, n5.y,
                     n5.z, n5.w, n6.x, n6.y, n6.z, n8.z, n8.w, n0.w + MED_MB + PERS_G * clamp(pmv / PERS_S, 0.0, 4.0) * (1.0 - sup) * isoGate * extGate + max(n15.y, 0.0) };  // v26: + isolation veto on structure corners
    const bool hvd = x4.y > 0.5 && x4.z < 0.5 && x4.w < 0.5;  // inb, !dmis, !nmis: 3x3 cold pixels take no raw samples (--cold-no-samples)
    if (!hvd) [unroll] for (int k = 2; k < 11; ++k) cl[k] -= 1e4;
    // v60 (p26 bit23, train/denoiser.py --v60): two more history candidates, both logits offsets from the history logit and only where the
    // history is valid: the fast history (X plane 9, reprojected by DnPrep) and the slow history with its low-frequency lag replaced
    // by the fast one (5x5 box over the valid neighbours, zero padding). The network's own logits of the current-frame candidates
    // (after the cold mask, before any runtime experiment below) also drive the fast-history update.
    const bool v60 = (pc.p26 & 8388608u) != 0;
    float clE[17]; [unroll] for (int k = 0; k < 17; ++k) clE[k] = cl[k + 1];
    float clF = -1e30, clR = -1e30, betaF = 0;
    float3 hf0 = 0, rectH = 0;
    if (v60)
    {
        const float4 n16 = gPool[pc.offOut + 16 * P + i];
        hf0 = gPool[pc.offX + 9 * P + i].xyz;
        float3 sd = 0; float sv = 0;
        [unroll] for (int ry = -2; ry <= 2; ++ry) [unroll] for (int rx = -2; rx <= 2; ++rx)
        {
            const int2 q = int2(tid.xy) + int2(rx, ry);
            if (any(q < 0) || q.x >= (int)W || q.y >= (int)H) continue;
            const uint j = (uint)q.y * W + (uint)q.x;
            const float4 xn = gPool[pc.offX + 4 * P + j];
            if (!(xn.y > 0.5 && xn.z < 0.5 && xn.w < 0.5)) continue;
            sd += gPool[pc.offX + 9 * P + j].xyz - hv[(ry + 2) * 5 + rx + 2]; sv += 1.0;
        }
        rectH = hist + sd / max(sv, 1.0);
        clF = n0.w + n15.z - (hvd ? 0.0 : 1e4);
        clR = n0.w + n15.w - (hvd ? 0.0 : 1e4);
        betaF = hvd ? 1.0 / (1.0 + exp(-n16.x)) : 0.0;
    }
    // --dhist (p26 bit20): on a disoccluded pixel the reprojected history (and its 5x5 median) belongs to the occluder that just moved
    // away, yet v30 still gives it ~75-90% of the weight, so every revealed strip starts with the occluder's colour and the history
    // carries it on as a translucent trail behind moving silhouettes. Take the history candidates away there (fresh start, as DLSS does).
    // Mode 1 drops unconditionally; modes 2/3 (bits 20-21) only where the history also contradicts the current frame's fine edge-aware
    // level 2 by more than 0.1 / 0.2 (log): on a silhouette whose 1-px rim flips surface with the sub-pixel jitter, history and level 2
    // are both the same fg/bg blend and agree, so the edge keeps its accumulated anti-aliasing; a revealed strip does not agree.
    const uint dhm = (pc.p26 >> 20) & 3u;
    if (dhm != 0 && !hvd)
    {
        const float3 dg = abs(log(1.0 + max(lev[2], 0.0)) - hist);
        const float gT = dhm == 3u ? 0.2 : 0.1;
        const float wd = dhm == 1u ? 1.0 : saturate((max(max(dg.x, dg.y), dg.z) - gT) / gT);
        cl[0] -= 20.0 * wd; cl[18] -= 20.0 * wd;
    }
    if (pc.outPlanes != 0 && hvd) cl[0] += asfloat(pc.outPlanes) * saturate(8.0 * gPool[pc.offX + 5 * P + i].z);  // --hbias experiment
    if (pc.stride != 0 && hvd) { const float cb = asfloat(pc.stride) * saturate(8.0 * gPool[pc.offX + 5 * P + i].z); cl[14] -= cb; cl[15] -= cb; }  // --cbias experiment
    float3 cgClamp[2] = { float3(0, 0, 0), float3(0, 0, 0) };
    bool cgOn = false;
    float ageW = 1.0, ageV = -1.0, staleV = 0.0, specV = 0.0; bool dfillV = false;
    if (pc.planesB != 0)
    {   // --cage N: per-pixel history age (frames of uninterrupted same-surface history), carried along the motion. A freshly revealed
        // strip starts from a single-frame estimate; holding the coarse levels to that young history freezes its error into streaks,
        // so the coarse clamp / gate below only phases in once the history is old enough (from N/4 to N frames).
        float pa = 0.0, pe = 0.0;
        const bool dfill = pc.offB != 0 && gPool[pc.offB + i].y > 0.5;  // --dhist 4: history taken from a neighbouring pixel, start over
        dfillV = dfill;
        const float2 q = float2(tid.xy) + gMotion.Load(int3(s, 0)).xy * float2(W, H) / float2(rw, rh);
        if (hvd && !dfill && pc.inW == 0 && all(q >= -0.5) && all(q <= float2(W, H) - 0.5))
        {   // max over the bilinear footprint: a 1-px history reject on an edge must not spread its reset into the surroundings
            const float2 q0 = floor(q), fq = q - q0;
            const int2 dm = int2((int)W - 1, (int)H - 1), a0 = clamp(int2(q0), int2(0, 0), dm), a1 = clamp(int2(q0) + 1, int2(0, 0), dm);
            const float4 A00 = gPool[pc.planesA + a0.y * W + a0.x], A10 = gPool[pc.planesA + a0.y * W + a1.x];
            const float4 A01 = gPool[pc.planesA + a1.y * W + a0.x], A11 = gPool[pc.planesA + a1.y * W + a1.x];
            pa = max(max(A00.x, A10.x), max(A01.x, A11.x));
            pe = lerp(lerp(A00.y, A10.y, fq.x), lerp(A01.y, A11.y, fq.x), fq.y);
        }
        const float age = hvd ? min(pa + 1.0, 255.0) : 0.0;
        // --cstale T: running mean (carried along the motion) of the signed log-luma gap between the current frame's fine edge-aware
        // level 2 and the history. Noise and coarse-grid bleed average out; a history that lags the scene (disocclusion trail,
        // smear behind a moving silhouette) keeps a persistent gap. Release the clamp / gate there, so the current frame can
        // correct the history instead of being held to it.
        const float dl = dot(log(1.0 + max(lev[2], 0.0)) - hist, float3(0.2126, 0.7152, 0.0722));
        const float ema = hvd ? lerp(pe, dl, 0.3) : 0.0;
        gPool[pc.planesB + i] = float4(age, ema, 0, 0); ageV = age;
        const float N = asfloat(pc.outW);
        ageW = saturate((age - 0.25 * N) / max(0.75 * N, 1.0));
        const float T0 = asfloat(pc.outH);
        if (T0 > 0.0) { staleV = saturate((abs(ema) - T0) / T0); ageW *= 1.0 - staleV; }
        // --cspec K: view-dependent shading does not follow the surface motion vectors. Under camera motion a glossy reflection
        // slides across the surface, so the reprojected history is stale there and holding the coarse levels to it freezes the old
        // reflection (bright / dark lagging patches on the wood floor, counter tops). Release by specular fraction x glossiness x motion.
        const float KS = asfloat(pc.bOff);
        if (KS > 0.0)
        {
            const float3 LWs = float3(0.2126, 0.7152, 0.0722);
            const float ls = dot(float3(x3.z, x3.w, x4.x), LWs), ld = dot(float3(x2.w, x3.x, x3.y), LWs);
            const float gl = saturate((0.6 - x2.y) / 0.4);
            specV = saturate(floor(KS) * ls / max(ls + ld, 1e-3) * gl) * saturate(8.0 * gPool[pc.offX + 5 * P + i].z);
            // fractional part b in (0,1): partial release. The clamped coarse value then follows the current frame by b per frame
            // (bounded lag of ~1/b frames) while its noise is damped by b, instead of the full noise of an unclamped coarse level.
            const float b = frac(KS);
            specV *= b > 0.0 ? b : 1.0;
            ageW *= 1.0 - specV;
        }
    }
    if (pc.inH != 0 && hvd)
    {   // --cgate: the coarse levels (1/2, 1/4 res, bilateral upsampled) bleed bright areas across edges, and the bleed changes from
        // frame to frame as the content slides over the coarse grid. Where a coarse level disagrees with BOTH the history (so it is
        // not mere noise the history already averaged out) and the finer, edge-aware level 2 (so it is not a real lighting change
        // that the current frame confirms), it is bleed: take its weight away.
        const float gv = asfloat(pc.inH);
        const float3 Hl = max(exp(hist) - 1.0, 0.0);
        if (gv >= 10.0)
        {   // range modes: compare against the 3x3 motion-compensated history range (log space). A converged history has a tight
            // range, so coarse-level noise / bleed falls outside it; a young, noisy or streaky history has a wide range and keeps
            // the coarse levels. [10,20): gate (onset at the range, full at +t). [20,30): clamp the coarse candidates into range +- t.
            float3 hmn = hv[12], hmx = hv[12];
            [unroll] for (int b = -1; b <= 1; ++b) [unroll] for (int a = -1; a <= 1; ++a) { hmn = min(hmn, hv[(b + 2) * 5 + a + 2]); hmx = max(hmx, hv[(b + 2) * 5 + a + 2]); }
            const bool clampMode = gv >= 20.0;
            const float t = max(gv - (clampMode ? 20.0 : 10.0), 1e-3);
            [unroll] for (int l = 3; l < 5; ++l)
            {
                const float3 s = log(1.0 + max(lev[l], 0.0));
                if (clampMode) cgClamp[l - 3] = lerp(s, clamp(s, hmn - t, hmx + t), ageW);
                else { const float3 o = max(max(s - hmx, hmn - s), 0.0); cl[11 + l] -= ageW * 8.0 * saturate(max(o.x, max(o.y, o.z)) / t); }
            }
            cgOn = clampMode;
        }
        else
        {
        const float tau = abs(gv), e = 0.02;
        const bool histOnly = gv < 0.0;   // negative t: gate on the history deviation alone
        [unroll] for (int l = 3; l < 5; ++l)
        {
            const float3 dh = abs(log((lev[l] + e) / (Hl + e))), d2 = abs(log((lev[l] + e) / (max(lev[2], 0.0) + e)));
            const float mh = max(dh.x, max(dh.y, dh.z));
            const float dv = histOnly ? mh : min(mh, max(d2.x, max(d2.y, d2.z)));
            cl[11 + l] -= 8.0 * saturate((dv - tau) / tau);
        }
        }
    }
    if (pc.act != 0 && hvd)
    {   // --cgateh: on top of the range clamp, take the weight off a coarse candidate that still sits far from the history
        const float th = asfloat(pc.act);
        [unroll] for (int l = 3; l < 5; ++l)
        {
            const float3 s = cgOn ? cgClamp[l - 3] : log(1.0 + max(lev[l], 0.0));
            const float3 dh = abs(s - hist);
            cl[11 + l] -= ageW * 8.0 * saturate((max(dh.x, max(dh.y, dh.z)) - th) / th);
        }
    }
    if ((pc.p27 & 536870912) != 0) cl[14] -= 1e4;  // dbg13 diagnostic: drop coarse level 3
    if ((pc.p27 & 1073741824) != 0) { cl[14] -= 1e4; cl[15] -= 1e4; }  // dbg14 diagnostic: drop coarse levels 3+4
    {   // --drop: diagnostic candidate ablation (p26 bits 8..14)
        const uint dp = pc.p26 >> 8;
        if (dp & 1) [unroll] for (int k = 2; k < 11; ++k) cl[k] -= 1e4;
        if (dp & 2) { cl[11] -= 1e4; cl[12] -= 1e4; }
        if (dp & 4) cl[13] -= 1e4;
        if (dp & 8) cl[1] -= 1e4;
        if (dp & 16) { cl[16] -= 1e4; cl[17] -= 1e4; }
        if (dp & 32) cl[18] -= 1e4;
        if (dp & 64) { cl[14] -= 1e4; cl[15] -= 1e4; }
    }
    float M = cl[0]; [unroll] for (int k = 1; k < 19; ++k) M = max(M, cl[k]);
    if (v60) M = max(M, max(clF, clR));
    float3 y = 0; float ws = 0;
    const float3 estIrr = max(float3(n7.w, n8.x, n8.y), 0);
    // v18 A (p26 bit5 = median, bit6 = trim-mean): the 9 raw candidates come from a robust 3x3 statistic of the sample
    const int rob = (pc.p26 & 32) ? 1 : (((pc.p26 & 64) ? 2 : 0));
    float3 rw9[9];
    [unroll] for (int k = 0; k < 9; ++k)
    {
        const int2 q = (k < 3) ? tc[6 + k] : (k < 6 ? tc[8 + k] : tc[10 + k]);
        rw9[k] = rob ? Sr10RobVal(q, rob) : LoadCol(q);
    }
    float3 src[19] = { hist, cur + n0.xyz,
                       log(1.0 + rw9[0]), log(1.0 + rw9[1]), log(1.0 + rw9[2]),
                       log(1.0 + rw9[3]), log(1.0 + rw9[4]), log(1.0 + rw9[5]),
                       log(1.0 + rw9[6]), log(1.0 + rw9[7]), log(1.0 + rw9[8]),
                       log(1.0 + lev[0]), log(1.0 + lev[1]), log(1.0 + lev[2]), log(1.0 + lev[3]), log(1.0 + lev[4]),
                       n7.xyz, log(1.0 + albK * max(exp(min(estIrr, 12.0)) - 1.0, 0)),
                       medH };  // v20 candidate 18: median of the history field
    if (v60)
    {   // fast-history update from the current-frame candidates only (their own renormalized mixture weights), so the fast state never
        // inherits the slow history's lag; beta = 0 where the history is invalid
        float me = clE[0]; [unroll] for (int k = 1; k < 17; ++k) me = max(me, clE[k]);
        float3 ec = 0; float es = 0;
        [unroll] for (int k = 0; k < 17; ++k) { const float we = exp(clE[k] - me); ec += we * src[k + 1]; es += we; }
        gPool[pc.offHist + P + i] = float4(betaF * hf0 + (1.0 - betaF) * (ec / es), 0);
    }
    // v18 A2 (p26 bit7): the current-frame candidate also comes from the robust 3x3 statistic (+ the learned residual)
    if ((pc.p26 & 128) != 0 && rob) src[1] = log(1.0 + Sr10RobVal(s, rob)) + n0.xyz;
    if (p0syn) src[1] = clamp(src[1], mB - P0K, mB + P0K);
    if (p0est) src[16] = clamp(src[16], mB - P0K, mB + P0K);
    if (p0raw) [unroll] for (int k = 2; k < 11; ++k) src[k] = clamp(src[k], mB - P0KR, mB + P0KR);
    if (cgOn) { src[14] = cgClamp[0]; src[15] = cgClamp[1]; }
    if (pc.up != 0)
    {   // --neut diagnostic: the chosen candidate groups carry the history value (same weights, no new information)
        const uint nm = pc.up;
        if (nm & 1) { src[14] = hist; src[15] = hist; }
        if (nm & 2) { src[11] = hist; src[12] = hist; src[13] = hist; }
        if (nm & 4) src[1] = hist;
        if (nm & 8) [unroll] for (int k = 2; k < 11; ++k) src[k] = hist;
        if (nm & 16) { src[16] = hist; src[17] = hist; }
        if (nm & 32) src[18] = hist;
    }
    float wk[19]; ws = 0;
    [unroll] for (int k = 0; k < 19; ++k) { wk[k] = exp(cl[k] - M); ws += wk[k]; }
    [unroll] for (int k = 0; k < 19; ++k) y += wk[k] * src[k];
    float wF = 0, wR = 0;
    if (v60) { wF = exp(clF - M); wR = exp(clR - M); y += wF * hf0 + wR * rectH; ws += wF + wR; }
    y /= ws;
    ws = wF + wR; [unroll] for (int k = 0; k < 19; ++k) ws += exp(cl[k] - M);  // debug views below report the network's own shares
    const float pw18 = exp(cl[18] - M) / ws;  // v20: share of the median-of-history candidate at this pixel (--dbg 6)

    gPool[pc.offHist + i] = float4(y, pmv);  // v22: .w = persistence of the history anomaly
    gPool[pc.offGuide + i] = float4(x2.z * 10.0, x1.z, x1.w, x2.x);
    gPool[pc.p25 + i] = tanh(gPool[pc.offOut + P + i]); gPool[pc.p25 + P + i] = tanh(gPool[pc.offOut + 2 * P + i]);
    oOut[tid.xy] = float4(max(exp(y) - 1.0, 0), 1);
    // v18 debug: dump one candidate as the image (the state keeps updating normally): --dbg 1 hist, 2 residual |n0|, 3 cur, 4 the strongest candidate
    if ((pc.p27 & 2097152) != 0) oOut[tid.xy] = float4(hgv, hgv, hgv, 1);  // v19 gate value
    else if ((pc.p27 & 4194304) != 0) oOut[tid.xy] = float4(pw18, pw18, pw18, 1);
    else if ((pc.p27 & 8388608) != 0) { const float pv = clamp(pmv / (4.0 * PERS_S), 0.0, 1.0); oOut[tid.xy] = float4(pv, pv, pv, 1); }  // v22 persistence  // v20 median-of-history weight
    else if ((pc.p27 & 16777216) != 0) oOut[tid.xy] = float4(sup, sup, sup, 1);  // v23 reproduction (1 = current frame supports the excess)
    else if ((pc.p27 & 33554432) != 0) oOut[tid.xy] = float4(dv > 0.05 ? 1.0 : 0.0, dv > 0.15 ? 1.0 : 0.0, dv > 0.40 ? 1.0 : 0.0, 1);  // v29 dv, three scales
    else if ((pc.p27 & 131072) != 0) oOut[tid.xy] = float4(max(exp(hist) - 1.0, 0), 1);
    else if ((pc.p27 & 262144) != 0) oOut[tid.xy] = float4(abs(n0.xyz), 1);
    else if ((pc.p27 & 524288) != 0) oOut[tid.xy] = float4(max(exp(cur) - 1.0, 0), 1);
    else if ((pc.p27 & 1048576) != 0)
    {
        float bb = cl[0]; [unroll] for (int kd = 1; kd < 19; ++kd) bb = max(bb, cl[kd]);
        float3 sv = src[0]; [unroll] for (int kd2 = 1; kd2 < 19; ++kd2) if (cl[kd2] >= bb - 0.01) sv = src[kd2];
        oOut[tid.xy] = float4(max(exp(sv) - 1.0, 0), 1);
    }
    // v30 debug: mixture weight shares, to see which candidate owns a pixel (--dbg 10 / 11 / 15)
    else if ((pc.p27 & 201326592) == 201326592) oOut[tid.xy] = float4(exp(cl[11] - M) / ws + exp(cl[12] - M) / ws, exp(cl[16] - M) / ws + exp(cl[17] - M) / ws, pw18, 1);  // dbg15: shares of level 0+1 / n7+est / median
    else if ((pc.p27 & 67108864) != 0) oOut[tid.xy] = float4(exp(cl[13] - M) / ws, exp(cl[14] - M) / ws, exp(cl[15] - M) / ws, 1);  // shares of level 2 / 3 / 4
    else if ((pc.p27 & 134217728) != 0) { float sr = 0; [unroll] for (int kr = 2; kr < 11; ++kr) sr += exp(cl[kr] - M) / ws; oOut[tid.xy] = float4(exp(cl[0] - M) / ws, exp(cl[1] - M) / ws, sr, 1); }  // shares of hist / cur / 9 raw
    else if ((pc.p27 & 268435456) != 0) { const float3 t3 = saturate(lev[3]); const float3 t4 = saturate(lev[4]); oOut[tid.xy] = float4(t3.x, t4.x, saturate(lev[0]).x, 1); }  // dbg12: radiance of level 3 / 4 / 0 (demodulated)
    const uint shw = (pc.p26 >> 16) & 15;  // --dshow n: display candidate value (state updates normally): 1..5 level n-1, 6 raw9 centre, 7 est, 8 est irr*alb, 9-13 affinity, 14 motion input
    if (shw >= 1 && shw <= 5) oOut[tid.xy] = float4(lev[shw - 1], 1);
    else if (shw == 6) oOut[tid.xy] = float4(rw9[4], 1);
    else if (shw == 7) oOut[tid.xy] = float4(max(exp(src[16]) - 1.0, 0), 1);
    else if (shw == 8) oOut[tid.xy] = float4(max(exp(src[17]) - 1.0, 0), 1);
    else if (shw == 14) { const float mvmIn = gPool[pc.offX + 5 * P + i].z; oOut[tid.xy] = float4(mvmIn, mvmIn, mvmIn, 1); }  // network motion-magnitude input
    else if (shw == 15) oOut[tid.xy] = float4(ageW, hvd ? 1.0 : 0.0, dfillV ? 1.0 : max(staleV, specV), 1);  // --cage: weight / history valid / --cstale, --cspec release or --dhist 4 fill
    else if (shw >= 9 && shw <= 13 && pc.offA != 0)
    {   // 9/10/11: centre-tap share of affinity level 2/1/0, 12: level-2 bw/(1+bw), 13: level-2 cw/(1+cw)
        const float HB[5] = { 1.0 / 16.0, 0.25, 0.375, 0.25, 1.0 / 16.0 };
        const uint ri = s.y * rw + s.x, lv = shw == 9 ? 2u : (shw == 10 ? 1u : (shw == 11 ? 0u : 2u));
        const float4 f0 = gPool[pc.offA + ri], f1 = gPool[pc.offA + AR + ri];
        const float4 a2 = gPool[pc.offA + 2 * AR + ri], a3 = gPool[pc.offA + 3 * AR + ri], a4 = gPool[pc.offA + 4 * AR + ri];
        const float ar[10] = { a2.x, a2.y, a2.z, a2.w, a3.x, a3.y, a3.z, a3.w, a4.x, a4.y };
        const float bw = ar[lv] > 20.0 ? ar[lv] : log(1.0 + exp(ar[lv])), cw = exp(clamp(ar[5 + lv], -6.0, 6.0));
        float den = 0, wc = 0; const int d = 1 << lv;
        for (int j = 0; j < 5; ++j) for (int k = 0; k < 5; ++k)
        {
            const int2 q = clamp(s + int2(k - 2, j - 2) * d, int2(0, 0), smax); const uint qi = q.y * rw + q.x;
            const float4 g0 = gPool[pc.offA + qi] - f0, g1 = gPool[pc.offA + AR + qi] - f1;
            float w = HB[k] * HB[j] * exp(-bw * (dot(g0, g0) + dot(g1, g1)));
            if (j == 2 && k == 2) { w *= cw; wc = w; }
            den += w;
        }
        const float v = shw <= 11 ? wc / den : (shw == 12 ? bw / (1.0 + bw) : cw / (1.0 + cw));
        oOut[tid.xy] = float4(v, v, v, 1);
    }
}

// Temporal accumulation of the coarse affinity levels 3 / 4 (render res, albedo-demodulated). They are wide single-frame blurs of the
// 1 spp input, so their low-frequency noise is redrawn every frame. Static, the network gives them ~2% of the mixture; under camera
// motion ~15-20%, and that fresh blotch noise is what crawls over flat walls while moving. Accumulating them along the motion
// vectors (same-surface pixels only: X plane 4 validity written by the render-res DnPrep) keeps the network's own weights but feeds
// it a stable coarse estimate. Raising the history weight instead drags frozen noise into streaks along the motion.
// offX = render-res X, offA = level planes (levels 3 / 4 rewritten in place), offB = previous accumulation (2 planes),
// offOut = new accumulation, p25 = blend weight of the current frame.
[numthreads(8, 8, 1)]
void DnCoarseTA(uint3 tid : SV_DispatchThreadID)
{
    const uint rw = pc.renderW, rh = pc.renderH;
    if (tid.x >= rw || tid.y >= rh) return;
    const uint AR = rw * rh, i = tid.y * rw + tid.x;
    const float4 v4 = gPool[pc.offX + 4 * AR + i];
    const float valid = pc.reset != 0 ? 0.0 : saturate(v4.y * (1.0 - v4.z) * (1.0 - v4.w));
    const float a = 1.0 - (1.0 - asfloat(pc.p25)) * valid;
    const float2 q = float2(tid.xy) + gMotion.Load(int3(tid.xy, 0)).xy;  // previous-frame pixel coordinates (render px)
    const float2 q0 = floor(q), fr = q - q0;
    const int2 smax = int2(rw - 1, rh - 1), c0 = clamp(int2(q0), int2(0, 0), smax), c1 = clamp(int2(q0) + 1, int2(0, 0), smax);
    [unroll] for (uint l = 0; l < 2; ++l)
    {
        const uint pb = pc.offB + l * AR;
        const float3 prev = lerp(lerp(gPool[pb + c0.y * rw + c0.x].xyz, gPool[pb + c0.y * rw + c1.x].xyz, fr.x),
                                 lerp(gPool[pb + c1.y * rw + c0.x].xyz, gPool[pb + c1.y * rw + c1.x].xyz, fr.x), fr.y);
        float4 c = gPool[pc.offA + (3 + l) * AR + i];
        c.xyz = lerp(prev, c.xyz, a);
        gPool[pc.offOut + l * AR + i] = c;
        gPool[pc.offA + (3 + l) * AR + i] = c;
    }
}

// v6 afk: one level of the learned-affinity a-trous filter at render res (mirrors af_filter in train/denoiser.py). 5x5 B3-spline taps
// with dilation 2^level (edge clamp), weight exp(-bandwidth * |f_q - f_p|^2) over 8 learned features, centre tap scaled by exp(cw).
// Level 0 reads the albedo-demodulated current frame directly. wOff = affinity head (5 fp32 planes: f0-3, f4-7, bw0-3, (bw4, cw0-2), (cw3, cw4, -, -)),
// offA = previous level, offOut = this level, p25 = level.
static const float AF_H[5] = { 1.0 / 16.0, 0.25, 0.375, 0.25, 1.0 / 16.0 };
float3 AfIn(int2 q, uint lev)
{
    if (lev == 0)
    {
        const float3 alb = Sr10Alb(q);
        return LoadCol(q) / alb;
    }
    return gPool[pc.offA + q.y * pc.renderW + q.x].xyz;
}
[numthreads(8, 8, 1)]
void DnAfLevel(uint3 tid : SV_DispatchThreadID)
{
    if (tid.x >= pc.renderW || tid.y >= pc.renderH) return;
    const uint rw = pc.renderW, AR = rw * pc.renderH, lev = pc.p25, i = tid.y * rw + tid.x;
    const float4 f0 = gPool[pc.wOff + i], f1 = gPool[pc.wOff + AR + i];
    const float4 a2 = gPool[pc.wOff + 2 * AR + i], a3 = gPool[pc.wOff + 3 * AR + i], a4 = gPool[pc.wOff + 4 * AR + i];
    const float ar[10] = { a2.x, a2.y, a2.z, a2.w, a3.x, a3.y, a3.z, a3.w, a4.x, a4.y };
    const float bw = ar[lev] > 20.0 ? ar[lev] : log(1.0 + exp(ar[lev]));  // softplus (torch threshold 20)
    float cw = exp(clamp(ar[5 + lev], -6.0, 6.0));
    // v15 specular-softness dial (p26 bit3 / bit4, level 0 only): interpolate the centre boost toward 1, i.e. 1 + (cw-1)*alpha
    // with alpha 0.7 / 0.4. The fine level is the only one that can keep a 1-2 px highlight sharp, so this softens metal glints
    // without touching the coarse levels the walls are made of.
    if (lev == 0 && (pc.p26 & 24)) cw = 1.0 + (cw - 1.0) * ((pc.p26 & 16) ? 0.4 : 0.7);
    const int d = 1 << lev; const int2 mxp = int2(rw - 1, pc.renderH - 1);
    const bool trust = lev == 0 && (pc.p26 & 1);  // v11: level-0 taps scaled by the learned per-sample trust sigmoid(a18)
    float3 num = 0; float den = 0;
    for (int j = 0; j < 5; ++j)
        for (int k = 0; k < 5; ++k)
        {
            const int2 q = clamp(int2(tid.xy) + int2(k - 2, j - 2) * d, int2(0, 0), mxp);
            const uint qi = q.y * rw + q.x;
            const float4 g0 = gPool[pc.wOff + qi] - f0, g1 = gPool[pc.wOff + AR + qi] - f1;
            float w = AF_H[k] * AF_H[j] * exp(-bw * (dot(g0, g0) + dot(g1, g1)));
            if (j == 2 && k == 2) w *= cw;
            if (trust)
            {
                float tl = gPool[pc.wOff + 4 * AR + qi].z;  // v11b outlier prior (p26 & 2): - beta * relu(l - max8 - tau), beta = bOff, tau = p27 (float bits), offB = DnAfNz output
                if (pc.p26 & 2) tl -= asfloat(pc.bOff) * max(gPool[pc.offB + 4 * AR + qi].y - asfloat(pc.p27), 0.0);
                w /= 1.0 + exp(-clamp(tl, -12.0, 12.0));
            }
            num += w * AfIn(q, lev); den += w;
        }
    gPool[pc.offOut + i] = float4(num / den, 0);
}

// v11: input B of the affinity head conv = [X render planes 1-4 (copied), noisy-radiance plane] (mirrors af_noisy in train/denoiser.py):
// l = log1p(mean(col / albedo)), l - max and l - mean of its 8 neighbours (edge clamp), log1p(mean(col)). offA = XR, offOut = 5-plane buffer.
float AfNzL(int2 q) { const float3 c = LoadCol(q) / Sr10Alb(q); return log(1.0 + (c.x + c.y + c.z) / 3.0); }
[numthreads(8, 8, 1)]
void DnAfNz(uint3 tid : SV_DispatchThreadID)
{
    if (tid.x >= pc.renderW || tid.y >= pc.renderH) return;
    const uint rw = pc.renderW, AR = rw * pc.renderH, i = tid.y * rw + tid.x;
    [unroll] for (uint k = 0; k < 4; ++k) gPool[pc.offOut + k * AR + i] = gPool[pc.offA + (k + 1) * AR + i];
    const int2 p = int2(tid.xy), mxp = int2(rw - 1, pc.renderH - 1);
    const float l = AfNzL(p);
    float mx = -1e30, sm = 0;
    [unroll] for (int j = -1; j <= 1; ++j) [unroll] for (int k = -1; k <= 1; ++k)
    {
        if (j == 0 && k == 0) continue;
        const float v = AfNzL(clamp(p + int2(k, j), int2(0, 0), mxp)); mx = max(mx, v); sm += v;
    }
    const float3 c = LoadCol(p);
    gPool[pc.offOut + 4 * AR + i] = float4(l, l - mx, l - sm / 8.0, log(1.0 + (c.x + c.y + c.z) / 3.0));
}

// v11 pyramid (levels 3 / 4, mirrors af_filter AF_PYR): a coarse buffer has 5 planes [f0-3, f4-7, (bw3, bw4, -, -), x, y] of outW x outH.
// DnAfDown = 2x2 box mean (odd sizes edge-clamped, coarse size = ceil(n / 2)) of inW x inH. p25 = 0: from the fine head wOff (f, softplus bw3 / bw4)
// and the fine level 2 at offB; p25 = 1: from the coarse buffer offA, x taken from its y plane.
// v13 (p27 bit 2): per-channel trimmed mean with the maximum of the 4 samples dropped (blocks that run past the image edge keep the
// box mean), mirrors train/denoiser.py _down2 with AF_TRIM.
[numthreads(8, 8, 1)]
void DnAfDown(uint3 tid : SV_DispatchThreadID)
{
    if (tid.x >= pc.outW || tid.y >= pc.outH) return;
    const uint IA = pc.inW * pc.inH, OA = pc.outW * pc.outH, o = tid.y * pc.outW + tid.x;
    float4 a0 = 0, a1 = 0, ab = 0, ax = 0, m0 = -1e30, m1 = -1e30, mb = -1e30, mx = -1e30;
    [unroll] for (uint t = 0; t < 4; ++t)
    {
        const uint2 q = min(tid.xy * 2 + uint2(t & 1, t >> 1), uint2(pc.inW - 1, pc.inH - 1));
        const uint qi = q.y * pc.inW + q.x;
        float4 v0, v1, vb, vx;
        if (pc.p25 == 0)
        {
            const float b3 = gPool[pc.wOff + 2 * IA + qi].w, b4 = gPool[pc.wOff + 3 * IA + qi].x;
            v0 = gPool[pc.wOff + qi]; v1 = gPool[pc.wOff + IA + qi];
            vb = float4(b3 > 20.0 ? b3 : log(1.0 + exp(b3)), b4 > 20.0 ? b4 : log(1.0 + exp(b4)), 0, 0);
            vx = gPool[pc.offB + qi];
        }
        else
        {
            v0 = gPool[pc.offA + qi]; v1 = gPool[pc.offA + IA + qi]; vb = gPool[pc.offA + 2 * IA + qi]; vx = gPool[pc.offA + 4 * IA + qi];
        }
        a0 += v0; a1 += v1; ab += vb; ax += vx;
        m0 = max(m0, v0); m1 = max(m1, v1); mb = max(mb, vb); mx = max(mx, vx);
    }
    const bool trim = ((pc.p27 & 4) != 0) && (tid.x * 2 + 1 < pc.inW) && (tid.y * 2 + 1 < pc.inH);
    const float4 o0 = trim ? (a0 - m0) * (1.0 / 3.0) : a0 * 0.25;
    const float4 o1 = trim ? (a1 - m1) * (1.0 / 3.0) : a1 * 0.25;
    const float4 ob = trim ? (ab - mb) * (1.0 / 3.0) : ab * 0.25;
    const float4 ox = trim ? (ax - mx) * (1.0 / 3.0) : ax * 0.25;
    gPool[pc.offOut + o] = o0; gPool[pc.offOut + OA + o] = o1; gPool[pc.offOut + 2 * OA + o] = ob;
    gPool[pc.offOut + 3 * OA + o] = float4(ox.xyz, 0);
}

// Coarse level: 5x5 B3 taps with dilation 4 (edge clamp) on coarse buffer offA (outW x outH) x -> y, bandwidth = plane 2 component p25, no centre boost.
[numthreads(8, 8, 1)]
void DnAfLevelC(uint3 tid : SV_DispatchThreadID)
{
    if (tid.x >= pc.outW || tid.y >= pc.outH) return;
    const uint cw_ = pc.outW, CA = cw_ * pc.outH, i = tid.y * cw_ + tid.x;
    const float4 f0 = gPool[pc.offA + i], f1 = gPool[pc.offA + CA + i], bb = gPool[pc.offA + 2 * CA + i];
    const float bw = pc.p25 == 0 ? bb.x : bb.y;
    const int2 mxp = int2(cw_ - 1, pc.outH - 1);
    float3 num = 0; float den = 0;
    for (int j = 0; j < 5; ++j)
        for (int k = 0; k < 5; ++k)
        {
            const int2 q = clamp(int2(tid.xy) + int2(k - 2, j - 2) * 4, int2(0, 0), mxp);
            const uint qi = q.y * cw_ + q.x;
            const float4 g0 = gPool[pc.offA + qi] - f0, g1 = gPool[pc.offA + CA + qi] - f1;
            const float w = AF_H[k] * AF_H[j] * exp(-bw * (dot(g0, g0) + dot(g1, g1)));
            num += w * gPool[pc.offA + 3 * CA + qi].xyz; den += w;
        }
    gPool[pc.offA + 4 * CA + i] = float4(num / den, 0);
}

// Joint-bilateral upsampling of coarse buffer offA (inW x inH, scale p26) into render-res level p25 (offOut), mixed with the pixel's own
// previous level (offB) like the a-trous centre tap: centre k_c exp(cw), 2x2 bilinear coarse taps (1 - k_c) bil exp(-bw |f - f_c|^2), k_c = (3/8)^2.
[numthreads(8, 8, 1)]
void DnAfUp(uint3 tid : SV_DispatchThreadID)
{
    if (tid.x >= pc.renderW || tid.y >= pc.renderH) return;
    const uint rw = pc.renderW, AR = rw * pc.renderH, i = tid.y * rw + tid.x, lev = pc.p25;
    const uint CA = pc.inW * pc.inH;
    const float4 f0 = gPool[pc.wOff + i], f1 = gPool[pc.wOff + AR + i];
    const float4 a2 = gPool[pc.wOff + 2 * AR + i], a3 = gPool[pc.wOff + 3 * AR + i], a4 = gPool[pc.wOff + 4 * AR + i];
    const float ab = lev == 3 ? a2.w : a3.x;
    const float bw = ab > 20.0 ? ab : log(1.0 + exp(ab));
    const float kc = AF_H[2] * AF_H[2], wc = kc * exp(clamp(lev == 3 ? a4.x : a4.y, -6.0, 6.0));
    float3 num = wc * gPool[pc.offB + i].xyz; float den = wc;
    const float2 u = (float2(tid.xy) + 0.5) / (float)pc.p26 - 0.5, u0 = floor(u), fr = u - u0;
    const int2 mxc = int2(pc.inW - 1, pc.inH - 1);
    [unroll] for (uint t = 0; t < 4; ++t)
    {
        const int2 q = clamp(int2(u0) + int2(t & 1, t >> 1), int2(0, 0), mxc);
        const uint qi = q.y * pc.inW + q.x;
        const float bil = ((t & 1) ? fr.x : 1.0 - fr.x) * ((t >> 1) ? fr.y : 1.0 - fr.y);
        const float4 g0 = gPool[pc.offA + qi] - f0, g1 = gPool[pc.offA + CA + qi] - f1;
        const float w = (1.0 - kc) * bil * exp(-bw * (dot(g0, g0) + dot(g1, g1)));
        num += w * gPool[pc.offA + 4 * CA + qi].xyz; den += w;
    }
    gPool[pc.offOut + i] = float4(num / den, 0);
}



// ------------------------------------------------------------------------------------------------
// Transformer variant (v2): 2 full-res stem convs -> 1/4-res tokens (64 ch) -> 4 pre-LN windowed-attention blocks (8x8 window, alternating 4-token
// shift, 4 heads, learned relative-position bias) whose queries also attend to the previous frame's k,v in the 3x3 token neighbourhood of the
// motion-reprojected position -> conv decoder (+ extra full-res layer). 8 recurrent feature channels are warped into the next frame by DnPrep.
// Mirrors TNet in train/denoiser.py. Weights per block (floats, offsets below) follow the DnConv layers.
// ------------------------------------------------------------------------------------------------
static const uint O_LN1G = 0, O_LN1B = 64, O_QKVW = 128, O_QKVB = 12416, O_REL = 12608, O_PROJW = 13520, O_PROJB = 17616,
                  O_LN2G = 17680, O_LN2B = 17744, O_FC1W = 17808, O_FC1B = 26000, O_FC2W = 26128, O_FC2B = 34320, O_HREL = 34384, O_HW = 34420,
                  O_SD = 34424, O_SN = 34428, O_TD = 34432, O_TN = 34436, O_TV = 34440; // block = 34444 floats
static float tx[64], tn[64], th[128];

float WF(uint i) { return gW[i >> 2][i & 3]; }
float Gelu(float x) { float u = clamp(0.7978845608 * (x + 0.044715 * x * x * x), -15.0, 15.0); return 0.5 * x * (1.0 + tanh(u)); }
float Dot64(uint f4) { float s = 0; [loop] for (uint i = 0; i < 16; ++i) { float4 w = gW[f4 + i]; s += w.x * tn[4 * i] + w.y * tn[4 * i + 1] + w.z * tn[4 * i + 2] + w.w * tn[4 * i + 3]; } return s; }
float Dot128(uint f4) { float s = 0; [loop] for (uint i = 0; i < 32; ++i) { float4 w = gW[f4 + i]; s += w.x * th[4 * i] + w.y * th[4 * i + 1] + w.z * th[4 * i + 2] + w.w * th[4 * i + 3]; } return s; }
void LoadTx(uint off, uint idx, uint P) { [loop] for (uint p = 0; p < 16; ++p) { float4 v = gPool[off + p * P + idx]; tx[4 * p] = v.x; tx[4 * p + 1] = v.y; tx[4 * p + 2] = v.z; tx[4 * p + 3] = v.w; } }
void LayerNormTx(uint g, uint b)
{
    float m = 0; for (uint i = 0; i < 64; ++i) m += tx[i];
    m /= 64.0;
    float v = 0; for (uint j = 0; j < 64; ++j) { float d = tx[j] - m; v += d * d; }
    float r = rsqrt(v / 64.0 + 1e-5);
    for (uint k = 0; k < 64; ++k) tn[k] = (tx[k] - m) * r * WF(g + k) + WF(b + k);
}

// Pre-LN + QKV projection per token. Reads tokens (offA), writes q (16 planes) to offOut and k,v (32 planes, head-major) to offHist.
// The k,v planes are kept for the next frame's temporal attention (ping-pong buffers per block).
[numthreads(8, 8, 1)]
void DnTfQKV(uint3 tid : SV_DispatchThreadID)
{
    if (tid.x >= pc.outW || tid.y >= pc.outH) return;
    uint P = pc.outW * pc.outH, idx = tid.y * pc.outW + tid.x, bf = pc.wOff * 4;
    LoadTx(pc.offA, idx, P);
    LayerNormTx(bf + O_LN1G, bf + O_LN1B);
    [loop] for (uint o4 = 0; o4 < 48; ++o4)
    {
        float4 r;
        [unroll] for (uint k = 0; k < 4; ++k) { uint o = o4 * 4 + k; r[k] = Dot64((bf + O_QKVW) / 4 + o * 16) + WF(bf + O_QKVB + o); }
        if (o4 < 16) gPool[pc.offOut + o4 * P + idx] = r;
        else gPool[pc.offHist + (o4 - 16) * P + idx] = r;
    }
}

groupshared float sK[64 * 16], sV[64 * 16];
groupshared float4 sG[64];

// Windowed multi-head self attention. One 8x8 group per window; window origin is shifted by pc.stride tokens; out-of-image keys are skipped.
// Token geometry (depth, normal at display pixel 4x,4y) is written to pc.inW (current frame) and read back next frame from pc.inH:
// spatial keys get a learned penalty for depth/normal differences (fix D); temporal keys on another surface are rejected / penalised and
// the temporal keys are gated by the history-valid fraction of the token's 4x4 footprint (fix A).
[numthreads(8, 8, 1)]
void DnTfAttn(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID)
{
    const int off = (int)pc.stride, tw = (int)pc.outW, thh = (int)pc.outH;
    const int x = (int)gid.x * 8 - off + (int)lid.x, y = (int)gid.y * 8 - off + (int)lid.y;
    const bool valid = x >= 0 && y >= 0 && x < tw && y < thh;
    const uint li = lid.y * 8 + lid.x, P = pc.outW * pc.outH, idx = valid ? (uint)(y * tw + x) : 0, bf = pc.wOff * 4;
    // p26 (transformer-SR): tokens / X live at render resolution (token = render pixel 4x,4y)
    const bool rmode = pc.p26 != 0;
    const uint XW = rmode ? pc.renderW : pc.dispW, XH = rmode ? pc.renderH : pc.dispH;
    // reproject this token (display pixel 4x,4y) exactly like DnPrep does: nearest jittered render sample's motion vector
    float2 tp = 0; int nx = 0, ny = 0; bool hvalid = false;
    float4 geo = 0; float ez = 1, vfrac = 0;
    if (valid)
    {
        const uint P0 = XW * XH, pix = (4 * y) * XW + 4 * x;
        const float4 x1 = gPool[pc.offX + P0 + pix], x2 = gPool[pc.offX + 2 * P0 + pix];
        geo = float4(x2.z * 10.0, x1.z, x1.w, x2.x);
        gPool[pc.inW + idx] = geo;
        [unroll] for (int vy = -1; vy <= 2; ++vy) [unroll] for (int vx = -1; vx <= 2; ++vx)
        {
            const int px = clamp(4 * x + vx, 0, (int)XW - 1), py = clamp(4 * y + vy, 0, (int)XH - 1);
            const float4 v4 = gPool[pc.offX + 4 * P0 + py * XW + px];
            vfrac += (v4.y > 0.5 && v4.z < 0.5 && v4.w < 0.5) ? 1.0 : 0.0;
        }
        vfrac *= 1.0 / 16.0;
    }
    sG[li] = geo;
    if (valid)
    {
        // same-surface test from DnPrep's X plane 4 (inb, depth mismatch, normal mismatch) at this pixel
        float4 xm = gPool[pc.offX + 4 * XW * XH + (4 * y) * XW + 4 * x];
        if (rmode)
        {
            const int2 s = int2(4 * x, 4 * y);
            tp = (float2(s) + gMotion.Load(int3(s, 0)).xy) * 0.25;
            ez = gExpZ.Load(int3(s, 0)).x;
            hvalid = pc.reset == 0 && vfrac >= 0.5;
        }
        else
        {
            const float2 dsz = float2(pc.dispW, pc.dispH), rsz = float2(pc.renderW, pc.renderH);
            float2 t = (float2(4 * x, 4 * y) + 0.5) * rsz / dsz;
            int2 s = clamp(int2(floor(t - float2(pc.jx, pc.jy))), int2(0, 0), int2(pc.renderW - 1, pc.renderH - 1));
            float2 pp = (t + gMotion.Load(int3(s, 0)).xy) * dsz / rsz;
            ez = gExpZ.Load(int3(s, 0)).x;
            hvalid = pc.reset == 0 && all(pp >= 0) && all(pp < dsz) && vfrac >= 0.5;
            tp = (pp - 0.5) * 0.25;
        }
        hvalid = hvalid && xm.y > 0.5 && xm.z < 0.5 && xm.w < 0.5;
        nx = (int)floor(tp.x + 0.5); ny = (int)floor(tp.y + 0.5);
    }
    [loop] for (uint h = 0; h < 4; ++h)
    {
        if (valid)
            for (uint j = 0; j < 4; ++j)
            {
                float4 kk = gPool[pc.offHist + (4 * h + j) * P + idx], vv = gPool[pc.offHist + (16 + 4 * h + j) * P + idx];
                sK[li * 16 + 4 * j] = kk.x; sK[li * 16 + 4 * j + 1] = kk.y; sK[li * 16 + 4 * j + 2] = kk.z; sK[li * 16 + 4 * j + 3] = kk.w;
                sV[li * 16 + 4 * j] = vv.x; sV[li * 16 + 4 * j + 1] = vv.y; sV[li * 16 + 4 * j + 2] = vv.z; sV[li * 16 + 4 * j + 3] = vv.w;
            }
        GroupMemoryBarrierWithGroupSync();
        if (valid)
        {
            float q[16], acc[16];
            for (uint j = 0; j < 4; ++j) { float4 qq = gPool[pc.offB + (4 * h + j) * P + idx]; q[4 * j] = qq.x; q[4 * j + 1] = qq.y; q[4 * j + 2] = qq.z; q[4 * j + 3] = qq.w; }
            for (uint d = 0; d < 16; ++d) acc[d] = 0;
            float m = -1e30, l = 0;
            [loop] for (uint b = 0; b < 64; ++b)
            {
                const int bx = (int)(b & 7), by = (int)(b >> 3);
                const int kx = (int)gid.x * 8 - off + bx, ky = (int)gid.y * 8 - off + by;
                if (kx < 0 || ky < 0 || kx >= tw || ky >= thh) continue;
                float s = 0; for (uint e = 0; e < 16; ++e) s += q[e] * sK[b * 16 + e];
                s = s * 0.25 + WF(bf + O_REL + h * 228 + (by - (int)lid.y + 7) * 15 + (bx - (int)lid.x + 7));
                const float4 gk = sG[b];
                s += WF(bf + O_SD + h) * saturate(abs(gk.x - geo.x) / max(geo.x, 0.05) * 10.0) + WF(bf + O_SN + h) * saturate((1.0 - dot(geo.yzw, gk.yzw)) * 2.0);
                float mn = max(m, s), c = exp(m - mn), p = exp(s - mn);
                l = l * c + p;
                for (uint f = 0; f < 16; ++f) acc[f] = acc[f] * c + p * sV[b * 16 + f];
                m = mn;
            }
            // temporal keys: previous frame's k,v (offGuide) in the 3x3 token neighbourhood of the motion-reprojected position
            if (hvalid)
                [loop] for (uint jn = 0; jn < 9; ++jn)
                {
                    const int kx = nx + (int)(jn % 3) - 1, ky = ny + (int)(jn / 3) - 1;
                    if (kx < 0 || ky < 0 || kx >= tw || ky >= thh) continue;
                    const uint kidx = (uint)(ky * tw + kx);
                    const float4 gp = gPool[pc.inH + kidx];
                    const float rd = abs(gp.x - ez) / max(ez, 0.05), nd = 1.0 - dot(gp.yzw, geo.yzw);
                    if (rd > 0.25 || nd > 0.5) continue; // previous token lies on a different surface
                    float hk[16], hvv[16];
                    for (uint j = 0; j < 4; ++j)
                    {
                        float4 kk = gPool[pc.offGuide + (4 * h + j) * P + kidx], vv = gPool[pc.offGuide + (16 + 4 * h + j) * P + kidx];
                        hk[4 * j] = kk.x; hk[4 * j + 1] = kk.y; hk[4 * j + 2] = kk.z; hk[4 * j + 3] = kk.w;
                        hvv[4 * j] = vv.x; hvv[4 * j + 1] = vv.y; hvv[4 * j + 2] = vv.z; hvv[4 * j + 3] = vv.w;
                    }
                    float s = 0; for (uint e = 0; e < 16; ++e) s += q[e] * hk[e];
                    const float dx = (float)kx - tp.x, dy = (float)ky - tp.y;
                    s = s * 0.25 + WF(bf + O_HREL + h * 9 + jn) + WF(bf + O_HW + h) * (dx * dx + dy * dy);
                    s += WF(bf + O_TD + h) * saturate(rd * 10.0) + WF(bf + O_TN + h) * saturate(nd * 2.0) + WF(bf + O_TV + h) * (1.0 - vfrac);
                    float mn = max(m, s), c = exp(m - mn), p = exp(s - mn);
                    l = l * c + p;
                    for (uint f = 0; f < 16; ++f) acc[f] = acc[f] * c + p * hvv[f];
                    m = mn;
                }
            for (uint j = 0; j < 4; ++j)
                gPool[pc.offOut + (4 * h + j) * P + idx] = float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]) / l;
        }
        GroupMemoryBarrierWithGroupSync();
    }
}

// x += proj(attn); x += fc2(gelu(fc1(LN2(x)))). Tokens (offA) are updated in place; attention output is read from offB.
[numthreads(8, 8, 1)]
void DnTfMLP(uint3 tid : SV_DispatchThreadID)
{
    if (tid.x >= pc.outW || tid.y >= pc.outH) return;
    uint P = pc.outW * pc.outH, idx = tid.y * pc.outW + tid.x, bf = pc.wOff * 4;
    LoadTx(pc.offA, idx, P);
    [loop] for (uint p = 0; p < 16; ++p) { float4 v = gPool[pc.offB + p * P + idx]; tn[4 * p] = v.x; tn[4 * p + 1] = v.y; tn[4 * p + 2] = v.z; tn[4 * p + 3] = v.w; }
    [loop] for (uint o = 0; o < 64; ++o) tx[o] += Dot64((bf + O_PROJW) / 4 + o * 16) + WF(bf + O_PROJB + o);
    LayerNormTx(bf + O_LN2G, bf + O_LN2B);
    [loop] for (uint h = 0; h < 128; ++h) th[h] = Gelu(Dot64((bf + O_FC1W) / 4 + h * 16) + WF(bf + O_FC1B + h));
    [loop] for (uint c = 0; c < 64; ++c) tx[c] += Dot128((bf + O_FC2W) / 4 + c * 32) + WF(bf + O_FC2B + c);
    [loop] for (uint w = 0; w < 16; ++w) gPool[pc.offA + w * P + idx] = float4(tx[4 * w], tx[4 * w + 1], tx[4 * w + 2], tx[4 * w + 3]);
}