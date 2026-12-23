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
[numthreads(8, 8, 1)]
void DnPrep(uint3 tid : SV_DispatchThreadID)
{
    // p27 bit8 (transformer-SR): one output per RENDER pixel at its own jittered sample position (X has render-res planes)
    const bool rmode = (pc.p27 & 256) != 0;
    const uint oW = rmode ? pc.renderW : pc.dispW, oH = rmode ? pc.renderH : pc.dispH;
    if (tid.x >= oW || tid.y >= oH) return;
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
    float3 cur = log(1.0 + col);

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
    int2 g = clamp(int2(floor(pp)), int2(0, 0), dmax);
    float4 gv = gPool[pc.offGuide + g.y * W + g.x];
    float dmis = saturate(abs(gv.x - ez) / max(ez, 0.05) * 20.0);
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
            float dm = saturate(abs(gk.x - ez) / max(ez, 0.05) * 20.0), nm = saturate((1.0 - dot(gk.yzw, nr.xyz)) * 4.0);
            tv[k] = tw[k] * (1 - dm) * (1 - nm);
            den += tv[k]; num += tv[k] * hs[k]; ds += tv[k] * dm; ns += tv[k] * nm; dx = max(dx, dm); nx = max(nx, nm);
        }
        if (den > 0.05) { hist = num / den; dmis = ds / den; nmis = ns / den; [unroll] for (int k = 0; k < 4; ++k) tv[k] /= den; }
        else { dmis = dx; nmis = nx; }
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
    float4 fA = 0, fB = 0;
    if (pc.p26 != 0)
    {
        uint P2 = pc.dispH * W;
        [unroll] for (int k = 0; k < 4; ++k) { uint ti = tp[k].y * W + tp[k].x; fA += tv[k] * gPool[pc.p25 + ti]; fB += tv[k] * gPool[pc.p25 + P2 + ti]; }
        float trust = inb * (1.0 - dmis) * (1.0 - nmis); // drop recurrent features warped from a different surface
        fA *= trust; fB *= trust;
    }
    if (pc.reset != 0) { hist = cur; inb = 0; dmis = 1; nmis = 1; fA = 0; fB = 0; }

    float mvm = saturate(length(mv * dsz / rsz) / 8.0);
    uint base = pc.offX + tid.y * oW + tid.x; uint P = oH * oW;
    gPool[base + 0 * P] = float4(cur, hist.r);
    gPool[base + 1 * P] = float4(hist.g, hist.b, nr.x, nr.y);
    gPool[base + 2 * P] = float4(nr.z, nr.w, min(depth, 100.0) * 0.1, dif.r);
    gPool[base + 3 * P] = float4(dif.g, dif.b, spc.r, spc.g);
    gPool[base + 4 * P] = float4(spc.b, inb, dmis, nmis);
    gPool[base + 5 * P] = float4(o.x * 2.0, o.y * 2.0, mvm, rsz.x / dsz.x);
    if (pc.p26 != 0) { gPool[base + 6 * P] = fA; gPool[base + 7 * P] = fB; }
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
    float4 kp[7];
    [unroll] for (int b = 0; b < 7; ++b) kp[b] = gPool[pc.offOut + (9 + b) * P + i];  // 25 kernel logits, ch 36..60
    float3 hist = float3(x0.w, x1.x, x1.y), cur = x0.xyz, albD = float3(x2.w, x3.x, x3.y) + float3(x3.z, x3.w, x4.x);
    const float2 u = (float2(tid.xy) + 0.5) * float2(pc.renderW, pc.renderH) / float2(pc.dispW, pc.dispH) - float2(pc.jx, pc.jy);
    const int2 s = clamp(int2(floor(u)), int2(0, 0), smax);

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

    // ---- 18 candidates: history, current + residual, 9 raw render samples (off on pixels without same-surface history),
    //      5 affinity levels, est radiance, est irradiance * albedo
    float cl[18] = { n0.w, n3.x, n3.y, n3.z, n3.w, n4.x, n4.y, n4.z, n4.w, n5.x, n5.y,
                     n5.z, n5.w, n6.x, n6.y, n6.z, n8.z, n8.w };
    const bool hvd = x4.y > 0.5 && x4.z < 0.5 && x4.w < 0.5;  // inb, !dmis, !nmis: 3x3 cold pixels take no raw samples (--cold-no-samples)
    if (!hvd) [unroll] for (int k = 2; k < 11; ++k) cl[k] -= 1e4;
    float M = cl[0]; [unroll] for (int k = 1; k < 18; ++k) M = max(M, cl[k]);
    float3 y = 0; float ws = 0;
    const float3 estIrr = max(float3(n7.w, n8.x, n8.y), 0);
    float3 src[18] = { hist, cur + n0.xyz,
                       log(1.0 + LoadCol(tc[6])), log(1.0 + LoadCol(tc[7])), log(1.0 + LoadCol(tc[8])),
                       log(1.0 + LoadCol(tc[11])), log(1.0 + LoadCol(tc[12])), log(1.0 + LoadCol(tc[13])),
                       log(1.0 + LoadCol(tc[16])), log(1.0 + LoadCol(tc[17])), log(1.0 + LoadCol(tc[18])),
                       log(1.0 + lev[0]), log(1.0 + lev[1]), log(1.0 + lev[2]), log(1.0 + lev[3]), log(1.0 + lev[4]),
                       n7.xyz, log(1.0 + albK * max(exp(min(estIrr, 12.0)) - 1.0, 0)) };
    [unroll] for (int k = 0; k < 18; ++k) { const float w = exp(cl[k] - M); y += w * src[k]; ws += w; }
    y /= ws;

    gPool[pc.offHist + i] = float4(y, 0);
    gPool[pc.offGuide + i] = float4(x2.z * 10.0, x1.z, x1.w, x2.x);
    gPool[pc.p25 + i] = tanh(gPool[pc.offOut + P + i]); gPool[pc.p25 + P + i] = tanh(gPool[pc.offOut + 2 * P + i]);
    oOut[tid.xy] = float4(max(exp(y) - 1.0, 0), 1);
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
    const float cw = exp(clamp(ar[5 + lev], -6.0, 6.0));
    const int d = 1 << lev; const int2 mxp = int2(rw - 1, pc.renderH - 1);
    float3 num = 0; float den = 0;
    for (int j = 0; j < 5; ++j)
        for (int k = 0; k < 5; ++k)
        {
            const int2 q = clamp(int2(tid.xy) + int2(k - 2, j - 2) * d, int2(0, 0), mxp);
            const uint qi = q.y * rw + q.x;
            const float4 g0 = gPool[pc.wOff + qi] - f0, g1 = gPool[pc.wOff + AR + qi] - f1;
            float w = AF_H[k] * AF_H[j] * exp(-bw * (dot(g0, g0) + dot(g1, g1)));
            if (j == 2 && k == 2) w *= cw;
            num += w * AfIn(q, lev); den += w;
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