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