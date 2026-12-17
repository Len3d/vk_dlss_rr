// Spatiotemporal variance-guided filtering (Schied et al. 2017) at render resolution, followed by AMD FidelityFX Super Resolution 1
// (EASU edge-adaptive upscale + RCAS sharpening) to display resolution. A classic, non-learned baseline for the denoiser comparison.
//
// Pipeline per frame:  SvTemporal -> SvVariance -> 5 x SvAtrous (first iteration feeds the history) -> SvModulate -> FsrEasu
//                      [-> SvTaa] -> FsrRcas
// With TAA on, the path tracer applies Halton sub-pixel jitter; EASU un-jitters its reconstruction and SvTaa accumulates the
// jittered frames at display resolution (motion-vector reprojection, Catmull-Rom history, render-res YCoCg variance clipping).
// Lighting is demodulated by (diffuse + specular) albedo so the filter does not blur texture detail. FSR1 runs in a reversible
// Reinhard space (c / (1 + max(c))) because EASU / RCAS are designed for perceptual-range input; RCAS writes linear HDR back for Tonemap.

struct PC
{
    uint renderW, renderH, dispW, dispH;
    uint reset, cur, stepSize, src;
    uint writeHist, taaOn; float alphaColor, alphaMoments;
    float rcasSharp, phiColor, phiNormal, pad1;
    float jitterX, jitterY, taaAlpha, pad2;   // render-pixel sub-sample offset of this frame (sample at px + 0.5 + jitter)
};
[[vk::push_constant]] PC pc;

[[vk::binding(0, 0)]]  [[vk::image_format("rgba16f")]] RWTexture2D<float4> gColor;
[[vk::binding(1, 0)]]  [[vk::image_format("rgba8")]]   RWTexture2D<float4> gDif;
[[vk::binding(2, 0)]]  [[vk::image_format("rgba8")]]   RWTexture2D<float4> gSpec;
[[vk::binding(3, 0)]]  [[vk::image_format("rgba16f")]] RWTexture2D<float4> gNrm;
[[vk::binding(4, 0)]]  [[vk::image_format("r32f")]]    RWTexture2D<float>  gDepth;
[[vk::binding(5, 0)]]  [[vk::image_format("rg16f")]]   RWTexture2D<float2> gMotion;
[[vk::binding(6, 0)]]  [[vk::image_format("r32f")]]    RWTexture2D<float>  gExpZ;     // view depth this surface point had in the previous frame
[[vk::binding(7, 0)]]  [[vk::image_format("r32f")]]    RWTexture2D<float>  gPrevDepth;
[[vk::binding(8, 0)]]  [[vk::image_format("rgba16f")]] RWTexture2D<float4> gPrevNrm;
[[vk::binding(9, 0)]]  [[vk::image_format("rgba16f")]] RWTexture2D<float4> gHistIllum[2]; // rgb = filtered illumination, a = history length
[[vk::binding(10, 0)]] [[vk::image_format("rgba32f")]] RWTexture2D<float4> gHistMom[2];   // x = E[l], y = E[l^2], z = history length
[[vk::binding(11, 0)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> gTmp[2];       // rgb = illumination, a = variance
[[vk::binding(12, 0)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> gSvOut;        // render res, Reinhard-encoded remodulated color
[[vk::binding(13, 0)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> gEasuOut;      // display res, Reinhard-encoded
[[vk::binding(14, 0)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> gOut;          // display res, linear HDR (read by Tonemap)
[[vk::binding(15, 0)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> gTaa[2];       // display res, Reinhard-encoded TAA history (a = length)

static const float kSky = 1e4;

float Lum(float3 c) { return dot(c, float3(0.2126, 0.7152, 0.0722)); }
float Max3(float3 c) { return max(c.r, max(c.g, c.b)); }
bool Inside(int2 p) { return all(p >= 0) && p.x < int(pc.renderW) && p.y < int(pc.renderH); }

// Albedo used for (de)modulation; emissive surfaces have zero albedo and are filtered as raw radiance.
float3 Albedo(int2 p)
{
    float3 a = gDif[p].rgb + gSpec[p].rgb;
    return Max3(a) < 1e-3 ? float3(1, 1, 1) : max(a, 0.01);
}

// Screen-space depth slope at p (smaller one-sided difference per axis, so it does not straddle depth edges).
float DepthSlope(int2 p, float z)
{
    int2 m = int2(pc.renderW - 1, pc.renderH - 1);
    float dx = min(abs(gDepth[min(p + int2(1, 0), m)] - z), abs(z - gDepth[max(p - int2(1, 0), 0)]));
    float dy = min(abs(gDepth[min(p + int2(0, 1), m)] - z), abs(z - gDepth[max(p - int2(0, 1), 0)]));
    return max(max(dx, dy), 1e-3 * z);
}

// SVGF edge-stopping weight between center (zc, nc, lc) and tap q at pixel distance dist.
float EdgeWeight(float zc, float slope, float3 nc, float lc, float zq, float3 nq, float lq, float dist, float phiL)
{
    float wz = (zc > kSky) != (zq > kSky) ? 1e3 : abs(zc - zq) / (slope * dist + 1e-6);
    float wn = pow(saturate(dot(nc, nq)), pc.phiNormal);
    float wl = abs(lc - lq) / phiL;
    return exp(-max(wz, 0) - max(wl, 0)) * wn;
}

// ------------------------------------------------------------------------------------------------ temporal accumulation
bool Consistent(int2 q, float ez, float3 n)
{
    if (!Inside(q)) return false;
    float pz = gPrevDepth[q];
    if ((pz > kSky) != (ez > kSky)) return false;
    if (ez > kSky) return true;
    return abs(pz - ez) <= 0.03 * ez + 0.01 && dot(gPrevNrm[q].xyz, n) > 0.9;
}

[numthreads(8, 8, 1)]
void SvTemporal(uint3 tid : SV_DispatchThreadID)
{
    int2 px = int2(tid.xy);
    if (!Inside(px)) return;
    float3 illum = max(gColor[px].rgb, 0) / Albedo(px);
    float l = Lum(illum);
    float2 mom = float2(l, l * l);
    float3 n = gNrm[px].xyz;
    float ez = gExpZ[px];
    const uint prev = 1 - pc.cur;

    float3 hI = 0; float2 hM = 0; float hLen = 0; float sw = 0;
    if (pc.reset == 0)
    {
        float2 p = float2(px) + gMotion[px];            // continuous previous-frame pixel index (centers at +0.5)
        int2 p0 = int2(floor(p)); float2 f = p - float2(p0);
        float bw[4] = { (1 - f.x) * (1 - f.y), f.x * (1 - f.y), (1 - f.x) * f.y, f.x * f.y };
        [unroll] for (int i = 0; i < 4; ++i)
        {
            int2 q = p0 + int2(i & 1, i >> 1);
            if (bw[i] > 0 && Consistent(q, ez, n))
            {
                hI += bw[i] * gHistIllum[prev][q].rgb; float4 m = gHistMom[prev][q]; hM += bw[i] * m.xy; hLen += bw[i] * m.z; sw += bw[i];
            }
        }
        if (sw < 0.01)
        {
            // bilinear footprint rejected (e.g. thin geometry): try a 3x3 neighbourhood around the reprojected position
            sw = 0; hI = 0; hM = 0; hLen = 0;
            int2 c = int2(floor(p + 0.5));
            for (int y = -1; y <= 1; ++y) for (int x = -1; x <= 1; ++x)
            {
                int2 q = c + int2(x, y);
                if (Consistent(q, ez, n)) { hI += gHistIllum[prev][q].rgb; float4 m = gHistMom[prev][q]; hM += m.xy; hLen += m.z; sw += 1; }
            }
        }
    }
    float len = 1;
    if (sw > 0.01)
    {
        hI /= sw; hM /= sw; hLen /= sw;
        len = min(hLen + 1, 64);
        float ac = max(pc.alphaColor, 1 / len), am = max(pc.alphaMoments, 1 / len);
        illum = lerp(hI, illum, ac); mom = lerp(hM, mom, am);
    }
    gTmp[0][px] = float4(illum, 0);
    gHistMom[pc.cur][px] = float4(mom, len, 0);
}

// ------------------------------------------------------------------------------------------------ variance estimation
// Temporal variance once enough history exists; otherwise a 7x7 bilateral estimate from the spatial neighbourhood.
[numthreads(8, 8, 1)]
void SvVariance(uint3 tid : SV_DispatchThreadID)
{
    int2 px = int2(tid.xy);
    if (!Inside(px)) return;
    float3 illum = gTmp[0][px].rgb;
    float4 m = gHistMom[pc.cur][px];
    float var;
    if (m.z >= 4) var = max(m.y - m.x * m.x, 0);
    else
    {
        float zc = gDepth[px], slope = DepthSlope(px, zc); float3 nc = gNrm[px].xyz; float lc = Lum(illum);
        float3 sI = 0; float2 sM = 0; float sw = 0;
        for (int y = -3; y <= 3; ++y) for (int x = -3; x <= 3; ++x)
        {
            int2 q = px + int2(x, y);
            if (!Inside(q)) continue;
            float3 iq = gTmp[0][q].rgb;
            float w = EdgeWeight(zc, slope, nc, lc, gDepth[q], gNrm[q].xyz, Lum(iq), length(float2(x, y)), pc.phiColor);
            sI += w * iq; sM += w * gHistMom[pc.cur][q].xy; sw += w;
        }
        sw = max(sw, 1e-6); illum = sI / sw; sM /= sw;
        var = max(sM.y - sM.x * sM.x, 0) * 4.0 / max(m.z, 1);
    }
    gTmp[1][px] = float4(illum, var);
}

// ------------------------------------------------------------------------------------------------ edge-avoiding a-trous wavelet
[numthreads(8, 8, 1)]
void SvAtrous(uint3 tid : SV_DispatchThreadID)
{
    int2 px = int2(tid.xy);
    if (!Inside(px)) return;
    const uint s = pc.src;
    const float kW[3] = { 3.0 / 8.0, 1.0 / 4.0, 1.0 / 16.0 };
    float4 c = gTmp[s][px];
    float zc = gDepth[px]; float3 nc = gNrm[px].xyz; float lc = Lum(c.rgb);

    // 3x3 Gaussian-prefiltered variance drives the luminance edge-stopping function
    float gv = 0;
    const float kG[2] = { 1.0 / 4.0, 1.0 / 8.0 };
    for (int y = -1; y <= 1; ++y) for (int x = -1; x <= 1; ++x)
    {
        int2 q = clamp(px + int2(x, y), 0, int2(pc.renderW - 1, pc.renderH - 1));
        gv += kG[abs(x)] * kG[abs(y)] * gTmp[s][q].a;
    }
    float phiL = pc.phiColor * sqrt(max(gv, 0)) + 1e-6;

    if (zc > kSky) { gTmp[1 - s][px] = c; if (pc.writeHist != 0) gHistIllum[pc.cur][px] = float4(c.rgb, gHistMom[pc.cur][px].z); return; }
    float slope = DepthSlope(px, zc);
    float3 sI = c.rgb * kW[0] * kW[0]; float sV = c.a * kW[0] * kW[0] * kW[0] * kW[0]; float sw = kW[0] * kW[0];
    for (int y = -2; y <= 2; ++y) for (int x = -2; x <= 2; ++x)
    {
        if (x == 0 && y == 0) continue;
        int2 q = px + int2(x, y) * int(pc.stepSize);
        if (!Inside(q)) continue;
        float4 cq = gTmp[s][q];
        float w = kW[abs(x)] * kW[abs(y)] * EdgeWeight(zc, slope, nc, lc, gDepth[q], gNrm[q].xyz, Lum(cq.rgb), length(float2(x, y)) * pc.stepSize, phiL);
        sI += w * cq.rgb; sV += w * w * cq.a; sw += w;
    }
    float4 o = float4(sI / sw, sV / (sw * sw));
    gTmp[1 - s][px] = o;
    if (pc.writeHist != 0) gHistIllum[pc.cur][px] = float4(o.rgb, gHistMom[pc.cur][px].z);
}

// ------------------------------------------------------------------------------------------------ remodulation
[numthreads(8, 8, 1)]
void SvModulate(uint3 tid : SV_DispatchThreadID)
{
    int2 px = int2(tid.xy);
    if (!Inside(px)) return;
    float3 c = max(gTmp[pc.src][px].rgb * Albedo(px), 0);
    gSvOut[px] = float4(c / (1 + Max3(c)), 1);
    gPrevDepth[px] = gDepth[px];
    gPrevNrm[px] = gNrm[px];
}

// ------------------------------------------------------------------------------------------------ FSR1 EASU (edge-adaptive spatial upsampling)
float3 In(int2 p) { return gSvOut[clamp(p, 0, int2(pc.renderW - 1, pc.renderH - 1))].rgb; }
float L2(float3 c) { return c.g + 0.5 * (c.r + c.b); }

// Accumulates edge direction and length for one bilinear quadrant: 'plus' pattern a (up), b (left), c (center), d (right), e (down).
void EasuSet(inout float2 dir, inout float len, float w, float a, float b, float c, float d, float e)
{
    float dc = d - c, cb = c - b;
    float lenX = max(abs(dc), abs(cb)); lenX = lenX > 0 ? 1.0 / lenX : 0;
    float dirX = d - b;
    dir.x += dirX * w;
    lenX = saturate(abs(dirX) * lenX); len += lenX * lenX * w;
    float ec = e - c, ca = c - a;
    float lenY = max(abs(ec), abs(ca)); lenY = lenY > 0 ? 1.0 / lenY : 0;
    float dirY = e - a;
    dir.y += dirY * w;
    lenY = saturate(abs(dirY) * lenY); len += lenY * lenY * w;
}

// Approximate Lanczos-2 tap, stretched along / across the edge direction.
void EasuTap(inout float3 aC, inout float aW, float2 off, float2 dir, float2 len2, float lob, float clp, float3 c)
{
    float2 v = float2(off.x * dir.x + off.y * dir.y, off.x * -dir.y + off.y * dir.x) * len2;
    float d2 = min(dot(v, v), clp);
    float wB = 2.0 / 5.0 * d2 - 1, wA = lob * d2 - 1;
    wB *= wB; wA *= wA;
    wB = 25.0 / 16.0 * wB - (25.0 / 16.0 - 1.0);
    float w = wB * wA;
    aC += c * w; aW += w;
}

[numthreads(8, 8, 1)]
void FsrEasu(uint3 tid : SV_DispatchThreadID)
{
    if (tid.x >= pc.dispW || tid.y >= pc.dispH) return;
    // render pixel i holds the sample at i + 0.5 + jitter, so remove the jitter to reconstruct at the display pixel center
    float2 pp = (float2(tid.xy) + 0.5) * float2(pc.renderW, pc.renderH) / float2(pc.dispW, pc.dispH) - 0.5 - float2(pc.jitterX, pc.jitterY);
    float2 fp = floor(pp); pp -= fp;
    int2 o = int2(fp);
    //     b c
    //   e f g h
    //   i j k l
    //     n o
    float3 b = In(o + int2(0, -1)), c = In(o + int2(1, -1));
    float3 e = In(o + int2(-1, 0)), f = In(o), g = In(o + int2(1, 0)), h = In(o + int2(2, 0));
    float3 i = In(o + int2(-1, 1)), j = In(o + int2(0, 1)), k = In(o + int2(1, 1)), l = In(o + int2(2, 1));
    float3 n = In(o + int2(0, 2)), oo = In(o + int2(1, 2));
    float bL = L2(b), cL = L2(c), eL = L2(e), fL = L2(f), gL = L2(g), hL = L2(h), iL = L2(i), jL = L2(j), kL = L2(k), lL = L2(l), nL = L2(n), oL = L2(oo);

    float2 dir = 0; float len = 0;
    EasuSet(dir, len, (1 - pp.x) * (1 - pp.y), bL, eL, fL, gL, jL);
    EasuSet(dir, len, pp.x * (1 - pp.y), cL, fL, gL, hL, kL);
    EasuSet(dir, len, (1 - pp.x) * pp.y, fL, iL, jL, kL, nL);
    EasuSet(dir, len, pp.x * pp.y, gL, jL, kL, lL, oL);

    float dirR = dot(dir, dir);
    bool zro = dirR < 1.0 / 32768.0;
    dir = zro ? float2(1, 0) : dir * rsqrt(dirR);
    len = len * 0.5; len *= len;
    float stretch = dot(dir, dir) / max(abs(dir.x), abs(dir.y));
    float2 len2 = float2(1 + (stretch - 1) * len, 1 - 0.5 * len);
    float lob = 0.5 + ((1.0 / 4.0 - 0.04) - 0.5) * len;
    float clp = 1.0 / lob;

    float3 aC = 0; float aW = 0;
    EasuTap(aC, aW, float2(0, -1) - pp, dir, len2, lob, clp, b);
    EasuTap(aC, aW, float2(1, -1) - pp, dir, len2, lob, clp, c);
    EasuTap(aC, aW, float2(-1, 1) - pp, dir, len2, lob, clp, i);
    EasuTap(aC, aW, float2(0, 1) - pp, dir, len2, lob, clp, j);
    EasuTap(aC, aW, float2(0, 0) - pp, dir, len2, lob, clp, f);
    EasuTap(aC, aW, float2(-1, 0) - pp, dir, len2, lob, clp, e);
    EasuTap(aC, aW, float2(1, 1) - pp, dir, len2, lob, clp, k);
    EasuTap(aC, aW, float2(2, 1) - pp, dir, len2, lob, clp, l);
    EasuTap(aC, aW, float2(2, 0) - pp, dir, len2, lob, clp, h);
    EasuTap(aC, aW, float2(1, 0) - pp, dir, len2, lob, clp, g);
    EasuTap(aC, aW, float2(1, 2) - pp, dir, len2, lob, clp, oo);
    EasuTap(aC, aW, float2(0, 2) - pp, dir, len2, lob, clp, n);

    // de-ring: clamp to the 2x2 neighbourhood
    float3 mn = min(min(f, g), min(j, k)), mx = max(max(f, g), max(j, k));
    gEasuOut[tid.xy] = float4(clamp(aC / aW, mn, mx), 1);
}

// ------------------------------------------------------------------------------------------------ temporal anti-aliasing (display res)
float3 ToYCoCg(float3 c) { return float3(dot(c, float3(0.25, 0.5, 0.25)), dot(c, float3(0.5, 0, -0.5)), dot(c, float3(-0.25, 0.5, -0.25))); }
float3 FromYCoCg(float3 c) { return float3(c.x + c.y - c.z, c.x + c.z, c.x - c.y - c.z); }
float3 TaaHist(int2 q) { return gTaa[1 - pc.cur][clamp(q, 0, int2(pc.dispW - 1, pc.dispH - 1))].rgb; }

// 4x4 Catmull-Rom resampling of the previous TAA output at continuous pixel position pos (centers at +0.5); keeps the history sharp
float3 TaaHistCR(float2 pos)
{
    float2 t = pos - 0.5, f0 = floor(t), f = t - f0;
    float2 w[4] = { f * (-0.5 + f * (1 - 0.5 * f)), 1 + f * f * (-2.5 + 1.5 * f), f * (0.5 + f * (2 - 1.5 * f)), f * f * (-0.5 + 0.5 * f) };
    float3 s = 0;
    [unroll] for (int j = 0; j < 4; ++j) [unroll] for (int i = 0; i < 4; ++i) s += w[i].x * w[j].y * TaaHist(int2(f0) + int2(i - 1, j - 1));
    return max(s, 0);
}

[numthreads(8, 8, 1)]
void SvTaa(uint3 tid : SV_DispatchThreadID)
{
    if (tid.x >= pc.dispW || tid.y >= pc.dispH) return;
    int2 p = int2(tid.xy);
    float2 rs = float2(pc.renderW, pc.renderH) / float2(pc.dispW, pc.dispH);
    float3 cur = gEasuOut[p].rgb;

    // render-res neighbourhood around the (jittered) sample nearest to this display pixel: closest-depth motion vector dilation
    // and colour statistics for history clipping (the upscaled EASU image is too smooth to give a useful variance)
    int2 rc = clamp(int2(floor((float2(p) + 0.5) * rs - float2(pc.jitterX, pc.jitterY))), 0, int2(pc.renderW - 1, pc.renderH - 1));
    float zMin = 1e30; int2 rz = rc;
    float3 m1 = 0, m2 = 0, mn = 1e9, mx = -1e9;
    for (int y = -1; y <= 1; ++y) for (int x = -1; x <= 1; ++x)
    {
        int2 q = clamp(rc + int2(x, y), 0, int2(pc.renderW - 1, pc.renderH - 1));
        float z = gDepth[q]; if (z < zMin) { zMin = z; rz = q; }
        float3 c = ToYCoCg(gSvOut[q].rgb); m1 += c; m2 += c * c; mn = min(mn, c); mx = max(mx, c);
    }
    float3 cy = ToYCoCg(cur);
    m1 /= 9; m2 /= 9; mn = min(mn, cy); mx = max(mx, cy);
    float3 sigma = sqrt(max(m2 - m1 * m1, 0));

    float2 prevPos = float2(p) + 0.5 + gMotion[rz] / rs;      // motion is in render pixels (previous - current)
    bool valid = pc.reset == 0 && all(prevPos >= 0) && prevPos.x <= pc.dispW && prevPos.y <= pc.dispH;
    float len = 0; float3 res = cur;
    if (valid)
    {
        float3 h = ToYCoCg(TaaHistCR(prevPos));
        len = gTaa[1 - pc.cur][clamp(int2(prevPos), 0, int2(pc.dispW - 1, pc.dispH - 1))].a;
        // variance clip (towards the box center) intersected with the min/max box
        float3 lo = max(m1 - 1.25 * sigma, mn), hi = min(m1 + 1.25 * sigma, mx);
        float3 ctr = 0.5 * (lo + hi), ext = max(0.5 * (hi - lo), 1e-5), d = h - ctr;
        float k = max(max(abs(d.x) / ext.x, abs(d.y) / ext.y), abs(d.z) / ext.z);
        if (k > 1) { h = ctr + d / k; len = min(len, 4); }    // clipped history: shorten it so the pixel re-converges quickly
        float a = max(pc.taaAlpha, 1 / (len + 1));
        // a large sub-pixel offset between the reprojected history and the pixel grid blurs it: favour the current frame a little
        float2 fr = abs(frac(prevPos) - 0.5); a = lerp(a, max(a, 0.25), saturate(2 * max(fr.x, fr.y) - 0.5) * 0.5);
        res = FromYCoCg(lerp(h, cy, a));
    }
    gTaa[pc.cur][p] = float4(clamp(res, 0, 0.999), min(len + 1, 32));
}

// ------------------------------------------------------------------------------------------------ FSR1 RCAS (robust contrast-adaptive sharpening)
float3 RcasIn(int2 q) { return pc.taaOn != 0 ? gTaa[pc.cur][q].rgb : gEasuOut[q].rgb; }

[numthreads(8, 8, 1)]
void FsrRcas(uint3 tid : SV_DispatchThreadID)
{
    if (tid.x >= pc.dispW || tid.y >= pc.dispH) return;
    int2 p = int2(tid.xy), m = int2(pc.dispW - 1, pc.dispH - 1);
    //    b
    //  d e f
    //    h
    float3 b = RcasIn(clamp(p + int2(0, -1), 0, m)), d = RcasIn(clamp(p + int2(-1, 0), 0, m)), e = RcasIn(p);
    float3 f = RcasIn(clamp(p + int2(1, 0), 0, m)), h = RcasIn(clamp(p + int2(0, 1), 0, m));
    float3 mn4 = min(min(b, d), min(f, h)), mx4 = max(max(b, d), max(f, h));
    // largest negative lobe that neither clips below 0 nor above 1 in any channel
    float3 hitMin = min(mn4, e) / (4.0 * mx4 + 1e-6);
    float3 hitMax = (1.0 - max(mx4, e)) / (4.0 * mn4 - 4.0);
    float3 lobeRGB = max(-hitMin, hitMax);
    float lobe = max(-(0.25 - 1.0 / 16.0), min(Max3(lobeRGB), 0)) * exp2(-pc.rcasSharp);
    // reduce sharpening on noise
    float bL = L2(b), dL = L2(d), eL = L2(e), fL = L2(f), hL = L2(h);
    float nz = 0.25 * (bL + dL + fL + hL) - eL;
    float rng = max(max(max(bL, dL), max(eL, fL)), hL) - min(min(min(bL, dL), min(eL, fL)), hL);
    nz = saturate(abs(nz) / max(rng, 1e-6));
    lobe *= -0.5 * nz + 1.0;
    float3 t = clamp((lobe * (b + d + f + h) + e) / (4.0 * lobe + 1.0), 0, 0.999);
    gOut[p] = float4(t / (1 - Max3(t)), 1);
}
