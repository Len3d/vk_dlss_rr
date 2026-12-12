// Tensor-core (VK_KHR_cooperative_matrix) fp16 kernels for the learned denoisers. Same math as dn.hlsl / train/denoiser.py, but:
//  - activations are fp16, channel-last (NHWC), channels padded to a multiple of 16; every tensor lives in the same pool buffer as dn.hlsl
//  - weights are repacked by the host into fp16 K x N row-major matrices (K = tap * Cin_pad + cin, N = Cout_pad), appended to the weight buffer
//  - 16x16x16 fp16 MMAs with fp32 accumulators; bias / activation / LayerNorm / GELU / softmax in fp32
// Compile one entry per define: CONV, QKV, ATTN, MLP.
#version 460
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_EXT_shader_explicit_arithmetic_types : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_EXT_samplerless_texture_functions : require
#extension GL_EXT_control_flow_attributes : require

layout(push_constant) uniform PC {
    uint renderW, renderH, dispW, dispH;
    float jx, jy; uint reset, offX;
    uint offHist, offGuide, offOut, wOff;
    uint inW, inH, planesA, planesB;
    uint offA, offB, outW, outH;
    uint outPlanes, stride, up, act;
    uint bOff, p25, p26, p27;
} pc;

// pool offsets are in 16-byte units (float4 / uvec4 = 8 halves)
layout(binding = 0, std430) buffer PoolF4 { vec4 pf4[]; };
layout(binding = 0, std430) buffer PoolU4 { uvec4 pu4[]; };
layout(binding = 1, std430) readonly buffer WF { float wf[]; };
layout(binding = 1, std430) readonly buffer WH { float16_t wh[]; };
layout(binding = 7) uniform texture2D gMotion;
layout(binding = 8) uniform texture2D gExpZ;

#define ACC coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define MA coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define MB coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>
const int RM = gl_CooperativeMatrixLayoutRowMajor;

uvec4 Pack8(float v[8]) { return uvec4(packFloat2x16(f16vec2(v[0], v[1])), packFloat2x16(f16vec2(v[2], v[3])), packFloat2x16(f16vec2(v[4], v[5])), packFloat2x16(f16vec2(v[6], v[7]))); }
void Unpack8(uvec4 u, out float v[8]) { for (int i = 0; i < 4; ++i) { vec2 f = vec2(unpackFloat2x16(u[i])); v[2 * i] = f.x; v[2 * i + 1] = f.y; } }
void SubSync() { subgroupMemoryBarrierShared(); subgroupBarrier(); }

// ------------------------------------------------------------------------------------------------ 3x3 conv
#if defined(CONV) || defined(CONV8)
vec4 PlanarF4(uint off, uint plane, uint nPlanes, uint pix, uint area) { return plane < nPlanes ? pf4[off + plane * area + pix] : vec4(0); }
uvec4 Planar8(uint off, uint ch, uint nPlanes, uint pix, uint area)
{
    const vec4 a = PlanarF4(off, ch / 4, nPlanes, pix, area), b = PlanarF4(off, ch / 4 + 1, nPlanes, pix, area);
    return uvec4(packFloat2x16(f16vec2(a.xy)), packFloat2x16(f16vec2(a.zw)), packFloat2x16(f16vec2(b.xy)), packFloat2x16(f16vec2(b.zw)));
}
// bilinear blend of 8 fp16 channels at 4 NHWC pixels (indices in pixels of a C-channel tensor at offA)
uvec4 Bilerp8(uint i00, uint i10, uint i01, uint i11, float fx, float fy, uint C, uint ch)
{
    float a[8], b[8], c[8], d[8], v[8];
    Unpack8(pu4[pc.offA + (i00 * C + ch) / 8], a); Unpack8(pu4[pc.offA + (i10 * C + ch) / 8], b);
    Unpack8(pu4[pc.offA + (i01 * C + ch) / 8], c); Unpack8(pu4[pc.offA + (i11 * C + ch) / 8], d);
    for (int k = 0; k < 8; ++k) v[k] = mix(mix(a[k], b[k], fx), mix(c[k], d[k], fx), fy);
    return Pack8(v);
}
// 8 fp16 input channels [ch, ch+8) of the (virtually concatenated, zero-padded, optionally upsampled) conv input at (ix, iy)
// up: 0 = same res, 1 = nearest 2x, 2 = aligned bilinear 2x, 3 = A at render res resampled to display res (jitter-aware), as dn.hlsl FetchA
uvec4 Fetch8(int ix, int iy, uint ch, uint CA, uint CB)
{
    if (ix < 0 || iy < 0 || ix >= int(pc.inW) || iy >= int(pc.inH) || ch >= CA + CB) return uvec4(0);
    const uint ipix = uint(iy) * pc.inW + uint(ix), area = pc.inW * pc.inH;
    if (ch < CA)
    {
        if ((pc.p27 & 1) != 0) return Planar8(pc.offA, ch, (pc.p27 >> 8) & 255, ipix, area);
        if (pc.up == 2)
        {
            const uint aW = (pc.inW + 1) / 2, aH = (pc.inH + 1) / 2;
            const uint x0 = uint(ix) >> 1, y0 = uint(iy) >> 1, x1 = min(x0 + (uint(ix) & 1), aW - 1), y1 = min(y0 + (uint(iy) & 1), aH - 1);
            return Bilerp8(y0 * aW + x0, y0 * aW + x1, y1 * aW + x0, y1 * aW + x1, (ix & 1) != 0 ? 0.5 : 0.0, (iy & 1) != 0 ? 0.5 : 0.0, CA, ch);
        }
        if (pc.up == 3)
        {
            const uint aW = pc.renderW, aH = pc.renderH;
            vec2 u = (vec2(ix, iy) + 0.5) * vec2(pc.renderW, pc.renderH) / vec2(pc.dispW, pc.dispH) - vec2(pc.jx, pc.jy) - 0.5;
            u = clamp(u, vec2(0), vec2(aW - 1, aH - 1));
            const uint x0 = uint(floor(u.x)), y0 = uint(floor(u.y)), x1 = min(x0 + 1, aW - 1), y1 = min(y0 + 1, aH - 1);
            return Bilerp8(y0 * aW + x0, y0 * aW + x1, y1 * aW + x0, y1 * aW + x1, u.x - float(x0), u.y - float(y0), CA, ch);
        }
        const uint aW = pc.up != 0 ? (pc.inW + 1) / 2 : pc.inW;
        const uint ax = pc.up != 0 ? uint(ix) >> 1 : uint(ix), ay = pc.up != 0 ? uint(iy) >> 1 : uint(iy);
        return pu4[pc.offA + ((ay * aW + ax) * CA + ch) / 8];
    }
    if ((pc.p27 & 2) != 0) return Planar8(pc.offB, ch - CA, (pc.p27 >> 16) & 255, ipix, area);
    return pu4[pc.offB + (ipix * CB + ch - CA) / 8];
}
#endif

#ifdef CONV
// planesA / planesB = padded channel counts of A / B; outPlanes = padded Cout; p26 = real Cout; wOff = fp16 weight offset (halves);
// bOff = fp32 bias offset (float4 units); p25 = output mode (0: NHWC fp16, 1: planar fp32 float4 planes like dn.hlsl)
// p27: bit0 = A is planar fp32 (dn.hlsl layout, no upsampling), bit1 = B is planar fp32; bits 8..15 / 16..23 = real plane counts of A / B
layout(constant_id = 0) const uint NT = 1;            // Cout_pad / 16
layout(local_size_x = 128) in;                        // 4 subgroups, two output rows of 16 pixels each (weight tiles reused for both rows)
const uint TW = 16, TH = 8;
layout(constant_id = 1) const uint SIN = 2304;       // input tile incl. halo (uvec4 = 8 halves), sized per layer by the host
layout(constant_id = 2) const uint KC = 0;           // input channels staged per pass (multiple of 16; 0 = all) - keeps wide layers within shared memory
shared uvec4 sIn[SIN];
shared float sAcc[4 * 256];
void main()
{
    const uint warp = gl_SubgroupID, lane = gl_SubgroupInvocationID;
    const uint S = pc.stride, CA = pc.planesA, CB = pc.planesB, CT = CA + CB, CO = pc.outPlanes;
    const int ox0 = int(gl_WorkGroupID.x * TW), oy0 = int(gl_WorkGroupID.y * TH);
    const int ix0 = ox0 * int(S) - 1, iy0 = oy0 * int(S) - 1;
    const uint cols = (TW - 1) * S + 3, rows = (TH - 1) * S + 3;
    const uint kcMax = KC == 0 ? CT : KC;

    ACC acc[8];
    [[unroll]] for (uint n = 0; n < 8; ++n) if ((n & 3) < NT) acc[n] = ACC(0.0);
    for (uint k0 = 0; k0 < CT; k0 += kcMax)
    {
        const uint kc = min(kcMax, CT - k0), n8 = kc / 8, total = rows * cols * n8;
        if (k0 != 0) barrier();
        for (uint e = gl_LocalInvocationIndex; e < total; e += 128)
        {
            const uint c8 = e % n8, pix = e / n8, rx = pix % cols, ry = pix / cols;
            sIn[e] = Fetch8(ix0 + int(rx), iy0 + int(ry), k0 + c8 * 8, CA, CB);
        }
        barrier();
        const uint nC = kc / 16;
        for (uint t = 0; t < 9; ++t)
        {
            const uint ty = t / 3, tx = t % 3, base0 = ((2 * warp * S + ty) * cols + tx) * kc, base1 = base0 + S * cols * kc;
            for (uint c = 0; c < nC; ++c)
            {
                MA a0, a1; coopMatLoad(a0, sIn, (base0 + c * 16) / 8, S * kc / 8, RM); coopMatLoad(a1, sIn, (base1 + c * 16) / 8, S * kc / 8, RM);
                [[unroll]] for (uint n = 0; n < 4; ++n) if (n < NT)
                {
                    MB b; coopMatLoad(b, wh, pc.wOff + (t * CT + k0 + c * 16) * CO + n * 16, CO, RM);
                    acc[n] = coopMatMulAdd(a0, b, acc[n]);
                    acc[4 + n] = coopMatMulAdd(a1, b, acc[4 + n]);
                }
            }
        }
    }

    const uint m = lane >> 1, cb = (lane & 1) * 8;
    [[unroll]] for (uint r = 0; r < 2; ++r)
    [[unroll]] for (uint n = 0; n < 4; ++n) if (n < NT)
    {
    const int ox = ox0 + int(m), oy = oy0 + int(2 * warp + r);
    const bool ok = ox < int(pc.outW) && oy < int(pc.outH);
    const uint pix = uint(oy) * pc.outW + uint(ox);
    {
        coopMatStore(acc[r * 4 + n], sAcc, warp * 256, 16, RM);
        SubSync();
        if (ok)
        {
            float v[8];
            for (uint j = 0; j < 8; ++j)
            {
                const uint co = n * 16 + cb + j;
                float x = co < pc.p26 ? sAcc[warp * 256 + m * 16 + cb + j] + wf[pc.bOff * 4 + co] : 0.0;
                v[j] = pc.act != 0 ? max(x, 0.0) : x;
            }
            if (pc.p25 == 0) pu4[pc.offOut + (pix * CO + n * 16 + cb) / 8] = Pack8(v);
            else
                for (uint q = 0; q < 2; ++q)
                {
                    const uint co4 = n * 16 + cb + q * 4;
                    if (co4 < pc.p26) pf4[pc.offOut + (co4 / 4) * pc.outW * pc.outH + pix] = vec4(v[4 * q], v[4 * q + 1], v[4 * q + 2], v[4 * q + 3]);
                }
        }
        SubSync();
    }
    }
}
#endif

// ------------------------------------------------------------------------------------------------ 3x3 conv, int8 tensor cores
#ifdef CONV8
// Same tiling / push constants as CONV, but activations are quantized to int8 while staged (per-input-channel scale, calibrated offline) and
// weights are int8 [tap * CT32 + cin][CO] (activation scale folded in, per-output-channel scale). 16x16x32 int8 MMAs, int32 accumulators.
// renderW = int8 weight offset (16-byte units), renderH = fp32 offset of { wScale[CO], invActScale[CT32] }.
layout(binding = 1, std430) readonly buffer WU4 { uvec4 wu4[]; };
#define ACCI coopmat<int, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define MA8 coopmat<int8_t, gl_ScopeSubgroup, 16, 32, gl_MatrixUseA>
#define MB8 coopmat<int8_t, gl_ScopeSubgroup, 32, 16, gl_MatrixUseB>
layout(constant_id = 0) const uint NT = 1;
layout(local_size_x = 128) in;
const uint TW = 16, TH = 8;
layout(constant_id = 1) const uint SIN = 2304;       // uvec4 = 16 int8 channels
shared uvec4 sIn[SIN];
shared int sAcc[4 * 256];
uint Q4(vec4 x) { const ivec4 q = ivec4(clamp(round(x), -127.0, 127.0)); return uint(q.x & 255) | uint(q.y & 255) << 8 | uint(q.z & 255) << 16 | uint(q.w & 255) << 24; }
void main()
{
    const uint warp = gl_SubgroupID, lane = gl_SubgroupInvocationID;
    const uint S = pc.stride, CA = pc.planesA, CB = pc.planesB, CT = (CA + CB + 31) & ~31u, CO = pc.outPlanes, qs = pc.renderH + CO;
    const int ox0 = int(gl_WorkGroupID.x * TW), oy0 = int(gl_WorkGroupID.y * TH);
    const int ix0 = ox0 * int(S) - 1, iy0 = oy0 * int(S) - 1;
    const uint cols = (TW - 1) * S + 3, rows = (TH - 1) * S + 3;
    const uint n16 = CT / 16, total = rows * cols * n16;
    for (uint e = gl_LocalInvocationIndex; e < total; e += 128)
    {
        const uint c16 = e % n16, pix = e / n16, rx = pix % cols, ry = pix / cols;
        const int ix = ix0 + int(rx), iy = iy0 + int(ry);
        uvec4 o;
        [[unroll]] for (uint h = 0; h < 2; ++h)
        {
            const uint ch = c16 * 16 + h * 8;
            float v[8]; Unpack8(Fetch8(ix, iy, ch, CA, CB), v);
            o[2 * h] = Q4(vec4(v[0] * wf[qs + ch], v[1] * wf[qs + ch + 1], v[2] * wf[qs + ch + 2], v[3] * wf[qs + ch + 3]));
            o[2 * h + 1] = Q4(vec4(v[4] * wf[qs + ch + 4], v[5] * wf[qs + ch + 5], v[6] * wf[qs + ch + 6], v[7] * wf[qs + ch + 7]));
        }
        sIn[e] = o;
    }
    barrier();

    ACCI acc[8];
    [[unroll]] for (uint n = 0; n < 8; ++n) if ((n & 3) < NT) acc[n] = ACCI(0);
    const uint nC = CT / 32, rs = S * CT / 16, wr = CO / 16;
    for (uint t = 0; t < 9; ++t)
    {
        const uint ty = t / 3, tx = t % 3, base0 = ((2 * warp * S + ty) * cols + tx) * CT, base1 = base0 + S * cols * CT;
        for (uint c = 0; c < nC; ++c)
        {
            MA8 a0, a1; coopMatLoad(a0, sIn, (base0 + c * 32) / 16, rs, RM); coopMatLoad(a1, sIn, (base1 + c * 32) / 16, rs, RM);
            [[unroll]] for (uint n = 0; n < 4; ++n) if (n < NT)
            {
                MB8 b; coopMatLoad(b, wu4, pc.renderW + (t * CT + c * 32) * wr + n, wr, RM);
                acc[n] = coopMatMulAdd(a0, b, acc[n]);
                acc[4 + n] = coopMatMulAdd(a1, b, acc[4 + n]);
            }
        }
    }

    const uint m = lane >> 1, cb = (lane & 1) * 8;
    [[unroll]] for (uint r = 0; r < 2; ++r)
    [[unroll]] for (uint n = 0; n < 4; ++n) if (n < NT)
    {
        const int ox = ox0 + int(m), oy = oy0 + int(2 * warp + r);
        const bool ok = ox < int(pc.outW) && oy < int(pc.outH);
        const uint pix = uint(oy) * pc.outW + uint(ox);
        coopMatStore(acc[r * 4 + n], sAcc, warp * 256, 16, RM);
        SubSync();
        if (ok)
        {
            float v[8];
            for (uint j = 0; j < 8; ++j)
            {
                const uint co = n * 16 + cb + j;
                float x = co < pc.p26 ? float(sAcc[warp * 256 + m * 16 + cb + j]) * wf[pc.renderH + co] + wf[pc.bOff * 4 + co] : 0.0;
                v[j] = pc.act != 0 ? max(x, 0.0) : x;
            }
            pu4[pc.offOut + (pix * CO + n * 16 + cb) / 8] = Pack8(v);
        }
        SubSync();
    }
}
#endif

// ------------------------------------------------------------------------------------------------ transformer blocks
const uint O_LN1G = 0, O_LN1B = 64, O_QKVB = 12416, O_REL = 12608, O_PROJB = 17616, O_LN2G = 17680, O_LN2B = 17744, O_FC1B = 26000, O_FC2B = 34320, O_HREL = 34384, O_HW = 34420,
           O_SD = 34424, O_SN = 34428, O_TD = 34432, O_TN = 34436, O_TV = 34440; // block = 34444 floats
// packed fp16 per block (halves from p25): qkvT [64][192], projT [64][64], fc1T [64][128], fc2T [128][64]
const uint H_QKV = 0, H_PROJ = 64 * 192, H_FC1 = H_PROJ + 64 * 64, H_FC2 = H_FC1 + 64 * 128;

#if defined(QKV) || defined(MLP)
layout(local_size_x = 128) in;                        // 4 subgroups x 16 tokens
shared uvec4 sA[4 * 128];                             // per subgroup 16 x 64 fp16
shared float sAcc[4 * 256];

// LayerNorm of 32 channels per lane (two lanes per token), written as fp16 into sA
void LayerNorm32(float x[32], uint g, uint b, uint warp, uint m, uint hf, bool ok)
{
    float s = 0, q = 0;
    for (uint i = 0; i < 32; ++i) s += x[i];
    s += subgroupShuffleXor(s, 1);
    const float mean = s / 64.0;
    for (uint i = 0; i < 32; ++i) { const float d = x[i] - mean; q += d * d; }
    q += subgroupShuffleXor(q, 1);
    const float r = inversesqrt(q / 64.0 + 1e-5);
    for (uint k = 0; k < 4; ++k)
    {
        float v[8];
        for (uint j = 0; j < 8; ++j) { const uint c = hf * 32 + k * 8 + j; v[j] = ok ? (x[k * 8 + j] - mean) * r * wf[g + c] + wf[b + c] : 0.0; }
        sA[warp * 128 + m * 8 + hf * 4 + k] = Pack8(v);
    }
}
#endif

#ifdef QKV
// tokens (offA, [tok][64]) -> LN1 -> q (offOut, [tok][64]) and k,v (offHist, [tok][128], kept for the next frame)
void main()
{
    const uint warp = gl_SubgroupID, lane = gl_SubgroupInvocationID, P = pc.outW * pc.outH, bf = pc.wOff * 4;
    const uint m = lane >> 1, hf = lane & 1, tok = (gl_WorkGroupID.x * 4 + warp) * 16 + m;
    const bool ok = tok < P;
    float x[32];
    for (uint k = 0; k < 4; ++k) { float v[8]; Unpack8(ok ? pu4[pc.offA + tok * 8 + hf * 4 + k] : uvec4(0), v); for (uint j = 0; j < 8; ++j) x[k * 8 + j] = v[j]; }
    LayerNorm32(x, bf + O_LN1G, bf + O_LN1B, warp, m, hf, ok);
    SubSync();
    MA a[4];
    for (uint k = 0; k < 4; ++k) coopMatLoad(a[k], sA, warp * 128 + k * 2, 8, RM);
    const uint cb = hf * 8;
    for (uint n = 0; n < 12; ++n)
    {
        ACC acc = ACC(0.0);
        for (uint k = 0; k < 4; ++k) { MB b; coopMatLoad(b, wh, pc.p25 + H_QKV + k * 16 * 192 + n * 16, 192, RM); acc = coopMatMulAdd(a[k], b, acc); }
        coopMatStore(acc, sAcc, warp * 256, 16, RM);
        SubSync();
        if (ok)
        {
            float v[8];
            for (uint j = 0; j < 8; ++j) v[j] = sAcc[warp * 256 + m * 16 + cb + j] + wf[bf + O_QKVB + n * 16 + cb + j];
            const uint o = n * 16 + cb;
            if (o < 64) pu4[pc.offOut + (tok * 64 + o) / 8] = Pack8(v);
            else pu4[pc.offHist + (tok * 128 + o - 64) / 8] = Pack8(v);
        }
        SubSync();
    }
}
#endif

#ifdef MLP
shared uvec4 sH[4 * 256];                             // per subgroup 16 x 128 fp16 hidden
shared float sX[4 * 1024];                            // per subgroup 16 x 64 fp32 residual stream
float Gelu(float x) { float u = clamp(0.7978845608 * (x + 0.044715 * x * x * x), -15.0, 15.0); return 0.5 * x * (1.0 + tanh(u)); }
// x += proj(attn); x += fc2(gelu(fc1(LN2(x)))). Tokens (offA) updated in place; attention output read from offB.
void main()
{
    const uint warp = gl_SubgroupID, lane = gl_SubgroupInvocationID, P = pc.outW * pc.outH, bf = pc.wOff * 4;
    const uint m = lane >> 1, hf = lane & 1, tok = (gl_WorkGroupID.x * 4 + warp) * 16 + m, cb = hf * 8;
    const bool ok = tok < P;
    const uint xb = warp * 1024 + m * 64, ab = warp * 256 + m * 16;
    for (uint k = 0; k < 4; ++k)
    {
        sA[warp * 128 + m * 8 + hf * 4 + k] = ok ? pu4[pc.offB + tok * 8 + hf * 4 + k] : uvec4(0);
        float v[8]; Unpack8(ok ? pu4[pc.offA + tok * 8 + hf * 4 + k] : uvec4(0), v);
        for (uint j = 0; j < 8; ++j) sX[xb + hf * 32 + k * 8 + j] = v[j];
    }
    SubSync();
    MA a[4];
    for (uint k = 0; k < 4; ++k) coopMatLoad(a[k], sA, warp * 128 + k * 2, 8, RM);
    for (uint n = 0; n < 4; ++n)
    {
        ACC acc = ACC(0.0);
        for (uint k = 0; k < 4; ++k) { MB b; coopMatLoad(b, wh, pc.p25 + H_PROJ + k * 16 * 64 + n * 16, 64, RM); acc = coopMatMulAdd(a[k], b, acc); }
        coopMatStore(acc, sAcc, warp * 256, 16, RM);
        SubSync();
        for (uint j = 0; j < 8; ++j) sX[xb + n * 16 + cb + j] += sAcc[ab + cb + j] + wf[bf + O_PROJB + n * 16 + cb + j];
        SubSync();
    }
    float x[32];
    for (uint i = 0; i < 32; ++i) x[i] = sX[xb + hf * 32 + i];
    LayerNorm32(x, bf + O_LN2G, bf + O_LN2B, warp, m, hf, ok);
    SubSync();
    for (uint k = 0; k < 4; ++k) coopMatLoad(a[k], sA, warp * 128 + k * 2, 8, RM);
    for (uint n = 0; n < 8; ++n)
    {
        ACC acc = ACC(0.0);
        for (uint k = 0; k < 4; ++k) { MB b; coopMatLoad(b, wh, pc.p25 + H_FC1 + k * 16 * 128 + n * 16, 128, RM); acc = coopMatMulAdd(a[k], b, acc); }
        coopMatStore(acc, sAcc, warp * 256, 16, RM);
        SubSync();
        float v[8];
        for (uint j = 0; j < 8; ++j) v[j] = Gelu(sAcc[ab + cb + j] + wf[bf + O_FC1B + n * 16 + cb + j]);
        sH[warp * 256 + m * 16 + n * 2 + hf] = Pack8(v);
        SubSync();
    }
    MA h[8];
    for (uint k = 0; k < 8; ++k) coopMatLoad(h[k], sH, warp * 256 + k * 2, 16, RM);
    for (uint n = 0; n < 4; ++n)
    {
        ACC acc = ACC(0.0);
        for (uint k = 0; k < 8; ++k) { MB b; coopMatLoad(b, wh, pc.p25 + H_FC2 + k * 16 * 64 + n * 16, 64, RM); acc = coopMatMulAdd(h[k], b, acc); }
        coopMatStore(acc, sAcc, warp * 256, 16, RM);
        SubSync();
        for (uint j = 0; j < 8; ++j) sX[xb + n * 16 + cb + j] += sAcc[ab + cb + j] + wf[bf + O_FC2B + n * 16 + cb + j];
        SubSync();
    }
    if (ok)
        for (uint k = 0; k < 4; ++k)
        {
            float v[8]; for (uint j = 0; j < 8; ++j) v[j] = sX[xb + hf * 32 + k * 8 + j];
            pu4[pc.offA + tok * 8 + hf * 4 + k] = Pack8(v);
        }
}
#endif

#ifdef ATTN
// Windowed multi-head self attention + temporal keys (same as DnTfAttn in dn.hlsl), fp16 q/k/v, fp32 math. One thread per (token, head).
// q: offB [tok][64]; k,v: offHist [tok][128] (k = 0..63, v = 64..127, head h = 16h..16h+15); previous frame k,v: offGuide; out: offOut [tok][64]
layout(local_size_x = 8, local_size_y = 8, local_size_z = 4) in;
shared uvec4 sKV[64 * 16];                            // window k,v: [token][128 halves]
shared vec4 sG[64];                                   // window token geometry (depth, normal)
void Load16(uint off4, out float o[16]) { float v[8]; Unpack8(pu4[off4], v); for (uint i = 0; i < 8; ++i) o[i] = v[i]; Unpack8(pu4[off4 + 1], v); for (uint i = 0; i < 8; ++i) o[8 + i] = v[i]; }
void main()
{
    const uvec3 gid = gl_WorkGroupID, lid = gl_LocalInvocationID;
    const uint h = lid.z;
    const int off = int(pc.stride), tw = int(pc.outW), thh = int(pc.outH);
    const int x = int(gid.x) * 8 - off + int(lid.x), y = int(gid.y) * 8 - off + int(lid.y);
    const bool valid = x >= 0 && y >= 0 && x < tw && y < thh;
    const uint li = lid.y * 8 + lid.x, idx = valid ? uint(y * tw + x) : 0, bf = pc.wOff * 4;
    sKV[li * 16 + h * 4 + 0] = valid ? pu4[pc.offHist + idx * 16 + h * 4 + 0] : uvec4(0);
    sKV[li * 16 + h * 4 + 1] = valid ? pu4[pc.offHist + idx * 16 + h * 4 + 1] : uvec4(0);
    sKV[li * 16 + h * 4 + 2] = valid ? pu4[pc.offHist + idx * 16 + h * 4 + 2] : uvec4(0);
    sKV[li * 16 + h * 4 + 3] = valid ? pu4[pc.offHist + idx * 16 + h * 4 + 3] : uvec4(0);
    // token geometry (fix D) and history-valid fraction of the 4x4 footprint (fix A); current geometry kept for next frame at pc.inW
    vec4 geo = vec4(0); float vfrac = 0;
    const bool rmode = pc.p26 != 0;  // transformer-SR: X / tokens at render resolution
    const uint XW = rmode ? pc.renderW : pc.dispW, XH = rmode ? pc.renderH : pc.dispH;
    if (valid)
    {
        const uint P0 = XW * XH, pix = uint(4 * y) * XW + uint(4 * x);
        const vec4 x1 = pf4[pc.offX + P0 + pix], x2 = pf4[pc.offX + 2 * P0 + pix];
        geo = vec4(x2.z * 10.0, x1.z, x1.w, x2.x);
        if (h == 0) pf4[pc.inW + idx] = geo;
        for (int vy = -1; vy <= 2; ++vy) for (int vx = -1; vx <= 2; ++vx)
        {
            const int px = clamp(4 * x + vx, 0, int(XW) - 1), py = clamp(4 * y + vy, 0, int(XH) - 1);
            const vec4 v4 = pf4[pc.offX + 4 * P0 + uint(py) * XW + uint(px)];
            vfrac += (v4.y > 0.5 && v4.z < 0.5 && v4.w < 0.5) ? 1.0 : 0.0;
        }
        vfrac *= 1.0 / 16.0;
    }
    if (h == 0) sG[li] = geo;
    barrier();
    if (!valid) return;
    vec2 tp = vec2(0); int nx = 0, ny = 0; bool hvalid = false; float ez = 1;
    {
        const vec4 xm = pf4[pc.offX + 4 * XW * XH + uint(4 * y) * XW + uint(4 * x)];
        if (rmode)
        {
            const ivec2 s = ivec2(4 * x, 4 * y);
            tp = (vec2(s) + texelFetch(gMotion, s, 0).xy) * 0.25;
            ez = texelFetch(gExpZ, s, 0).x;
            hvalid = pc.reset == 0 && vfrac >= 0.5;
        }
        else
        {
            const vec2 dsz = vec2(pc.dispW, pc.dispH), rsz = vec2(pc.renderW, pc.renderH);
            const vec2 t = (vec2(4 * x, 4 * y) + 0.5) * rsz / dsz;
            const ivec2 s = clamp(ivec2(floor(t - vec2(pc.jx, pc.jy))), ivec2(0), ivec2(pc.renderW - 1, pc.renderH - 1));
            const vec2 pp = (t + texelFetch(gMotion, s, 0).xy) * dsz / rsz;
            ez = texelFetch(gExpZ, s, 0).x;
            hvalid = pc.reset == 0 && all(greaterThanEqual(pp, vec2(0))) && all(lessThan(pp, dsz)) && vfrac >= 0.5;
            tp = (pp - 0.5) * 0.25;
        }
        hvalid = hvalid && xm.y > 0.5 && xm.z < 0.5 && xm.w < 0.5;
        nx = int(floor(tp.x + 0.5)); ny = int(floor(tp.y + 0.5));
    }
    float q[16], acc[16];
    Load16(pc.offB + (idx * 64 + 16 * h) / 8, q);
    for (uint d = 0; d < 16; ++d) acc[d] = 0;
    float mx = -1e30, l = 0;
    for (uint b = 0; b < 64; ++b)
    {
        const int bx = int(b & 7), by = int(b >> 3);
        const int kx = int(gid.x) * 8 - off + bx, ky = int(gid.y) * 8 - off + by;
        if (kx < 0 || ky < 0 || kx >= tw || ky >= thh) continue;
        float kk[8], vv[8], s = 0;
        Unpack8(sKV[b * 16 + h * 2], kk); for (uint e = 0; e < 8; ++e) s += q[e] * kk[e];
        Unpack8(sKV[b * 16 + h * 2 + 1], kk); for (uint e = 0; e < 8; ++e) s += q[8 + e] * kk[e];
        s = s * 0.25 + wf[bf + O_REL + h * 228 + uint((by - int(lid.y) + 7) * 15 + (bx - int(lid.x) + 7))];
        const vec4 gk = sG[b];
        s += wf[bf + O_SD + h] * clamp(abs(gk.x - geo.x) / max(geo.x, 0.05) * 10.0, 0.0, 1.0) + wf[bf + O_SN + h] * clamp((1.0 - dot(geo.yzw, gk.yzw)) * 2.0, 0.0, 1.0);
        const float mn = max(mx, s), c = exp(mx - mn), p = exp(s - mn);
        l = l * c + p;
        Unpack8(sKV[b * 16 + 8 + h * 2], vv); for (uint f = 0; f < 8; ++f) acc[f] = acc[f] * c + p * vv[f];
        Unpack8(sKV[b * 16 + 8 + h * 2 + 1], vv); for (uint f = 0; f < 8; ++f) acc[8 + f] = acc[8 + f] * c + p * vv[f];
        mx = mn;
    }
    if (hvalid)
        for (uint jn = 0; jn < 9; ++jn)
        {
            const int kx = nx + int(jn % 3) - 1, ky = ny + int(jn / 3) - 1;
            if (kx < 0 || ky < 0 || kx >= tw || ky >= thh) continue;
            const uint kidx = uint(ky * tw + kx);
            const vec4 gp = pf4[pc.inH + kidx];
            const float rd = abs(gp.x - ez) / max(ez, 0.05), nd = 1.0 - dot(gp.yzw, geo.yzw);
            if (rd > 0.25 || nd > 0.5) continue;  // previous token lies on a different surface
            float hk[16], hv[16];
            Load16(pc.offGuide + (kidx * 128 + 16 * h) / 8, hk); Load16(pc.offGuide + (kidx * 128 + 64 + 16 * h) / 8, hv);
            float s = 0; for (uint e = 0; e < 16; ++e) s += q[e] * hk[e];
            const float dx = float(kx) - tp.x, dy = float(ky) - tp.y;
            s = s * 0.25 + wf[bf + O_HREL + h * 9 + jn] + wf[bf + O_HW + h] * (dx * dx + dy * dy);
            s += wf[bf + O_TD + h] * clamp(rd * 10.0, 0.0, 1.0) + wf[bf + O_TN + h] * clamp(nd * 2.0, 0.0, 1.0) + wf[bf + O_TV + h] * (1.0 - vfrac);
            const float mn = max(mx, s), c = exp(mx - mn), p = exp(s - mn);
            l = l * c + p;
            for (uint f = 0; f < 16; ++f) acc[f] = acc[f] * c + p * hv[f];
            mx = mn;
        }
    float o[8];
    for (uint i = 0; i < 8; ++i) o[i] = acc[i] / l;
    pu4[pc.offOut + (idx * 64 + 16 * h) / 8] = Pack8(o);
    for (uint i = 0; i < 8; ++i) o[i] = acc[8 + i] / l;
    pu4[pc.offOut + (idx * 64 + 16 * h) / 8 + 1] = Pack8(o);
}
#endif
