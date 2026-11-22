#ifndef SHADER_COMMON_H_INCLUDED
#define SHADER_COMMON_H_INCLUDED

#define SPEC_CONSTANT_R11G11B10_NORMAL  (1 << 0)
#define SPEC_CONSTANT_ALPHA_TEST        (1 << 1)
#define SPEC_CONSTANT_MEMEXPORT         (1 << 5)

#ifdef UNLEASHED_RECOMP
    #define SPEC_CONSTANT_BICUBIC_GI_FILTER (1 << 2)
    #define SPEC_CONSTANT_ALPHA_TO_COVERAGE (1 << 3)
    #define SPEC_CONSTANT_REVERSE_Z         (1 << 4)
#endif

#if !defined(__cplusplus) || defined(__INTELLISENSE__)

#define FLT_MIN asfloat(0xff7fffff)
#define FLT_MAX asfloat(0x7f7fffff)

// Xenos multiplies as Shader Model 3: +-0 or a denormal times anything (an
// infinity or NaN too) is 0. Games rely on it: a blend weight of 0 hides a
// garbage stream (NaN) instead of turning the vertex into NaN. After Xenia's
// ZeroIfAnyOperandIsZero.
#define XE_MUL_ZERO(T) \
    precise T mulz(T a, T b) { return select(or(abs(a) < asfloat(0x00800000), abs(b) < asfloat(0x00800000)), (T)0.0, a * b); }
XE_MUL_ZERO(float)
XE_MUL_ZERO(float2)
XE_MUL_ZERO(float3)
XE_MUL_ZERO(float4)
// NaN-safe clamps (XENOS_NAN_SAFE at translation, a test for Intel GPUs,
// #18): where NVIDIA's and AMD's saturate/min/max drop a NaN operand, Intel's
// may keep it, so a NaN anywhere turns a pixel white. These make the NaN a 0
// before clamping, which is what Xenos itself does for a saturated result.
#define XE_NAN_SAFE(T) \
    precise T xsat(T v) { return saturate(select(isnan(v), (T)0.0, v)); } \
    precise T xclamp(T v) { return clamp(select(isnan(v), (T)0.0, v), FLT_MIN, FLT_MAX); }
XE_NAN_SAFE(float)
XE_NAN_SAFE(float2)
XE_NAN_SAFE(float3)
XE_NAN_SAFE(float4)
precise float xsqrt(float v) { return sqrt(max(v, 0.0)); }

precise float dotz(float4 a, float4 b) { precise float4 p = mulz(a, b); return p.x + p.y + p.z + p.w; }
precise float dotz(float3 a, float3 b) { precise float3 p = mulz(a, b); return p.x + p.y + p.z; }
precise float dotz(float2 a, float2 b) { precise float2 p = mulz(a, b); return p.x + p.y; }

#ifdef __spirv__

struct PushConstants
{
    uint64_t VertexShaderConstants;
    uint64_t PixelShaderConstants;
    uint64_t SharedConstants;
};

[[vk::push_constant]] ConstantBuffer<PushConstants> g_PushConstants;

// Shared constants (bytes):
//   0 texture descriptor indices, [2D, 3D, Cube, 1D][32 fetch slots]
// 512 sampler descriptor indices [32]
// 640 bool constants as the hardware addresses them (VS b0-127, PS b128-255)
// 672 swapped texcoords, 676 alpha threshold, 680 half pixel offset
// 688 guest memory base: GPU address of guest physical address 0 (vertex data
//     read by vfetchRaw and memexport targets live there)
// 696 the 96 vertex fetch constants, 2 dwords each as the GPU sees them
// 1464 16 declared vertex elements (uint4 each): fetch constant index,
//     offset and stride in dwords, format | signed << 8 | integer << 9 |
//     swap red/blue << 11
// 1720 NDC transform (float4): oPos.xy = oPos.xy * xy + zw * oPos.w; identity
//     with the hardware viewport transform, pixels to NDC without it
// 1736 alpha test function, 1740 resolution scale: host pixels per guest
//     pixel (the pixel shader position is in guest pixels)
#define g_Booleans(i)              vk::RawBufferLoad<uint>(g_PushConstants.SharedConstants + 640 + (i) * 4)
#define g_SwappedTexcoords         vk::RawBufferLoad<uint>(g_PushConstants.SharedConstants + 672)
#define g_AlphaThreshold           vk::RawBufferLoad<float>(g_PushConstants.SharedConstants + 676)
#define g_HalfPixelOffset          vk::RawBufferLoad<float2>(g_PushConstants.SharedConstants + 680)
#define g_GuestMemoryBase          vk::RawBufferLoad<uint64_t>(g_PushConstants.SharedConstants + 688, 8)
#define g_VertexFetch(i)           vk::RawBufferLoad<uint2>(g_PushConstants.SharedConstants + 696 + (i) * 8)
#define g_VertexElement(i)         vk::RawBufferLoad<uint4>(g_PushConstants.SharedConstants + 1464 + (i) * 16)
// (at 1720: 8-aligned, not 16; a load declared 16-aligned reads garbage on
// NVIDIA, and then every vertex lands off screen)
#define g_NdcTransform             vk::RawBufferLoad<float4>(g_PushConstants.SharedConstants + 1720, 8)
#define g_AlphaFunc                vk::RawBufferLoad<uint>(g_PushConstants.SharedConstants + 1736)
#define g_ResolutionScale          vk::RawBufferLoad<float>(g_PushConstants.SharedConstants + 1740)

[[vk::constant_id(0)]] const uint g_SpecConstants = 0;

#define g_SpecConstants() g_SpecConstants

#else

#define DEFINE_SHARED_CONSTANTS() \
    uint4 g_BooleanWords[2] : packoffset(c16); \
    uint g_SwappedTexcoords : packoffset(c18.x); \
    float g_AlphaThreshold : packoffset(c18.y); \
    float2 g_HalfPixelOffset : packoffset(c18.z);

#define g_Booleans(i) g_BooleanWords[(i) >> 2][(i) & 3]
#define g_ResolutionScale 1.0

uint g_SpecConstants();

#endif

#ifdef XENOS_VERTEX_SHADER
#define SAMPLE(texture, samplerState, texCoord) (texture).SampleLevel(samplerState, texCoord, 0)
#else
#define SAMPLE(texture, samplerState, texCoord) (texture).Sample(samplerState, texCoord)
#endif

Texture2D<float4> g_Texture2DDescriptorHeap[] : register(t0, space0);
Texture3D<float4> g_Texture3DDescriptorHeap[] : register(t0, space1);
TextureCube<float4> g_TextureCubeDescriptorHeap[] : register(t0, space2);
SamplerState g_SamplerDescriptorHeap[] : register(s0, space3);

uint2 getTexture2DDimensions(Texture2D<float4> texture)
{
    uint2 dimensions;
    texture.GetDimensions(dimensions.x, dimensions.y);
    return dimensions;
}

// A texture index carries its render scale above bit 20, in halves (textures
// resolved from scaled render targets: 2 x scale - 2, so 1x is 0, as every
// other texture's, and 1.5x is 1); fetch offsets, filter weights and bicubic
// taps are in the guest's texels.
uint textureHeapIndex(uint resourceDescriptorIndex)
{
    return resourceDescriptorIndex & 0xFFFFFu;
}

float2 getGuestTexture2DDimensions(uint resourceDescriptorIndex)
{
    // (rounded: at 1.5x an odd guest size's host one is a third off)
    return round(float2(getTexture2DDimensions(g_Texture2DDescriptorHeap[textureHeapIndex(resourceDescriptorIndex)])) /
        (float((resourceDescriptorIndex >> 20) + 2) * 0.5));
}

float4 tfetch2D(uint resourceDescriptorIndex, uint samplerDescriptorIndex, float2 texCoord, float2 offset)
{
    Texture2D<float4> texture = g_Texture2DDescriptorHeap[textureHeapIndex(resourceDescriptorIndex)];
    return SAMPLE(texture, g_SamplerDescriptorHeap[samplerDescriptorIndex], texCoord + offset / getGuestTexture2DDimensions(resourceDescriptorIndex));
}

float4 tfetch1D(uint resourceDescriptorIndex, uint samplerDescriptorIndex, float texCoord, float offset)
{
    Texture2D<float4> texture = g_Texture2DDescriptorHeap[textureHeapIndex(resourceDescriptorIndex)];
    return SAMPLE(texture, g_SamplerDescriptorHeap[samplerDescriptorIndex], float2(texCoord + offset / getGuestTexture2DDimensions(resourceDescriptorIndex).x, 0.5));
}

float2 getWeights2D(uint resourceDescriptorIndex, uint samplerDescriptorIndex, float2 texCoord, float2 offset)
{
    Texture2D<float4> texture = g_Texture2DDescriptorHeap[textureHeapIndex(resourceDescriptorIndex)];
    return select(isnan(texCoord), 0.0, frac(texCoord * getGuestTexture2DDimensions(resourceDescriptorIndex) + offset - 0.5));
}

float w0(float a)
{
    return (1.0f / 6.0f) * (a * (a * (-a + 3.0f) - 3.0f) + 1.0f);
}

float w1(float a)
{
    return (1.0f / 6.0f) * (a * a * (3.0f * a - 6.0f) + 4.0f);
}

float w2(float a)
{
    return (1.0f / 6.0f) * (a * (a * (-3.0f * a + 3.0f) + 3.0f) + 1.0f);
}

float w3(float a)
{
    return (1.0f / 6.0f) * (a * a * a);
}

float g0(float a)
{
    return w0(a) + w1(a);
}

float g1(float a)
{
    return w2(a) + w3(a);
}

float h0(float a)
{
    return -1.0f + w1(a) / (w0(a) + w1(a)) + 0.5f;
}

float h1(float a)
{
    return 1.0f + w3(a) / (w2(a) + w3(a)) + 0.5f;
}

float4 tfetch2DBicubic(uint resourceDescriptorIndex, uint samplerDescriptorIndex, float2 texCoord, float2 offset)
{
    Texture2D<float4> texture = g_Texture2DDescriptorHeap[textureHeapIndex(resourceDescriptorIndex)];
    SamplerState samplerState = g_SamplerDescriptorHeap[samplerDescriptorIndex];
    float2 dimensions = getGuestTexture2DDimensions(resourceDescriptorIndex);
    
    float x = texCoord.x * dimensions.x + offset.x;
    float y = texCoord.y * dimensions.y + offset.y;

    x -= 0.5f;
    y -= 0.5f;
    float px = floor(x);
    float py = floor(y);
    float fx = x - px;
    float fy = y - py;

    float g0x = g0(fx);
    float g1x = g1(fx);
    float h0x = h0(fx);
    float h1x = h1(fx);
    float h0y = h0(fy);
    float h1y = h1(fy);

    float4 r =
        g0(fy) * (g0x * SAMPLE(texture, samplerState, float2(px + h0x, py + h0y) / float2(dimensions)) +
            g1x * SAMPLE(texture, samplerState, float2(px + h1x, py + h0y) / float2(dimensions))) +
        g1(fy) * (g0x * SAMPLE(texture, samplerState, float2(px + h0x, py + h1y) / float2(dimensions)) +
            g1x * SAMPLE(texture, samplerState, float2(px + h1x, py + h1y) / float2(dimensions)));

    return r;
}

float4 tfetch3D(uint resourceDescriptorIndex, uint samplerDescriptorIndex, float3 texCoord)
{
    return SAMPLE(g_Texture3DDescriptorHeap[textureHeapIndex(resourceDescriptorIndex)], g_SamplerDescriptorHeap[samplerDescriptorIndex], texCoord);
}

struct CubeMapData
{
    float3 cubeMapDirections[2];
    uint cubeMapIndex;
};

float4 tfetchCube(uint resourceDescriptorIndex, uint samplerDescriptorIndex, float3 texCoord, inout CubeMapData cubeMapData)
{
    return SAMPLE(g_TextureCubeDescriptorHeap[textureHeapIndex(resourceDescriptorIndex)], g_SamplerDescriptorHeap[samplerDescriptorIndex], cubeMapData.cubeMapDirections[texCoord.z]);
}

float4 tfetchR11G11B10(uint4 value)
{
    if (g_SpecConstants() & SPEC_CONSTANT_R11G11B10_NORMAL)
    {
        return float4(
            (value.x & 0x00000400 ? -1.0 : 0.0) + ((value.x & 0x3FF) / 1024.0),
            (value.x & 0x00200000 ? -1.0 : 0.0) + (((value.x >> 11) & 0x3FF) / 1024.0),
            (value.x & 0x80000000 ? -1.0 : 0.0) + (((value.x >> 22) & 0x1FF) / 512.0),
            0.0);
    }
    else
    {
        return asfloat(value);
    }
}

float4 tfetchTexcoord(uint swappedTexcoords, float4 value, uint semanticIndex)
{
    return (swappedTexcoords & (1ull << semanticIndex)) != 0 ? value.yxwz : value;
}

float4 cube(float4 value, inout CubeMapData cubeMapData)
{
    uint index = cubeMapData.cubeMapIndex;
    cubeMapData.cubeMapDirections[index] = value.xyz;
    ++cubeMapData.cubeMapIndex;
    
    return float4(0.0, 0.0, 0.0, index);
}

precise float4 dst(float4 src0, float4 src1)
{
    float4 dest;
    dest.x = 1.0;
    dest.y = mulz(src0.y, src1.y);
    dest.z = src0.z;
    dest.w = src1.w;
    return dest;
}

float4 max4(float4 src0)
{
    return max(max(src0.x, src0.y), max(src0.z, src0.w));
}

float2 getPixelCoord(uint resourceDescriptorIndex, float2 texCoord)
{
    return getTexture2DDimensions(g_Texture2DDescriptorHeap[textureHeapIndex(resourceDescriptorIndex)]) * texCoord;
}

float computeMipLevel(float2 pixelCoord)
{
    float2 dx = ddx(pixelCoord);
    float2 dy = ddy(pixelCoord);
    float deltaMaxSqr = max(dot(dx, dx), dot(dy, dy));
    return max(0.0, 0.5 * log2(deltaMaxSqr));
}

// Byte i of the result is byte (i ^ x) of v: 8in16 swaps bytes in halves
// (x = 1), 16in32 swaps halves (x = 2), 8in32 reverses (x = 3). Written with
// shift amounts picked at run time rather than as the usual shift-and-or byte
// swap: Intel's Windows shader compiler turns "byte swap, then keep the low
// byte" into the low byte of the unswapped value, so vertex colours came out
// with alpha in blue (a blue sky, blue slider tracks, yellow fading text, #18).
uint memExportSwap32(uint v, uint endian)
{
    uint x = endian == 1 ? 1u : (endian == 3 ? 2u : (endian == 2 || endian == 4 || endian == 5 ? 3u : 0u));
    uint4 bytes = (v >> ((uint4(0, 1, 2, 3) ^ x) * 8u)) & 0xFFu;
    return bytes.x | (bytes.y << 8) | (bytes.z << 16) | (bytes.w << 24);
}

uint4 memExportSwap(uint4 v, uint endian)
{
    v = uint4(memExportSwap32(v.x, endian), memExportSwap32(v.y, endian),
        memExportSwap32(v.z, endian), memExportSwap32(v.w, endian));
    if (endian == 4)
        v = v.yxwz;
    else if (endian == 5)
        v = v.wzyx;
    return v;
}

// Vertex fetch without a declared element, after Xenia: the fetch constant
// gives the dword address (dword 0) and endianness (dword 1, bits 0-1).
// Alpha test with RB_COLORCONTROL's function (never, <, ==, <=, >, !=, >=,
// always) against the reference value.
bool alphaTestPasses(float alpha)
{
#ifdef __spirv__
    uint func = g_AlphaFunc;
#else
    uint func = 6;
#endif
    float reference = g_AlphaThreshold;
    switch (func)
    {
    case 0: return false;
    case 1: return alpha < reference;
    case 2: return alpha == reference;
    case 3: return alpha <= reference;
    case 4: return alpha > reference;
    case 5: return alpha != reference;
    case 6: return alpha >= reference;
    default: return true;
    }
}

// Guest physical memory is 512 MB; addresses wrap like the console's, which
// also keeps a garbage index (an unused stream, NaN) inside the buffer
// instead of faulting the GPU.
#define GUEST_MEMORY_MASK 0x1FFFFFFCu

uint vfetchLoad(uint byteAddress, uint endian)
{
#ifdef __spirv__
    return memExportSwap32(
        vk::RawBufferLoad<uint>(g_GuestMemoryBase + (byteAddress & GUEST_MEMORY_MASK)), endian);
#else
    return 0;
#endif
}

float4 vfetchNormalize(uint4 c, uint4 widths, bool isSigned, bool isInteger)
{
    float4 v;
    if (isSigned)
    {
        int4 shift = 32 - int4(widths);
        int4 sc = (int4(c) << shift) >> shift;
        v = float4(sc);
        if (!isInteger)
            v = max(v / float4((1u << (widths - 1u)) - 1u), -1.0);
    }
    else
    {
        v = float4(c);
        if (!isInteger)
            v /= float4((1u << widths) - 1u);
    }
    return v;
}

float4 vfetchRaw(float indexValue, uint fetchConstant, uint stride, int offset, uint format,
    bool isSigned, bool isInteger, int expAdjust, bool isIndexRounded)
{
#ifdef __spirv__
    uint2 constant = g_VertexFetch(fetchConstant);
#else
    uint2 constant = 0;
#endif
    uint endian = constant.y & 3;
    int index = int(floor(isIndexRounded ? indexValue + 0.5 : indexValue));
    int position = index * int(stride) + offset;  // in dwords from the buffer start
    uint address = (constant.x & 0xFFFFFFFCu) + uint(position) * 4;
    // Outside the buffer the fetch constant describes (size in dwords, bits
    // 2-25): zero, instead of whatever memory lies there (a stray vertex
    // collapses rather than flying off).
    uint size = (constant.y >> 2) & 0xFFFFFFu;
    if (position < 0 || uint(position) >= size)
        return 0.0;

    uint d0 = vfetchLoad(address, endian);
    // Components a format lacks read as 0 (the fetch swizzle supplies constants).
    float4 v = 0.0;
    switch (format)
    {
    case 6: // k_8_8_8_8
        v = vfetchNormalize(uint4(d0, d0 >> 8, d0 >> 16, d0 >> 24) & 0xFF, 8, isSigned, isInteger);
        break;
    case 7: // k_2_10_10_10
        v = vfetchNormalize(uint4(d0 & 0x3FF, (d0 >> 10) & 0x3FF, (d0 >> 20) & 0x3FF, d0 >> 30),
            uint4(10, 10, 10, 2), isSigned, isInteger);
        break;
    case 16: // k_10_11_11
        v.xyz = vfetchNormalize(uint4(d0 & 0x7FF, (d0 >> 11) & 0x7FF, d0 >> 22, 0),
            uint4(11, 11, 10, 1), isSigned, isInteger).xyz;
        break;
    case 17: // k_11_11_10
        v.xyz = vfetchNormalize(uint4(d0 & 0x3FF, (d0 >> 10) & 0x7FF, d0 >> 21, 0),
            uint4(10, 11, 11, 1), isSigned, isInteger).xyz;
        break;
    case 25: // k_16_16
        v.xy = vfetchNormalize(uint4(d0 & 0xFFFF, d0 >> 16, 0, 0), 16, isSigned, isInteger).xy;
        break;
    case 26: // k_16_16_16_16
    {
        uint d1 = vfetchLoad(address + 4, endian);
        v = vfetchNormalize(uint4(d0 & 0xFFFF, d0 >> 16, d1 & 0xFFFF, d1 >> 16), 16, isSigned, isInteger);
        break;
    }
    case 31: // k_16_16_FLOAT
        v.xy = f16tof32(uint2(d0, d0 >> 16));
        break;
    case 32: // k_16_16_16_16_FLOAT
    {
        uint d1 = vfetchLoad(address + 4, endian);
        v = f16tof32(uint4(d0, d0 >> 16, d1, d1 >> 16));
        break;
    }
    case 33: // k_32
        v.x = isSigned ? float(int(d0)) : float(d0);
        break;
    case 34: // k_32_32
        v.xy = isSigned ? float2(int2(d0, vfetchLoad(address + 4, endian))) : float2(d0, vfetchLoad(address + 4, endian));
        break;
    case 35: // k_32_32_32_32
    {
        uint4 d = uint4(d0, vfetchLoad(address + 4, endian), vfetchLoad(address + 8, endian), vfetchLoad(address + 12, endian));
        v = isSigned ? float4(int4(d)) : float4(d);
        break;
    }
    case 36: // k_32_FLOAT
        v.x = asfloat(d0);
        break;
    case 37: // k_32_32_FLOAT
        v.xy = asfloat(uint2(d0, vfetchLoad(address + 4, endian)));
        break;
    case 38: // k_32_32_32_32_FLOAT
        v = asfloat(uint4(d0, vfetchLoad(address + 4, endian), vfetchLoad(address + 8, endian), vfetchLoad(address + 12, endian)));
        break;
    case 57: // k_32_32_32_FLOAT
        v.xyz = asfloat(uint3(d0, vfetchLoad(address + 4, endian), vfetchLoad(address + 8, endian)));
        break;
    }
    return v * exp2(float(expAdjust));
}

// A fetch of a declared vertex element, set up at draw time from the vertex
// declaration. Components a format lacks read as (0, 0, 0, 1) like D3D9.
float4 vfetchElement(float indexValue, uint slot)
{
#ifdef __spirv__
    uint4 element = g_VertexElement(slot);
#else
    uint4 element = 0;
#endif
    uint flags = element.w;
    float4 v = vfetchRaw(indexValue, element.x, element.z, int(element.y), flags & 0xFF,
        (flags & 0x100) != 0, (flags & 0x200) != 0, 0, false);
    uint format = flags & 0xFF;
    // Formats with fewer than four components get w = 1.
    if (format == 36 || format == 37 || format == 57 || format == 25 || format == 31 ||
        format == 33 || format == 34 || format == 16 || format == 17)
        v.w = 1.0;
    if ((flags & 0x800) != 0)
        v = v.zyxw;
    return v;
}

// Memory export (eA/eM#), after Xenia's SPIR-V translator. eA comes from
// "mad eA, index, const0100, stream constant": x = base in dwords, y = element
// index, z = format info, w = element count. Elements of 32, 64 and 128 bits
// are stored; narrower formats would need atomics and are skipped.

// Converts to integers of the given widths (D3D rounding) and masks them.
uint4 memExportToInt(float4 v, uint4 widths, bool isSigned, bool isNorm)
{
    v = select(isnan(v), 0.0, v);
    uint4 mask = (1u << widths) - 1u;
    if (isSigned)
    {
        float4 maxValue = float4((1u << (widths - 1u)) - 1u);
        if (isNorm)
            v = clamp(v, -1.0, 1.0) * maxValue;
        else
            v = clamp(v, -maxValue - 1.0, maxValue);
        return uint4(int4(v + select(v < 0.0, -0.5, 0.5))) & mask;
    }
    float4 maxValue = float4(mask);
    if (isNorm)
        v = saturate(v) * maxValue;
    else
        v = clamp(v, 0.0, maxValue);
    return uint4(v + 0.5) & mask;
}

void memExportStore(uint byteAddress, uint dword)
{
#ifdef __spirv__
    vk::RawBufferStore<uint>(g_GuestMemoryBase + (byteAddress & GUEST_MEMORY_MASK), dword);
#endif
}

void memExport(float4 eA, float4 eM0, float4 eM1, float4 eM2, float4 eM3, float4 eM4, uint written)
{
    uint4 address = asuint(eA);
    if (written == 0 || any((address >> uint4(30, 23, 23, 23)) != uint4(1, 0x96, 0x96, 0x96)))
        return;

    uint info = address.z;
    uint format = (info >> 8) & 0x3F;
    bool isSigned = (info & (1u << 16)) != 0;
    bool isNorm = (info & (1u << 17)) == 0;
    bool swapRedBlue = (info & (1u << 19)) != 0;
    uint endian = info & 7;
    uint index = address.y & 0x7FFFFF;
    uint count = address.w & 0x7FFFFF;

    float4 elements[5] = { eM0, eM1, eM2, eM3, eM4 };
    for (uint i = 0; i < 5; i++)
    {
        if ((written & (1u << i)) == 0 || index + i >= count)
            continue;

        float4 e = swapRedBlue ? elements[i].zyxw : elements[i];
        uint4 packed = 0;
        uint dwords = 1;
        switch (format)
        {
        case 6: // k_8_8_8_8
        case 14: // k_8_8_8_8_A
        case 50: // k_8_8_8_8_AS_16_16_16_16
        {
            uint4 c = memExportToInt(e, 8, isSigned, isNorm);
            packed.x = c.x | (c.y << 8) | (c.z << 16) | (c.w << 24);
            break;
        }
        case 7: // k_2_10_10_10
        case 54: // k_2_10_10_10_AS_16_16_16_16
        {
            uint4 c = memExportToInt(e, uint4(10, 10, 10, 2), isSigned, isNorm);
            packed.x = c.x | (c.y << 10) | (c.z << 20) | (c.w << 30);
            break;
        }
        case 16: // k_10_11_11
        case 55: // k_10_11_11_AS_16_16_16_16
        {
            uint4 c = memExportToInt(e, uint4(11, 11, 10, 1), isSigned, isNorm);
            packed.x = c.x | (c.y << 11) | (c.z << 22);
            break;
        }
        case 17: // k_11_11_10
        case 56: // k_11_11_10_AS_16_16_16_16
        {
            uint4 c = memExportToInt(e, uint4(10, 11, 11, 1), isSigned, isNorm);
            packed.x = c.x | (c.y << 10) | (c.z << 21);
            break;
        }
        case 25: // k_16_16
        {
            uint4 c = memExportToInt(e, 16, isSigned, isNorm);
            packed.x = c.x | (c.y << 16);
            break;
        }
        case 26: // k_16_16_16_16
        {
            uint4 c = memExportToInt(e, 16, isSigned, isNorm);
            packed.xy = c.xz | (c.yw << 16);
            dwords = 2;
            break;
        }
        case 31: // k_16_16_FLOAT
            packed.x = f32tof16(e.x) | (f32tof16(e.y) << 16);
            break;
        case 32: // k_16_16_16_16_FLOAT
            packed.xy = f32tof16(e.xz) | (f32tof16(e.yw) << 16);
            dwords = 2;
            break;
        case 36: // k_32_FLOAT
            packed.x = asuint(e.x);
            break;
        case 37: // k_32_32_FLOAT
            packed.xy = asuint(e.xy);
            dwords = 2;
            break;
        case 38: // k_32_32_32_32_FLOAT
            packed = asuint(e);
            dwords = 4;
            break;
        default:
            return;
        }

        packed = memExportSwap(packed, endian);
        uint byteAddress = (address.x << 2) + (index + i) * dwords * 4;
        for (uint j = 0; j < dwords; j++)
            memExportStore(byteAddress + j * 4, packed[j]);
    }
}

#endif

#endif
