#pragma once

#include "shader.h"
#include "shader_code.h"

struct StringBuffer
{
    std::string out;

    template<class... Args>
    void print(fmt::format_string<Args...> fmt, Args&&... args)
    {
        fmt::vformat_to(std::back_inserter(out), fmt.get(), fmt::make_format_args(args...));
    }

    template<class... Args>
    void println(fmt::format_string<Args...> fmt, Args&&... args)
    {
        fmt::vformat_to(std::back_inserter(out), fmt.get(), fmt::make_format_args(args...));
        out += '\n';
    }
};

struct ShaderRecompiler : StringBuffer
{
    uint32_t indentation = 0;
    bool isPixelShader = false;
    // NG2: a pixel shader that hides a character's cut-off parts reads
    // TEXCOORD6.y, the part's id (a whole number), and compares it with the
    // ids in SupDel: to 0.0001, or (two shaders) by its whole-number part.
    // Interpolated, it comes out a hair off inside a part on NVIDIA (speckled
    // cut limbs; 4.99995 taken as part 4); it is snapped to the whole number
    // when within 0.001 of one. It stays interpolated: the triangles joining
    // two parts must get in-between values, as on the console (flat made the
    // joins of cut limbs show as long stretched triangles).
    bool snapTexCoord6 = false;
    const uint8_t* constantTableData = nullptr;
    std::unordered_map<uint32_t, VertexElement> vertexElements;
    std::unordered_map<uint32_t, std::string> interpolators;
    std::unordered_map<uint32_t, const ConstantInfo*> float4Constants;
    std::unordered_map<uint32_t, const char*> boolConstants;
    std::unordered_map<uint32_t, const char*> samplers;
    std::unordered_map<uint32_t, uint32_t> ifEndLabels;
    uint32_t specConstantsMask = 0;
    // Vertex fetch constants (0-95) read through vfetchRaw, so the host can
    // upload only the vertex data a shader reads.
    uint32_t vertexFetchMask[3] = {};
    // Float constant registers (0-255) read from the host's constant buffer, and
    // the texture fetch slots (0-31) sampled: the host uploads and binds only these.
    uint64_t floatConstantMask[4] = {};
    uint32_t textureSlotMask = 0;
    bool hasMemExport = false;
    VertexFetchInstruction lastFullVertexFetch{};
    std::unordered_map<uint32_t, uint32_t> declaredElementSlots;

#ifdef UNLEASHED_RECOMP
    bool hasMtxProjection = false;
    bool hasMtxPrevInvViewProjection = false;
#endif

    void indent()
    {
        for (uint32_t i = 0; i < indentation; i++)
            out += '\t';
    }

    const char* memExportRegister(uint32_t exportRegister);

    void printDstSwizzle(uint32_t dstSwizzle, bool operand);
    void printDstSwizzle01(uint32_t dstRegister, uint32_t dstSwizzle);

    void recompile(const VertexFetchInstruction& instr, uint32_t address);
    void recompile(const TextureFetchInstruction& instr, bool bicubic);
    void recompile(const AluInstruction& instr);

    void recompile(const uint8_t* shaderData, const std::string_view& include);
};
