#include "shader.h"
#include "shader_recompiler.h"
#include "dxc_compiler.h"

static std::unique_ptr<uint8_t[]> readAllBytes(const char* filePath, size_t& fileSize)
{
    FILE* file = fopen(filePath, "rb");
    fseek(file, 0, SEEK_END);
    fileSize = ftell(file);
    fseek(file, 0, SEEK_SET);
    auto data = std::make_unique<uint8_t[]>(fileSize);
    fread(data.get(), 1, fileSize, file);
    fclose(file);
    return data;
}

static void writeAllBytes(const char* filePath, const void* data, size_t dataSize)
{
    FILE* file = fopen(filePath, "wb");
    fwrite(data, 1, dataSize, file);
    fclose(file);
}

// DXC decorates a nointerpolation input read with GetAttributeAtVertex both
// Flat and PerVertexKHR: Flat is taken out, the input is read per vertex.
static std::vector<uint32_t> withoutFlatOnPerVertexInputs(const void* spirv, size_t size)
{
    constexpr uint32_t OP_DECORATE = 71, DECORATION_FLAT = 14, DECORATION_PER_VERTEX = 5285, HEADER_WORDS = 5;

    const uint32_t* words = static_cast<const uint32_t*>(spirv);
    const size_t count = size / sizeof(uint32_t);

    std::vector<uint32_t> perVertex;
    for (size_t i = HEADER_WORDS; i < count; i += words[i] >> 16)
    {
        if ((words[i] & 0xFFFF) == OP_DECORATE && words[i + 2] == DECORATION_PER_VERTEX)
            perVertex.push_back(words[i + 1]);
    }

    std::vector<uint32_t> out(words, words + HEADER_WORDS);
    for (size_t i = HEADER_WORDS; i < count; i += words[i] >> 16)
    {
        const bool isFlatOnPerVertex = (words[i] & 0xFFFF) == OP_DECORATE && words[i + 2] == DECORATION_FLAT &&
            std::find(perVertex.begin(), perVertex.end(), words[i + 1]) != perVertex.end();
        if (!isFlatOnPerVertex)
            out.insert(out.end(), words + i, words + i + (words[i] >> 16));
    }
    return out;
}

struct RecompiledShader
{
    uint8_t* data = nullptr;
    IDxcBlob* dxil = nullptr;
    std::vector<uint8_t> spirv;
    std::vector<uint8_t> spirvBarycentric;  // a variant (NG2_BARYCENTRIC), or empty
    uint32_t specConstantsMask = 0;
    uint32_t vertexFetchMask[3] = {};
    uint64_t floatConstantMask[4] = {};
    uint32_t textureSlotMask = 0;
};

int main(int argc, char** argv)
{
#ifndef XENOS_RECOMP_INPUT
    if (argc < 4)
    {
        printf("Usage: XenosRecomp [input path] [output path] [shader common header file path]");
        return 0;
    }
#endif

    const char* input =
#ifdef XENOS_RECOMP_INPUT 
        XENOS_RECOMP_INPUT
#else
        argv[1]
#endif
    ;

    const char* output =
#ifdef XENOS_RECOMP_OUTPUT 
        XENOS_RECOMP_OUTPUT
#else
        argv[2]
#endif
        ;
    
    const char* includeInput =
#ifdef XENOS_RECOMP_INCLUDE_INPUT
        XENOS_RECOMP_INCLUDE_INPUT
#else
        argv[3]
#endif
        ;

    size_t includeSize = 0;
    auto includeData = readAllBytes(includeInput, includeSize);
    std::string_view include(reinterpret_cast<const char*>(includeData.get()), includeSize);

    if (std::filesystem::is_directory(input))
    {
        std::vector<std::unique_ptr<uint8_t[]>> files;
        std::map<XXH64_hash_t, RecompiledShader> shaders;

        for (auto& file : std::filesystem::recursive_directory_iterator(input))
        {
            if (std::filesystem::is_directory(file))
            {
                continue;
            }
            
            size_t fileSize = 0;
            auto fileData = readAllBytes(file.path().string().c_str(), fileSize);
            bool foundAny = false;

            for (size_t i = 0; fileSize > sizeof(ShaderContainer) && i < fileSize - sizeof(ShaderContainer) - 1;)
            {
                auto shaderContainer = reinterpret_cast<const ShaderContainer*>(fileData.get() + i);
                size_t dataSize = shaderContainer->virtualSize + shaderContainer->physicalSize;

                if ((shaderContainer->flags & 0xFFFFFF00) == 0x102A1100 &&
                    dataSize <= (fileSize - i) &&
                    shaderContainer->field1C == 0 &&
                    shaderContainer->field20 == 0)
                {
                    XXH64_hash_t hash = XXH3_64bits(shaderContainer, dataSize);
                    auto shader = shaders.try_emplace(hash);
                    if (shader.second)
                    {
                        shader.first->second.data = fileData.get() + i;
                        foundAny = true;
                    }

                    i += dataSize;
                }
                else
                {
                    i += sizeof(uint32_t);
                }
            }

            if (foundAny)
                files.emplace_back(std::move(fileData));
        }

        std::atomic<uint32_t> progress = 0;
        std::atomic<bool> failed = false;

        std::for_each(std::execution::par_unseq, shaders.begin(), shaders.end(), [&](auto& hashShaderPair)
            {
                auto& shader = hashShaderPair.second;

                thread_local ShaderRecompiler recompiler;
                recompiler = {};
                recompiler.recompile(shader.data, include);

                shader.specConstantsMask = recompiler.specConstantsMask;
                std::copy(std::begin(recompiler.vertexFetchMask), std::end(recompiler.vertexFetchMask),
                    shader.vertexFetchMask);
                std::copy(std::begin(recompiler.floatConstantMask), std::end(recompiler.floatConstantMask),
                    shader.floatConstantMask);
                shader.textureSlotMask = recompiler.textureSlotMask;

                thread_local DxcCompiler dxcCompiler;

#ifdef XENOS_RECOMP_DXIL
                shader.dxil = dxcCompiler.compile(recompiler.out, recompiler.isPixelShader, recompiler.specConstantsMask != 0, false);
                assert(shader.dxil != nullptr);
                assert(*(reinterpret_cast<uint32_t *>(shader.dxil->GetBufferPointer()) + 1) != 0 && "DXIL was not signed properly!");
#endif

                IDxcBlob* spirv = dxcCompiler.compile(recompiler.out, recompiler.isPixelShader, false, true);
                if (spirv == nullptr)
                {
                    // Asserts are compiled out in release builds; never ship a hole in the cache.
                    fmt::println(stderr, "SPIR-V compilation failed for shader {:016X}", hashShaderPair.first);
                    failed = true;
                    return;
                }

                bool result = smolv::Encode(spirv->GetBufferPointer(), spirv->GetBufferSize(), shader.spirv, smolv::kEncodeFlagStripDebugInfo);
                if (!result)
                {
                    fmt::println(stderr, "smol-v encoding failed for shader {:016X}", hashShaderPair.first);
                    failed = true;
                }

                spirv->Release();

                // Shaders with a NG2_BARYCENTRIC variant: compiled again with it
                // (used where the GPU has fragment shader barycentrics).
                if (recompiler.snapTexCoord6)
                {
                    IDxcBlob* variant = dxcCompiler.compile(recompiler.out, recompiler.isPixelShader, false, true, true);
                    std::vector<uint32_t> variantWords;
                    if (variant != nullptr)
                        variantWords = withoutFlatOnPerVertexInputs(variant->GetBufferPointer(), variant->GetBufferSize());
                    if (variant == nullptr ||
                        !smolv::Encode(variantWords.data(), variantWords.size() * sizeof(uint32_t), shader.spirvBarycentric, smolv::kEncodeFlagStripDebugInfo))
                    {
                        fmt::println(stderr, "SPIR-V barycentric variant failed for shader {:016X}", hashShaderPair.first);
                        failed = true;
                    }
                    if (variant != nullptr)
                        variant->Release();
                }

                size_t currentProgress = ++progress;
                if ((currentProgress % 10) == 0 || (currentProgress == shaders.size() - 1))
                    fmt::println("Recompiling shaders... {}%", currentProgress / float(shaders.size()) * 100.0f);
            });

        if (failed)
            return 1;

        fmt::println("Creating shader cache...");

        StringBuffer f;
        f.println("#include \"shader_cache.h\"");
        f.println("ShaderCacheEntry g_shaderCacheEntries[] = {{");

        std::vector<uint8_t> dxil;
        std::vector<uint8_t> spirv;

        for (auto& [hash, shader] : shaders)
        {
            f.println("\t{{ 0x{:X}, {}, {}, {}, {}, {}, {{ 0x{:X}, 0x{:X}, 0x{:X} }}, {{ 0x{:X}, 0x{:X}, 0x{:X}, 0x{:X} }}, 0x{:X}, {}, {} }},",
                hash, dxil.size(), (shader.dxil != nullptr) ? shader.dxil->GetBufferSize() : 0, spirv.size(), shader.spirv.size(), shader.specConstantsMask,
                shader.vertexFetchMask[0], shader.vertexFetchMask[1], shader.vertexFetchMask[2],
                shader.floatConstantMask[0], shader.floatConstantMask[1], shader.floatConstantMask[2], shader.floatConstantMask[3],
                shader.textureSlotMask, spirv.size() + shader.spirv.size(), shader.spirvBarycentric.size());

            if (shader.dxil != nullptr)
            {
                dxil.insert(dxil.end(), reinterpret_cast<uint8_t *>(shader.dxil->GetBufferPointer()),
                    reinterpret_cast<uint8_t *>(shader.dxil->GetBufferPointer()) + shader.dxil->GetBufferSize());
            }
            
            spirv.insert(spirv.end(), shader.spirv.begin(), shader.spirv.end());
            spirv.insert(spirv.end(), shader.spirvBarycentric.begin(), shader.spirvBarycentric.end());
        }

        f.println("}};");

        fmt::println("Compressing DXIL cache...");

        int level = ZSTD_maxCLevel();

#ifdef XENOS_RECOMP_DXIL
        std::vector<uint8_t> dxilCompressed(ZSTD_compressBound(dxil.size()));
        dxilCompressed.resize(ZSTD_compress(dxilCompressed.data(), dxilCompressed.size(), dxil.data(), dxil.size(), level));

        f.print("const uint8_t g_compressedDxilCache[] = {{");

        for (auto data : dxilCompressed)
            f.print("{},", data);

        f.println("}};");
        f.println("const size_t g_dxilCacheCompressedSize = {};", dxilCompressed.size());
        f.println("const size_t g_dxilCacheDecompressedSize = {};", dxil.size());
#endif

        fmt::println("Compressing SPIRV cache...");

        std::vector<uint8_t> spirvCompressed(ZSTD_compressBound(spirv.size()));
        spirvCompressed.resize(ZSTD_compress(spirvCompressed.data(), spirvCompressed.size(), spirv.data(), spirv.size(), level));

        f.print("const uint8_t g_compressedSpirvCache[] = {{");

        for (auto data : spirvCompressed)
            f.print("{},", data);

        f.println("}};");

        f.println("const size_t g_spirvCacheCompressedSize = {};", spirvCompressed.size());
        f.println("const size_t g_spirvCacheDecompressedSize = {};", spirv.size());
        f.println("const size_t g_shaderCacheEntryCount = {};", shaders.size());
        // A cache from before the masks would leave them zero: the renderer links against this.
        f.println("extern const int g_shaderCacheHasMasks = 1;");

        writeAllBytes(output, f.out.data(), f.out.size());
    }
    else
    {
        ShaderRecompiler recompiler;
        size_t fileSize;
        recompiler.recompile(readAllBytes(input, fileSize).get(), include);
        writeAllBytes(output, recompiler.out.data(), recompiler.out.size());
    }

    return 0;
}
