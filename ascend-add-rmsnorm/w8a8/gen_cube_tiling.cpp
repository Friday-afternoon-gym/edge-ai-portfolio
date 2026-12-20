#include "acl/acl.h"
#include "tiling/matrix/matmul_tiling.h"
#include "tiling/platform/platform_ascendc.h"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

int main(int argc, char** argv) {
    const char* out_path = (argc > 1) ? argv[1] : "cube_tiling.bin";
    constexpr int M = 16, K = 896, N = 128;

    aclInit(nullptr);
    aclrtSetDevice(0);
    auto* platform = platform_ascendc::PlatformAscendCManager::GetInstance();
    if (!platform) {
        std::fprintf(stderr, "Failed to obtain PlatformAscendCManager instance\n");
        return 1;
    }

    matmul_tiling::MatmulApiTiling setup(*platform);
    using Pos   = matmul_tiling::TPosition;
    using Fmt   = matmul_tiling::CubeFormat;
    using Dtype = matmul_tiling::DataType;

    setup.SetAType(Pos::GM, Fmt::ND, Dtype::DT_INT8);
    setup.SetBType(Pos::GM, Fmt::ND, Dtype::DT_INT8);
    setup.SetCType(Pos::GM, Fmt::ND, Dtype::DT_INT32);
    setup.SetShape(M, N, K);
    setup.SetOrgShape(M, N, K);
    setup.SetBias(false);
    setup.SetBufferSpace(-1, -1, -1);

    optiling::TCubeTiling spec;
    const auto status = setup.GetTiling(spec);
    if (status < 0) {
        std::fprintf(stderr, "GetTiling failed: %lld\n", (long long)status);
        return 2;
    }

    std::printf("cube tiling M=%d N=%d Ka=%d Kb=%d cores=%d bytes=%zu\n",
                spec.get_M(), spec.get_N(), spec.get_Ka(), spec.get_Kb(),
                spec.get_usedCoreNum(), spec.GetDataSize());
    if (spec.get_usedCoreNum() != 1) {
        std::fprintf(stderr, "Unexpected usedCoreNum=%d\n", spec.get_usedCoreNum());
        return 3;
    }

    std::vector<uint8_t> encoded(spec.GetDataSize());
    spec.SaveToBuffer(encoded.data(), encoded.size());

    FILE* fp = std::fopen(out_path, "wb");
    if (!fp) return 4;
    if (std::fwrite(encoded.data(), 1, encoded.size(), fp) != encoded.size()) {
        std::fclose(fp);
        return 5;
    }
    std::fclose(fp);
    return 0;
}
