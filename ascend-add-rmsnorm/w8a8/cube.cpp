#include "kernel_operator.h"
#include "lib/matrix/matmul/matmul.h"

using namespace AscendC;

namespace {
constexpr uint32_t CUBE_M = 16, CUBE_K = 896, CUBE_N = 128;
using W8AType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, int8_t>;
using W8BType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, int8_t>;
using W8CType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, int32_t>;
} // namespace

extern "C" __global__ __aicore__ void relay_int8_cube(
    GM_ADDR lhs, GM_ADDR rhs, GM_ADDR acc, GM_ADDR tile)
{
    if (g_coreType == AIV || GetBlockIdx() != 0) return;
    TPipe pipe;
    TCubeTiling tiling;
    auto* dst = reinterpret_cast<uint32_t*>(&tiling);
    auto* src = reinterpret_cast<__gm__ uint32_t*>(tile);
    for (uint32_t i = 0; i < sizeof(tiling) / sizeof(uint32_t); ++i) {
        dst[i] = src[i];
    }
    if (tiling.M != CUBE_M || tiling.N != CUBE_N ||
        tiling.Ka != CUBE_K || tiling.Kb != CUBE_K || tiling.usedCoreNum != 1) {
        return;
    }
    GlobalTensor<int8_t> a, b;
    GlobalTensor<int32_t> c;
    a.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(lhs), CUBE_M * CUBE_K);
    b.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(rhs), CUBE_K * CUBE_N);
    c.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(acc), CUBE_M * CUBE_N);
    matmul::MatmulImpl<W8AType, W8BType, W8CType, W8CType> cube;
    cube.SetSubBlockIdx(0);
    cube.Init(&tiling, &pipe);
    cube.SetTensorA(a);
    cube.SetTensorB(b);
    cube.IterateAll(c);
}

extern "C" __global__ __aicore__ void relay_scale_output(
    GM_ADDR acc, GM_ADDR scales, GM_ADDR weights, GM_ADDR result)
{
    TPipe pipe;
    TQue<QuePosition::VECIN, 1> inAcc, inA, inB;
    TQue<QuePosition::VECOUT, 1> out;
    TBuf<TPosition::VECCALC> work, repeated;
    pipe.InitBuffer(inAcc, 1, CUBE_N * sizeof(int32_t));
    pipe.InitBuffer(inA, 1, 8 * sizeof(float));
    pipe.InitBuffer(inB, 1, CUBE_N * sizeof(float));
    pipe.InitBuffer(out, 1, CUBE_N * sizeof(half));
    pipe.InitBuffer(work, CUBE_N * sizeof(float));
    pipe.InitBuffer(repeated, 64 * sizeof(float));

    GlobalTensor<int32_t> src;
    GlobalTensor<float> a, b;
    GlobalTensor<half> dst;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(acc), CUBE_M * CUBE_N);
    a.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scales), CUBE_M * 8);
    b.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(weights), CUBE_N);
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(result), CUBE_M * CUBE_N);

    uint32_t row = GetBlockIdx();
    auto x  = inAcc.AllocTensor<int32_t>();
    auto ra = inA.AllocTensor<float>();
    auto cb = inB.AllocTensor<float>();
    DataCopy(x, src[row * CUBE_N], CUBE_N);
    DataCopy(ra, a[row * 8], 8);
    DataCopy(cb, b[0], CUBE_N);
    inAcc.EnQue(x);
    inA.EnQue(ra);
    inB.EnQue(cb);
    x  = inAcc.DeQue<int32_t>();
    ra = inA.DeQue<float>();
    cb = inB.DeQue<float>();

    auto y         = work.Get<float>();
    auto broadcast = repeated.Get<float>();
    Cast(y, x, RoundMode::CAST_NONE, CUBE_N);
    Brcb(broadcast, ra, 1, BrcbRepeatParams(1, 8));
    PipeBarrier<PIPE_V>();

    BinaryRepeatParams params;
    params.src1BlkStride = 0;
    params.src1RepStride = 0;
    Mul(y, y, broadcast, 64, CUBE_N / 64, params);
    PipeBarrier<PIPE_V>();
    Mul(y, y, cb, CUBE_N);
    PipeBarrier<PIPE_V>();

    auto y16 = out.AllocTensor<half>();
    Cast(y16, y, RoundMode::CAST_NONE, CUBE_N);
    out.EnQue(y16);
    y16 = out.DeQue<half>();
    DataCopy(dst[row * CUBE_N], y16, CUBE_N);
    inAcc.FreeTensor(x);
    inA.FreeTensor(ra);
    inB.FreeTensor(cb);
    out.FreeTensor(y16);
}

void cube_run(void* stream, uint8_t* a, uint8_t* b, uint8_t* c, uint8_t* tile) {
    relay_int8_cube<<<1, nullptr, stream>>>(a, b, c, tile);
}

void scale_run(void* stream, uint8_t* accumulator, uint8_t* token, uint8_t* weight, uint8_t* output) {
    relay_scale_output<<<CUBE_M, nullptr, stream>>>(accumulator, token, weight, output);
}
