#include "kernel_operator.h"
using namespace AscendC;

constexpr uint32_t RN_ROWS = 8;
#ifndef HIDDEN
#define HIDDEN 896
#endif
constexpr uint32_t RN_H = HIDDEN;
static_assert(RN_H == 896 || RN_H == 1024, "tested widths");
#ifdef PAD_REDUCTION
constexpr uint32_t RN_REDUCE = 1024;
#else
constexpr uint32_t RN_REDUCE = RN_H;
#endif
constexpr uint32_t RN_SCALAR_PAD = 8;  // 8 floats = one 32-byte UB block.
constexpr float RN_EPS = 1.0e-6f;

template<bool Fused>
class RowNorm {
public:
    __aicore__ inline RowNorm() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR r, GM_ADDR gamma, GM_ADDR y, TPipe* p) {
        pipe = p;
        row = GetBlockIdx();
        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x), RN_ROWS * RN_H);
        gammaGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(gamma), RN_H);
        yGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(y), RN_ROWS * RN_H);

        if constexpr (Fused) {
            rGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(r), RN_ROWS * RN_H);
            pipe->InitBuffer(inR, 1, RN_H * sizeof(half));
            pipe->InitBuffer(sumBuf, RN_H * sizeof(half));
        }
        pipe->InitBuffer(inX, 1, RN_H * sizeof(half));
        pipe->InitBuffer(inGamma, 1, RN_H * sizeof(half));
        pipe->InitBuffer(outY, 1, RN_H * sizeof(half));
        pipe->InitBuffer(x32Buf, RN_H * sizeof(float));
        pipe->InitBuffer(gamma32Buf, RN_H * sizeof(float));
        pipe->InitBuffer(squareBuf, RN_REDUCE * sizeof(float));
        pipe->InitBuffer(workBuf, RN_REDUCE * sizeof(float));
        pipe->InitBuffer(scalarBuf, RN_SCALAR_PAD * sizeof(float));
        pipe->InitBuffer(preRsqrtBuf, RN_SCALAR_PAD * sizeof(float));
        pipe->InitBuffer(nrSqBuf, RN_SCALAR_PAD * sizeof(float));
        pipe->InitBuffer(nrProdBuf, RN_SCALAR_PAD * sizeof(float));
        pipe->InitBuffer(nrRefinedBuf, RN_SCALAR_PAD * sizeof(float));
        pipe->InitBuffer(y32Buf, RN_H * sizeof(float));
    }

    __aicore__ inline void Process() {
        // MTE2 -> Vector: the input queues establish the relevant dependency.
        LocalTensor<half> x16 = inX.AllocTensor<half>();
        LocalTensor<half> gamma16 = inGamma.AllocTensor<half>();
        DataCopy(x16, xGm[row * RN_H], RN_H);
        DataCopy(gamma16, gammaGm[0], RN_H);
        inX.EnQue(x16);
        inGamma.EnQue(gamma16);
        x16 = inX.DeQue<half>();
        gamma16 = inGamma.DeQue<half>();

        LocalTensor<float> x32 = x32Buf.Get<float>();
        LocalTensor<float> gamma32 = gamma32Buf.Get<float>();
        LocalTensor<float> square = squareBuf.Get<float>();
        LocalTensor<float> work = workBuf.Get<float>();
        LocalTensor<float> inv = scalarBuf.Get<float>();
        LocalTensor<float> preRsqrt = preRsqrtBuf.Get<float>();
        LocalTensor<float> nrSq = nrSqBuf.Get<float>();
        LocalTensor<float> nrProd = nrProdBuf.Get<float>();
        LocalTensor<float> nrRefined = nrRefinedBuf.Get<float>();
        LocalTensor<float> y32 = y32Buf.Get<float>();
        LocalTensor<half> y16 = outY.AllocTensor<half>();

        // Keep exactly the FP16 rounding point used by the split baseline.
        if constexpr (Fused) {
            LocalTensor<half> r16 = inR.AllocTensor<half>();
            DataCopy(r16, rGm[row * RN_H], RN_H);
            inR.EnQue(r16);
            r16 = inR.DeQue<half>();
            LocalTensor<half> z = sumBuf.Get<half>();
            Add(z, x16, r16, RN_H);
            PipeBarrier<PIPE_V>();
            Cast(x32, z, RoundMode::CAST_NONE, RN_H);
            inR.FreeTensor(r16);
        } else {
            Cast(x32, x16, RoundMode::CAST_NONE, RN_H);
        }
        Cast(gamma32, gamma16, RoundMode::CAST_NONE, RN_H);
        PipeBarrier<PIPE_V>();
        // Pad only the squared-sum input in UB. Never read beyond the GM row.
        if constexpr (RN_REDUCE > RN_H) {
            Duplicate(square[RN_H], 0.0f, static_cast<int32_t>(RN_REDUCE - RN_H));
            PipeBarrier<PIPE_V>();
        }
        Mul(square, x32, x32, RN_H);
        PipeBarrier<PIPE_V>();
        Duplicate(inv, 0.0f, RN_SCALAR_PAD);
        PipeBarrier<PIPE_V>();
        ReduceSum(inv, square, work, static_cast<int32_t>(RN_REDUCE));
        PipeBarrier<PIPE_V>();

        // inv[0] = rsqrt(sum(x^2)/H + eps); other 7 lanes are scratch.
        Muls(inv, inv, (1.0f / RN_H), RN_SCALAR_PAD);
        PipeBarrier<PIPE_V>();
        Adds(inv, inv, RN_EPS, RN_SCALAR_PAD);
        PipeBarrier<PIPE_V>();

        // preserve input a for Newton refinement before Rsqrt overwrites inv.
        Adds(preRsqrt, inv, 0.0f, RN_SCALAR_PAD);
        PipeBarrier<PIPE_V>();
        Rsqrt(inv, inv, static_cast<int32_t>(RN_SCALAR_PAD));
        PipeBarrier<PIPE_V>();

        // Newton refinement of the approximate FP32 Rsqrt output:
        // a = preRsqrt[0] = mean(x^2) + epsilon; r0 = inv[0].
        // r1 = r0 * (1.5 - 0.5 * a * r0 * r0).
        // Operate on 8 lanes (32 B) so each vector instruction has a
        // 32-byte-aligned tensor. Only element 0 is semantically used.
        // Three separate scratch tensors avoid binary-operation aliasing.
        Mul(nrSq, inv, inv, RN_SCALAR_PAD);        // r0^2
        PipeBarrier<PIPE_V>();
        Mul(nrProd, preRsqrt, nrSq, RN_SCALAR_PAD); // a*r0^2
        PipeBarrier<PIPE_V>();
        Muls(nrProd, nrProd, -0.5f, RN_SCALAR_PAD);
        PipeBarrier<PIPE_V>();
        Adds(nrProd, nrProd, 1.5f, RN_SCALAR_PAD);
        PipeBarrier<PIPE_V>();
        Mul(nrRefined, inv, nrProd, RN_SCALAR_PAD); // refined inv
        PipeBarrier<PIPE_V>();

        // GetValue crosses from vector to scalar. Build with --cce-auto-sync.
        float invRms = nrRefined.GetValue(0);

        // y_i = x_i * gamma_i * invRms (FP32 intermediate).
        Mul(y32, x32, gamma32, RN_H);
        PipeBarrier<PIPE_V>();
        Muls(y32, y32, invRms, RN_H);
        PipeBarrier<PIPE_V>();
        Cast(y16, y32, RoundMode::CAST_NONE, RN_H);

        // Vector -> MTE3: queue establishes the relevant dependency.
        outY.EnQue(y16);
        y16 = outY.DeQue<half>();
        DataCopy(yGm[row * RN_H], y16, RN_H);
        outY.FreeTensor(y16);


        inX.FreeTensor(x16);
        inGamma.FreeTensor(gamma16);
    }

private:
    TQue<QuePosition::VECIN, 1> inR;
    TBuf<TPosition::VECCALC> sumBuf;
    GlobalTensor<half> rGm;
    TPipe* pipe;
    uint32_t row;
    TQue<QuePosition::VECIN, 1> inX;
    TQue<QuePosition::VECIN, 1> inGamma;
    TQue<QuePosition::VECOUT, 1> outY;
    TBuf<TPosition::VECCALC> x32Buf;
    TBuf<TPosition::VECCALC> gamma32Buf;
    TBuf<TPosition::VECCALC> squareBuf;
    TBuf<TPosition::VECCALC> workBuf;
    TBuf<TPosition::VECCALC> scalarBuf;
    TBuf<TPosition::VECCALC> preRsqrtBuf;
    TBuf<TPosition::VECCALC> nrSqBuf;
    TBuf<TPosition::VECCALC> nrProdBuf;
    TBuf<TPosition::VECCALC> nrRefinedBuf;
    TBuf<TPosition::VECCALC> y32Buf;
    GlobalTensor<half> xGm;
    GlobalTensor<half> gammaGm;
    GlobalTensor<half> yGm;
};


// Materialized residual for the two-launch baseline.
extern "C" __global__ __aicore__
void residual_add(GM_ADDR x, GM_ADDR r, GM_ADDR z) {
    TPipe pipe;
    TQue<QuePosition::VECIN, 1> inX, inR;
    TQue<QuePosition::VECOUT, 1> out;
    pipe.InitBuffer(inX, 1, RN_H * sizeof(half));
    pipe.InitBuffer(inR, 1, RN_H * sizeof(half));
    pipe.InitBuffer(out, 1, RN_H * sizeof(half));
    GlobalTensor<half> xGm, rGm, zGm;
    xGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x), RN_ROWS * RN_H);
    rGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(r), RN_ROWS * RN_H);
    zGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(z), RN_ROWS * RN_H);
    const uint32_t offset = GetBlockIdx() * RN_H;
    auto a = inX.AllocTensor<half>();
    auto b = inR.AllocTensor<half>();
    DataCopy(a, xGm[offset], RN_H);
    DataCopy(b, rGm[offset], RN_H);
    inX.EnQue(a);
    inR.EnQue(b);
    a = inX.DeQue<half>();
    b = inR.DeQue<half>();
    auto sum = out.AllocTensor<half>();
    Add(sum, a, b, RN_H);
    out.EnQue(sum);
    sum = out.DeQue<half>();
    DataCopy(zGm[offset], sum, RN_H);
    out.FreeTensor(sum);
    inX.FreeTensor(a);
    inR.FreeTensor(b);
}

extern "C" __global__ __aicore__
void norm_only(GM_ADDR z, GM_ADDR gamma, GM_ADDR y) {
    TPipe pipe;
    RowNorm<false> op;
    op.Init(z, z, gamma, y, &pipe);
    op.Process();
}

extern "C" __global__ __aicore__
void add_norm(GM_ADDR x, GM_ADDR r, GM_ADDR gamma, GM_ADDR y) {
    TPipe pipe;
    RowNorm<true> op;
    op.Init(x, r, gamma, y, &pipe);
    op.Process();
}

void launch(bool fused, void* stream, uint8_t* x, uint8_t* r,
            uint8_t* g, uint8_t* z, uint8_t* y) {
    if (fused) {
        add_norm<<<RN_ROWS, nullptr, stream>>>(x, r, g, y);
    } else {
        residual_add<<<RN_ROWS, nullptr, stream>>>(x, r, z);
        norm_only<<<RN_ROWS, nullptr, stream>>>(z, g, y);
    }
}
