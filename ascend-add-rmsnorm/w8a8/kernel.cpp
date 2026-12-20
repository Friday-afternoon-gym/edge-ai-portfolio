#include "kernel_operator.h"
using namespace AscendC;
constexpr int LANES = 8;

enum RunKind { ADD_ONLY, NORM_ONLY, QUANT_ONLY, FUSED_PATH };
template<RunKind mode,int InputDepth=1,bool VectorBroadcast=false>
class Kernel {
    static constexpr bool add = mode == ADD_ONLY || mode == FUSED_PATH;
    static constexpr bool norm = mode == NORM_ONLY || mode == FUSED_PATH;
    static constexpr bool quant = mode == QUANT_ONLY || mode == FUSED_PATH;
    static constexpr bool fpout = mode == ADD_ONLY || mode == NORM_ONLY || mode == FUSED_PATH;
    TPipe* pipe;
    uint32_t H, first, last;
    GlobalTensor<half> x, r, gamma, fp;
    GlobalTensor<int8_t> q;
    GlobalTensor<float> scale;
    TQue<QuePosition::VECIN,InputDepth> aIn, bIn;
    TQue<QuePosition::VECOUT,1> fpOut, qOut, scaleOut;
    TBuf<TPosition::VECCALC> x32, tmp32, w32, gamma32;
    TBuf<TPosition::VECCALC> invB, baseB, stepB, prodB, resultB, roundedB, intsB;

    TBuf<TPosition::VECCALC> broadcastB, reciprocalB, c127B;

    __aicore__ inline void mulBroadcast(LocalTensor<float> y, LocalTensor<float> replicated) {
        // The first eight float32 lanes hold one replicated scalar. Reuse
        // this 32-byte block for each source-1 block and vector repeat.
        BinaryRepeatParams stride;
        stride.src1BlkStride=0;
        stride.src1RepStride=0;
        Mul(y,y,replicated,64,H/64,stride);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void normalize(LocalTensor<float> y, LocalTensor<float> in) {
        auto squared = tmp32.Get<float>();
        auto inv = invB.Get<float>();
        auto base = baseB.Get<float>();
        auto step = stepB.Get<float>();
        auto prod = prodB.Get<float>();
        auto refined = resultB.Get<float>();
        Mul(squared,in,in,H);
        PipeBarrier<PIPE_V>();
        Duplicate(inv,0.0f,LANES);
        PipeBarrier<PIPE_V>();
        ReduceSum(inv,squared,w32.Get<float>(),H);
        PipeBarrier<PIPE_V>();
        Muls(inv,inv,1.0f/H,LANES);
        PipeBarrier<PIPE_V>();
        Adds(base,inv,1e-6f,LANES);
        PipeBarrier<PIPE_V>();
        Rsqrt(inv,base,LANES);
        PipeBarrier<PIPE_V>();
        Mul(step,inv,inv,LANES);
        PipeBarrier<PIPE_V>();
        Mul(prod,base,step,LANES);
        PipeBarrier<PIPE_V>();
        Muls(prod,prod,-0.5f,LANES);
        PipeBarrier<PIPE_V>();
        Adds(prod,prod,1.5f,LANES);
        PipeBarrier<PIPE_V>();
        Mul(refined,inv,prod,LANES);
        PipeBarrier<PIPE_V>();
        Mul(y,in,gamma32.Get<float>(),H);
        PipeBarrier<PIPE_V>();
        if constexpr(VectorBroadcast) {
            auto replicated=broadcastB.Get<float>();
            Brcb(replicated,refined,1,BrcbRepeatParams(1,8));
            PipeBarrier<PIPE_V>();
            mulBroadcast(y,replicated);
        } else {
            Muls(y,y,refined.GetValue(0),H);
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void quantize(LocalTensor<float> y, uint32_t row) {
        auto maximum = invB.Get<float>();
        auto magnitudes = tmp32.Get<float>();
        // The quantization scale uses the maximum across all hidden channels.
        Abs(magnitudes,y,H);
        PipeBarrier<PIPE_V>();
        Duplicate(maximum,0.0f,LANES);
        PipeBarrier<PIPE_V>();
        ReduceMax(maximum,magnitudes,w32.Get<float>(),H,false);
        PipeBarrier<PIPE_V>();
        Maxs(maximum,maximum,1e-12f,LANES);
        PipeBarrier<PIPE_V>();
        auto scaleLocal = scaleOut.AllocTensor<float>();
        if constexpr(VectorBroadcast) {
            auto replicated=broadcastB.Get<float>();
            auto reciprocal=reciprocalB.Get<float>();
            Brcb(replicated,maximum,1,BrcbRepeatParams(1,8));
            PipeBarrier<PIPE_V>();
            Muls(scaleLocal,replicated,1.0f/127.0f,LANES);
            PipeBarrier<PIPE_V>();
            Div(reciprocal,c127B.Get<float>(),replicated,LANES);
            PipeBarrier<PIPE_V>();
            mulBroadcast(y,reciprocal);
        } else {
            const float maxVal=maximum.GetValue(0);
            Duplicate(scaleLocal,maxVal*(1.0f/127.0f),LANES);
            Muls(y,y,127.0f/maxVal,H);
            PipeBarrier<PIPE_V>();
        }
        scaleOut.EnQue(scaleLocal);
        scaleLocal=scaleOut.DeQue<float>();
        DataCopy(scale[row*LANES],scaleLocal,LANES);
        scaleOut.FreeTensor(scaleLocal);

        Mins(y,y,127.0f,H);
        PipeBarrier<PIPE_V>();
        Maxs(y,y,-127.0f,H);
        PipeBarrier<PIPE_V>();
        auto ints=intsB.Get<int16_t>();
        auto halfTmp=roundedB.Get<half>();
        auto qLocal=qOut.AllocTensor<int8_t>();
        Cast(ints,y,RoundMode::CAST_RINT,H);
        PipeBarrier<PIPE_V>();
        Cast(halfTmp,ints,RoundMode::CAST_NONE,H);
        PipeBarrier<PIPE_V>();
        Cast(qLocal,halfTmp,RoundMode::CAST_RINT,H);
        qOut.EnQue(qLocal);
        qLocal=qOut.DeQue<int8_t>();
        DataCopy(q[row*H],qLocal,H);
        qOut.FreeTensor(qLocal);
    }

public:
    __aicore__ inline Kernel() {}
    __aicore__ inline void Init(TPipe* p, GM_ADDR ax, GM_ADDR ar, GM_ADDR g,
                              GM_ADDR af, GM_ADDR aq, GM_ADDR as, uint64_t shape) {
        pipe = p;
        uint32_t rows = static_cast<uint32_t>(shape);
        H = (shape >> 32) & 0xffff;
        const uint32_t blocks = shape >> 48;
        const uint32_t IN = H * sizeof(half);
        const uint32_t FLOAT_ROW = H * sizeof(float);
        first = (GetBlockIdx()*rows)/blocks;
        last = ((GetBlockIdx()+1)*rows)/blocks;
        x.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(ax),rows*H);
        pipe->InitBuffer(aIn,InputDepth,IN);
        if constexpr(VectorBroadcast) {
            pipe->InitBuffer(broadcastB,64*sizeof(float));
            pipe->InitBuffer(reciprocalB,LANES*sizeof(float));
            pipe->InitBuffer(c127B,LANES*sizeof(float));
            Duplicate(c127B.Get<float>(),127.0f,LANES);
            PipeBarrier<PIPE_V>();
        }
        if constexpr(add) {
            r.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(ar),rows*H);
            pipe->InitBuffer(bIn,InputDepth,IN);
        }
        if constexpr(fpout) {
            fp.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(af),rows*H);
            pipe->InitBuffer(fpOut,1,IN);
        }
        if constexpr(norm || quant) {
            pipe->InitBuffer(x32,FLOAT_ROW);
            pipe->InitBuffer(tmp32,FLOAT_ROW);
            pipe->InitBuffer(w32,FLOAT_ROW);
            pipe->InitBuffer(invB,32);
        }
        if constexpr(norm) {
            gamma.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(g),H);
            pipe->InitBuffer(gamma32,FLOAT_ROW);
            pipe->InitBuffer(baseB,32);
            pipe->InitBuffer(stepB,32);
            pipe->InitBuffer(prodB,32);
            pipe->InitBuffer(resultB,32);
            auto gamma16=aIn.template AllocTensor<half>();
            DataCopy(gamma16,gamma[0],H);
            aIn.EnQue(gamma16);
            gamma16=aIn.template DeQue<half>();
            Cast(gamma32.Get<float>(),gamma16,RoundMode::CAST_NONE,H);
            PipeBarrier<PIPE_V>();
            aIn.FreeTensor(gamma16);
        }
        if constexpr(quant) {
            q.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(aq),rows*H);
            scale.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(as),rows*LANES);
            pipe->InitBuffer(qOut,1,H*sizeof(int8_t));
            pipe->InitBuffer(scaleOut,1,32);
            pipe->InitBuffer(roundedB,IN);
            pipe->InitBuffer(intsB,IN);
        }
    }
    __aicore__ inline void Prefetch(uint32_t row) {
        auto a=aIn.template AllocTensor<half>();
        DataCopy(a,x[row*H],H);
        aIn.EnQue(a);
        if constexpr(add) {
            auto b=bIn.template AllocTensor<half>();
            DataCopy(b,r[row*H],H);
            bIn.EnQue(b);
        }
    }
    __aicore__ inline void Process() {
        if constexpr(InputDepth==2) {
            if (first<last) Prefetch(first);
        }
        for (uint32_t row=first;row<last;++row) {
            if constexpr(InputDepth==1) Prefetch(row);
            else if (row+1<last) Prefetch(row+1);
            auto a=aIn.template DeQue<half>();
            LocalTensor<half> fo;
            if constexpr(fpout) fo=fpOut.AllocTensor<half>();
            if constexpr(add) {
                auto b=bIn.template DeQue<half>();
                Add(fo,a,b,H);
                PipeBarrier<PIPE_V>();
                bIn.FreeTensor(b);
            }
            if constexpr(norm || quant) {
                auto vec=x32.Get<float>();
                if constexpr(add) Cast(vec,fo,RoundMode::CAST_NONE,H);
                else Cast(vec,a,RoundMode::CAST_NONE,H);
                PipeBarrier<PIPE_V>();
                if constexpr(norm) normalize(vec,vec);
                if constexpr(mode == NORM_ONLY) {
                    Cast(fo,vec,RoundMode::CAST_NONE,H);
                    PipeBarrier<PIPE_V>();
                }
                if constexpr(quant) {
                    if constexpr(norm) {
                        auto y16=roundedB.Get<half>();
                        Cast(y16,vec,RoundMode::CAST_NONE,H);
                        PipeBarrier<PIPE_V>();
                        Cast(vec,y16,RoundMode::CAST_NONE,H);
                        PipeBarrier<PIPE_V>();
                    }
                    quantize(vec,row);
                }
            }
            if constexpr(fpout) {
                fpOut.EnQue(fo);
                fo=fpOut.DeQue<half>();
                DataCopy(fp[row*H],fo,H);
                fpOut.FreeTensor(fo);
            }
            aIn.FreeTensor(a);
        }
    }
};

#define ENTRY(name, mode, depth, vec) \
extern "C" __global__ __aicore__ void name( \
    GM_ADDR x,GM_ADDR r,GM_ADDR g,GM_ADDR f,GM_ADDR q,GM_ADDR s,uint64_t shape) { \
    TPipe pipe; Kernel<mode,depth,vec> op; op.Init(&pipe,x,r,g,f,q,s,shape); op.Process(); \
}
ENTRY(rn_add, ADD_ONLY, 1, false)
ENTRY(rn_norm, NORM_ONLY, 1, false)
ENTRY(rn_quant, QUANT_ONLY, 1, false)
ENTRY(rn_fused, FUSED_PATH, 1, false)
ENTRY(rn_fused_db, FUSED_PATH, 2, false)
ENTRY(rn_fused_vec, FUSED_PATH, 1, true)
ENTRY(rn_fused_vec_db, FUSED_PATH, 2, true)

void dispatch(int variant,void* stream,uint32_t rows,uint32_t blocks,uint32_t hidden,
              uint8_t *x,uint8_t *r,uint8_t *g,uint8_t *res,
              uint8_t *y,uint8_t *q,uint8_t *s) {
    uint64_t shape=(uint64_t(blocks)<<48)|(uint64_t(hidden)<<32)|rows;
    if (variant==4) {
        rn_fused_vec_db<<<blocks,nullptr,stream>>>(x,r,g,res,q,s,shape);
    } else if (variant==3) {
        rn_fused_vec<<<blocks,nullptr,stream>>>(x,r,g,res,q,s,shape);
    } else if (variant==2) {
        rn_fused_db<<<blocks,nullptr,stream>>>(x,r,g,res,q,s,shape);
    } else if (variant==1) {
        rn_fused<<<blocks,nullptr,stream>>>(x,r,g,res,q,s,shape);
    } else {
        rn_add<<<blocks,nullptr,stream>>>(x,r,g,res,q,s,shape);
        rn_norm<<<blocks,nullptr,stream>>>(res,r,g,y,q,s,shape);
        rn_quant<<<blocks,nullptr,stream>>>(y,r,g,res,q,s,shape);
    }
}
