#include "acl/acl.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#define CHECK(call) do { int e=(call); if (e!=ACL_SUCCESS) { \
    std::fprintf(stderr, "%s failed: %d\n", #call, e); std::exit(2); } } while (0)
using Half = aclFloat16;
constexpr int H=HIDDEN, N=8*H;
constexpr size_t bytes=N*sizeof(Half);
void launch(bool,void*,uint8_t*,uint8_t*,uint8_t*,uint8_t*,uint8_t*);

static uint8_t *allocate(size_t n) {
    void *p=nullptr;
    CHECK(aclrtMalloc(&p,n,ACL_MEM_MALLOC_HUGE_FIRST));
    return static_cast<uint8_t*>(p);
}

static void upload(uint8_t* device,const Half* data,size_t n=bytes) {
    CHECK(aclrtMemcpy(device,n,data,n,ACL_MEMCPY_HOST_TO_DEVICE));
}

static float fp(float v) { return aclFloat16ToFloat(aclFloatToFloat16(v)); }

// Independent host reference. Round the residual once to binary16, then
// accumulate in double precision. Compare to the ideal unrounded output.
static std::vector<double> reference(Half *x,Half *r,Half *g) {
    std::vector<double> y(N);
    for (int i=0;i<N;i+=H) {
        double power=0;
        for (int j=i;j<i+H;++j) {
            y[j]=fp(aclFloat16ToFloat(x[j])+aclFloat16ToFloat(r[j]));
            power+=y[j]*y[j];
        }
        double inv=1/std::sqrt(power/H+1.e-6);
        for (int j=i;j<i+H;++j) y[j]*=inv*aclFloat16ToFloat(g[j-i]);
    }
    return y;
}

int main() {
    CHECK(aclInit(nullptr));
    CHECK(aclrtSetDevice(0));
    aclrtStream stream=nullptr;
    CHECK(aclrtCreateStream(&stream));
    uint8_t *a=allocate(bytes),*b=allocate(bytes),*g=allocate(H*2);
    uint8_t *tmp=allocate(bytes),*out=allocate(bytes);
    void *buf=nullptr;
    CHECK(aclrtMallocHost(&buf,5*bytes));
    Half *x=static_cast<Half*>(buf),*r=x+N,*gamma=r+N,*split=gamma+N,*fused=split+N;
    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> dist(-1,1);
    double worst=0;
    int mismatch=0, errors=0;
    const int cases=12;
    for (int c=0;c<cases;++c) {
        for (int j=0;j<H;++j) gamma[j]=aclFloatToFloat16(1+dist(rng)*0.5f);
        for (int i=0;i<N;++i) {
            float t=dist(rng), s=dist(rng);
            if (c==0) t=s=0;
            if (c==1) s=-t;
            if (c==2) { t=t>=0?0.001f:-0.001f; s=0; }
            if (c==3) { t*=200; s*=200; }
            x[i]=aclFloatToFloat16(t);
            r[i]=aclFloatToFloat16(s);
        }
        auto ref=reference(x,r,gamma);
        upload(a,x); upload(b,r); upload(g,gamma,H*2);
        for (int mode=0;mode<2;++mode) {
            // Poison the output before each launch to detect missing stores.
            CHECK(aclrtMemset(out,bytes,0xff,bytes));
            launch(mode,stream,a,b,g,tmp,out);
            CHECK(aclrtSynchronizeStream(stream));
            CHECK(aclrtMemcpy(mode?fused:split,bytes,out,bytes,ACL_MEMCPY_DEVICE_TO_HOST));
        }
        for (int i=0;i<N;++i) {
            mismatch+=split[i]!=fused[i];
            double got=aclFloat16ToFloat(fused[i]);
            double err=std::abs(got-ref[i]);
            if (!std::isfinite(got) || err>0.001+0.001*std::abs(ref[i])) {
                if (errors<3) std::printf("case=%d i=%d got=%g ref=%g\n",c,i,got,ref[i]);
                ++errors;
            }
            worst=std::max(worst,err);
        }
    }
    std::printf("H=%d n=%d mismatch=%d errors=%d max_abs=%.9f\n",H,cases*N,mismatch,errors,worst);
    if (!errors && !mismatch) {
        // One stream sync per batch. Measures host-observed amortized time,
        // excluding initialization, data copies, allocation and warmup.
        constexpr int reps=50, rounds=40;
        std::vector<double> samples[2];
        for (int round=-4;round<rounds;++round) {
            for (int j=0;j<2;++j) {
                const int mode=(round%2==0)?j:1-j;
                const auto t0=std::chrono::steady_clock::now();
                for (int i=0;i<reps;++i) launch(mode,stream,a,b,g,tmp,out);
                CHECK(aclrtSynchronizeStream(stream));
                const auto t1=std::chrono::steady_clock::now();
                const double us=std::chrono::duration<double,std::micro>(t1-t0).count()/reps;
                if (round>=0) samples[mode].push_back(us);
            }
        }
        std::printf("round,split_us,fused_us\n");
        for (int i=0;i<rounds;++i) std::printf("%d,%.5f,%.5f\n",i,samples[0][i],samples[1][i]);
        for (int m=0;m<2;++m) {
            auto &v=samples[m];
            std::sort(v.begin(),v.end());
            std::printf("%s median_us=%.5f p95_us=%.5f\n",m?"fused":"split",(v[19]+v[20])/2,v[37]);
        }
    }
    CHECK(aclrtFreeHost(buf));
    for (auto p:{out,tmp,g,b,a}) CHECK(aclrtFree(p));
    CHECK(aclrtDestroyStream(stream));
    CHECK(aclrtResetDevice(0));
    CHECK(aclFinalize());
    return errors||mismatch;
}
