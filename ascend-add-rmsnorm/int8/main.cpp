#include "acl/acl.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CHECK(call) do { int rc=(call); if (rc!=ACL_SUCCESS) { \
    std::fprintf(stderr,"%s: %d\n",#call,rc); std::exit(2); } } while(0)
constexpr int H=WIDTH, SCALE_LANES=8;
using Half=aclFloat16;
void dispatch(int,void*,uint32_t,uint32_t,uint8_t*,uint8_t*,uint8_t*,uint8_t*,uint8_t*,uint8_t*,uint8_t*);
static uint8_t* dev(size_t n) {
    void* b=nullptr; CHECK(aclrtMalloc(&b,n,ACL_MEM_MALLOC_HUGE_FIRST));
    return static_cast<uint8_t*>(b);
}
static Half fp16(float x) { return aclFloatToFloat16(x); }
static float fp32(Half x) { return aclFloat16ToFloat(x); }

static bool run(aclrtStream stream,int rows,int profile) {
    const int n=rows*H;
    const size_t hbytes=n*sizeof(Half), sbytes=rows*SCALE_LANES*sizeof(float);
    auto x=dev(hbytes),r=dev(hbytes),g=dev(H*2),res=dev(hbytes);
    auto y=dev(hbytes),q=dev(n),s=dev(sbytes);
    std::vector<Half> hx(n),hr(n),hg(H),ref(n),written(n);
    std::vector<int8_t> quant[3]={std::vector<int8_t>(n),std::vector<int8_t>(n),std::vector<int8_t>(n)};
    std::vector<float> scales[3]={std::vector<float>(rows*SCALE_LANES),std::vector<float>(rows*SCALE_LANES),std::vector<float>(rows*SCALE_LANES)};
    std::vector<float> refNorm(n),refScale(rows);
    std::mt19937 rng(20261220+rows+H);
    std::uniform_real_distribution<float> dist(-1.5f,1.5f);
    for (auto& a:hg) a=fp16(1+dist(rng)/3);
    for (int row=0;row<rows;++row) {
        double power=0;
        for (int j=0;j<H;++j) {
            float a=dist(rng),b=dist(rng);
            if(row==0) a=b=0;
            if(row==1) b=-a;
            if(row==2) {a*=0.001f; b=0;}
            if(row==3) {a*=120; b*=80;}
            int i=row*H+j;
            hx[i]=fp16(a); hr[i]=fp16(b);
            ref[i]=fp16(fp32(hx[i])+fp32(hr[i]));
            double v=fp32(ref[i]);
            power+=v*v;
        }
        double inv=1/std::sqrt(power/H+1e-6);
        float peak=1e-12f;
        for(int j=0;j<H;++j) {
            int i=row*H+j;
            refNorm[i]=fp32(fp16(double(fp32(ref[i]))*fp32(hg[j])*inv));
            peak=std::max(peak,std::abs(refNorm[i]));
        }
        refScale[row]=peak/127;
    }
    CHECK(aclrtMemcpy(x,hbytes,hx.data(),hbytes,ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK(aclrtMemcpy(r,hbytes,hr.data(),hbytes,ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK(aclrtMemcpy(g,H*2,hg.data(),H*2,ACL_MEMCPY_HOST_TO_DEVICE));
    uint32_t blocks=std::min(rows,8);
    bool ok=true;
    if (profile>=0) {
        for(int i=0;i<220;++i) dispatch(profile,stream,rows,blocks,x,r,g,res,y,q,s);
        CHECK(aclrtSynchronizeStream(stream));
    } else {
        int residualMismatch=0,finiteErrors=0,maxLsb=0,maxBetween=0;
        double maxScaleRel=0,err2[3]={},energy=0,dp=0,qenergy=0;
        for(int mode=0;mode<3;++mode) {
            CHECK(aclrtMemset(res,hbytes,0xff,hbytes));
            CHECK(aclrtMemset(q,n,128,n));
            CHECK(aclrtMemset(s,sbytes,0xff,sbytes));
            dispatch(mode,stream,rows,blocks,x,r,g,res,y,q,s);
            CHECK(aclrtSynchronizeStream(stream));
            CHECK(aclrtMemcpy(written.data(),hbytes,res,hbytes,ACL_MEMCPY_DEVICE_TO_HOST));
            for(int i=0;i<n;++i) residualMismatch+=(ref[i]!=written[i]);
            CHECK(aclrtMemcpy(quant[mode].data(),n,q,n,ACL_MEMCPY_DEVICE_TO_HOST));
            CHECK(aclrtMemcpy(scales[mode].data(),sbytes,s,sbytes,ACL_MEMCPY_DEVICE_TO_HOST));
            for(int row=0;row<rows;++row) {
                float scale=scales[mode][row*SCALE_LANES];
                if(!std::isfinite(scale) || scale<=0) {++finiteErrors; continue;}
                maxScaleRel=std::max(maxScaleRel,double(std::abs(scale-refScale[row])/refScale[row]));
                for(int j=0;j<H;++j) {
                    int i=row*H+j;
                    const int refQ=int(std::lrint(refNorm[i]/refScale[row]));
                    if(quant[mode][i]==-128) ++finiteErrors;
                    maxLsb=std::max(maxLsb,std::abs(quant[mode][i]-refQ));
                    double dx=quant[mode][i]*scale, e=dx-refNorm[i];
                    err2[mode]+=e*e;
                    if(mode) {
                        if (mode==2) {
                            energy+=double(refNorm[i])*refNorm[i];
                            qenergy+=dx*dx;
                            dp+=dx*refNorm[i];
                        }
                        maxBetween=std::max(maxBetween,std::abs(quant[0][i]-quant[1][i]));
                    }
                }
            }
        }
        double cosine=energy>0&&qenergy>0?dp/std::sqrt(energy*qenergy):1;
        ok=(residualMismatch==0 && finiteErrors==0 && maxLsb<=1 && maxBetween<=1
            && maxScaleRel<=0.002 && cosine>=0.9999);
        std::printf("verify M=%d H=%d pass=%d residual_diff=%d missing=%d max_lsb_ref=%d max_lsb_between=%d scale_rel=%.7g mse_split=%g mse_fused=%g mse_double=%g cosine=%.9f\n",
            rows,H,ok,residualMismatch,finiteErrors,maxLsb,maxBetween,maxScaleRel,err2[0]/n,err2[1]/n,err2[2]/n,cosine);
        if(ok && rows>=8) {
            std::vector<double> samples[3];
            for(int i=-4;i<24;++i) {
                for(int j=0;j<3;++j) {
                    int mode=(i%2==0)?j:2-j;
                    auto start=std::chrono::steady_clock::now();
                    for(int k=0;k<30;++k) dispatch(mode,stream,rows,blocks,x,r,g,res,y,q,s);
                    CHECK(aclrtSynchronizeStream(stream));
                    auto end=std::chrono::steady_clock::now();
                    if(i>=0) samples[mode].push_back(std::chrono::duration<double,std::micro>(end-start).count()/30);
                }
            }
            for(int mode=0;mode<3;++mode) {
                auto& v=samples[mode];
                std::sort(v.begin(),v.end());
                std::printf("host M=%d H=%d path=%s median_us=%.5f p95_us=%.5f\n",
                    rows,H,mode==0?"split":mode==1?"fused":"double",(v[11]+v[12])/2,v[22]);
            }
        }
    }
    for(auto p:{s,q,y,res,g,r,x}) CHECK(aclrtFree(p));
    return ok;
}

int main(int argc,char **argv) {
    int mode=-1;
    if(argc==2 && std::strcmp(argv[1],"split")==0) mode=0;
    else if(argc==2 && std::strcmp(argv[1],"fused")==0) mode=1;
    else if(argc==2 && std::strcmp(argv[1],"double")==0) mode=2;
    else if(argc!=1) return 2;
    CHECK(aclInit(nullptr)); CHECK(aclrtSetDevice(0));
    aclrtStream stream=nullptr; CHECK(aclrtCreateStream(&stream));
    bool ok=true;
    if(mode<0) for(int rows:{1,8,67,256}) ok=run(stream,rows,-1)&&ok;
    else ok=run(stream,256,mode);
    CHECK(aclrtDestroyStream(stream)); CHECK(aclrtResetDevice(0)); CHECK(aclFinalize());
    return ok?0:1;
}
