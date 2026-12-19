// Offline planner for the 24 x 7 F16 linear weights of Qwen2.5-0.5B.
#include "ggml.h"
#include "gguf.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iostream>
#include <memory>
#include <numeric>
#include <regex>
#include <stdexcept>
#include <vector>
using namespace std;

constexpr ggml_type types[] = {GGML_TYPE_Q4_0, GGML_TYPE_Q5_0, GGML_TYPE_Q8_0};
struct Matrix {
    string name;
    array<double,3> loss{};
    array<size_t,3> extra{};
    int pick = 0;
};

using File = unique_ptr<gguf_context, decltype(&gguf_free)>;
File metadata(const char * path) {
    File ctx(gguf_init_from_file(path, {true, nullptr}), gguf_free);
    if (!ctx) throw runtime_error("Cannot read GGUF metadata");
    return ctx;
}

// Compare each candidate to the original FP16 values, never requantize.
vector<Matrix> measure(const char * path) {
    auto src = metadata(path);
    ifstream in(path, ios::binary);
    regex pattern(R"(blk[.][0-9]+[.](attn_q|attn_k|attn_v|attn_output|ffn_gate|ffn_up|ffn_down)[.]weight)");
    vector<Matrix> result;
    for (int i=0; i<gguf_get_n_tensors(src.get()); ++i) {
        Matrix a{gguf_get_tensor_name(src.get(),i)};
        if (!regex_match(a.name,pattern)) continue;
        const auto * ne = gguf_get_tensor_ne(src.get(),i);
        if (gguf_get_tensor_type(src.get(),i)!=GGML_TYPE_F16 ||
            (ne[0]!=896 && ne[0]!=4864) || ne[1]<=0 || ne[1]>4864 || ne[2]!=1 || ne[3]!=1)
            throw runtime_error("Unexpected shape or dtype of " + a.name);
        const size_t n=ne[0]*ne[1];
        vector<ggml_fp16_t> half(n);
        in.seekg(gguf_get_data_offset(src.get())+gguf_get_tensor_offset(src.get(),i));
        if (!in.read(reinterpret_cast<char *>(half.data()),n*sizeof(half[0])))
            throw runtime_error("Incomplete tensor");
        vector<float> w(n), deq(n);
        ggml_fp16_to_fp32_row(half.data(),w.data(),n);
        double power=inner_product(w.begin(),w.end(),w.begin(),0.);
        if (!(power>0) || !isfinite(power)) throw runtime_error("Invalid source weights");
        for (int j=0; j<3; ++j) {
            auto t=types[j];
            size_t bytes=ggml_row_size(t,ne[0])*ne[1];
            a.extra[j]=bytes-ggml_row_size(types[0],ne[0])*ne[1];
            vector<uint8_t> buf(bytes);
            auto * trait=ggml_get_type_traits(t);
            trait->from_float_ref(w.data(),buf.data(),n);
            trait->to_float(buf.data(),deq.data(),n);
            double sse=0;
            for (size_t k=0;k<n;++k) {
                double d=double(deq[k])-w[k];
                sse+=d*d;
            }
            a.loss[j]=sse/power;
        }
        result.push_back(a);
    }
    if (result.size()!=168) throw runtime_error("Expected 168 decoder matrices");
    return result;
}

// dp[b] = minimum total relative squared error with AT MOST b cost units.
// The gcd keeps all costs exact. Starting a new row prevents picking twice.
void solve(vector<Matrix>& a,size_t budget) {
    size_t unit=0;
    for (auto& m:a) for (auto c:m.extra) unit=gcd(unit,c);
    const size_t B=budget/unit;
    vector<double> dp(B+1,0),next(B+1);
    vector<vector<uint8_t>> trace(a.size(), vector<uint8_t>(B+1));
    for (size_t i=0;i<a.size();++i) {
        for (size_t b=0;b<=B;++b) {
            next[b]=dp[b]+a[i].loss[0];
            for (int j=1;j<=2;++j) {
                auto cost=a[i].extra[j]/unit;
                if (cost<=b && dp[b-cost]+a[i].loss[j]<next[b]) {
                    next[b]=dp[b-cost]+a[i].loss[j];
                    trace[i][b]=j;
                }
            }
        }
        swap(dp,next);
    }
    size_t b=B;
    for (size_t i=a.size();i-->0;) {
        a[i].pick=trace[i][b];
        b-=a[i].extra[a[i].pick]/unit;
    }
}

int main(int argc,char **argv) try {
    if (argc!=4 && argc!=5)
        throw runtime_error("usage: plan f16.gguf extra_MiB output_prefix [check.gguf]");
    int mib=stoi(argv[2]);
    if (mib<0 || mib>512) throw runtime_error("Budget must be 0..512 MiB");
    ggml_free(ggml_init({1024*1024,nullptr,true}));
    auto a=measure(argv[1]);
    solve(a,size_t(mib)<<20);
    ofstream spec(string(argv[3])+".txt"), report(string(argv[3])+".csv");
    if (!spec || !report) throw runtime_error("Cannot create reports");
    report << "tensor,q4_rel_sse,q5_rel_sse,q8_rel_sse,selected,extra_bytes\n";
    double base=0, chosen=0;
    size_t used=0;
    int counts[3]={};
    File check(nullptr,gguf_free);
    if (argc==5) check=metadata(argv[4]);
    for (const auto & m:a) {
        auto t=types[m.pick];
        if (check) {
            auto id=gguf_find_tensor(check.get(),m.name.c_str());
            if (id<0 || gguf_get_tensor_type(check.get(),id)!=t)
                throw runtime_error("Wrong output type for "+m.name);
        }
        spec<<"^"<<regex_replace(m.name,regex("[.]"),"[.]")<<"$="<<ggml_type_name(t)<<"\n";
        report<<m.name;
        for (auto v:m.loss) report<<","<<v;
        report<<","<<ggml_type_name(t)<<","<<m.extra[m.pick]<<"\n";
        counts[m.pick]++;
        base+=m.loss[0]; chosen+=m.loss[m.pick]; used+=m.extra[m.pick];
    }
    cout<<"Q4_0/Q5_0/Q8_0="<<counts[0]<<"/"<<counts[1]<<"/"<<counts[2]
        <<" extra_bytes="<<used<<" mean_rel_sse="<<base/a.size()<<" -> "<<chosen/a.size()
        <<" checked_types="<<(check?a.size():0)<<"\n";
} catch(const exception &e) {
    cerr<<e.what()<<"\n";
    return 1;
}

