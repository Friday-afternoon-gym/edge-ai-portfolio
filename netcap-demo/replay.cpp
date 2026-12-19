// Offline Ethernet replay. Capture storage is borrowed from libpcap, so the
// producer must copy a record before advancing the reader. No live interface.
#include <pcap/pcap.h>
#include <cstdint>
#include <condition_variable>
#include <deque>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <tuple>
#include <vector>
using Frame = std::vector<uint8_t>;

class Inbox {
    static constexpr size_t capacity = 64;
    std::deque<Frame> pending;
    std::mutex mu;
    std::condition_variable readable, writable;
    bool closed = false;
public:
    void push(Frame frame) {
        std::unique_lock<std::mutex> lock(mu);
        writable.wait(lock, [this]{return pending.size()<capacity;});
        pending.push_back(std::move(frame));
        readable.notify_one();
    }
    std::optional<Frame> pop() {
        std::unique_lock<std::mutex> lock(mu);
        readable.wait(lock,[this]{return !pending.empty() || closed;});
        if (pending.empty()) return std::nullopt;
        Frame result=std::move(pending.front());
        pending.pop_front();
        writable.notify_one();
        return result;
    }
    // Only the producer calls close, after its last push. Drain before exit.
    void close() {
        std::lock_guard<std::mutex> lock(mu);
        closed=true;
        readable.notify_one();
    }
};

static unsigned be16(const uint8_t *p) { return p[0]*256u + p[1]; }
static uint32_t be32(const uint8_t *p) { return (be16(p)<<16) | be16(p+2); }
using Flow = std::tuple<uint32_t,unsigned,uint32_t,unsigned>;

static std::optional<Flow> decode(const Frame& f) {
    if (f.size()<34 || be16(f.data()+12)!=0x0800) return {};
    auto ip=f.data()+14;
    const auto h=(ip[0]&15u)*4, len=be16(ip+2);
    if (ip[0]>>4!=4 || h<20 || len<h+8 || len>f.size()-14) return {};
    // Inspect only the outer IPv4 header. An ICMP error may quote a UDP header.
    if (ip[9]!=17 || (be16(ip+6)&0x3fff)) return {};
    auto udp=ip+h;
    if (be16(udp+4)<8 || be16(udp+4)!=len-h) return {};
    return Flow{be32(ip+12),be16(udp),be32(ip+16),be16(udp+2)};
}

int main(int argc,char **argv) {
    if (argc!=2) {std::cerr<<"usage: replay input.pcap\n"; return 2;}
    char error[PCAP_ERRBUF_SIZE]={};
    std::unique_ptr<pcap_t,decltype(&pcap_close)> file(pcap_open_offline(argv[1],error),pcap_close);
    if (!file) {std::cerr<<error<<"\n";return 2;}
    if (pcap_datalink(file.get())!=DLT_EN10MB) {std::cerr<<"Requires Ethernet\n";return 2;}
    Inbox queue;
    std::map<Flow,uint64_t> flows;
    uint64_t accepted=0, total=0;
    std::thread worker([&] {
        while (auto frame=queue.pop()) {
            if (auto key=decode(*frame)) {
                ++flows[*key];
                ++accepted;
            }
        }
    });
    pcap_pkthdr *header=nullptr;
    const u_char *data=nullptr;
    int rc;
    while ((rc=pcap_next_ex(file.get(),&header,&data))>=0) {
        if (!rc) continue;
        ++total;
        if (header->caplen>=34 && header->caplen<=65549)
            queue.push(Frame(data,data+header->caplen));
    }
    queue.close();
    worker.join();
    if (rc==PCAP_ERROR) {std::cerr<<pcap_geterr(file.get())<<"\n"; return 1;}
    std::cout<<"frames="<<total<<" udp="<<accepted<<" ignored="<<total-accepted
             <<" flows="<<flows.size()<<"\n";
    // Output only aggregate counts. Do not dump addresses or payloads.
    for (const auto &entry:flows) std::cout<<"packets="<<entry.second<<"\n";
}
