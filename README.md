# Edge AI Portfolio

基于 **Atlas 200I DK A2**（4 核 ARM AArch64 CPU + Ascend 310B4 NPU，CANN `8.0.RC2.alpha001`）的两组端侧推理与自定义算子优化实验，以及一个网络采集线程与协议解析离线回归示例。

## 核心项目总览（与最新简历对应）

| 项目入口 | 核心问题与实现方案 | 关键实测结果与代码证据 |
|---|---|---|
| **[Qwen2.5 端侧推理与低比特量化](qwen-mix/advanced/)**<br>（ARM AArch64 · `llama.cpp`） | 1. 定位隐藏维 `896` 与 K-Quant `256` 块长不匹配回退，引入 `imatrix` 校准与非对齐 `IQ4_NL` 回退补丁<br>2. 在 24 层 `FFN-down` 实现离线权重与在线计算图配对 `H32` Hadamard 正交旋转<br>3. 对比 `FlashAttention` 下对称与非对称低比特 KV Cache（`K8V4`）及长提示首 token 开销<br>4. 修正 `Prompt Lookup` 生成边界并校验逐 token ID 等价性与微批归约分歧 | • 168 个解码层张量中 **132 个**变更类型，较同校准 `Q4_K_M` 体积缩小 **7.51%**（[补丁](qwen-mix/imatrix/non256.patch) · [类型回读](qwen-mix/imatrix/tensor-types.csv)）<br>• 免校准 `Q4_0` 样本 PPL **20.66 → 19.96**，同权重文件 ARM 3 线程 `TG32` **18.50 tokens/s**（[旋转工具](qwen-mix/advanced/rotate_gguf.py) · [图补丁](qwen-mix/advanced/ffn-h32.patch) · [帕累托图](qwen-mix/advanced/quantization-tradeoffs.png)）<br>• `K8V4` 将 4096 深度 CPU KV 缓冲从 **51.00 降至 20.72 MiB**，512-token 样本 PPL **20.98**（对称 `K4V4` 为 236.14，[KV 实测](qwen-mix/advanced/kv_long_arm.csv)）<br>• F16 两类提示各 3 轮 48 token 与逐词贪心完全一致，重复模式中位吞吐 **6.94 → 13.70 tokens/s**（[对照表](qwen-mix/advanced/lookup_control.csv)） |
| **[Ascend C 残差归一化融合与 W8A8 推理](ascend-add-rmsnorm/w8a8/)**<br>（Ascend 310B4 · Ascend C） | 1. 单核融合残差 `Add`、`RMSNorm`（FP32 归约 + 牛顿迭代）与逐 token `INT8` 动态量化，采用 `Brcb` 向量广播与向量除法，支持运行时行宽与逻辑分块<br>2. 接入 DaVinci Cube `INT8×INT8→INT32` 矩阵乘（`MatmulImpl`）与 Vector 逐行/逐列 scale 回乘<br>3. 使用 `msprof` 三轮采集设备任务耗时与硬件周期，拆解标量广播、纯向量广播与两槽预取 | • 16 组形状及非均匀分块回归中，`INT8` 输出对 CPU 参考最大相差 **1 LSB**（[融合核](ascend-add-rmsnorm/w8a8/kernel.cpp) · [数值回归](ascend-add-rmsnorm/w8a8/npu_numerical.csv)）<br>• `16×896×128` 实测 **2,048 个 `INT32` 累加值与 CPU 逐项一致**，FP16 回乘全部通过阈值，三阶段摊销中位耗时 **249.97 μs**（[Cube 与反量化核](ascend-add-rmsnorm/w8a8/cube.cpp) · [端到端记录](ascend-add-rmsnorm/w8a8/w8a8_e2e.csv)）<br>• `256×896` 下单缓冲融合快于分离三算子；纯向量版标量占比约从 **58% 降至 51%**，总周期增加约 **11%–15%**（[周期汇总](ascend-add-rmsnorm/w8a8/npu_vector.csv) · [W8A8 采集](ascend-add-rmsnorm/w8a8/w8a8_profile.csv)） |
| **[NetCap 通用离线解析示例](netcap-demo/)**<br>（Linux C++17 · `libpcap`） | 1. 读线程拷贝报文并通过移动语义与有界条件变量队列转交解析线程，结束时排空队列<br>2. 限定外层 IPv4 直接上层协议，消除 ICMP 差错报文引用内层 UDP 头导致的重复计数 | • 覆盖空输入、IPv4 选项、ICMP 引用、分片、截断与非法长度的 **10,000 帧合成报文回归测试**全部通过（[离线回放源码](netcap-demo/replay.cpp) · [回归脚本](netcap-demo/test.py)） |

## 推荐阅读顺序

1. **项目一（Qwen2.5 量化与端侧运行时）**：先读 [qwen-mix/advanced/](qwen-mix/advanced/) 查看配对 `H32` 图补丁、`K8V4` 长上下文实测与 `Prompt Lookup` 等价对照；再看 [qwen-mix/imatrix/](qwen-mix/imatrix/) 的校准与非 256 对齐回退补丁；底层 `Q4_0` 块格式手算核对与固定预算动态规划基线见 [qwen-mix/](qwen-mix/)。
2. **项目二（Ascend C 算子融合与 W8A8 链路）**：先读 [ascend-add-rmsnorm/w8a8/](ascend-add-rmsnorm/w8a8/) 查看纯 Vector 融合核、DaVinci Cube `INT8` 矩阵乘及 `msprof` 硬件周期拆解；单缓冲与双缓冲三算子对比见 [ascend-add-rmsnorm/int8/](ascend-add-rmsnorm/int8/)；最初的双算子融合基线见 [ascend-add-rmsnorm/](ascend-add-rmsnorm/)。
3. **项目三（NetCap 离线回放示例）**：直接阅读 [netcap-demo/replay.cpp](netcap-demo/replay.cpp) 与 [netcap-demo/test.py](netcap-demo/test.py)，只需普通 Linux 环境、`g++` 与 `libpcap` 即可复现。

## 目录结构与演进脉络

```text
edge-ai-portfolio/
├── qwen-mix/                  # 阶段 1：Q4_0 逐字节核对 + 12 MiB 预算动态规划混合精度基线
│   ├── imatrix/               # 阶段 2：imatrix 激活校准 + 非 256 对齐矩阵 IQ4_NL 回退补丁
│   └── advanced/              # 阶段 3：24 层 FFN-down 配对 H32 + 非对称 K8V4 缓存 + Prompt Lookup 等价核验
├── ascend-add-rmsnorm/        # 阶段 1：Ascend C 残差 Add + RMSNorm 双算子融合与 9 次 msprof 基线
│   ├── int8/                  # 阶段 2：Add + RMSNorm + 逐 token INT8 动态量化三算子融合（单缓冲 vs 两槽预取）
│   └── w8a8/                  # 阶段 3：纯 Vector Brcb 动态分块 + DaVinci Cube INT8 矩阵乘 + Vector scale 回乘
└── netcap-demo/               # 通用双线程离线 PCAP 解析与 ICMP 内嵌头部去重回归示例
```

## 测量边界与仓库约定

- **硬件分工与口径**：Qwen2.5 量化与 PPL 在 x86-64 Linux（WikiText-2 固定切分）复核，端侧吞吐与内存在 Atlas 200I DK A2 的 ARM CPU（启用 KleidiAI）实测；昇腾 NPU 部分专门针对自定义 Ascend C 算子与 W8A8 微基准进行数值回归和 `msprof` 设备侧剖析，未夸大为整模 NPU 端到端服务加速。
- **数据与安全边界**：各目录均提供完整源码、补丁、汇总 CSV 与复现脚本；仓库不分发模型权重（`.gguf`）、原始校准语料或真实网络抓包文件。实验扩展代码与文档在 AI 辅助下整理并在真机复核。
