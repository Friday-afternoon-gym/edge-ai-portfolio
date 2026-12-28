# Edge LLM Runtime & Ascend NPU Operator Portfolio

面向 **端侧大模型推理引擎与异构算子加速（Edge LLM / AI Infra）** 的工程实践仓库，全部源码与性能数据均在 **Huawei Atlas 200I DK A2**（4 核 ARMv8 AArch64 CPU + `Ascend 310B4` NPU，CANN `8.0.RC2.alpha001`）真机环境完成端到端构建与回归核验。

---

## 核心工程项目总览（与简历一一对应）

| 项目入口 | 核心架构与系统实现 | 真机实测核心指标与代码证据 |
|---|---|---|
| **[1. Qwen2.5 端侧 C++ 推理运行时与低比特量化](qwen-mix/advanced/)**<br>（C++17 · `llama.cpp` / `libllama` · ARM NEON · KleidiAI） | • **`EdgeLLMRuntime` C++ 服务运行时**：封装共享前缀 `Prefix KV` 槽位驻留、`llama_memory_seq_rm` 增量后缀回收与 BPE 分词拼接边界校验<br>• **自适应门控投机解码**：滚动 `2–4` gram 哈希索引 + EMA 接受率门控与连续未命中冷却退避，微批并行贪心校验并回滚未接受 KV<br>• **ARM NEON 配对 `H32` 正交旋转**：24 层 `FFN-down` 离线权重旋转 + `<arm_neon.h>` 寄存器内 5 级蝶形在线核与单步免屏障调度，兼容 KleidiAI `SDOT`<br>• **长上下文非对称 `K8V4` 与非对齐 `imatrix` 量化**：独立调控 K/V 位宽抑制 Key 离群崩塌；定制隐藏维 `896` 非 `256` 对齐张量回退分发策略 | • `419`-token 共享前缀下 **TTFT 中位数从 `6.60 s` 降至 `511 ms`（提速 `12.9×` / `-92.3%`）**，`5/5` 请求逐 token 严格一致（[运行时源码](qwen-mix/advanced/src/edge_llm_runtime.cpp) · [契约单测](qwen-mix/advanced/tests/test_runtime_contract.cpp) · [SLA 数据](qwen-mix/advanced/v2-results/prefix_kv_service_sla.csv)）<br>• 结构化 JSON 与 RAG 代码抽取 **Decode 吞吐达 `2.11×` 与 `2.20×`（TPOT P50 降 `46%`）**，开放域问答自动退避消除固定草稿负优化（`0.97× → 1.06×`，[投机解码数据](qwen-mix/advanced/v2-results/adaptive_speculative_sla.csv)）<br>• `4864` 维单线程 `H32` 算子 **`40.99 → 9.04 μs`（`4.53×`，`0` 误差）**，整模 `PP128` 较标量旋转提升 **`5.8%`**，免校准 `Q4_0` PPL **`20.66 → 19.96`**（[NEON 核](qwen-mix/advanced/include/hadamard32_neon.hpp) · [算子微基准](qwen-mix/advanced/v2-results/neon_h32_kernel.csv) · [整模对照](qwen-mix/advanced/v2-results/full_model_neon_h32.csv)）<br>• `4096` 上下文 `K8V4` 将 KV 缓冲压缩 **`59.4%`（`51.00 → 20.72 MiB`）**，修复 `K4V4` PPL `236.14 → 20.98`；非对齐 `imatrix` 策略在 `168` 个解码层矩阵中重分配 **`132` 个**，较同校准 `Q4_K_M` 缩减体积 **`7.51%`**（[KV 实测](qwen-mix/advanced/kv_long_arm.csv) · [量化补丁](qwen-mix/imatrix/non256.patch)） |
| **[2. 昇腾 NPU Ascend C 融合算子库与 W8A8 运行时](ascend-add-rmsnorm/w8a8/)**<br>（C++17 · Ascend C · CANN · `Ascend 310B4` · `msprof`） | • **片上 `UB` 三算子融合预处理**：单核融合 `FP16` 残差加法、`FP32` 牛顿迭代 `RMSNorm` 与逐 token `INT8` 动态量化，支持动态分块与 `Brcb` 向量广播<br>• **在线 `TilingCache` 动态库**：CMake 构建 `libascend_tiling_cache.so`，按 `(dtype, M, N, K)` 在线调用 Host SDK 求解 `TCubeTiling` 并常驻设备 GM 复用<br>• **`msprof` 驱动的 `UB` 常驻双尺度反量化**：将逐通道 `weight_scale[N]` 与分批 `token_scale` 常驻 `UB` 并改为整行连续 DMA 突发搬运<br>• **Shape-Aware 自动路由与真实模型层回归**：建立 16 组 `Qwen2.5` 几何同平台 NPU `FP16` 对照与时延阈值路由，接入第 0 层真实导出权重做逐位累加校验 | • 覆盖多维与非均匀尾块的 16 组动态分块回归中，`INT8` 输出对 CPU 参考误差 **`≤ 1 LSB`**（[融合与矩阵乘核](ascend-add-rmsnorm/w8a8/kernels/w8a8_kernels.cpp) · [数值回归](ascend-add-rmsnorm/w8a8/npu_numerical.csv)）<br>• 在线缓存 `32` 个设备侧计划、累计命中 **`17,920` 次（命中率 `99.82%`）**，彻底消除离线 `.bin` 依赖与重复 H2D 拷贝（[缓存库](ascend-add-rmsnorm/w8a8/src/tiling_cache.cpp) · [统计表](ascend-add-rmsnorm/w8a8/results/tiling_cache.csv)）<br>• 三轮 `msprof` 实测 `256×896×4864` 反量化核稳定在 **`483–499 μs`**，DaVinci Cube `INT8` 较同尺寸 Cube `FP16` 提速 **`1.36×`（硬件周期减少 `26.5%`）**（[剖析汇总](ascend-add-rmsnorm/w8a8/results/msprof_ffn_summary.csv)）<br>• 线性层权重显存压缩 **`50%`**，小批量访存受限区间（`M=16`）FFN 层端到端提速 **`1.24×–1.38×`**（独立选路复测 `1.20×–1.32×`，`16` 组回放 `0` 误差）；真实 `Qwen2.5-0.5B` 第 0 层四组权重合计 **`434,176` 个 `INT32` 累加值与 CPU `0` 误差**，对 `FP64` 参考余弦相似度 **`0.9992–0.9999`**（[全形状基准](ascend-add-rmsnorm/w8a8/results/fp16_vs_w8a8_qwen_shapes.csv) · [路由表](ascend-add-rmsnorm/w8a8/results/shape_routes.csv) · [真实层精度](ascend-add-rmsnorm/w8a8/results/real_qwen_layer_accuracy.csv)） |

---

## 仓库工程架构与演进脉络

两个项目均采用 **从底层数值基线 → 硬件特性适配 → 标准化 CMake C++ 运行时库** 的三阶段递进组织，完整保留各阶段可复现源码、补丁与实测 CSV：

```text
edge-ai-portfolio/
├── qwen-mix/                              # 项目一：Qwen2.5 端侧推理运行时与低比特量化（ARM AArch64 · llama.cpp）
│   ├── advanced/                          # ★ V2 主线：CMake C++ 运行时库（Prefix KV 复用 + 自适应投机解码 + ARM NEON H32 + K8V4）
│   │   ├── CMakeLists.txt
│   │   ├── include/                       # hadamard32_neon.hpp, edge_llm_runtime.hpp
│   │   ├── src/                           # edge_llm_runtime.cpp (libllama C++17 推理服务封装)
│   │   ├── patches/                       # apply_neon_h32.py (llama-graph.cpp NEON 蝶形与单步免屏障调度补丁)
│   │   ├── tests/                         # H32 零误差单测 + 运行时分词边界/上下文契约单测
│   │   ├── benchmarks/                    # 自适应投机解码与 Prefix KV 多轮请求 SLA 基准
│   │   └── v2-results/                    # 板端实测 CSV（NEON 微基准、整模吞吐、投机解码与 Prefix KV SLA）
│   ├── imatrix/                           # 阶段 2：imatrix 激活重要性校准 + 896 非 256 对齐矩阵 IQ4_NL/Q8_0 分发补丁
│   └── (stage-1 root)                     # 阶段 1：Q4_0 块格式逐字节编解码校验 + 固定字节预算动态规划混合精度基线
│
└── ascend-add-rmsnorm/                    # 项目二：昇腾 NPU Ascend C 融合算子库与 W8A8 运行时（Ascend 310B4 · CANN）
    ├── w8a8/                              # ★ V2 主线：CMake 算子运行时库（在线 TilingCache + UB 常驻双尺度反量化 + Shape 路由 + 真实层验证）
    │   ├── CMakeLists.txt
    │   ├── include/ & src/                # libascend_tiling_cache.so 在线 TCubeTiling 求解与设备 GM 缓存
    │   ├── kernels/                       # w8a8_kernels.cpp (融合 Add+RMSNorm+Quant、Cube FP16/INT8 GEMM、UB 双尺度反量化)
    │   ├── benchmarks/                    # w8a8_runtime_bench.cpp (16 组 Qwen2.5 形状对照、自动选路回放、真实层校验、msprof 入口)
    │   ├── tools/                         # export_qwen_layer.py (从 GGUF 导出 Qwen2.5 第 0 层真实权重与量化尺度)
    │   └── results/                       # 板端实测 CSV（全形状对比、路由表、TilingCache 命中统计、真实层精度、msprof 周期汇总）
    ├── int8/                              # 阶段 2：Add + RMSNorm + 逐行 INT8 动态量化三算子融合（单缓冲 vs 两槽预取对照）
    └── (stage-1 root)                     # 阶段 1：FP16 Add + RMSNorm 双算子片上 UB 融合与 9 轮 msprof 基线
```

---

## 快速导航与复现环境

- **硬件与软件栈**：
  - **板端环境**：Huawei Atlas 200I DK A2（4 × ARMv8 Cortex-A55 AArch64 CPU + 1 × `Ascend 310B4` NPU `dav-m300`），Ubuntu 22.04 AArch64，GCC `11.3`，CMake `3.22+`，CANN `8.0.RC2.alpha001`，ARM KleidiAI。
  - **PPL 评测环境**：x86-64 Linux（固定 WikiText-2 标准测试切分，与板端共用同一 SHA-256 `.gguf` 权重文件以确保精度与性能口径严格闭环）。
- **一键复现入口**：
  - 项目一完整构建、契约单测与板端 SLA 评测：见 [`qwen-mix/advanced/README.md`](qwen-mix/advanced/README.md)（`bash run_board_qwen_v2.sh`）。
  - 项目二 CMake 算子库构建、真实权重导出、16 组形状路由与 `msprof` 剖析：见 [`ascend-add-rmsnorm/w8a8/README.md`](ascend-add-rmsnorm/w8a8/README.md)（`bash run_v2_pipeline.sh`）。
