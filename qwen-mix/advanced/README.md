# Qwen2.5 端侧 C++ 推理运行时与低比特量化加速

面向 **Huawei Atlas 200I DK A2**（ARMv8 AArch64 CPU，启用 ARM KleidiAI）构建基于 `libllama` 的 C++17 端侧大模型推理运行时 `EdgeLLMRuntime`，融合 **共享前缀 `Prefix KV` 槽位复用**、**EMA 自适应门控 `Prompt Lookup` 投机解码**、**ARM NEON 寄存器内配对 `H32` 正交旋转** 以及 **长上下文非对称 `K8V4` KV Cache**，在保障逐 token 确定性等价的前提下系统性降低端侧首字延迟（`TTFT`）、解码步延迟（`TPOT`）与内存驻留开销。

```text
System/RAG Prefix ──► [Prefix KV Slot 0 常驻 + BPE 边界校验 + 后缀增量淘汰] ──► TTFT 6.60 s → 511 ms (12.9×)
                                        │
User Query ─────────► [2~4-gram 滚动索引 + EMA 接受率门控投机控制器] ────────► 结构化/代码 Decode 2.11×~2.20×，自由问答零负优化
                                        │
24× FFN-down ───────► [ARMv8 NEON 5 级寄存器蝶形 H32 + KleidiAI SDOT Q4_0] ──► 算子 4.53×，整模 PP128 +5.8%，PPL 20.66 → 19.96
```

## 工程目录结构

```text
qwen-mix/advanced/
├── CMakeLists.txt                       # CMake 构建：libedge_llm_runtime.a、H32 单测、运行时契约单测与 SLA 基准
├── include/
│   ├── hadamard32_neon.hpp              # ARMv8 NEON float32x4_t 8 寄存器 5 级蝶形 FWHT 内核与标量参考实现
│   └── edge_llm_runtime.hpp             # EdgeLLMRuntime、NgramLookupIndex 与自适应门控配置接口
├── src/
│   └── edge_llm_runtime.cpp             # Prefix KV 驻留/后缀回收、分词边界守卫、EMA 投机解码与未命中 KV 回滚实现
├── patches/
│   └── apply_neon_h32.py                # 向 llama.cpp 注入 NEON H32 核与短序列（nrows ≤ 4）单线程免屏障调度补丁
├── tests/
│   ├── test_hadamard32_neon.cpp         # H32 正交重构精度、NEON vs 标量零误差校验与多批次带宽微基准
│   └── test_runtime_contract.cpp        # Prefix KV 复用一致性、上下文预算守卫、陈旧缓存失效与 BPE 拼接边界单测
├── benchmarks/
│   └── run_v2_qwen_benchmarks.cpp       # 三类负载投机解码 SLA 与多轮共享前缀 Prefix KV 冷/热服务基准
├── v2-results/                          # V2 板端实测汇总 CSV
│   ├── neon_h32_kernel.csv              # ARM NEON vs 标量 H32 算子耗时与有效内存带宽
│   ├── full_model_neon_h32.csv          # 同二进制整模 Raw Q4_0 vs 标量 H32 vs NEON H32 吞吐对照
│   ├── adaptive_speculative_sla.csv     # 三类真实负载下无草稿 / 固定草稿 / 自适应门控投机解码吞吐与 TPOT 对照
│   └── prefix_kv_service_sla.csv        # 419-token 共享前缀多轮请求冷预填充 vs Prefix KV 复用（F16 / K8V4）SLA
└── rotate_gguf.py / ffn-h32.patch / ... # 阶段基线：离线权重 H32 旋转脚本、帕累托绘图与 4096 长上下文 KV 实验脚本
```

---

## 核心模块设计与板端实测

### 1. `EdgeLLMRuntime` 与共享前缀 `Prefix KV` 槽位复用

在端侧 Agent、RAG 与结构化指令跟随场景中，多轮请求通常共享数百至数千 token 的固定 System Prompt 或知识库上下文。[`EdgeLLMRuntime`](src/edge_llm_runtime.cpp) 基于 `libllama` 底层 `llama_memory` 接口实现单序列前缀常驻机制：
- **增量后缀清理**：首次调用 `cache_system_prefix()` 将共享前缀预填充并锁定于 `[0, prefix_len_)`；后续请求通过 `llama_memory_seq_rm(mem, 0, prefix_len_, -1)` 仅淘汰上一轮历史问答后缀，直接从 `pos = prefix_len_` 增量预填充当前用户查询。
- **BPE 分词边界与契约校验**：针对子词分词器在文本拼接处可能产生的跨边界 token 合并问题，运行时自动校验 `tokenize(prefix + query)` 的前缀 token 等价性及上下文容量预算，并通过 [`test_runtime_contract.cpp`](tests/test_runtime_contract.cpp) 全部边界单测。

#### 多轮共享前缀请求服务 SLA（`419`-token 共享前缀 × 5 轮不同技术查询，旋转 `Q4_0` 权重）

| 服务配置 | KV 类型 | 与冷基线逐 token 一致率 | TTFT 中位数 (ms) | TTFT P95 (ms) | TPOT P50 / P95 (ms) | 驻留 RSS (MiB) |
|---|---|---:|---:|---:|---:|---:|
| 每次重算前缀（冷预填充基线） | `F16` | `5 / 5`（基准） | `6,600.98` | `6,740.82` | `59.52 / 204.53` | `773.80` |
| **`Prefix KV` 槽位复用（热路径）** | **`F16`** | **`5 / 5`（100% 一致）** | **`510.99`（提速 `12.9×`）** | **`607.51`（-91.0%）** | `59.71 / 209.45` | `777.73` |
| **`Prefix KV` 槽位复用（省内存档）** | **`K8V4`** | 独立低比特 KV 路径 | **`675.69`（提速 `9.8×`）** | **`808.30`（-88.0%）** | `67.27 / 226.34` | **`749.21`（-28.5 MiB）** |

原始采集数据见 [`v2-results/prefix_kv_service_sla.csv`](v2-results/prefix_kv_service_sla.csv)。

---

### 2. EMA 自适应门控 `Prompt Lookup` 投机解码

无需额外加载草稿小模型，`NgramLookupIndex` 从当前上下文与已生成序列中实时构建 `2–4` gram 滚动 FNV-1a 哈希表（含 `memcmp` 精确防碰撞核验），将草稿序列打包进单次 `llama_decode` 微批完成并行贪心验证，并通过 `llama_memory_seq_rm` 即时回滚未命中的尾部 KV 槽位。

为解决固定窗口草稿在自由生成场景因频繁未命中引发算力浪费与负优化的问题，引入 **EMA 接受率自适应门控控制器**：
- 根据滑窗指数移动平均接受率（阈值 `0.50 / 0.25`）动态缩放最大草稿步长 `allowed_draft ∈ {8, 4, 2, 0}` 与最小匹配阶数 `min_ngram ∈ {2, 3, 4}`；
- 连续两步零命中立即触发 `6` 步冷却退避（`cooldown`），期间仅允许高置信度 `4-gram` 微探针，杜绝无效矩阵计算。

#### 三类工作负载投机解码实测（ARM 3 线程，`F16`，每组 3 轮 × `48` 生成 token）

| 工作负载类型 | 解码模式 | 逐 token 等价校验 | Decode 中位吞吐 (tokens/s) | 相对基线加速比 | TPOT P50 / P95 (ms) | 草稿接受率 | 主模型前向步数 |
|---|---|---:|---:|---:|---:|---:|---:|
| **结构化 JSON Schema 生成** | 无草稿贪心基线 | `100%` | `4.91` | `1.00×` | `171.12 / 289.20` | — | `47` |
| | 固定窗口 (`draft=8`) | `100%` | `10.50` | `2.14×` | `90.88 / 97.83` | `100.0%` | `7` |
| | **自适应门控 (`Adaptive`)** | **`100%`** | **`10.34`** | **`2.11×`** | **`91.85 / 98.24`** | **`100.0%`** | **`7`** |
| **RAG 代码片段抽取** | 无草稿贪心基线 | `100%` | `4.82` | `1.00×` | `166.66 / 315.00` | — | `47` |
| | 固定窗口 (`draft=8`) | `100%` | `10.38` | `2.15×` | `92.62 / 108.00` | `100.0%` | `6` |
| | **自适应门控 (`Adaptive`)** | **`100%`** | **`10.59`** | **`2.20×`** | **`89.06 / 97.98`** | **`100.0%`** | **`6`** |
| **开放域自由技术问答** | 无草稿贪心基线 | `100%` | `4.92` | `1.00×` | `155.98 / 287.11` | — | `47` |
| | 固定窗口 (`draft=8`) | `100%` | `4.80` | `0.97×`（退化） | `161.12 / 382.14` | `35.3%`（`12/34`） | `35` |
| | **自适应门控 (`Adaptive`)** | **`100%`** | **`5.22`** | **`1.06×`（零退化）** | **`151.27 / 303.61`** | **`50.0%`（`12/24`）** | **`35`** |

完整记录见 [`v2-results/adaptive_speculative_sla.csv`](v2-results/adaptive_speculative_sla.csv)（早期 `ubatch` 归约对齐实验对照保留于 [`lookup_control.csv`](lookup_control.csv)）。

---

### 3. ARMv8 NEON 寄存器内配对 `H32` 正交旋转与 KleidiAI `Q4_0` 联动

SwiGLU 激活层 `gate ⊙ up` 逐元素相乘会显著放大单通道离群尖峰，劣化 32 元素共享缩放因子的均匀 `Q4_0` 量化精度。通过 [`rotate_gguf.py`](rotate_gguf.py) 离线对 24 层 `FFN-down` 权重每 32 列右乘归一化 Walsh-Hadamard 正交矩阵 $H_{32}$（$W' = W H_{32}$，落盘仍为标准 `Q4_0` 块格式并写入 GGUF 元数据标记），在线推理于 `FFN-down` 矩阵乘前对激活执行配对变换 $x' = x H_{32}$，由 $(x H_{32})(W H_{32})^\top = x W^\top$ 严格保持内积语义，**下游矩阵乘 100% 走 ARM KleidiAI `SDOT` 高速内核**。

- **手写 ARMv8 NEON 蝶形核（[`hadamard32_neon.hpp`](include/hadamard32_neon.hpp)）**：利用 8 个 `float32x4_t` 向量寄存器一次装载 32 个 `FP32` 元素，前 3 级通过跨寄存器向量加减（`vaddq_f32` / `vsubq_f32`）完成跨距 `16/8/4` 蝶形，后 2 级通过 `vtrnq_f32` 与 `vcombine_f32` 寄存器内转置重排完成跨距 `2/1` 蝶形，最后融合 `vmulq_n_f32(..., 1/√32)` 一次性写回，消除标量循环的栈内存反复读写。
- **短序列免屏障任务调度（[`apply_neon_h32.py`](patches/apply_neon_h32.py)）**：微基准定位到 `M=1` 单步解码在 3 线程分派下存在约 `81 μs` 线程池同步屏障开销，遂对 `nrows ≤ 4` 自动切为单任务直通执行（`n_tasks = 1`）。

#### 算子级微基准（`K = 4864`，与标量参考 `max_abs_diff = 0`）与整模吞吐、PPL 收益

| 测试层级 | 指标项 | 标量 `H32` 实现 | **ARM NEON `H32` 实现** | 收益幅度 |
|---|---|---:|---:|---:|
| **算子微基准（单线程，`K=4864`）** | `M = 1`（单步 Decode） | `40.99 μs` | **`9.04 μs`（`4.30 GB/s`）** | **`4.53×` 加速** |
| | `M = 32` | `1,214.23 μs` | **`312.45 μs`（`3.99 GB/s`）** | **`3.89×` 加速** |
| | `M = 128`（Prefill 批） | `5,048.98 μs` | **`1,405.69 μs`（`3.54 GB/s`）** | **`3.59×` 加速** |
| **同构建整模吞吐（5 轮 KleidiAI `Q4_0`）** | `PP128` / `TG32` (tokens/s) | `58.90 / 12.89` | **`62.31 / 12.91`** | **`PP128` 提升 `+5.8%`** |
| **WikiText-2 语言建模困惑度（PPL ↓）** | 免校准 `Q4_0`（原图 `20.6562`） | `19.9568` | **`19.9568`**（同权重 SHA-256） | **PPL 降低 `0.70`** |

> 注：在独立三线程轻量基准构建（[`rotation_arm.csv`](rotation_arm.csv)）中，同一旋转 `Q4_0` 权重文件的 `TG32` 达 **`18.50 tokens/s`**（原图 `Q4_0` 为 `18.85 tokens/s`）。各量化方案的质量-体积-吞吐帕累托前沿见下图及 [`pareto_metrics.csv`](pareto_metrics.csv)、[`v2-results/neon_h32_kernel.csv`](v2-results/neon_h32_kernel.csv)、[`v2-results/full_model_neon_h32.csv`](v2-results/full_model_neon_h32.csv)。

![Qwen 量化质量、体积与吞吐帕累托对照](quantization-tradeoffs.png)

---

### 4. 非对称 `K8V4` 长上下文 KV Cache 内存治理

针对 GQA 模型在长上下文场景下的 KV 内存占用与量化敏感度差异，固定 `Q4_0` 权重并开启 `FlashAttention` 独立评估 Key / Value 位宽组合：

| KV Cache 配置 | 512-token PPL ↓ | 4096-token PPL ↓ | 4096 深度 CPU KV 缓冲 | 4096 深度进程峰值 RSS | 定位与工程取舍 |
|---|---:|---:|---:|---:|---|
| `F16` KV（基线） | `20.6562` | `18.1840` | `51.00 MiB` | `827.48 MiB` | 延迟优先默认配置 |
| `K8V8`（对称 8-bit） | `20.9121` | — | — | — | 精度稳健，压缩率有限 |
| `K4V4`（对称 4-bit） | `236.1393`（崩塌） | — | — | — | Key 受 RoPE 旋转离群通道影响严重劣化注意力分布 |
| **`K8V4`（Key `Q8_0` + Value `Q4_0`）** | **`20.9750`** | **`18.4679`** | **`20.72 MiB`（-59.4%）** | **`768.27 MiB`（-59.2 MiB）** | **内存受限长上下文高性价比方案** |

完整分档（`512 / 2048 / 4096`）内存、吞吐与首字探针数据见 [`kv_long_arm.csv`](kv_long_arm.csv)、[`kv_quality.csv`](kv_quality.csv)、[`kv_long_quality.csv`](kv_long_quality.csv) 与 [`kv_ttft.csv`](kv_ttft.csv)。

---

## 快速构建与一键复现

### V2 端侧 C++ 运行时最小调用示例

```cpp
#include "edge_llm_runtime.hpp"

edge_llm::RuntimeConfig cfg;
cfg.model_path = "rot-q4_0.gguf";
cfg.n_ctx      = 4096;
cfg.n_threads  = 3;
cfg.flash_attn = true;

edge_llm::EdgeLLMRuntime runtime(cfg);
runtime.cache_system_prefix(system_prompt); // 锁定共享 System/RAG 前缀 KV

auto res = runtime.generate(
    user_query,
    /*max_new_tokens=*/64,
    /*reuse_cached_prefix=*/true,
    edge_llm::SpecMode::ADAPTIVE_GATED
);
```

### 板端完整构建、单测与 SLA 基准复现

在配备 CMake、GCC、Python 3 与本地 KleidiAI 源码的 AArch64 Linux 环境中运行：

```bash
# 一键完成：NEON H32 零误差单测 -> 打补丁构建 KleidiAI libllama.so -> 整模吞吐对照 -> 运行时契约单测 -> 投机解码与 Prefix KV SLA 采集
bash run_board_qwen_v2.sh \
  /path/to/llama.cpp \
  /path/to/qwen2.5-0.5b-instruct-f16.gguf \
  /path/to/q4_0.gguf \
  /path/to/rot-q4_0.gguf \
  /path/to/kleidiai-src \
  /path/to/output-dir
```
