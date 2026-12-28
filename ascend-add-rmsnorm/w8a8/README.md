# 昇腾 NPU Ascend C 融合算子库与 W8A8 推理运行时

基于 **Huawei Atlas 200I DK A2**（`Ascend 310B4` NPU，CANN `8.0.RC2.alpha001`）构建标准化 CMake C++/Ascend C 算子运行时，打通 **片上 `UB` 三算子融合预处理（残差 `Add + RMSNorm + 逐 token INT8 动态量化`）→ 在线 `TilingCache` 驱动的 DaVinci Cube `INT8×INT8→INT32` 矩阵乘 → 片上 `UB` 常驻双尺度 Vector 反量化** 全链路，在 `Qwen2.5-0.5B-Instruct` 全部四类真实线性层几何上实现 **Shape-Aware 时延自动选路**，并基于第 0 层真实导出权重完成 `434,176` 项 `INT32` 硬件累加零误差校验与三轮 `msprof` 硬件周期剖析。

```text
FP16 x + residual ──► [Vector 融合核: Add + FP32 RMSNorm + 逐行动态量化] ──► FP16 residual_out + INT8 A + FP32 token_scale
                                                                                       │
Host TilingCache (MatmulApiTiling → GM 常驻缓存, 命中率 99.82%) ───────────────────────┼──► [DaVinci Cube: A_i8 × W_i8 → INT32]
                                                                                       │
weight_scale[N] + token_scale[M] 常驻 UB 整行连续 DMA ─────────────────────────────────┴──► [Vector 双尺度反量化回乘] ──► FP16 Y
```

## 工程目录结构

```text
ascend-add-rmsnorm/w8a8/
├── CMakeLists.txt                       # 统一构建：libascend_tiling_cache.so + ccec 设备算子核 + 基准测试与选路程序
├── include/
│   └── tiling_cache.h                   # 线程安全在线 TCubeTiling 求解与设备侧 GM 哈希缓存接口
├── src/
│   └── tiling_cache.cpp                 # Host SDK MatmulApiTiling 动态求解与 GM 常驻复用实现（零离线 .bin 依赖）
├── kernels/
│   └── w8a8_kernels.cpp                 # 融合 Add+RMSNorm+Quant 核、Cube FP16/INT8 GEMM 核、UB 常驻双尺度反量化核
├── benchmarks/
│   └── w8a8_runtime_bench.cpp           # 16 组 Qwen2.5 几何 FP16 vs W8A8 基准、时延选路回放、真实层精度校验与 msprof 入口
├── tools/
│   └── export_qwen_layer.py             # 从 Qwen2.5-0.5B-Instruct GGUF 导出第 0 层四类真实线性权重与每通道 W8 scale
├── results/
│   ├── tiling_cache.csv                 # 在线 TilingCache 计划数、命中次数（17,920）与冷未命中统计
│   ├── fp16_vs_w8a8_qwen_shapes.csv     # 16 组真实线性层几何 NPU FP16 基线 vs W8A8 耗时、显存与余弦相似度对照
│   ├── shape_routes.csv                 # 基于 5% 时延余量的 Shape-Aware 自动路由决策与零误差回放记录
│   ├── real_qwen_layer_accuracy.csv     # 第 0 层四组真实权重 434,176 个 INT32 零误差与 FP64 余弦相似度记录
│   └── msprof_ffn_summary.csv           # 256×896×4864 三轮独立 msprof AI Core 任务耗时与硬件周期拆解
└── run_v2_pipeline.sh                   # 板端一键编译、真实层导出、全形状基准、选路验证与三轮 msprof 采集脚本
```

---

## 核心架构设计与真机实测

### 1. 在线 `TilingCache` 动态库（`libascend_tiling_cache.so`）

针对 `Ascend 310B4` 上高层量化算子 `aclnnQuantMatmulV4` 缺少预置内核配置的底层限制，封装独立 C++ 动态库 [`libascend_tiling_cache.so`](src/tiling_cache.cpp)：
- **在线硬件感知求解**：以 `(dtype, M, N, K)` 为哈希键，线程安全调用 CANN Host Tiling SDK `MatmulApiTiling`（自动读取 `AscendCPlatform` 硬件核数与缓存容量）动态生成 `TCubeTiling` 参数，彻底消除离线 `.bin` 文件依赖。
- **设备侧 GM 常驻零拷贝复用**：首次求解后自动执行 `aclrtMalloc` 与 `H2D` 写入设备全局内存，后续同形状调用直接返回设备侧常驻地址。在 16 组 `Qwen2.5` 形状基准测试中，**32 个唯一计划累计命中 `17,920` 次（冷未命中 `32` 次，缓存命中率 `99.82%`）**（见 [`results/tiling_cache.csv`](results/tiling_cache.csv)）。

---

### 2. 片上 `UB` 融合预处理与 `msprof` 驱动的双尺度反量化优化

- **单核三算子融合预处理**：将残差加法（保留 `FP16` 残差输出供后续层连接）、`RMSNorm`（`FP32` 平方归约 + `Rsqrt` 一阶牛顿迭代）与逐 token 对称 `INT8` 动态量化融合于单次 Vector 核启动，省去两轮中间激活张量落盘 GM；匹配 `Ascend 310B4` 单物理 AI Core（`1 AIC + 1 AIV`）拓扑采用单逻辑块全量流水，避免虚拟分块重复加载 `gamma`。在覆盖非均匀分块与多行宽的 16 组数值回归中，`INT8` 输出对 CPU 参考误差 **`≤ 1 LSB`**（[融合数值回归](npu_numerical.csv) · [向量广播周期拆解](npu_vector.csv)）。
- **`UB` 常驻双尺度反量化尾核**：通过 `msprof` 拆解 AI Core 周期开销，重构 [`w8a8_kernels.cpp`](kernels/w8a8_kernels.cpp) 反量化尾核，将逐输出通道 `weight_scale[0..N-1]`（最大 `4864 × 4B = 19 KiB`）与分批 `token_scale` 提前一次性常驻片上 `UB`（`192 KiB`），并按整行连续 DMA 突发搬运 `INT32` 累加值与 `FP16` 输出，消除列切块内层 `EnQue/DeQue` 标量队列同步开销。

#### `256×896×4864`（`ffn_gate_up`）三轮独立 `msprof` AI Core 周期拆解

| 推理链路 | 算子阶段 | 三轮任务中位耗时区间 (μs) | 三轮硬件周期中位数区间 (cycles) | 微架构性能归因 |
|---|---|---:|---:|---|
| **同平台 NPU FP16 分离基线** | `fp16_add` | `213.67 – 218.87` | `106,120 – 108,729` | 独立读写 GM 残差张量 |
| | `fp16_rmsnorm` | `606.40 – 606.78` | `302,482 – 302,667` | 二次遍历 GM 输入激活 |
| | `fp16_cube_gemm` | `988.63 – 1,006.94` | `493,586 – 502,748` | DaVinci Cube `FP16×FP16` 矩阵乘 |
| **融合 NPU W8A8 推理链路** | `fused_add_norm_quant` | `1,315.57 – 1,318.31` | `657,048 – 658,417` | 单核融合残差、归一化与逐行动态量化 |
| | **`int8_cube_gemm`** | **`727.74 – 740.69`** | **`363,150 – 369,621`** | **较 Cube `FP16` 提速 `1.36×`（硬件周期减少 `26.5%`）** |
| | **`vector_dual_scale`** | **`482.79 – 498.88`** | **`240,678 – 248,728`** | **`UB` 常驻行/列 scale + 整行连续突发搬运** |

完整三轮采集数据见 [`results/msprof_ffn_summary.csv`](results/msprof_ffn_summary.csv)。

---

### 3. 同平台 NPU `FP16` 基线对照与 Shape-Aware 自动路由

在同一 ACL 流与计时口径下，覆盖 `Qwen2.5-0.5B` 全部 4 类线性层几何 × 4 档 token 批大小（`M ∈ {16, 64, 128, 256}`，共 16 组）对比同平台分离 `FP16` 基线与融合 `W8A8` 链路，并实现基于 `5%` 实测时延滞回余量的 **Shape-Aware 自动路由**（在 `W8A8` 具备显著带宽收益的几何区间启用量化链路，其余小列宽/算力尾核受限区间自动路由至 `FP16`，16 组重放校验 `0` 差异）：

| Qwen2.5 线性层 | 矩阵维度 `(K, N)` | 权重显存 (`FP16 → W8A8`) | `M=16` 首轮基准 (`FP16 → W8A8`) | `M=16` 加速比 | `M=16` 路由复测 (`FP16 → W8A8`) | `FP64` 余弦相似度 |
|---|---|---:|---:|---:|---:|---:|
| **`ffn_gate_up`** | `(896, 4864)` | `8,512 → 4,275 KiB` (**-49.8%**) | **`593.28 → 430.36 μs`** | **`1.38×`** | **`594.89 → 450.86 μs`（`1.32×`，选 `W8A8`）** | `0.99986` |
| **`ffn_down_proj`** | `(4864, 896)` | `8,512 → 4,259.5 KiB` (**-50.0%**) | **`761.56 → 614.20 μs`** | **`1.24×`** | **`746.57 → 623.84 μs`（`1.20×`，选 `W8A8`）** | `0.99959` |
| `attn_qo_proj` | `(896, 896)` | `1,568 → 787.5 KiB` (**-49.8%**) | `134.60 → 181.96 μs` | `0.74×` | `134.95 → 180.15 μs`（自动路由 `FP16`） | `0.99987` |
| `attn_kv_proj` | `(896, 128)` | `224 → 112.5 KiB` (**-49.8%**) | `86.58 → 127.79 μs` | `0.68×` | `85.37 → 127.27 μs`（自动路由 `FP16`） | `0.99991` |

- **微架构拐点分析**：在占解码层参数量主导的 `8.5 MiB` FFN 大矩阵上，小批量（`M=16`）推理受限于外部 GM 权重读取带宽，`W8A8` 权重减半带来的访存节省大幅覆盖动态量化与反量化开销，取得 **`1.24×–1.38×` 实测加速**；而在小权重注意力投影或大批量大输出列（如 `256×4864`，需外存读写 `4.98 MiB` `INT32` 累加张量）场景下，Shape-Aware 路由器自动切换最优执行路径，同时指明了后续向 `L0C → UB` 片上直通融合（`Matmul + Dequant` Epilogue Fusion）演进的硬件优化方向。详见 [`results/fp16_vs_w8a8_qwen_shapes.csv`](results/fp16_vs_w8a8_qwen_shapes.csv) 与 [`results/shape_routes.csv`](results/shape_routes.csv)。

---

### 4. 真实导出 `Qwen2.5-0.5B-Instruct` 第 0 层权重端到端精度校验

通过 [`tools/export_qwen_layer.py`](tools/export_qwen_layer.py) 从 `Qwen2.5-0.5B-Instruct` 模型直接导出第 0 层四类真实线性投影权重与归一化参数，在 `M=64` 下逐元素校验 DaVinci Cube `INT32` 硬件累加精度及端到端 `W8A8` 输出保真度：

| 真实导出层张量 | 形状 `(M, K, N)` | 逐项核验元素数 | Cube `INT32` 硬件累加误差项 | W8A8 vs 未量化 `FP64` 余弦相似度 | W8A8 NRMSE |
|---|---:|---:|---:|---:|---:|
| `blk.0.attn_v.weight` | `(64, 896, 128)` | `8,192` | **`0`（100% 逐位精确）** | **`0.999480`** | `3.22%` |
| `blk.0.attn_q.weight` | `(64, 896, 896)` | `57,344` | **`0`（100% 逐位精确）** | **`0.999861`** | `1.67%` |
| `blk.0.ffn_gate.weight` | `(64, 896, 4864)` | `311,296` | **`0`（100% 逐位精确）** | **`0.999778`** | `2.11%` |
| `blk.0.ffn_down.weight` | `(64, 4864, 896)` | `57,344` | **`0`（100% 逐位精确）** | **`0.999189`** | `4.03%` |

四组真实层合计 **`434,176` 个 `INT32` 硬件累加元素实现零比特误差**，端到端 `W8A8` 输出与高精度 `FP64` 参考的余弦相似度达 **`0.9992–0.9999`**（详见 [`results/real_qwen_layer_accuracy.csv`](results/real_qwen_layer_accuracy.csv)）。

---

## 一键构建与复现

在装有 CANN `8.0.RC2.alpha001`（`ccec`、Host Tiling 库、`msprof`）的 Atlas 200I DK A2 环境中执行：

```bash
export CANN_ROOT=/usr/local/Ascend/ascend-toolkit/8.0.RC2.alpha001
source "$CANN_ROOT/aarch64-linux/script/set_env.sh"

# CMake 统一构建 + 导出 Qwen2.5 第 0 层真实权重 + 16 组全形状基准与自动路由验证 + 三轮 msprof 采集
bash run_v2_pipeline.sh /path/to/qwen2.5-0.5b-instruct-f16.gguf /path/to/output-dir
```
