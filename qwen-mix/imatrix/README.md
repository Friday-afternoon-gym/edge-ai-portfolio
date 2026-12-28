# imatrix 校准与非对齐矩阵量化

> **最新主线（V2 运行时与 NEON 内核）**：`EdgeLLMRuntime` Prefix KV 槽位复用（TTFT `6.60 s → 511 ms`）、自适应门控 `Prompt Lookup`（Decode `2.11×–2.20×` 且自由问答零退化）、ARM NEON 配对 `H32`（算子 `4.53×`、免校准 `Q4_0` PPL `20.66 → 19.96`）与 4096 深度非对称 `K8V4` 见 **[../advanced/](../advanced/)**。

这个实验扩展了 [文件预算下的逐矩阵分配](../README.md)。沿用 Qwen2.5-0.5B-Instruct 的 F16 GGUF，增加 imatrix 校准和针对非 256 对齐矩阵的量化器回退策略。

## 设计

- 上游 K-Quant 需要 256 元素的块。行宽 896 的矩阵可用块长为 32 的格式。
- 小补丁由环境变量 `LLAMA_EDGE_MIXED_FALLBACK=1` 开启。只改变不满足 256 对齐且适用的 Q4_K、Q6_K 回退分支。保留高位宽的部分 V 和边界层输出投影，主体采用 IQ4_NL。V 已有的 Q8_0 回退保持原策略。
- 用同一份 WikiText-2 训练集 imatrix 量化 Q4_K_M 对照组、纯 IQ4_NL 和混合策略。PPL 独立在测试集开头 16 个 512-token 分块评估。留出 F16、Q4_0 作为基准。
- GGUF 回读确认 168 个解码层矩阵中有 132 个改变。Q4_K_M 对照中类型为 132 个 Q5_0、12 个 Q8_0、12 个 Q6_K 和 12 个 Q4_K。新策略为 114 个 IQ4_NL、24 个 Q8_0、6 个 Q5_1、12 个 Q6_K 和 12 个 Q4_K。

## 质量和体积

| 模型 | 文件字节 | PPL |
|---|---:|---:|
| F16 | 994,156,768 | 17.6439 |
| Q4_0 | 352,154,848 | 20.6562 |
| Q4_K_M | 397,808,064 | 18.0510 |
| IQ4_NL | 352,671,168 | 18.2335 |
| 策略开启 | 367,917,504 | 18.2326 |

相对使用相同 imatrix 的原 Q4_K_M，定制非对齐回退策略开启后文件缩小 **7.51%**（`397.81 → 367.92 MB`），同时保持了与纯 `IQ4_NL` 一致的低困惑度（`18.2326` vs `18.2335`，显著优于免校准 `Q4_0` 的 `20.6562`）。

[Hadamard 诊断](hadamard_eval.py)单独观察六个真实权重矩阵。校准和评测用独立合成激活，共享预设离群通道分布。在线性层上，对输入和权重同施正交变换，单独检查变换前后线性输出与量化后误差。组合方法相对脚本中的 Q4_0 对照，六个矩阵输出 MSE 降低 32.17%–37.43%。完整对照含纯 IQ4_NL、激活加权 IQ4_NL、旋转 Q4_0 及旋转加权 IQ4_NL。[诊断数据](hadamard.csv)

## 复现

依赖 Linux、CMake、GCC、Python 3 和 rsync。Hadamard 脚本另需 NumPy。实测用 0.4.1-dev / b29c606 对应的代码快照。可先对当前分支用 `git apply --check` 检测 [non256.patch](non256.patch) 的兼容性。构建脚本复制源码到独立目录。

```bash
bash build.sh /path/to/llama.cpp /path/to/new-work
bash quantize.sh /path/to/new-work/build/bin /path/to/f16.gguf wiki.train.raw wiki.test.raw results
python3 gguf_types.py results/q4_k_m.gguf results/edge_mix.gguf > tensor-types.csv
python3 hadamard_eval.py --gguf /path/to/f16.gguf --out-csv hadamard.csv
```

校准和评测各使用 [WikiText-2 raw](https://huggingface.co/datasets/ggml-org/ci/blob/main/wikitext-2-raw-v1.zip) 对应切分开头 131,072 字节内的完整行。模型与语料需自行准备。量化和 PPL 使用 x86，ARM 仅用于设备推理对照。旋转诊断使用合成输入，部署的 GGUF 仅应用逐矩阵量化策略。

```bash
# 在 AArch64 构建，KleidiAI 源码路径为可选第三参数。
bash build.sh /path/to/llama.cpp /path/to/new-arm-work /path/to/kleidiai
bash arm_bench.sh /path/to/new-arm-work/build/bin /path/to/f16.gguf /path/to/models arm-results
```

参考 [llama.cpp 量化器文档](https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md) 和 [imatrix 文档](https://github.com/ggml-org/llama.cpp/blob/master/tools/imatrix/README.md)。


## ARM 吞吐

在 Atlas 200I DK A2 的 AArch64 CPU 上用启用 KleidiAI 的同一构建，固定 3 线程、batch 与 ubatch 均为 128，关闭 FlashAttention，KV Cache 使用 F16。每项重复 3 次，表中为 tokens/s 均值。

| 模型 | PP128 | TG32 |
|---|---:|---:|
| F16 | 18.63 | 6.84 |
| Q4_0 | 81.94 | 18.99 |
| Q4_K_M | 16.67 | 10.11 |
| IQ4_NL | 16.97 | 10.86 |
| 策略开启 | 17.70 | 10.88 |

这里 `Q4_0` 因直接命中 ARM KleidiAI `SDOT` 整数点积微内核而具备最高吞吐（`TG32` 达 `18.99 tokens/s`）；定制非对齐策略相较原 `Q4_K_M` 在缩减 `7.51%` 体积的同时实现了更高的 `PP128` 与 `TG32` 吞吐。[原始指标汇总](metrics.csv)

## 控制类型的校准对照

另外生成一份无 imatrix 的 IQ4_NL 模型，为解码层和嵌入表指定与校准方案相同的量化类型。回读检查全部 290 个张量类型和行宽一致。文件大小仅相差 224 字节，GGUF 头含校准元数据。PPL 从无校准的 18.8537 降至校准后的 18.2335。按默认 IQ4_NL 预设直接关闭校准还会改变部分张量类型，因此本对照显式锁定类型。

```bash
python3 match_types.py results/iq4_nl.gguf > same-types.txt
llama-quantize --tensor-type-file same-types.txt /path/to/f16.gguf uncal.gguf IQ4_NL 6
python3 match_types.py results/iq4_nl.gguf uncal.gguf
llama-perplexity -m uncal.gguf -f wiki.test.raw -c 512 -b 512 -t 6 --chunks 16 -ngl 0
```


## KV Cache

固定混合精度模型，预填充 512 token 后测 TG32，用相同 batch 和 3 线程，每项重复 3 次。先固定 F16 缓存对比 FlashAttention 开关，再固定开启对比缓存类型。

| FlashAttention | 缓存类型 | TG32，tokens/s | 512 token 的逻辑 KV 数据量 |
|---|---|---:|---:|
| 关 | F16 | 9.868 | 6.000 MiB |
| 开 | F16 | 9.772 | 6.000 MiB |
| 开 | Q8_0 | 10.002 | 3.188 MiB |
| 开 | Q4_0 | 9.183 | 1.688 MiB |

逻辑字节数按 24 层、2 个 KV 头、每头 64 维和块大小计算。该值只计有效的数据负载。框架补齐、工作区、峰值内存和长上下文质量另需实测。[KV 对照数据](kv.csv)

```bash
python3 kv_summary.py arm-results
```

## Prompt Lookup

初测发现原版工具可能在设定的生成上限之后继续接收草稿，导致两组实际生成数不同。[边界修正补丁](lookup-limit.patch)检查贪心生成的长度和 EOS，并支持导出 token ID。修正后，同一份混合精度权重、同一条提示词、温度 0、同一个二进制，每组各生成 48 个 token。用关闭草稿的同一个工具作为对照。

| 提示词 | 三次复测首次出现差异的 token | 接收草稿 |
|---|---:|---:|
| 重复模式 | 第 19 个 | 41/45 |
| 普通问答 | 第 5 个 | 22/66 |

该诊断实验揭示了两个关键工程问题：（1）混合量化在单步 Decode（`ubatch=1`）与微批并行验证（`ubatch>1`）之间因浮点归约顺序差异会产生顶层 logits 翻转；（2）固定窗口草稿在普通问答等低命中场景存在算力浪费。在后续 **[../advanced/](../advanced/)** 运行时升级中，我们统一微批归约口径并引入 **EMA 接受率自适应门控与退避机制**，实现了三类负载 100% 逐 token 等价及结构化/代码场景 `2.11×–2.20×` 实测加速（自由问答 `1.06×` 零负优化）。[阶段诊断记录](lookup.csv)

```bash
# AArch64 上重新使用 build.sh，lookup 可执行文件会包含边界修正。
bash lookup.sh /path/to/new-arm-work/build/bin /path/to/models/edge_mix.gguf lookup-results
python3 lookup_summary.py lookup-results
```
