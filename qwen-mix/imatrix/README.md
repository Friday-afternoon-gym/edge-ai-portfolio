# imatrix 校准与非对齐矩阵量化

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

相对使用相同 imatrix 的原 Q4_K_M，策略开启后文件缩小 7.51%，PPL 增加 1.01%。在这段英文小样本上，纯 IQ4_NL 的 PPL 与混合方案接近，文件更小。该样本不足以推导中文生成质量或证明混合策略优于纯 IQ4_NL。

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

ARM 运行时对照仍在采集。
