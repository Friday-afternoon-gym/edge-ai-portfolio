# Qwen2.5-0.5B-Instruct 的逐矩阵混合精度量化

> **版本导览（三阶段演进）**
> - **当前页（阶段 1 基线）**：`Q4_0` 块格式逐字节复现与 12 MiB 预算动态规划混合精度规划
> - **[阶段 2：imatrix 校准与非对齐矩阵量化](imatrix/)**：行宽 `896` K-Quant 回退定位、`LLAMA_EDGE_MIXED_FALLBACK` 补丁与 168 张量类型回读
> - **[阶段 3（最新 · 简历主线）：配对 H32、低比特 KV Cache 与 Prompt Lookup](advanced/)**：24 层 `FFN-down` 离线+在线配对 `H32` 旋转、非对称 `K8V4` 长上下文实测与 `Prompt Lookup` 逐 token 等价验证

**约束**　以 Q4_0 文件为起点，只能增加 12 MiB。把有限的空间分配给哪些矩阵，才能减少权重重构误差？分配后如何检查语言建模质量和板端速度？

## 用什么作选择

1. [check_row.py](check_row.py) 直接读 GGUF，重现 Q4_0 的带符号缩放和半字节打包。第 0 层 FFN gate 首行有 896 个权重，28 块共 504 字节，和原生输出完全相同。测试还覆盖了全零块、符号和饱和边界。
2. [plan.cpp](plan.cpp) 读取 24 层共 168 个 F16 线性层权重。使用 GGML 的参考函数独立量化再反量化，得到 Q4_0、Q5_0、Q8_0 三个候选的相对平方误差 `sum((W-Q)^2) / sum(W^2)`。每个矩阵同权，代价按真实行大小计算。Embedding、归一化和偏置保持量化器原有策略。
3. 把每个矩阵视为一个只能选一项的分组。动态规划以额外字节数为约束，最小化各组误差之和。费用除以最大公约数，仍保留精确字节约束。用两行数组交替更新，另存每步选择以便回溯，时间复杂度为 O(矩阵数 × 预算单位数 × 3)。
4. 输出正则规则交给 llama-quantize，再读回 168 个张量核对实际类型。分配结果见 [allocation.csv](allocation.csv)。本次 63 个 Q4_0、57 个 Q5_0、48 个 Q8_0，增加 12,472,320 字节，平均相对平方误差从 0.008470 降至 0.003741。
5. [control.py](control.py) 以固定种子逐步随机提升位宽，直至额外字节数和规划方案完全相等。它是等大小随机对照，采样分布并非所有可行解上的均匀分布。

## 实验记录

| 方案 | GGUF 字节数 | WikiText-2 PPL ↓ | ARM PP128，tokens/s | ARM TG32，tokens/s |
|---|---:|---:|---:|---:|
| F16 | 994,156,768 | 17.6439 | 10.4978 | 5.1738 |
| Q4_0 | 352,154,848 | 20.6562 | 15.0913 | 7.6032 |
| 随机 42 | 364,627,168 | 19.7452 | — | — |
| 随机 43 | 364,627,168 | 20.2659 | — | — |
| 随机 44 | 364,627,168 | 20.0069 | — | — |
| 规划方案 | 364,627,168 | **19.0930** | 14.6375 | 7.3542 |

相对 F16，混合精度模型的文件缩小 63.32%，TG32 均值提高 42.14%。换成 Q4_0 基线时，文件增大 3.54%，PPL 较 Q4_0 下降 7.57%，三组同大小随机对照的 PPL 均高于规划方案。TG32 均值下降约 3.27%。重构误差是代理指标，规划过程没有利用评测文本。PPL 仅覆盖 WikiText-2 测试集开头的 16 个 512-token 分块，采用 llama-perplexity 默认计分规则。样本小，无法外推到中文问答、整套基准或其他模型。板端仅重复 3 次，吞吐差异需要更多重复确认。

**硬件分工**　x86-64 Linux 完成量化和 PPL 评测。Atlas 200I DK A2 的 ARM CPU 负责吞吐实测，3 线程、无 GPU 卸载。实测数据见 [arm.csv](arm.csv)。不同版本 llama.cpp 对文件类型标记和内存统计的解释可能不同，文件大小统一用 stat 读取。

## 复现步骤

在 Linux 安装 CMake、G++、Python 3，准备支持 `--tensor-type-file` 的 [llama.cpp 源码](https://github.com/ggml-org/llama.cpp)、[Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) 的 F16 GGUF 和 [WikiText-2 raw](https://huggingface.co/datasets/ggml-org/ci/blob/main/wikitext-2-raw-v1.zip) 中的 wiki.test.raw。使用受信任的本地文件。实测离线构建报告为 0.4.1-dev / b29c606，板端已有构建未记录 commit。GGML 内部接口可能随版本变化。

```bash
bash reproduce.sh /path/to/llama.cpp /path/to/f16.gguf /path/to/wiki.test.raw
```

若要核对输入，本次 F16 文件的 SHA-256 为 `16287f435fba4b03f4bb945048a3b9843b46294519c0eae507dffe560a5cd6bc`，测试文本为 `173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08`。转换器版本和嵌入表处理方式都会影响结果。

将输入的 F16 文件命名为 f16.gguf，与 work 里的 q4.gguf 和 mix.gguf 一起放到 ARM 板端，在同一目录运行下列命令。

```bash
for m in f16 q4 mix; do
  llama-bench -m "$m.gguf" -p 128 -n 32 -b 128 -ub 128 -t 3 -ngl 0 -r 3 -o json > "$m.json"
done
```

[上游量化器说明](https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md)介绍了按张量设置类型和预算选项。本例把候选重构、字节分配和验证单独实现，方便检查目标函数与最终分配之间的关系。未实现激活感知量化或模型推理内核。

[后续的 imatrix 校准与非对齐矩阵策略](imatrix/)

[配对 H32、长上下文 KV Cache 和 Prompt Lookup](advanced/)
