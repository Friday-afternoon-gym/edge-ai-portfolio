# 配对 H32、低比特 KV Cache 与 Prompt Lookup

在 Atlas 200I DK A2 验证 Qwen2.5-0.5B-Instruct 的 CPU 推理。这里的后续实验沿用 [校准与非对齐回退对照](../imatrix/) 的模型和测量口径。模型权重由使用者自行准备。

## 把 H32 接进执行图

[GGUF 工具](rotate_gguf.py)对 24 层 FFN-down 权重的输入维度做 32 元素一组的正交旋转，并写入标记。[图补丁](ffn-h32.patch)遇到标记时才会在对应投影前运行同一变换。FP32 蝶形计算使用 CPU 图节点。部署标记模型须使用这个构建，未应用补丁的推理器无法正确执行配对变换。这个实验使用固定 Hadamard。学习旋转与其它投影路径属于后续研究。

| 权重与校准 | 原图 PPL | 配对 H32 PPL |
|---|---:|---:|
| F16 | 17.6439 | 17.6426 |
| Q4_0，无校准 | 20.6562 | 19.9568 |
| Q4_0，有 imatrix | 19.6111 | 19.8338 |
| IQ4_NL，有 imatrix | 18.2335 | 18.6757 |

PPL 在 x86 使用 WikiText-2 测试切分的 16 个 512-token 分块。有校准的方案使用独立训练切分并分别重算 imatrix。FP16 舍入使两图在有限精度下存在差异。另用 2 个 512-token 分块比较保存的概率分布，工具报告 top-1 一致率为 100%，真值概率差的 RMS 为 0.042 个百分点。结论限于本次样本。

用**同一个 SHA-256 所标识的旋转 Q4_0 文件**完成了 x86 困惑度和板端吞吐测试。Atlas ARM CPU 启用 KleidiAI，3 线程、3 次重复、128 批大小、F16 KV。原图 PP128 / TG32 为 **81.91 / 18.85**，旋转版为 **77.90 / 18.50 tokens/s**。相对当前配对对照，TG32 开销约 1.9%。旋转后 Q4_0 的样本 PPL 降低约 0.70。两种 imatrix 对照均未获得同方向收益，按各格式分别报告。

![Qwen 量化质量、体积与吞吐对照](quantization-tradeoffs.png)

[帕累托数据](pareto_metrics.csv)保留前一轮五个样本，并加入复测的 H32 样本。当前一轮的五种方案与新增复测共享设备和主要参数。最严格的旋转开销比较使用 [配对记录](rotation_arm.csv)，不跨轮相减。以实测点的文件字节、PPL、TG32 做支配判断，不外推连续曲线。

## 按 K、V 位宽分别评估缓存

固定 Q4_0 权重和 FlashAttention 开启。512-token 分块的 PPL 为 F16 **20.6562**，K8V8 **20.9121**，K4V4 **236.1393**，K8V4 **20.9750**。其中 K4V4 到 K8V4 只改变 Key 位宽，说明在这个配置里 Key 的位宽是主要差别。单独定位离群通道仍需采集真实激活。另用两个 4096-token 分块对比 F16 和 K8V4，PPL 为 **18.1840** 和 **18.4679**。

在等待 4096 个 token 已填充后，用同一 Atlas ARM 构建测 TG32。保持 FlashAttention 开启时，F16 到 K8V4 的进程峰值 RSS 从 **827.48 降至 768.27 MiB**，工具报告 CPU KV 缓冲从 **51.00 降至 20.72 MiB**。对应 TG32 从 **6.49 到 4.62 tokens/s**。这是单轮长上下文实验。KV 缓冲、RSS 和算术块压缩率是三个不同指标。结果表同时给出 512、2048、4096 三档。[板端内存与速度](kv_long_arm.csv) · [x86 质量](kv_quality.csv)

## Prompt Lookup 的可复现边界

保留 [先前的混合量化分歧记录](../imatrix/lookup.csv)。原设置下，普通提示在第 5 个 token 两条路径的 top-1 排序翻转。复测统一微批大小后，混合模型在 ubatch=1 的两条提示各一次均一致，吞吐下降。本次 F16 用 ubatch=128 进行两条提示各三次，所有 **48 个 token ID** 每组完全相同。重复模式实际 48-token 生成中位速度为 **6.94 → 13.70 tokens/s**。普通提示为 **6.95 → 5.22 tokens/s**。重复模式速度收益限于本次 F16 与提示，附带速度变化不能推广到混合量化或其它输入。[六组 F16 和两组混合对照](lookup_control.csv)

## 复现

```bash
# 在带有 CMake、GCC、Git、Python 的 Linux 环境运行。AArch64 可传本地 KleidiAI 源码。
bash build_rotation.sh /path/to/llama.cpp /path/to/new_work
python3 rotate_gguf.py f16.gguf rotated-f16.gguf
/path/to/new_work/build/bin/llama-quantize f16.gguf plain-q4.gguf Q4_0 6
/path/to/new_work/build/bin/llama-quantize rotated-f16.gguf h32-q4.gguf Q4_0 6
for model in plain-q4.gguf h32-q4.gguf; do
  /path/to/new_work/build/bin/llama-perplexity -m "$model" -f wiki.test.raw -c 512 -b 512 -t 6 --chunks 16 -ngl 0
  /path/to/new_work/build/bin/llama-bench -m "$model" -t 3 -b 128 -ub 128 -p 128 -n 32 -r 3 -ngl 0 -fa off -ctk f16 -ctv f16 -o json
done
bash long_kv.sh /path/to/llama-bench plain-q4.gguf kv-results
bash lookup_retest.sh /path/to/patched-llama-lookup f16.gguf mixed.gguf lookup-results
python3 plot_pareto.py pareto_metrics.csv quantization-tradeoffs.png
```

实测基于 llama.cpp 0.4.1-dev 的本地基线快照，量化参数、语料和硬件说明见上一轮 [项目说明](../imatrix/README.md)。同一公开目录中的 Python 脚本用 NumPy 或 Matplotlib。低比特 KV 类型、设备内核和 First Token 延迟都受具体构建影响，本组基准覆盖预填充后 Decode。本机首 token 探针见下节。

## 预填充开始至首 token

同一 Q4_0 文件，固定 ARM 3 线程、ubatch=256、FlashAttention 开，关闭草稿。使用合成提示与同一个 `llama-lookup` 测从预填充开始到首 token 已采样。计时排除模型加载、客户端和网络。

| 实际提示 token 数 | F16 KV | K8V4 |
|---|---:|---:|
| 508 | 5.745 s | 8.965 s |
| 4092 | 96.649 s | 305.706 s |

每组一次。这块板的这套构建上，K8V4 的内存收益伴随更长的首 token 等待，长提示时差距更明显。不能把本表作服务并发或 TTFT 分位数推断。[首 token 记录](kv_ttft.csv) · [长上下文质量对照](kv_long_quality.csv)

```bash
EDGE_TTFT_PROBE=1 bash build_rotation.sh /path/to/llama.cpp /path/to/probe_work /path/to/kleidiai
bash ttft_long.sh /path/to/probe_work/build/bin/llama-lookup plain-q4.gguf ttft-results
```
