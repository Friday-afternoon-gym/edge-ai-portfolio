# Edge AI Portfolio

在 Atlas 200I DK A2 上做的两组端侧推理实验，以及一个用于说明数据采集线程与解析逻辑的离线示例。

| 目录 | 关注的问题 | 可核对的结果 |
|---|---|---|
| [Qwen 混合精度量化](qwen-mix/) | 给定额外 12 MiB，如何选择每个权重矩阵的位宽？ | [168 个矩阵的选择](qwen-mix/allocation.csv)与 [ARM 吞吐实测](qwen-mix/arm.csv) |
| [Ascend C 残差加法与 RMSNorm 融合](ascend-add-rmsnorm/) | 保留原有舍入点，能否减少一次中间结果写回和一次启动？ | [三种配置、九次 msprof 采集](ascend-add-rmsnorm/results.csv) |
| [NetCap 通用离线示例](netcap-demo/) | 怎样避免把 ICMP 引用的 UDP 头重复计数？ | [合成帧回归测试](netcap-demo/test.py) |

## 阅读顺序

- 从 [check_row.py](qwen-mix/check_row.py) 检查一个真实权重行，再看 [plan.cpp](qwen-mix/plan.cpp) 如何用动态规划决定精度，最后对照同大小随机方案的困惑度和板端速度。
- 对照 [kernel.cpp](ascend-add-rmsnorm/kernel.cpp) 的分离与融合路径，再看 [main.cpp](ascend-add-rmsnorm/main.cpp) 的数值参考和计时边界。
- [replay.cpp](netcap-demo/replay.cpp) 可以在普通 Linux 主机上运行，只需要 libpcap 和 C++17。

模型推理基准使用 ARM CPU。NPU 部分单独测试自定义算子。各目录列出了输入、版本、复现命令和实验局限。仓库不分发模型、语料或实采报文。实验扩展代码和文档在 AI 辅助下整理。

## 扩展实验

- [imatrix 与非对齐矩阵量化](qwen-mix/imatrix/)，比较五种量化方案并回读实际张量类型。
- [残差加法、RMSNorm 与逐行 INT8 融合](ascend-add-rmsnorm/int8/)，比较分离启动、融合单缓冲和两槽预取。
## 继续阅读

- [Qwen 端侧升级](qwen-mix/advanced/)包含配对 H32 整模、K8V4 长上下文与逐 token 验证的 Prompt Lookup。
- [Ascend C W8A8](ascend-add-rmsnorm/w8a8/)包含纯 Vector、动态 Shape、Cube INT8 和三轮硬件周期分析。
