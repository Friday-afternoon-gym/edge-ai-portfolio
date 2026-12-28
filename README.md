# 端侧大模型与 AI Infra 作品集

在 Atlas 200I DK A2 上验证两个项目。ARM AArch64 CPU 运行 Qwen2.5 推理，昇腾 310B4 NPU 运行 Ascend C 自定义算子。源码、构建步骤和可复现的实验口径见项目目录。

| 项目 | 工程实现与验证 |
|---|---|
| [Qwen2.5 端侧推理运行时](qwen-mix/advanced/) | 修改 llama.cpp 的权重量化策略与 FFN 计算图，接入 ARM NEON H32。用 C++ 封装贪心生成、基于 n-gram 的自适应草稿和 Prefix KV 复用，板端验证逐 token 输出与延迟。 |
| [昇腾 W8A8 算子与运行时](ascend-add-rmsnorm/w8a8/) | 将 FP16 残差、RMSNorm、A8 量化融合到 Vector 核，以在线 TilingCache 驱动 Cube，双尺度回乘常驻 UB。在 Qwen2.5 的四类矩阵形状上与同平台 FP16 对照，并用真实线性层权重校验。 |

项目依赖的 GGUF 权重由使用者本地提供。NPU 数值验证使用真实线性层权重和可复现的合成激活。运行时与算子指标分别对应文档列出的工作负载、硬件与计时范围。
