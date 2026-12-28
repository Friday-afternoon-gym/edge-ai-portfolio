# 昇腾 NPU W8A8 算子与运行时

本项目在 Atlas 200I DK A2 / Ascend 310B4 / CANN 8.0.RC2.alpha001 上验证一条 W8A8 投影链路。验证包括 Qwen2.5-0.5B 的四类线性层形状、首层线性权重和同平台 FP16 基线。

## 工程实现

- [在线 TilingCache](src/tiling_cache.cpp)按数据类型和 `(M,N,K)` 缓存 CANN 生成的 Cube tiling，首次上传至设备 GM，后续复用设备地址。形状对照基准记录 [32 个计划、17,920 次命中、32 次冷未命中](results/tiling_cache.csv)。动态库与设备核由 [CMake](CMakeLists.txt) 构建。
- [Ascend C kernel](kernels/w8a8_kernels.cpp)将残差加法、FP32 RMSNorm 和逐行 INT8 动态量化融合，接入 Cube 整数矩阵乘与 Vector 回乘。尾核将行、列 scale 搬入 UB，再按整行搬运累加值和输出，减少内层搬运与队列操作。
- [端到端基准](benchmarks/w8a8_runtime_bench.cpp)在同一平台与流上对照 FP16 Add → RMSNorm → FP16 Cube 与 W8A8 链路。310B4 的这组测量采用单核配置。旧版 [16 组动态分块回归](npu_numerical.csv)与[向量广播实测](npu_vector.csv)留作前处理对照。

## 测量

- [16 组时延矩阵](results/fp16_vs_w8a8_qwen_shapes.csv)使用四类真实投影形状和四档 M，输入及权重由基准生成。M=16 时 FFN gate/up 形状 **593.275 → 430.363 μs**，FFN down **761.558 → 614.195 μs**，分别为 **1.38×** 和 **1.24×**，W8 权重含 scale 占用约减半。其余形状以表中结果为准。
- [形状路由复测](results/shape_routes.csv)在每个形状完成数值校验后比较两路延迟，W8A8 至少低 5% 才采用。16 组中有 3 组选择 W8A8，重放所选实现与其参考输出逐项一致。两组 M=16 FFN 复测分别为 **594.893 → 450.857 μs** 和 **746.570 → 623.840 μs**。
- [三轮 msprof](results/msprof_ffn_summary.csv)在 `256×896×4864` 下测得优化后的回乘约 **483–499 μs**。该形状的 W8A8 三任务之和约 **2.54 ms**，FP16 约 **1.81–1.83 ms**。这组数据显示 Cube INT8 更快，整条链路仍受前处理和回乘影响。
- [真实权重校验](results/real_qwen_layer_accuracy.csv)用首层四个真实线性权重和合成激活，FFN-down 使用合成单位 gamma。CPU 以相同 INT8 输入和权重校验 **434,176 个累加值，差异为 0**。最终输出与高精度参考的余弦相似度为 **0.999189–0.999861**。此组 M=64 佳值接近 FP16 耗时，速度结果与 M=16 形状扫描分别报告。

## 复现

在已安装 CANN 的 AArch64 Linux 板端运行，使用含 NumPy 的 Python 和新的输出目录。使用 `EDGE_TIMING_LOCK` 可以与同板其他基准共用互斥锁。

```bash
bash run_v2_pipeline.sh /path/to/qwen2.5-0.5b-instruct-f16.gguf /path/to/new-run
```

构建验证程序、从本地 GGUF 导出测试张量以及采集三轮 msprof 的日志和 CSV 都写入指定运行目录。指标描述单层算子链。
