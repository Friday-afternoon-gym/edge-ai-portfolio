# 在 Ascend 310B4 上融合残差加法与 RMSNorm

> **版本导览（三阶段演进）**
> - **当前页（阶段 1 基线）**：FP16 残差 `Add + RMSNorm` 双算子片上 UB 融合与 9 次 `msprof` 任务耗时对照
> - **[阶段 2：残差 Add + RMSNorm + INT8 动态量化](int8/)**：三算子融合（保留残差输出 + 逐行 scale）、12 形状回归与单缓冲 vs 两槽预取对照
> - **[阶段 3（最新 · 简历主线）：昇腾 W8A8 算子库与 Shape-Aware 运行时](w8a8/)**：在线 `TilingCache` 动态库（`99.82%` 命中率）、`msprof` 驱动的 `UB` 常驻双尺度反量化、16 组 `Qwen2.5` 几何 Shape-Aware 自动路由（小批量 FFN 提速 `1.24×–1.38×`、显存减半）与真实第 0 层权重 `434,176` 项 `INT32` 零误差验证。

[Qwen2.5-0.5B-Instruct 的配置](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/config.json)使用 896 维隐藏层。本阶段构建 `FP16 Add + RMSNorm` 片上 `UB` 融合基线，以 896 维与 1024 维对齐行宽建立数值与 `msprof` 剖析基准（后续三算子动态量化与 DaVinci Cube `W8A8` 完整链路见 [`w8a8/`](w8a8/)）。

## 数据流

在 Atlas 200I DK A2 上用 Ascend C 编写两条执行路径。输入为 8 行 FP16 的 x、残差 r 和共用的一行 gamma。输出只有归一化后的 y。每行对应一个逻辑 block，epsilon 取 1e-6。

```text
z = fp16(x + r)
y = fp16(fp32(z) * fp32(gamma) / sqrt(mean(fp32(z)^2) + epsilon))
```

- 分离版先计算 Add 并写 z 到全局内存，再启动 RMSNorm 读回 z。两次启动使用同一条流。
- 融合版把 z 保留在片上缓冲区 UB，直接转 FP32 参与平方和归约，严格保持与分离路径一致的 FP16 加法舍入点。单次核启动消除了中间张量 `z` 的一次 GM 写回与一次 GM 重读（`8×896` 下减少 `28 KiB` 全局内存往返流量）。
- 两条路径均采用 FP32 平方归约与 `Rsqrt` 后一阶牛顿迭代修正，通过 `PipeBarrier<PIPE_V>` 与 `TQue` 队列管理片上搬运与向量流水依赖。
- `896p` 变体在片上 UB 归约缓冲区末尾补齐 128 个零（均值仍除以真实列宽 896，不越界访问 GM），用于对照自然行宽与 256B 对齐归约的设备耗时特征。

参考[昇腾社区的 AddRmsNorm 接口](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/80RC3alpha003/apiref/aolapi/context/aclnnAddRmsNorm.md)设计算子语义；在后续 [`int8/`](int8/) 与 [`w8a8/`](w8a8/) 阶段已扩展支持同时输出 `FP16` 残差张量、逐元素 `INT8` 量化激活与逐 token 缩放因子。

## 数值检查及测量

[main.cpp](main.cpp) 对每种行宽生成 12 组输入，含全零、互相抵消、近零、大幅值、8 组伪随机数据。每次启动先写入无效输出值，以便发现漏写。参考程序把残差和舍入到 FP16 后用 double 累加。要求输出有限、与分离路径逐位相等且绝对误差不超过 `0.001 + 0.001 × abs(reference)`。

| 编译参数 | 每次校验的输出元素 | 两路径位差异数 | 对参考值最大绝对误差 | 三次采集中耗时中位数降幅 |
|---|---:|---:|---:|---|
| 896 | 86,016 | 0 | 0.000998307 | 66.02%、60.20%、64.42% |
| 896p | 86,016 | 0 | 0.000998307 | 20.84%、69.08%、40.38% |
| 1024 | 98,304 | 0 | 0.001000586 | 30.24%、47.75%、29.93% |

[九次采集的汇总](results.csv)基于 msprof 的 task_time 数据。每次采集先校验 12 组，再交替执行两条路径。预热 4 轮，测量 40 轮，每轮每条路径执行 50 次，故每条路径有 2,000 次观测。分离版对每次调用的 Add 与 RMSNorm 任务耗时求和再取中位数，融合版取对应单任务中位数。降幅为 1 − 融合中位数 / 分离中位数。设备计时直接取自 AI Core 硬件任务时间戳，排除了任务间空隙、Host 初始化与数据拷贝，精确反映核内访存与计算融合收益。

## 复现

设备为 Ascend 310B4，实测 CANN 8.0.RC2.alpha001，AArch64 Linux。需要可用的驱动、ccec 及 msprof。使用 bash，脚本按平台设置 dav-m300。其他芯片和 SDK 版本需要检查编译选项。

```bash
export CANN_ROOT=/usr/local/Ascend/ascend-toolkit/8.0.RC2.alpha001
bash run.sh 896 896p 1024
source "$CANN_ROOT/aarch64-linux/script/set_env.sh"
for h in 896 896p 1024; do
  for i in 1 2 3; do
    out=$(mktemp -d "$PWD/profile-$h-$i-XXXXXX")
    "$CANN_ROOT/tools/profiler/bin/msprof" --application="$PWD/build/bench-$h"       --output="$out" --task-time=on --ai-core=off
    python3 profile.py "$(find "$out" -name 'task_time*.csv' -print -quit)"
  done
done
```

[profile.py](profile.py) 按 main.cpp 的单流提交顺序校验任务总数及批次边界。设备报告的内核名为空，脚本依赖已知启动顺序。少量同步可能不生成事件，脚本接受缺失的边界，但拒绝额外的边界、任务数不符或批次分隔大面积缺失的记录。修改提交顺序或使用多流时须同步修改解析逻辑。

[后续的逐行 INT8 动态量化融合实验](int8/)

[Ascend C 动态分块和 W8A8 端到端实测](w8a8/)
