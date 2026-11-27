# Matmul + Swish + 缩放

## 函数签名

```cpp
extern "C" void solution(const float* input_matrix, const float* weight_matrix, const float* bias, const float scaling_factor, float* output, size_t batch_size, size_t in_features, size_t out_features);
```

四个指针均指向设备内存；缩放因子和三个尺寸按值传入。

## 数据类型与内存布局

输入、权重、偏置和输出元素均为 FP32，缩放因子也是 FP32；尺寸类型为 `size_t`。
令 B、K、N 分别表示 batch_size、in_features、out_features：

- input_matrix：连续行主序 B × K，元素地址为 `b * K + k`。
- weight_matrix：连续行主序 N × K，元素地址为 `n * K + k`；计算时逻辑转置，不要求物理转置。
- bias：长度 N，按输出列广播到所有 batch 行。
- output：连续行主序 B × N，元素地址为 `b * N + n`。

## 数学定义

对每个 `0 ≤ b < B`、`0 ≤ n < N`，先求

`z[b,n] = sum(k=0..K-1, input_matrix[b,k] * weight_matrix[n,k]) + bias[n]`，

再写入 `output[b,n] = scaling_factor * z[b,n] / (1 + exp(-z[b,n]))`。
缩放在 Swish 之后进行，sigmoid 的参数是未缩放的 z。种子实现用 FP32 FMA 累加，随后加偏置、计算 sigmoid 并缩放。

## 全部测试配置

| B | K（In） | N（Out） | scaling_factor |
|---:|---:|---:|---:|
| 128 | 1024 | 512 | 2.0 |
| 256 | 2048 | 1024 | 1.5 |
| 64 | 512 | 256 | 0.5 |
| 512 | 4096 | 2048 | 3.0 |
| 32 | 256 | 128 | 1.0 |

## 计分信息

题面为 practice-2026-11-24 的 Problem C，评测设备为 NVIDIA H20。
基础分为 1000，最高 1500；标程总 GPU 耗时为 0.208339 ms。
得分按 `1000 * min(1.5, 0.208339 / 实测总毫秒数)` 计算并保留四位小数；平台更新标程耗时后会重新计分。

## 题面实现约束

题面明确了 FP32 设备指针接口、输入输出形状、行主序布局及上述计算顺序；未另列精度模式、线程组织、临时内存或算子融合限制。
本仓库要求使用自包含 CUDA C++，只包含 CUDA / 标准库头文件，不使用 Triton、Thrust 或 CUTLASS / CuTe C++ 头文件，不缓存输入或结果。
本次使用共享内存分块 GEMM，并在同一 kernel 中完成偏置、Swish 和缩放；不添加 schedule 段。

## 待人类确认

- 题面文本未给出正确性比较的绝对 / 相对误差容限及输入数值分布，也未说明非有限值的测试要求。
- 题面未说明尺寸是否可能为零、是否还有未列出的 shape，或输入输出是否允许别名；实现对零输出尺寸直接返回，并处理不足整块的边界。
