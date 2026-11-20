# 知识库（写给 agent 的"经验手册"）

模型权重固定，要让 agent 知道"这类卡上什么方法有效"，只能把知识放进 context。本目录就是这些知识，按需被 agent 读取。**每个文件都要标注来源与是否已在本机验证**，未验证的数字不得当事实用。

## 计划的文件（均待填，按需要的紧迫程度排序）

| 文件 | 内容 | 状态 |
|---|---|---|
| `h20-hopper.md` | H20 的 SM 数、峰值算力（各精度）、HBM 带宽、L2/共享内存容量；roofline 拐点；与 H100/H200 的差异 | 待查官方规格并核实 |
| `triton-hopper.md` | 平台 Triton 版本支持的 Hopper 特性（TMA、warp specialization、FP8 dot）、常见坑 | 待确认平台版本 |
| `cute-dsl-4.3.5.md` | CuTe DSL 4.3.5 的 GEMM/attention 写法要点、可用的 Hopper 原语（TMA/WGMMA）、示例位置 | 待读官方文档 |
| `cuda-cpp-hopper.md` | CUDA C++ 在 Hopper 上的 wgmma/TMA/cp.async/cluster 用法要点 | 待填 |
| `roofline.md` | 算术强度与瓶颈分类的推导（本仓库 `profile` 用的就是这套） | 待填 |
| `patterns/` | 每类算子的常见优化套路（逐元素融合、flash 式注意力、分组 GEMM、FP8 缩放等） | 随各题推进补充 |
| `pitfalls.md` | 本项目踩过的坑（反作弊、计时、精度） | 随时追加 |

## 写作规则

- 写**具体机制**，不写泛泛建议。
- 每条结论注明：来源（官方文档/论文/本机实测）+ 日期。
- 本机实测得到的结论，附复现方式。
