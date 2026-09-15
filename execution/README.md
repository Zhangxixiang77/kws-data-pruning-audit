# Execution 目录

可复现执行包——本 track 的主要验证锚点。

## 结构（已就位）

```
execution/
  README.md              # 本文件
  requirements.txt       # 冻结的依赖版本
  reproduce.py           # entry_point：从干净环境重跑主结果（含 --minimal）
  aggregate_results.py   # 审计路径：从 outputs/ 原始产物重算全部 headline 数值
  configs/
    headline.yaml        # 主结果配置（含 expected 值与 tolerance 字段）
  src/                   # 数据集、模型、打分信号实现
  select_data.py         # 全部选择策略（random/top_k/stratified/class_priority/combo）
  compute_scores.py      # GSC 探针打分；compute_scores_esc50.py 为 ESC-50 版
  train_baseline.py      # GSC 训练器；train_esc50.py 为 ESC-50 版
  analyze_scores.py      # 打分分布 / 简并 / 尾部富集分析
  data/
    download.sh          # 公开数据获取（ModelScope 镜像 + 大小校验）
  outputs/               # 实验输出（指标 json、ckpt、选择清单、probe 分数）
```

许可说明：GSC v2 为 CC BY 4.0，ESC-50 为 CC BY-NC 3.0；模型从零训练，
不使用任何预训练权重。

## 复现级别声明

R0：干净环境运行 `reproduce.py --config configs/headline.yaml` 在声明容差
（±1.0pt）内复现主结果；`--minimal` 提供算力受限时的降级验证。

## 纪律

- outputs/ 中的结果由实验脚本生成，禁止手工编辑
- 随机种子固定并记录；每次训练输出对应 config 的哈希
