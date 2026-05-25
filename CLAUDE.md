# CLAUDE.md

本文件为 Claude Code (claude.ai/code) 在本仓库中工作时提供指导。
与用户对话请始终使用中文。

## 项目概述

KT (Knowledge Tracing) 公平性研究项目。研究深度 KT 模型在不同学生行为子群上的预测精度差异。

## 目录结构

- `ms_kt_opt/` — 核心库（模型、数据加载、指标、IRT、BKT）
- `scripts/` — 实验脚本（公平性分析、缓解实验、统计检验等）
- `tools/` — 图表生成和工具脚本
- `results/` — 预计算的实验结果（JSON），按类别分到子目录
- `figures/` — 论文图片
- `paper/` — 论文草稿
- `Datasets/` — 数据集（不在 git 中，需单独下载）

## 环境

- Python 3.13，使用 uv 管理环境：`/home/nemotte/python/torch/.venv/`
- 运行命令：`/home/nemotte/python/torch/.venv/bin/python3`
- 安装包：`uv pip install <pkg>`

## 数据格式

每个数据集在 `Datasets/<name>/` 下包含：
- `train_test/train_all_feature.txt`, `test_all_feature.txt`：每用户 6 行（序列长度、题目 ID、时间戳、尝试次数、作答时间、正确性）
- `graph/ques_skill.csv`：题目-技能映射
- `graph/ques_hierarchy.csv`：题目知识层级
- `encode/`：ID 映射字典
