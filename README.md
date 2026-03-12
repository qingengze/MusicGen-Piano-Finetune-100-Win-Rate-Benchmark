# 🎹 MusicGen-Piano-Finetune: 100% Win Rate Benchmark

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/release/python-390/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/get-started/locally/)
[![Hugging Face Model](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model-yellow)](https://huggingface.co/ChiSasiki/musicgen-piano-finetuned)

本项目包含对 Meta **MusicGen (Small)** 模型进行古典钢琴垂直领域微调的全套流程。通过 150 轮（Epochs）的特训，模型在钢琴音色拟合、和弦行进逻辑以及长序列生成的稳定性上实现了跨越式的提升。

---

## 🚀 核心战报 (Benchmark Results)

我们在包含 **50 首** 未参与训练的验证集曲目（Hold-out Set）上进行了严格的盲测。结果显示，微调模型在所有维度上均实现了对官方原版模型的“降维打击”。

| 指标 (Metric) | 官方 `musicgen-small` | **微调模型 (150 Epochs)** | 提升幅度 (Improvement) |
| :--- | :---: | :---: | :---: |
| **交叉熵损失 (CE Loss)** | 2.8448 | **2.6071** | **-8.36%** 📉 |
| **生成困惑度 (PPL)** | 17.20 | **13.56** | **-21.16%** 📉 |
| **单局胜率 (Win Rate)** | 0.0% | **100.0% (50/50)** | **🏆 绝对碾压** |

> **结论：** 困惑度（PPL）暴降 21.16% 意味着模型在预测下一个钢琴音符时，搜索范围从“极度困惑”缩小到了极小的高概率空间，显著消除了原版模型常见的电噪感与和弦错乱。

---

## 🧠 技术攻坚 (Technical Deep Dive)

本项目在开发过程中，深入挖掘并修复了 `AudioCraft` 框架在评估模式下的多个底层逻辑缺陷，展现了深度学习工程化中的排雷能力：

1.  **Teacher Forcing NaN 陷阱修复：** 修复了在 `compute_predictions()` 时，由于 `Delay Pattern`（交错延迟密码本）导致的边缘无效位污染。通过精准提取 `lm_output.mask` 并进行有效位过滤，彻底解决了评估时 Loss 报 `NaN` 的行业通病。
2.  **数值稳定性调优：** 针对 RTX 4090 硬件特性，实现全链路 FP32 高精度权重转换与条件注入，确保了深层 Transformer 在长序列注意力计算时的数值不溢出。
3.  **零提示掩码优化 (Null Mask Fix)：** 解决了无文本提示（Unconditional）模式下，Cross-Attention 掩码全空导致的 Softmax 除零异常（NaN 传染）。

---

## 💾 模型权重与下载

经过 150 轮特训的权重已托管至 Hugging Face：
👉 **[ChiSasiki/musicgen-piano-finetuned](https://huggingface.co/ChiSasiki/musicgen-piano-finetuned)**

---

## 📂 项目结构

```text
├── config/
│   └── piano_finetune.yaml      # Dora 实验核心配置文件 (LR, Epochs 等)
├── data_prep/
│   └── make_jsonl.py            # 音频切片与数据集清单 (JSONL) 生成工具
├── data_processed/
│   ├── dumb_train.jsonl         # 训练集清单示例
│   └── dumb_valid.jsonl         # 验证集清单示例
├── evaluation/
│   ├── eval_ce_robust.py        # 【核心】50首规模稳健 Loss/PPL 压测脚本
│   ├── eval_lad.py              # 潜空间声学距离续写评测
│   └── generate_compare.py      # A/B Test 自动对比生成工具
└── requirements.txt             # 基于 RTX 4090 验证的依赖环境
