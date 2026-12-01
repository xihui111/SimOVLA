# SimOVLA

[![CPU 测试](https://github.com/xihui111/SimOVLA/actions/workflows/cpu.yml/badge.svg?branch=main)](https://github.com/xihui111/SimOVLA/actions/workflows/cpu.yml)

在 LIBERO Object 仿真中对 SmolVLA 做在线强化学习后训练。项目基于社区 FlowVLA-RL，冻结视觉语言主干，更新模型内部动作专家及关联投影。重点是实跑闭环、逐回合配对、多 seed 对照与可核验恢复。

[English](README.md) · [复现](docs/reproducibility.md) · [架构与源码](docs/architecture.md) · [实验详情](docs/experiments.md)

## 关键结果

Task0 B6 用七个策略完成 **3,500 个配对评价回合**。Task1 在独立的固定 Test 中，三个训练 seed 分别达到 **65%、65%、70%**，相对原 SFT 的 40% 平均高 **26.67 个百分点**。

| 评价 | 原 SFT | 强化学习后策略 |
| --- | ---: | --- |
| Task0 B6，七模型共 3,500 回合 | 44.0% | 三组 KL 66.4% / 72.0% / 66.2%，三组 NoKL 69.4% / 76.6% / 68.4% |
| Task1 Monitor，各 20 回合 | 11/20 | Task0 KL-S29 12/20，Task1 S17/S29/S43 为 12/20、15/20、16/20 |
| Task1 Test，各 20 回合 | 8/20 | Task0 KL-S29 11/20，Task1 S17/S29/S43 为 13/20、13/20、14/20 |

Task1 三训练 seed 的 Test 均值为 **66.67%**，样本标准差 **2.89 个百分点**；相对 SFT 的平均差值为 **+26.67 个百分点**。每个末点共用 10 个初态与两个评价 seed。相比 SFT，三模型分别新增 5/5/6 个成功，均未丢失原成功。相比 Task0 KL-S29，三组各丢失 3 个成功。Task0 三组 NoKL 相对同 seed KL 的差值分别为 **+3.0、+4.6、+2.2 个百分点**，属于本固定协议的描述统计，不代表全新任务泛化。

## 技术路线与工程结论

- 双路 RGB、本体状态和语言输入 SmolVLA。动作专家 SDE 生成连续动作块，LIBERO 闭环执行。每组同初态四回合，奖励中心化后重打分，GRPO 更新可训练参数。冻结 ODE 评价沿用真实模型和配对协议。[架构图](docs/architecture.md)
- 检查点覆盖 AdamW、RNG 和逻辑进度。独立物理交互账本记录重采、失败和确认控制步。历史 Task1-S17 一次 CUDA 组恢复通过学习器端点核对。[范围](docs/limitations.md)
- Suppress-Z 四案两臂均 2/4，固定三步抑制没有改善成功率，峰值抬升均下降。OMP2 去预热组吞吐 +0.74%，完整 trainer 变慢，按预设门槛保留 OMP4。[实验图表](docs/experiments.md)

## 同初态演示

![实际 LIBERO 回放中的末端轨迹和目标物抬升](assets/demo/paired-trajectory.png)

图取自 D38 真实模拟器回放遥测。new-000 / 45117 中，Task0 KL-S29 在第 137 步成功，SFT 走满 280 步失败。new-019 / 53117 中两路均失败。这两案按诊断目的预选。成功率来自完整固定评价。

## 最小运行

```bash
python scripts/verify_results.py
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[test]"
PYTHONPATH="$PWD/src:$PWD/scripts" python -m pytest -q
python scripts/demo_grpo_signal.py
```

首条命令复算真实评价表，无需 PyTorch 或模拟器。最后一条用实际损失函数验证合成奖励的梯度。真实模型加载、仿真和恢复命令见 [独立复现指南](docs/reproducibility.md)。

[FlowVLA-RL](https://github.com/BlackMirean/FlowVLA-RL)、[SmolVLA](https://arxiv.org/abs/2506.01844)、[LeRobot](https://github.com/huggingface/lerobot) 和 [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) 提供上游实现。项目工作集中在本轮实验、精度与恢复工程、故障诊断和证据分析。[来源和许可](NOTICE.md)
