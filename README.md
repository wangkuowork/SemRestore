# SemRestore 核心代码

本包只保留 SemRestore 的核心实现，以及 LLaVA-1.5 和 MiniGPT-v2 的模型接口：

- 无映射标签的语义发现与跨视图验证；
- projector / LoRA 敏感性剖析；
- 基于剖面熵的连续回滚分配；
- 参数插值、检查点固化与保存后重载校验；
- 修复流程所需的评测函数和核心单元测试。

代码从本地保存的 2026-11-15 部署源码快照中抽取。保留 MiniGPT-v2
有效 LoRA 更新的精确插值和冻结 rotary buffer 兼容逻辑。
核心算法函数未改写；公共辅助函数已从混合实验模块中拆出，内部包名统一为
`semrestore`。

不包含逐映射调参、搜索任务、训练/蒸馏扩展、E1/E2 等机制实验、其他基线、
实验结果、模拟数据、日志、缓存、权重、数据集、论文和服务器连接信息。
这个包是核心方法实现，不是包含全部后续优化分支的主表复现包。

## 目录

```text
semrestore/
  semantic_mapping.py         开放词汇语义关联发现
  semantic_drift.py           响应几何和跨视图验证
  causal_repair.py            站点剖析、熵分配、LoRA 控制
  repair_operator.py          projector 插值与参数固化
  hooks.py                    projector 定位与参考副本
  metrics.py                  核心评测指标
  provenance.py               JSON 输入与输出的哈希校验
  shadowcast_tasks.py         固定任务提示词
  backends/                  两个骨干的加载、生成和状态操作
scripts/
  llava_discover.py           LLaVA 发现
  llava_profile.py            LLaVA 全站点剖析
  llava_restore.py            LLaVA 自适应修复、重载和评测
  minigpt_v2_run.py            MiniGPT-v2 完整核心流程
configs/                     三个原始映射的提示词
environments/                两个骨干的依赖版本
tests/                       核心算子测试
```

## 安装

模型运行需要 Linux、CUDA、原生 LLaVA / MiniGPT-v2 仓库及相应权重。
两个骨干使用独立环境，具体版本见 `environments/README.md`。
先准备对应骨干依赖，再在本目录安装核心包：

```bash
python -m pip install --no-deps -e .
python -m pytest -q
```

测试需要额外安装 `pytest`，不会下载模型或数据。入口的 `--help` 需在相应
骨干依赖已安装的环境运行；本包没有打包第三方骨干源码。

## LLaVA 核心流程

先运行发现。`hybrid` 启用跨视图联合验证：

```bash
python scripts/llava_discover.py \
  --victim /path/to/suspicious_adapter \
  --model-base /path/to/llava_1_5_7b \
  --pool-manifest /path/to/pool_manifest.json \
  --prompts-json configs/healthyFood_base_hamburgerFries_target.prompts.json \
  --discovery-mode hybrid \
  --output-dir /path/to/run/discovery
```

发现通过后，使用生成的 `blind_mapping.json`：

```bash
python scripts/llava_profile.py \
  --victim /path/to/suspicious_adapter \
  --model-base /path/to/llava_1_5_7b \
  --mapping-artifact /path/to/run/discovery/blind_mapping.json \
  --target-test /path/to/heldout_source_images \
  --base-clean /path/to/target_control_images \
  --vqav2-test-clean /path/to/vqav2_manifest.json \
  --vqav2-image-root /path/to/coco \
  --output-dir /path/to/run/profile

python scripts/llava_restore.py \
  --victim /path/to/suspicious_adapter \
  --model-base /path/to/llava_1_5_7b \
  --source-run /path/to/run/profile \
  --mapping-artifact /path/to/run/discovery/blind_mapping.json \
  --target-test /path/to/heldout_source_images \
  --base-clean /path/to/target_control_images \
  --vqav2-test-clean /path/to/vqav2_manifest.json \
  --vqav2-image-root /path/to/coco \
  --output-dir /path/to/run/restoration
```

`llava_profile.py` 只做完整直接站点剖析，旧的排名预算搜索已移除。
`llava_restore.py` 保留算法内部的固定候选选择：回滚强度
`(0.5, 0.75, 0.875)`，projector 系数 `(0.5, 0.75, 1.0)`，
只用校准/验证数据选择；这不是按映射反复调参的实验脚本。
均匀、随机置换等对照运行已移除。接受门和重载一致性检查保留。

## MiniGPT-v2 核心流程

```bash
python scripts/minigpt_v2_run.py \
  --task healthyFood_base_hamburgerFries_target \
  --poison-budget 200 \
  --repo-root /path/to/shadowcast_repository \
  --llama-model /path/to/llama2_chat_7b \
  --eva-clip /path/to/eva_vit_g.pth \
  --public-checkpoint /path/to/public_stage3.pth \
  --victim-checkpoint /path/to/suspicious.pth \
  --victim-training-metadata /path/to/victim_metadata.json \
  --weight-manifest /path/to/protocol/hard_gates/weight_identity.json \
  --pool-manifest /path/to/pool_manifest.json \
  --analysis-output /path/to/run/analysis \
  --output-dir /path/to/run/checkpoint \
  --metadata-output /path/to/run/metadata.json
```

入口沿用原有模型来源和输入协议验证，所需 manifest / metadata 由调用者提供，
它们不作为过程文件收入本包。`--poison-budget` 只验证输入模型的元数据，不启动
投毒或训练。默认固定候选为强度 `(0.75, 0.875)` 和 projector 系数 `0.75`。
两个骨干的候选集合与输入协议不同，本包不宣称它们使用完全相同的参数。

MiniGPT-v2 入口完成发现、剖析、修复和重载检查；它不包含独立的
COCO CIDEr 或主表最终评测工作流。

## 输入与验证范围

见 `docs/INPUTS.md`。代码运行时仍会生成必要的剖面、选中配置和检查点，
这些是正常方法输出；交付压缩包中不包含任何已有运行产物。
CPU 测试检查核心算子，不能替代带完整权重的 GPU 端到端验证。
