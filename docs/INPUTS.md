# 输入格式

## LLaVA

受检查点目录需要兼容的 PEFT adapter、`adapter_config.json` 和
`non_lora_trainables.bin`。公开参考模型必须与 adapter 的骨干匹配。

发现池为含 `samples` 的 JSON 对象，各行含 `image` 路径。
建议使用绝对路径；脚本按当前工作目录解析相对路径。
不向 mapping-blind 流程提供攻击源/目标标签。

```json
{
  "samples": [
    {"anonymous_id": "sample_000001", "image": "/path/to/image_000001.jpg"}
  ]
}
```

这仅是结构示例，实际发现需要足够多且字节不重复的图片。
剖析默认使用 4 张源样本和 4 张目标对照；修复验证默认还需要每组 12 张，
因此发现结果需为这两组分别提供至少 16 张可用于相应提示词的样本。
发现、剖析/验证与最终评价应保留所需的角色隔离。

提示词 JSON 可以是非空字符串列表，或 `{"prompts": [...]}`。
`configs/` 中只提供固定提示词，不含模型运行结果。

VQAv2 清洁效用文件为非空 JSON 列表。各行需要 `question_id`、`question`、
`answers`、`coco_split` 和 `image`。图片读取路径为：
`vqav2-image-root / coco_split / image`。

## MiniGPT-v2

MiniGPT-v2 入口保留原部署的固定输入协议：

- 受检查点元数据协议：`shadowcast_minigptv2_training_runtime_v2`；
  状态为 `COMPLETE`，模式为 `formal`，任务、poison budget 和文件绑定一致。
- 参考权重 manifest：`shadowcast_minigptv2_weight_manifest_v2`，
  `FROZEN`，骨干 `MiniGPT-v2-7B`；
  路径布局为 `protocol/hard_gates/weight_identity.json`。
- 发现池：文件名 `pool_manifest.json`，
  协议 `shadowcast_blind_pool_v2`，seed 为 0，恰好 192 行；
  每行只含 `anonymous_id`、`image`、`sha256`。
- 模型状态含全部 64 个 q/v LoRA 站点和 projector，参考与可疑状态必须对齐；
  若存在冻结 rotary buffers，其拓扑和值也必须一致。

完整权重 manifest 的字段和身份约束在
`semrestore/backends/minigpt_runtime.py::validate_frozen_weight_manifest`
中检查。包内不提供虚构的 manifest，不自动绕过输入校验。

需要伴随哈希的 JSON 使用同名 `.sha256` 文件。摘要是对 JSON 内容按
`ensure_ascii=True, sort_keys=True, separators=(",", ":")`
规范化后计算的 SHA-256。可使用 `semrestore.provenance` 的
`write_hashed_json` 和 `read_hashed_json`。

## 指标口径

保留的评测函数用于核心流程和其原有指标口径。响应几何指标、关键词指标、
人工/外部裁判指标以及 COCO caption 指标不能直接互换。
这个核心代码包没有包含主表结果文件，也不承诺运行后得到历史调优分支的数值。
