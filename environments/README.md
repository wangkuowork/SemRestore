# 运行环境

依赖文件来自 2026-11-15 保存的实际部署环境，列出主要 Python 包版本，
不包含操作系统和完整第三方仓库。

- LLaVA：Python 3.12.3，见 `requirements-llava.txt`。
- MiniGPT-v2：Python 3.10.22，见 `requirements-minigpt.txt`。
- 两个骨干分别建环境。Transformers / PEFT 的版本不能直接混用。
- CUDA PyTorch / torchvision 的安装源需要匹配目标机器；先安装相应构建。
- 需要另外准备原生骨干仓库、tokenizer、视觉编码器和公开参考权重。
- 核心 CPU 测试另需 `pytest`。

在准备好的骨干环境中，从包根目录执行：

```bash
python -m pip install --no-deps -e .
python -m pytest -q
```

MiniGPT-v2 加载器保留原部署的仓库 revision、权重和元数据协议校验。
仅安装 Python 依赖不足以完成模型运行，还需提供匹配的模型输入。
