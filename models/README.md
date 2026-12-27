# ONNX 模型目录说明

本仓库不提交大型模型权重文件（`*.onnx` 已在 `.gitignore` 中忽略）。

请将预训练 [kwai/DouZero](https://github.com/kwai/DouZero) 的 `.ckpt` 权重按如下目录结构准备后，使用导出脚本生成 ONNX 模型：

## 期望目录结构

```text
models/
├── adp/
│   ├── landlord.onnx
│   ├── landlord_up.onnx
│   └── landlord_down.onnx
├── wp/
│   ├── landlord.onnx
│   ├── landlord_up.onnx
│   └── landlord_down.onnx
└── sl/
    ├── landlord.onnx
    ├── landlord_up.onnx
    └── landlord_down.onnx
```

## 从 PyTorch `.ckpt` 导出

在已安装 `torch` 和 `onnx` 的环境中运行：

```powershell
python scripts\export_onnx.py --src-models <DouZero_ckpt根目录> --out-models models
```

其中 `<DouZero_ckpt根目录>` 下需包含 `adp/`、`wp/`、`sl/` 子目录，各自包含 `landlord.ckpt`、`landlord_up.ckpt`、`landlord_down.ckpt`（也可通过环境变量 `DOUZERO_CKPT_DIR` 指定）。

> 提示：若仅运行单元测试，无需放置模型；使用 `allow_untrained=True` 会自动回退到轻量测试评分器。
