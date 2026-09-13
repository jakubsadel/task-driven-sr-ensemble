# Pretrained components

The binary files live in the [v1.0.0 release](https://github.com/jakubsadel/task-driven-sr-ensemble/releases/tag/v1.0.0), outside the Git history. Run the installer from the repository root:

```bash
tdsr-checkpoints --download --set all
tdsr-checkpoints --verify --set all
```

`manifest.yaml` records the relative installation paths and SHA-256 checksums.

| Directory | Purpose |
| --- | --- |
| `rams/` | Task-tuned RAMS ×2; both temporal windows share one checkpoint |
| `sbfburst/` | Task-tuned SBFBurst ×2; both temporal windows share one checkpoint |
| `magnat/` | Final MagNAt checkpoint used in the fixed-canvas inference branch |
| `pwc/` | Frozen optical-flow network for SR alignment and training |
| `fastplate/` | Four ONNX OCR models and their matching alphabet/preprocessing configurations |
| `parseq/` | Frozen recognizer used only for OCR-aware training |

The default `inference` set includes everything except PARSeq. The `training` set includes PWC and PARSeq; image-only training needs PWC. Dataset files and optimizer checkpoints are not distributed here.

The model implementations and weights retain their upstream terms; see [the third-party notices](../THIRD_PARTY_NOTICES.md).
