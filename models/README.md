# Models Directory

Stores trained Multi-Task DR Framework artifacts:
- `best_multitask_dr.pt` — PyTorch checkpoint (EfficientNet-B3 shared encoder + DR detection head + 5-grade severity head + 4-lesion U-Net decoder)
- `best_multitask_dr.onnx` — Optional ONNX export for fast cross-platform CPU inference
- `baseline_cls_dr.pt` — Classification-only ablation checkpoint for research comparison
- `class_mapping.json` — Severity grade & lesion channel mappings
- `model_metadata.json` — Architecture, preprocessing spec, and validation/test metrics (QWK, accuracy, F1, AUC, lesion Dice/IoU)

Intermediate checkpoints under `models/checkpoints/` are gitignored.
