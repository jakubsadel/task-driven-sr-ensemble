# RAMS OCR loss pilot

The pilot compares three frozen OCR training losses and an image-only control on the full RESTORE Stage 2 mixture. The unit of comparison is the same RAMS checkpoint, optimizer state, update count, training sequence and validation tracks. Labels come from the dataset transcription. The official test stays held out. The pilot uses one seed (42).

The study adopted PARSeq after five complete image-only epochs. [Stage 2 OCR decision](restore-training.md#stage-2-ocr-decision-2026-11-30)

## Protocol

1. Train a 12-block RGB RAMS ×2 from scratch on RLPRR using the project's 166/18 split and 100 epochs of 11 AdamW updates. Use the final weights to initialize Stage 2 with a fresh AdamW optimizer.
2. Warm up on the Stage 2 image objective for five epochs. Save the epoch-three and epoch-five RAMS weights and optimizer moments. The training mixture contains 20% real A, 20% real B, 40% LRLPR synth, 5% ELP and 15% UKR. Each epoch draws 3,520 examples in 220 updates of 16. Each arm reuses the frozen FP32 PWC-aligned batches and identical sample order for a given absolute epoch.
3. Continue the common epoch-five checkpoint for ten epochs with one of the objectives below. Evaluate every epoch. Compare relative epochs five and ten, and use the fixed final epoch for the primary result.
4. For a separate timing comparison, activate PP-OCR at absolute Stage 2 epoch three or eight. The late checkpoint comes from the continuing image-only control. All branches retain the corresponding AdamW moments. Compare starts at 3, 5 and 8 at absolute epochs 10 and 13, and inspect outcomes at matched OCR exposure. Repeat the timing comparison for the OCR teacher with the highest main-arm exact match after ten epochs if that teacher is different from PP-OCR. Ties go to lower pooled CER. This follow-up selection uses the same validation set. Timing results apply to the tested readers and seed.

| Arm | Frozen reader and objective |
| --- | --- |
| Image | Masked RGB L1 + 0.1 × Sobel MSE + 0.05 × SR-to-LR consistency + 0.05 × character-weighted L1 |
| PARSeq | Full RGB 128 × 32 bicubic resize, autoregressive character CE conditioned on the GT prefix, including EOS |
| PP-OCR | PP-OCRv6 Medium, CTC against the clean text. For LRLPR Brazilian layout the target also accepts one optional separator after character three. CTC sums the probabilities of the allowed strings before taking the logarithm |
| FastPlate | CCT-S v1 Global, differentiable RGB preprocessing and per-position CE including the padding slots |

Each OCR arm adds its objective to the same image loss. On 32 matched training batches from a separate sampler seed, compute the L2 norms of the two gradients on all trainable RAMS parameters, with no optimizer steps. Set the fixed OCR weight to 0.1 divided by the median of the per-batch OCR-to-image gradient norm ratios. Each timing branch calibrates at its own starting checkpoint. The split, immutable PP-OCR revision, checkpoint hashes, calibration batch names, gradient norms and cosines can be inspected in the split manifest, implementation, tracking and calibration files.

## Measurements and execution

Validate on all 1,000 real A and 1,000 real B tracks every epoch. The primary outcome is the arithmetic mean of the A/B strict exact matches under FastPlate CCT-S v2. Report A and B exact match and corpus CER, plus RGB PSNR, SSIM and LPIPS-Alex. The second reader, European MobileViT, provides an additional architecture because FastPlate v1 and v2 come from the same family. Predictions and plate IDs are written locally to paired per-epoch CSVs. W&B records Stage 2 pilot metrics in `rams-ocr-pilot-seed42`. The RLPRR pretraining run belongs to `restore-rlprr` alongside the other Stage 1 architectures. The analysis uses paired resampling by unique plate to retain all tracks of a plate together.

From the repository root, install the existing project environment with the `ensemble` and `ocr-pilot` extras and make the shared checkpoints available. PP-OCR uses the revision pinned in the loss module and LPIPS requires its pretrained AlexNet backbone. Select the training GPU with `CUDA_VISIBLE_DEVICES`. Run in a fresh output directory to start a new study.

```bash
.venv/bin/python tools/run_rams_ocr_pilot.py --output outputs/rams-ocr-pilot
.venv/bin/python tools/summarize_rams_ocr_pilot.py outputs/rams-ocr-pilot
```

The launcher uses a separate process for each arm, caps each at 7,200 wall-clock seconds including calibration and validation, and resumes completed epochs from the same output directory. The shared RLPRR stage and input preparation can also run separately with `python -m task_driven_sr.training.rams_ocr_pilot rlprr` and `cache` using the same `--output`, followed by the launcher with `--prepared-inputs`. The project account is `task-driven-misr/xtreme-lpr`. [RAMS OCR pilot workspace](https://forge.coreweave.com/task-driven-misr/xtreme-lpr?nw=clpuhrjhgah)
