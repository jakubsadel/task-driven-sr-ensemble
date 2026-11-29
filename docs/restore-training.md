# RESTORE training

The 21 runs combine three architectures (`rams`, `sbfburst`, `fastmagnat`) with the seven variants below. All three use the same SR-Forge trainer. FastMagNAt uses the graph operators from `misr-ocr` and takes nine RGB frames at ×2.

| Variant | SR initialization | Training data | PARSeq CE |
| --- | --- | --- | --- |
| `01_rlprr` | Scratch | RLPRR | Off |
| `02_real_scratch` | Scratch | Real UFPR | On |
| `03_real_pretrained` | Last weights from 01 | Real UFPR | On |
| `04_real_synth` | Last weights from 01 | Real and synthetic UFPR | On |
| `05_full` | Last weights from 01 | Both UFPR sources, ELP and Ukrainian plates | On |
| `06_full_no_ce` | Last weights from 01 | Full mixture | Weight zero |
| `07_full_scratch` | Scratch | Full mixture | On |

## Running a variant

Install the graph and ONNX dependencies from the ensemble installation instructions and download the shared PWC, PARSeq and FastPlate checkpoints with `tdsr-checkpoints --download --set all`. Run commands from the repository root in the Python environment.

```bash
# Inspect a resolved recipe without loading datasets or weights.
tdsr-train --config configs/restore/train.yaml --print-config model=fastmagnat variant=05_full

# Produce the stage-1 weights, then start the full-data variant with a fresh optimizer.
tdsr-train --config configs/restore/train.yaml model=fastmagnat variant=01_rlprr
tdsr-train --config configs/restore/train.yaml model=fastmagnat variant=05_full
```

Set `RESTORE_DATA_ROOT` to the parent of the dataset directories (default `~/datasets`) and `RESTORE_OUTPUT_ROOT` for the results (default `outputs/restore`). For datasets on different drives, use `--paths configs/restore/paths.local.yaml`. Git ignores this local file. It can override individual entries in the `paths` section of [train.yaml](../configs/restore/train.yaml). For example, the file can contain just `ufpr: /data/UFPR-SR-Plates`. To select a GPU, set `CUDA_VISIBLE_DEVICES` and keep the logical device at `cuda:0`.

Hydra composes [model](../configs/restore/model), [variant](../configs/restore/variant), [stage](../configs/restore/stage) and [data](../configs/restore/data) groups. The model sets the microbatch and reference position. The variant selects the stage, data mixture and initialization. The stage supplies the datasets, objectives and validation policy. Shared budgets and paths live in [train.yaml](../configs/restore/train.yaml).

## Sampling and supervision

All runs use seed 42, frozen PWC, FP32, RGB 32 × 72 inputs and 64 × 144 targets. Each optimizer update uses 16 samples. The microbatches are 16 for RAMS, 4 for SBFBurst and 1 for FastMagNAt, with gradient accumulation of 1, 4 and 16 respectively. AdamW uses a fixed learning rate and weight decay of 0.0001 each.

Stage 1 uses the supplied RLPRR seed-42 lists (166 train, 18 validation), 100 epochs and 11 updates per epoch. Stage 2 uses 50 epochs and 220 updates per epoch. The sampler draws equally from the active sources, cycling through shuffled scenes within each source. Each architecture sees the same draws in the same order for a given variant and epoch. Controls 02 and 07 continue for 1,100 updates after epoch 50, giving 55 epochs total.

Real UFPR uses center target `hr-003.png` and LR frames 1, 1, 2, 2, 3, 4, 4, 5, 5. Frame 3 is the common reference. The official `split.txt` assigns scenes to train, validation and test. All stage-2 variants, including real-only runs, read the corrected transcription from `resolved_label` in `paths.ufpr_labels` (the synthetic UFPR export's `hr_selection.csv`). This field preserves the original text for an exact OCR match or fallback and uses the selected one-character PARSeq correction for a near match. Real UFPR training and validation use this same mapping. Synthetic UFPR reads `manifest.jsonl` and checks each exported text and split against its source scene.

The stage-2 training dataset excludes every corrected plate text found in UFPR validation or test from all sources. In the nine-frame export, 73 such texts occur in 105 official training scenes. Filtering them leaves 3,861 real and 3,861 synthetic UFPR scenes. The official validation and test sets retain their original scenes and share 21 corrected plate texts with each other.

ELP reads its nine-frame export from `manifest.jsonl`. The Ukrainian set uses its `restore_manifest.csv` train rows with status `ok`. It generates a repeatable nine-frame burst from each HR image using the degradation profile in [full.yaml](../configs/restore/data/full.yaml).

Stage 1 optimizes masked RGB L1 plus 0.1 × Sobel MSE. Stage 2 adds 0.05 × SR-to-LR consistency and 0.05 × character-weighted L1. YOLO character boxes receive triple pixel weight for ELP and Ukrainian plates. Both UFPR sources use uniform weights over valid pixels. Frozen PARSeq adds CE with weight 0.02 starting at the sixth epoch. Variant 06 sets only that weight to zero. The study's masked L1 is averaged across RGB channels and has weight 1.

## Results and resumption

Each run saves its resolved config, metrics, trainer checkpoints and raw SR weights under `<output_root>/<model>/<variant>/seed-42/`. Variants 03–06 load `<model>_last.pth` from epoch 100 of variant 01 of the same architecture. For stage-2 ablations use `<model>_last.pth` from epoch 50. Controls keep that file and write the epoch-55 weights to `<model>_extended_last.pth`.

Stage 1 selects `best` by RLPRR image loss. In stage 2, frozen FastPlate CCT-S v2 reads each SR output on the official real UFPR validation split. Maximum plate exact match selects the best epoch within the primary budget. Ties go to lower corpus CER and then to the earlier epoch. Metrics include both `plate_exact_match` and `cer`.

Pass `--resume <run_dir>/checkpoint_last.pth` to continue an interrupted primary run. Use `checkpoint_extended_last.pth` for an interrupted control extension. Keep the matching raw SR weights in the same directory as the trainer checkpoint.
