# RESTORE training

The study combines RAMS, SBFBurst and FastMagNAt with eight variants per architecture. This gives three Stage 1 runs and 21 Stage 2 runs. Each Stage 2 epoch draws 3,520 scenes. Percentages below are sampler quotas.

| Variant | SR initialization | Training data per epoch | PARSeq CE | Epochs |
| --- | --- | --- | --- | ---: |
| `01_rlprr` | Scratch | RLPRR | Off | 100 |
| `02_a_real_scratch` | Scratch | A real 100% | On | 50 + 5 |
| `03_a_real_pretrained` | After 01 | A real 100% | On | 50 |
| `04_ab_real` | After 01 | A real 50%, B real 50% | On | 50 |
| `05_real_synth` | After 01 | A real 25%, B real 25%, LRLPR synth 50% | On | 50 |
| `06_full` | After 01 | A real 20%, B real 20%, LRLPR synth 40%, ELP 5%, UKR 15% | On | 50 |
| `07_full_no_ce` | After 01 | Same as 06 | Weight zero | 50 |
| `08_full_scratch` | Scratch | Same as 06 | On | 50 + 5 |

## Running a variant

Install the graph and ONNX dependencies from the ensemble installation instructions and download the shared PWC, PARSeq and FastPlate checkpoints with `tdsr-checkpoints --download --set all`. Run commands from the repository root in the Python environment.

```bash
# Inspect a resolved recipe without loading datasets or weights.
tdsr-train --config configs/restore/train.yaml --print-config model=fastmagnat variant=06_full

# Produce the stage-1 weights, then start the full-data variant with a fresh optimizer.
tdsr-train --config configs/restore/train.yaml model=fastmagnat variant=01_rlprr
tdsr-train --config configs/restore/train.yaml model=fastmagnat variant=06_full
```

Set `RESTORE_DATA_ROOT` to the parent of the dataset directories (default `~/datasets`) and `RESTORE_OUTPUT_ROOT` for the results (default `outputs/restore`). For datasets on different drives, use `--paths configs/restore/paths.local.yaml`. Git ignores this local file. It can override individual entries in the `paths` section of [train.yaml](../configs/restore/train.yaml). For example, the file can contain just `lrlpr: /data/LRLPR-26`. To select a GPU, set `CUDA_VISIBLE_DEVICES` and keep the logical device at `cuda:0`.

Hydra composes [model](../configs/restore/model), [variant](../configs/restore/variant), [stage](../configs/restore/stage) and [data](../configs/restore/data) groups. The model sets the microbatch and reference position. The variant selects the stage, data mixture and initialization. The stage supplies the datasets, objectives and validation policy. Shared budgets and paths live in [train.yaml](../configs/restore/train.yaml).

Pass `paths.tracking.enabled=true` to log to the W&B project `task-driven-misr/xtreme-lpr`. The Stage 1 group `restore-rlprr` contains `rams-rlprr`, `sbfburst-rlprr` and `fastmagnat-rlprr`. Stage 2 runs go to group `restore-stage2` as `<model>-<variant>`, for example `sbfburst-06_full`. Each run records its seed in the configuration. For the KP Labs Ray cluster and the RAu5 fleet, see [RESTORE on clusters](restore-cluster.md).

## Sampling and supervision

All runs use seed 42, frozen PWC, FP32, RGB 32 × 72 inputs and 64 × 144 targets. Each optimizer update uses 16 samples in Stage 1 and 32 in Stage 2. The microbatches are 16 for RAMS, 8 for SBFBurst and 4 for FastMagNAt, with gradient accumulation of 1, 2 and 4 in Stage 1 and 2, 4 and 8 in Stage 2. The RLPRR pretraining used microbatch 4 for SBFBurst and 1 for FastMagNAt, with the same effective batch. On the RTX 4090 a FastMagNAt update of 16 scenes takes 1.24 s with microbatch 4 instead of 2.14 s with microbatch 1. An SBFBurst update with PARSeq takes 0.49 s with microbatch 8 instead of 0.57 s with microbatch 4. Validation uses the training microbatch of each architecture, never a larger one. Against single-scene validation, this reduces the time per scene by a factor of 2–4. On 128 validation scenes, exact match and the image metrics agreed with single-scene validation to within numerical noise. CER differed by at most one character in about 900. AdamW uses a learning rate and weight decay of 0.0001 each. The `schedule` group sets the learning-rate schedule, and each stage picks its default. Stage 1 keeps the rate `constant`. Stage 2 uses `wsd`: the rate stays at 0.0001 for 80 epochs (`study.stable_epochs`) and then falls linearly to 1e-6 in epoch 100, so every variant decays in the same epochs. On RAMS 06_full at batch 32, this decay over the last 20 % of the epochs beat the constant rate by 1.9 points of exact match at epochs 96–100 and a cosine decay over the whole run by 4.9 points. Decaying from epoch 75 gave the same result, and decaying from epoch 50 gave no gain. `schedule=constant`, `cosine` and `cooldown` remain available. Schedules step once per epoch after validation. [Schedules](../configs/restore/schedule)

Stage 1 uses the supplied RLPRR seed-42 lists (166 train, 18 validation), 100 epochs and 11 updates per epoch. Stage 2 uses 100 epochs and 320 updates per epoch, about 1.02 million samples per run. The sampler draws exact per-source quotas and shuffles the scenes using the same seed across architectures. The full mixture draws 2,048 real A, 2,048 real B, 4,096 pooled LRLPR synth, 512 ELP and 1,536 UKR scenes per epoch. Controls 02 and 08 train the same 100 epochs from random weights. They do not make up the 1,100 RLPRR updates of the pretrained variants, which amount to 1.7 % of the Stage 2 samples. If a comparison turns out close, a control can still get more updates (see the end of this section).

The real LRLPR loader reads official plate texts and track assignments from the v1 CSV. Scenario A uses PNG and B uses JPEG. Both use HR3 as the target and LR3 as the reference in the nine-frame sequence 1, 1, 2, 2, 3, 4, 4, 5, 5. SBFBurst and FastMagNAt move the reference to the first slot. RAMS keeps it in slot five.

LRLPR synth, ELP and UKR read their nine-frame offline exports. LR5 is their reference. The loader checks LRLPR synth against the source track, label, scenario and HR3 in the training split. Every training source excludes plates reserved for LRLPR validation and test. YOLO boxes come from the ELP and UKR export manifests. [LRLPR and UKR exports](lrlpr-synthesis.md)

Stage 1 optimizes masked RGB L1 plus 0.1 × Sobel MSE. Stage 2 adds 0.05 × SR-to-LR consistency and 0.05 × character-weighted L1. YOLO character boxes receive triple pixel weight for ELP and Ukrainian plates. All LRLPR sources use uniform weights over valid pixels. The study's masked L1 is averaged across RGB channels and has weight 1.

### Stage 2 OCR decision (2026-11-30)

For the OCR-enabled variants, train epochs 1–5 with the image objective alone. **Starting with epoch 6**, add frozen PARSeq with a weight per architecture: **0.002** for RAMS and **0.003** for SBFBurst and FastMagNAt, the same for every mixture. Each weight brings the OCR gradient to about 12% of the image gradient; see the calibration below. PARSeq receives the full 128 × 32 RGB image and predicts each character from the preceding ground-truth characters. The pilot and Stage 2 both average cross-entropy over each plate's characters and EOS, then over plates. Variant 07 is the image-only control. [Stage 2 recipe](../configs/restore/stage/finetune.yaml) · [Shared PARSeq implementation](../task_driven_sr/training/parseq.py)

After five image-only epochs on the full mixture, the RAMS pilot measured the gradient of each objective with respect to the trainable RAMS parameters on 32 batches. The median ratio of unweighted OCR to image gradient norms was 62.38. The pilot used 0.001603 to target 10%. Applying the study weight of 0.002 to those measurements gives 12.48%. [Pilot protocol](rams-ocr-pilot.md)

On 2026-12-02 the same measurement was repeated for all three architectures on the final Stage 2 recipe: batch 32, 320 updates per epoch, registered HR3 and the shift-tolerant pixel losses. Each architecture first trained five image-only epochs of variant 06 from its RLPRR weights. RAMS used epoch 5 of a 100-epoch run of this recipe. The gradients accumulated over the training microbatches. The 32 batches of 32 scenes were drawn with sampler seed 1719, as in the pilot. On the pilot's epoch-5 RAMS weights this procedure reproduced the pilot's batches and its median, 62.38. The table gives train mode. Because of edge dropout, FastMagNAt's eval mode differs: its median is 44.80 and its share at 0.003 is 13.4%. For RAMS and SBFBurst the two modes agree.

| Model | Median OCR/image ratio | Interquartile range | Weight for 10% | Weight | OCR share | Median cosine |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RAMS | 59.87 | 51.5–78.0 | 0.00167 | 0.002 | 12.0% | 0.02 |
| SBFBurst | 41.38 | 30.9–55.2 | 0.00242 | 0.003 | 12.4% | 0.11 |
| FastMagNAt | 40.65 | 32.4–54.1 | 0.00246 | 0.003 | 12.2% | 0.09 |

The study sets the weights with a whole-number mantissa so that every architecture gets about the same OCR share, 12%. RAMS keeps the weight used in its recipe tests. The `misr-ocr` rounding of each 10% weight to a mantissa step of 0.5 would give 0.0015, 0.0025 and 0.0025 (9.0%, 10.3% and 10.2%). The per-batch spread of the ratio, an interquartile range of roughly ±30%, is larger than either difference. The weights are set as `parseq_weight` in [configs/restore/model](../configs/restore/model).

A first calibration on 2026-12-01 used the earlier recipe: batch 16, 220 updates per epoch, unregistered HR3 and pixel losses without shift tolerance. It gave medians of 56.86, 49.85 and 35.09, and weights of 0.002, 0.002 and 0.003 for 10%. Batch 32 alone raises the RAMS median on the same epoch-5 weights from 56.76 to 59.87.

The same batches also break down the image objective. The table gives medians after five epochs for RAMS / SBFBurst / FastMagNAt. The share is the term's gradient norm divided by the norm of the whole image gradient, so shares do not add up to 100%.

| Term (weight) | Share of the image gradient | Cosine with masked L1 |
| --- | --- | --- |
| `masked_l1` (1.0) | 78% / 90% / 76% | 1 |
| `sobel_mse` (0.1) | 29% / 27% / 15% | 0.47 / 0.27 / 0.38 |
| `sr_lr_consistency` (0.05) | 15% / 16% / 22% | −0.25 / −0.41 / 0.64 |
| `char_l1` (0.05) | 4% / 5% / 4% | 0.85 / 0.88 / 0.94 |

- **Consistency:** at the start of Stage 2 this term points along L1, with cosines of 0.76–0.97. In the first calibration, after five epochs it pointed against L1 for all three architectures, with cosines of −0.56, −0.44 and −0.40. With registered targets this holds only for RAMS and SBFBurst. For FastMagNAt it points along L1. The LR reference differs from the downsampled HR in brightness, contrast, blur and JPEG. On real LRLPR it is also a separate photograph. Against the LR reference, the HR target itself scores a median L1 of 0.155, while the SR scores 0.08–0.09.
- **Character L1:** for LRLPR scenes, which have no character boxes, this term equals masked L1 without the shift tolerance. Hence its cosines with masked L1 are 0.85–0.94 rather than 1. The character boost for ELP and UKR does not change its direction.

On 2026-12-01 the study decided to keep all weights unchanged.

Run the measurement with `python -m task_driven_sr.training.ocr_calibration --weights <model>_last.pth --output calibration.json -- model=<model>`. [Calibration](../task_driven_sr/training/ocr_calibration.py)

### Registered HR targets and shift-tolerant pixel losses (2026-12-01)

In LRLPR, LR and HR are separate crops of the same plate. The loader letterboxes each crop onto its canvas, so on the 64 × 144 canvas the HR3 plate is about 9% larger than in the upscaled LR3 reference (Scenario A, both axes) and up to several pixels off. Plain pixel losses against such targets reward blur. The first Stage 2 runs became more washed out with every epoch. UFPR, used in the XLPSR challenge, has the same mismatch. The challenge recipe tolerated it with a shift-tolerant loss.

- **Registration.** [lrlpr_registration](../task_driven_sr/training/lrlpr_registration.py) gives every real training and validation HR3 one transform onto the LR3 geometry, with horizontal and vertical scales and a shift (4 parameters). A global transform cannot reshape characters, unlike dense flow: the challenge's PWC teacher flow lowered PARSeq exact match from 15.5% to 5.7%. Scenario A starts from a least-squares fit to the annotated plate corners, which grayscale NCC refines at LR resolution within ±0.03 scale and ±1.5 px. Scenario B has no corners, so a coarse-to-fine NCC search is bounded to scales 0.72–1.05 / 0.78–1.10 and shifts of 20 × 12 px. Over all 20,000 scenes, median NCC rises from 0.63 to 0.89 (A) and from 0.66 to 0.91 (B). The A corner error falls from 5.4 to 2.5 px, with a 90th percentile of 12.0 → 3.4 px, and no scene gets worse. The loader warps each HR3 once from the original image and moves its valid mask with it. The transforms are in `registration/v1/hr3_to_lr3.csv` (`paths.lrlpr_registration`).
- **Pixel losses.** Stage 2 wraps masked L1 and Sobel MSE in `CorrectedLoss(border=3, do_correction=false)`. Each image takes its best whole-image shift within ±3 px, which absorbs the 1–2.5 px left after registration. `study.pixel_shift_border=0` restores plain losses. SR-to-LR consistency, character L1 and PARSeq stay unchanged. Stage 1 keeps plain losses because RLPRR pairs are aligned.

A RAMS test compared the two together with two options of the challenge recipe: variant 06, 30 epochs of 320 updates, seed 42, validation on registered HR3. The options are a legible HR (`hr_choice=legible`: FastPlate picks another HR frame when it misreads HR3; this changes 12% of A and 4% of B tracks) and the challenge's scene-consistent LR degradation (`lr_degradation=${lr_degradation_profile}`: blur, contrast, brightness and gamma on real LR). The table reports epoch 30, with the mean over epochs 26–30 in brackets. The XLPSR development set (39 sequences) uses the submission input path and averages windows s0 and s1.

| Run | Exact A / B [%] | CER | LPIPS | Challenge score (LRLPR) | Challenge score (XLPSR dev) |
| --- | --- | ---: | ---: | ---: | ---: |
| Plain losses, no registration | 12.8 / 8.5 | 0.439 | 0.389 | 0.334 (0.324) | (0.458) |
| **Registration + border 3** | **29.2 / 26.5** | **0.261** | **0.129** | **0.607 (0.592)** | **(0.528)** |
| + legible HR | 31.6 / 26.3 | 0.258 | 0.130 | 0.609 (0.591) | (0.528) |
| + LR degradation | 14.6 / 21.4 | 0.349 | 0.158 | 0.474 (0.454) | (0.506) |
| + legible HR + LR degradation | 16.5 / 21.9 | 0.329 | 0.154 | 0.502 (0.471) | (0.509) |

The study adopts registration with border 3, keeps HR3 and leaves the LR degradation off. The legible HR did not change the epoch 26–30 means, and its FastPlate-based selection would tie the training targets to the evaluation reader. Both options remain available and disabled by default.

## Results and resumption

Each run saves its resolved config, metrics, trainer checkpoints and raw SR weights under `<output_root>/<model>/<variant>/seed-42/`. Variants 03–07 load `<model>_last.pth` from epoch 100 of variant 01 of the same architecture. For Stage 2 ablations use `<model>_last.pth` from epoch 100. At the end of the constant-rate phase, after epoch 80, each Stage 2 run also keeps `checkpoint_stable.pth` and `<model>_stable.pth`.

RESTORE saves SR weights after every epoch under `epochs/001.pth`, `epochs/002.pth` and so on. With an archive disk configured on WSL, each completed file is copied to that disk and checked with SHA-256 before its WSL copy is replaced by a symlink. During training the weights are in a staging directory beside the final archive. After archival the same links point into the final run directory. Each epoch includes the trainable parameters and all model buffers. Frozen SR parameters are stored once in `epochs/frozen.pth` when present. Use `task_driven_sr.training.checkpointing.load_epoch_weights(path)` to reconstruct the full SR state dict. W&B receives the best, final and stable snapshots at the end of training. Each snapshot consists of the raw SR weights and the trainer checkpoint for resuming.

When `D:\RESTORE\checkpoints` exists on the training machine, completed W&B runs are copied there under `<group>/<run-id>__<run-name>-seed<seed>/`, for example `restore-rlprr/pqztxmuq__sbfburst-rlprr-seed42/`. The run ID distinguishes repeated training runs. The original W&B name, ID, group and project path are recorded in `wandb-run.json`. Untracked runs use `<model>/<variant>-seed<seed>/`. The archive includes the resolved configuration, validation and training metrics, epoch weights and full checkpoints. Each copy is verified against SHA-256 before publication. Set `RESTORE_ARCHIVE_ROOT` to select a different disk or pass `paths.archive_root=null` to disable copying. To archive an existing run, execute `python -m task_driven_sr.training.archive RUN_DIR ARCHIVE_ROOT`.

Stage 1 selects `best` by RLPRR image loss. Every Stage 2 variant evaluates the same 1,000 real A and 1,000 real B tracks each epoch. Frozen FastPlate CCT-S v2 reads each SR once. The validation record contains `plate_exact_match_A`, `plate_exact_match_B`, `cer_A` and `cer_B`. The `plate_exact_match` used for `best` is the arithmetic mean of the two scenario exact matches. Ties go to lower pooled corpus `cer` (total edits divided by total GT characters), then the earlier epoch. The record also contains the XLPSR challenge score (`challenge_score`, `challenge_score_A`, `challenge_score_B`). As in the challenge rules, each character scores +2 when correct at its position, 0 when left as `_` and −1 when wrong or surplus. The score is divided by its maximum, two points per ground-truth character, so it ranges from −0.5 to 1. As in the challenge submission, characters below a FastPlate confidence of 0.25 count as `_`. Exact match and CER use the plain reading. The official test B is held for final evaluation.

Validation also records per-scene RGB PSNR (dB), SSIM and LPIPS-Alex, averaged over scenes as `psnr`, `ssim` and `lpips`. Stage 2 adds separate means with suffixes `_A` and `_B`. These reporting metrics carry zero loss weight. The reference is the ×2 pseudo-GT in Stage 1 and the registered HR3 in Stage 2, compared pixel to pixel without shift tolerance. The official LRLPR test B only supplies LR images and text GT, so these image scores are available on validation.

Both images are clipped to [0, 1] on the common 144 × 64 canvas, using the loader geometry without additional registration. PSNR uses the valid RGB MSE with a floor of 10⁻¹² (120 dB for identical images). SSIM uses an 11 × 11 Gaussian window and the eroded valid mask. LPIPS averages the spatial AlexNet v0.1 distance over valid positions. Invalid input pixels in both images are filled with the same neutral gray to prevent differences in padding from entering the feature extractor. The LPIPS package supplies the calibrated linear weights and loads the ImageNet AlexNet backbone from the torchvision cache or downloads it on first use.

The Stage 2 OCR training target is the manifest transcription. PARSeq receives the reconstructed SR image and cross-entropy is computed against the encoded ground-truth sequence. HR3 supplies the image reference.

Pass `--resume <run_dir>/checkpoint_last.pth` to continue an interrupted run. Keep the matching raw SR weights in the same directory as the trainer checkpoint. To give a finished Stage 2 run k more epochs at the constant rate, start a new run from its stable state: pass `--resume <run_dir>/checkpoint_stable.pth`, `study.stable_epochs=<80 + k>`, `study.finetune_epochs=<100 + k>` and a new `output_dir`. The new run trains epochs 81 to 100 + k and decays over the last 20, with the optimizer state of epoch 80. A run without `<run_dir>`, for example from a cluster, restores both files from its W&B run files or the D archive.

## LRLPR-26 split

Build the scene manifest before generating bursts. Run from the repository root with the extracted official dataset.

```bash
uv run python task_driven_sr/training/lrlpr_split.py ~/datasets/LRLPR-26 ~/datasets/RESTORE_LRLPR26/splits/v1/lrlpr.csv
```

Each row identifies a source directory relative to the dataset root, its scenario, layout, trimmed official plate text, split and membership in the earlier 512-scene diagnostic. All occurrences of a plate stay together. The diagnostic plates stay in training. The official test takes precedence for the single overlapping plate, `MIQ4C10`. Its training track is marked `excluded_test_overlap`. Generate synthetic frames only for rows with `split=train`.

| Scenario | Training scenes | Validation scenes (Brazilian / Mercosur) | Official test scenes |
| --- | ---: | ---: | ---: |
| A | 9,000 | 1,000 (500 / 500) | 0 |
| B | 8,999 | 1,000 (200 / 800) | 3,000 |

The v1 CSV has SHA-256 `43acd23fce28939345cd2aa19ce1d4c41a0c02bae7db6c9b4fbb609ccde19e06`. The official test provides five real LR frames and a transcription per track for evaluating recognition.
