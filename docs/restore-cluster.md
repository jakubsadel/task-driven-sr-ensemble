# RESTORE on clusters

The KP Labs Ray cluster and the RAu5 fleet (SkyPilot) use the same Hydra recipes as a local machine. The difference is storage. A job reads its data from one bundle on a read-only NAS share, and its disk disappears when the job ends. So each epoch also goes to W&B, where it stays until it has been archived on drive D. This approach follows `misr-ocr`.

| Piece | Where |
| --- | --- |
| Launcher of one run, shared by both clusters | [tools/cluster/train.sh](../tools/cluster/train.sh) |
| Packages: PyTorch 2.8 with CUDA 12.8 wheels | [tools/cluster/requirements.txt](../tools/cluster/requirements.txt) |
| Data bundle | [tools/cluster/build_bundle.sh](../tools/cluster/build_bundle.sh) |
| Code bundle (fleet) | [tools/cluster/build_code.sh](../tools/cluster/build_code.sh) |
| Ray job (`probe`, `train`) and W&B key sealing | [tools/ray/job.sh](../tools/ray/job.sh), [tools/ray/seal_wandb_key.py](../tools/ray/seal_wandb_key.py) |
| Fleet managed job | [fleet/restore-train.yaml](../fleet/restore-train.yaml) |
| Epoch uploads, resume, archiving and pruning | [task_driven_sr/training/wandb_epochs.py](../task_driven_sr/training/wandb_epochs.py) |

## Common to both clusters

### Data bundle

```bash
bash tools/cluster/build_bundle.sh restore-bundle-20261201-reg /mnt/d/RESTORE/cluster
```

The bundle is about 2.5 GB. It contains:

- RLPR-v2, LRLPR-26 and the v1 split;
- the v1 registration of the real LRLPR HR3 targets to LR3, which Stage 2 requires;
- LRLPR synth v5, UKR synth v5 and ELP;
- the PWC, PARSeq and FastPlate CCT-S v2 checkpoints;
- the AlexNet backbone of LPIPS;
- `rlprr/<model>_last.pth` from the three RLPRR pretraining runs.

Copy the `.tar` and its `.sha256` to each cluster's NAS directory. The job checks the tar and every extracted file against SHA-256. A new bundle needs a new name, passed through `RESTORE_BUNDLE` on Ray or `BUNDLE` on the fleet. The default is `restore-bundle-20261201-reg`. The older `restore-bundle-20261201` lacks the registration, so Stage 2 cannot run from it.

### Runs and epochs in W&B

Stage 2 runs log to `task-driven-misr/xtreme-lpr` in group `restore-stage2` and are named `<model>-<variant>`, for example `sbfburst-06_full`. Stage 2 initializes from the RLPRR weights in the bundle. Local disk archiving is disabled on the clusters.

After every epoch, [tools/cluster/train.sh](../tools/cluster/train.sh) uploads one version of the artifact `restore-epochs-<run id>` and waits until W&B has stored it. Each version contains:

- `NNN.pth`: the trainable SR weights of that epoch, numbered from 1, as in the local `epochs/` folder;
- `frozen.pth`: the frozen PWC weights, which W&B stores only once for all versions;
- `checkpoint.pth`: the resume state of that epoch.

The aliases `epoch-NNN`, `latest` and `best` mark versions. When an upload fails, training continues and the epoch is uploaded again at the end of the run. If an epoch is still missing then, the job ends with an error. At the end of a run, W&B also receives the usual `best` and `last` run files.

`RESTORE_RUN_ID` fixes the W&B run ID. If that run already has epoch uploads, the launcher downloads the `latest` and `best` versions and recreates `checkpoint_last.pth`, `checkpoint_best.pth` and the matching SR weights. Training then continues from the latest epoch in the same W&B run. To get a new ID, run `python -c "from wandb.sdk.lib.runid import generate_id; print(generate_id())"`.

### Archiving and cleaning W&B

Epoch artifacts take up space in W&B: about 21 MiB per SBFBurst epoch plus the resume state. After runs have finished, copy them to drive D and then remove their epoch versions from W&B.

```bash
# Download every epoch and the best/last run files, verify, and write sha256.json.
python -m task_driven_sr.training.wandb_epochs archive --group restore-stage2
# Compare every version with the archive; --apply deletes the versions.
python -m task_driven_sr.training.wandb_epochs prune --group restore-stage2
python -m task_driven_sr.training.wandb_epochs prune --group restore-stage2 --apply
```

`archive` skips runs that are still running. It fails when an epoch is missing or when the published final weights differ from the last epoch. A run branched from another run's epoch (below) uploads only the epochs after it: pass `--first-epoch <that epoch + 1>`. Runs land in `/mnt/d/RESTORE/checkpoints/<group>/<run id>__<name>-seed42/`, the same layout as local runs. Each folder contains `epochs/NNN.pth`, `epochs/frozen.pth`, the best and last weights and checkpoints, `config_resolved.yaml`, `wandb-run.json` and `wandb-history.jsonl`. To restrict either command to particular runs, add `--run <id>`, repeated as needed.

`prune` checks the archive again before touching W&B. It refuses to delete when any version differs from the archived file. The `best`, `last` and `stable` run files stay in W&B.

## KP Labs Ray cluster

The code reaches the workers as the `working_dir` of `rayrun`. The data bundle comes from the NAS share `Projekty ML`, by default from `/media/ml_projects/Deforestration/xlpsr` (`RESTORE_NAS`), which is `\\mldisk.kplabs.pl\Projekty ML\Deforestration\xlpsr` on Windows.

1. Install `rayrun` locally, with the same tag as in `runtime_env.yaml`, and install the `ray` extra of this project: `uv pip install -e ".[ray]"`.
2. Keep `runtime_env.yaml` in the repository root. Git ignores it because the `rayrun` line contains the GitLab token. It sets `working_dir: .`, excludes `outputs/`, `checkpoints/` and weights, and lists the packages of `tools/cluster/requirements.txt` plus `rayrun`. When you change the requirements, change both files.
3. On each worker pod, run the probe. It creates the pod's RSA key in `/tmp/jsadel-restore`, prints the public half, the package versions and the GPU, and checks the bundle on the NAS.

   ```bash
   rayrun --node-group kp-desktops13 -- bash tools/ray/job.sh probe
   ```

   Save the printed PEM block, for example as `tools/ray/kp-desktops13.pem`. Git ignores it. Then seal your W&B key with it:

   ```bash
   python tools/ray/seal_wandb_key.py tools/ray/kp-desktops13.pem
   ```

   The command line of a job is visible on the dashboard. Only the pod holding the private key can read this ciphertext. If the pod's `/tmp` is cleaned, run the probe again and reseal the key.

4. Pass the sealed key and one or more `<model>:<variant>` pairs. The job runs them in order. Overrides after `--` apply to every run.

   ```bash
   rayrun --node-group kp-desktops13 --num-gpus 1 -- \
       bash tools/ray/job.sh train "<sealed key>" sbfburst:06_full sbfburst:07_full_no_ce
   ```

To continue a lost run, submit it again on its own with the ID of its W&B run:

```bash
rayrun --node-group kp-desktops13 --num-gpus 1 -- \
    env RESTORE_RUN_ID=<run id> bash tools/ray/job.sh train "<sealed key>" sbfburst:06_full
```

To branch a new run from an epoch of a finished run, for example an LR cooldown from a constant-LR run, give the new run its own ID and name the source with `RESTORE_INIT_FROM=<W&B run id>:<epoch>`. `tools/cluster/train.sh` then starts from that epoch's uploaded weights, optimizer and RNG state (`wandb_epochs restore --epoch`). A restarted job continues the new run's own uploads instead. With `schedule=cooldown` the LR decays linearly from its initial value to 1e-6 over the remaining epochs; set `lr_scheduler.params.total_iters` to their number minus one:

```bash
rayrun --node-group kp-desktops13 --num-gpus 1 -- \
    env RESTORE_RUN_ID=<new run id> RESTORE_INIT_FROM=<source run id>:50 bash tools/ray/job.sh train "<sealed key>" \
    rams:06_full -- schedule=cooldown lr_scheduler.params.total_iters=49 paths.tracking.name=<name>
```

## RAu5 fleet (SkyPilot)

Each run is a managed job, so SkyPilot restarts it after a node failure. The fixed `RUN_ID` lets a restart continue from the latest uploaded epoch. The API server rejects uploads with 502, so the job reads code and data from the read-only NAS storage `restorenas-superresolution/xlpsr`. On the share this is `\\157.158.77.125\main\Datasets\SuperResolution\xlpsr`. Follow the fleet guide for VPN, the client in `~/fleet-env` and `sky api login`.

1. Commit the code to run, pack it, and copy both tars with their `.sha256` files to the share:

   ```bash
   bash tools/cluster/build_code.sh /mnt/d/RESTORE/cluster   # prints restore-code-<sha>
   ```

2. Launch one job per run. The W&B key travels as a SkyPilot secret.

   ```bash
   export WANDB_API_KEY=...
   sky jobs launch -n sbfburst-06_full fleet/restore-train.yaml --secret WANDB_API_KEY \
     --env CODE=restore-code-<sha> --env MODEL=sbfburst --env VARIANT=06_full \
     --env RUN_ID=$(python -c "from wandb.sdk.lib.runid import generate_id; print(generate_id())")
   ```

   The job requests an RTX 5090. To use a different GPU, pass `--gpus`. Setup builds a venv with the cluster packages on the NGC 25.06 image. It uses the PyPI CUDA 12.8 wheels, because the PyG and CuPy wheels are built against them, and replaces OpenCV with the headless build because the image has no libGL. Follow jobs with `sky jobs queue` and `sky jobs logs <id>`, and use W&B for metrics.

The fleet job has not yet run on the fleet. The server was unreachable on 30.11 and 01.12.2026. The shared launcher, the epoch uploads, resume, archiving and pruning have been tested on a local GPU through the Ray job script.
