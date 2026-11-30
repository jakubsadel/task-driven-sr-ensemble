"""Matched RAMS fine-tuning arms and whole-batch OCR gradient calibration."""
import hashlib
import json
import math
import statistics
import time
from pathlib import Path

import torch

from .fastplate_loss import FastPlateLoss
from .pilot_data import device_batch, save_tensor
from .pilot_sequence_loss import PARSeqPilotLoss, PPOCRPilotLoss


_TEACHERS = {"parseq": PARSeqPilotLoss, "ppocr": PPOCRPilotLoss, "fastplate": FastPlateLoss}
_LOSSES = ("image_loss", "ocr_loss", "ocr_weighted", "total_loss")


def _write_json(path, data):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _budget(started, seconds):
    if time.time() - started >= seconds:
        raise TimeoutError(f"Pilot arm reached its cumulative {seconds}s wall-clock limit")


def _calibrate(ctx, model, teacher, dataset, started):
    """Take two gradients of the two scalar full-batch means at the shared RAMS weights."""
    params = tuple(p for p in model.parameters() if p.requires_grad)
    records = []
    model.eval()
    for raw in ctx.data.stage2(dataset, "calibration", epoch=0):
        _budget(started, ctx.cfg.max_run_seconds)
        batch = device_batch(raw, ctx.device)
        if len(batch["label"]) != ctx.cfg.batch_size:
            raise ValueError("Calibration requires complete effective batches")
        sr = model(batch["lrs"])
        image = ctx.objective(sr, batch)
        ocr = teacher(sr, batch["label"], batch["brazilian"])
        image_grads = torch.autograd.grad(image, params, retain_graph=True)
        ocr_grads = torch.autograd.grad(ocr, params)
        g_image = torch.cat([g.flatten() for g in image_grads]).float()
        g_ocr = torch.cat([g.flatten() for g in ocr_grads]).float()
        im_norm, ocr_norm = torch.linalg.vector_norm(g_image), torch.linalg.vector_norm(g_ocr)
        ratio = ocr_norm / im_norm
        cosine = torch.dot(g_image, g_ocr) / (im_norm * ocr_norm)
        im_norm, ocr_norm, ratio, cosine = torch.stack((im_norm, ocr_norm, ratio, cosine)).tolist()
        if not all(math.isfinite(x) for x in (im_norm, ocr_norm, ratio, cosine)) or min(im_norm, ocr_norm) <= 0:
            raise ValueError("Cannot calibrate from a zero or nonfinite full-batch gradient")
        records.append(dict(names=batch["name"], image_grad_norm=im_norm, ocr_grad_norm=ocr_norm,
                            ratio=ratio, cosine=cosine))
    if len(records) != ctx.cfg.calibration_batches:
        raise ValueError(f"Expected {ctx.cfg.calibration_batches} calibration batches, got {len(records)}")
    median = statistics.median(row["ratio"] for row in records)
    return {"lambda": ctx.cfg.gradient_target / median, "median_ratio": median,
            "median_cosine": statistics.median(row["cosine"] for row in records), "batches": records}


def _training_epoch(ctx, model, teacher, optimizer, weight, ds, relative_epoch, start_epoch, started, log):
    """Log each 20-update mean. Return the final window for a joint train/validation record."""
    model.train()
    # All arms use the same epoch seed, including a replay after an interrupted epoch.
    epoch = start_epoch + relative_epoch
    torch.manual_seed(ctx.cfg.seed + epoch)
    first_step = relative_epoch * ctx.cfg.steps_per_epoch
    sums = torch.zeros(4, device=ctx.device)
    count = 0
    final_metrics = {}
    for raw in ctx.data.stage2(ds, "train", epoch=epoch):
        _budget(started, ctx.cfg.max_run_seconds)
        if count >= ctx.cfg.steps_per_epoch or len(raw["label"]) != ctx.cfg.batch_size:
            raise ValueError("Training sampler violated the configured batch or epoch size")
        batch = device_batch(raw, ctx.device)
        optimizer.zero_grad(set_to_none=True)
        sr = model(batch["lrs"])
        image = ctx.objective(sr, batch)
        ocr = image.new_zeros(()) if teacher is None else teacher(sr, batch["label"], batch["brazilian"])
        weighted = weight * ocr
        total = image + weighted
        total.backward()
        optimizer.step()
        sums += torch.stack((image, ocr, weighted, total)).detach()
        count += 1
        if count % 20 == 0 or count == ctx.cfg.steps_per_epoch:
            means = (sums / ((count - 1) % 20 + 1)).tolist()
            if not all(math.isfinite(x) for x in means):
                raise FloatingPointError(f"Nonfinite training loss at step {first_step + count}")
            final_metrics = dict(zip((f"train/{name}" for name in _LOSSES), means, strict=True))
            if count < ctx.cfg.steps_per_epoch:
                log(first_step + count, final_metrics)
            sums.zero_()
    if count != ctx.cfg.steps_per_epoch:
        raise ValueError(f"Expected {ctx.cfg.steps_per_epoch} training batches, got {count}")
    return final_metrics


def run_arm(ctx, arm, start_epoch=None):
    """Train or resume one branch. Step counts in each run start at its common initialization."""
    cfg = ctx.cfg
    if arm not in {"image", *_TEACHERS}:
        raise ValueError(f"Unknown pilot arm {arm!r}")
    if start_epoch is None or start_epoch == cfg.warmup_epochs:
        start_epoch, epochs, name = cfg.warmup_epochs, cfg.comparison_epochs, arm
        source, initial_metrics = ctx.root / "shared.pth", ctx.root / "initial-metrics.json"
    else:
        if arm not in _TEACHERS or start_epoch not in (3, 8):
            raise ValueError("Timing arms require an OCR teacher and a fork at epoch 3 or 8")
        epochs, name = 13 - start_epoch, f"{arm}-branch{start_epoch:02d}"
        source = ctx.root / f"branch-{start_epoch:02d}.pth"
        initial_metrics = ctx.root / f"branch-{start_epoch:02d}-metrics.json"
    folder = ctx.root / name
    folder.mkdir(parents=True, exist_ok=True)
    started_path = folder / "started.json"
    if not started_path.exists():
        _write_json(started_path, {"started_unix": time.time()})
    started = json.loads(started_path.read_text())["started_unix"]
    if (folder / "last.json").is_file():
        return json.loads((folder / "last.json").read_text())
    _budget(started, cfg.max_run_seconds)

    source_optimizer = source.with_name(f"{source.stem}-optimizer.pt")
    with source.open("rb") as handle:
        source_hash = hashlib.file_digest(handle, "sha256").hexdigest()
    with source_optimizer.open("rb") as handle:
        optimizer_hash = hashlib.file_digest(handle, "sha256").hexdigest()
    protocol = dict(arm=arm, branch_epoch=start_epoch, comparison_epochs=epochs, source_sha256=source_hash,
                    optimizer_sha256=optimizer_hash, seed=cfg.seed,
                    steps_per_epoch=cfg.steps_per_epoch, batch_size=cfg.batch_size,
                    calibration_seed=cfg.calibration_seed, calibration_batches=cfg.calibration_batches,
                    gradient_target=cfg.gradient_target)
    run_state = folder / "tracking.json"
    state = json.loads(run_state.read_text()) if run_state.is_file() else {}
    if state and state["protocol"] != protocol:
        raise ValueError(f"Branch initialization or calibration/training protocol changed in {folder}")
    with ctx.tracker(name, "comparison", extra=protocol) as run:
        if state and state["run_id"] != run.id:
            raise ValueError(f"Resume must use the original W&B run {state['run_id']}")
        if not state:
            state = dict(run_id=run.id, protocol=protocol, logged_step=-1)
            _write_json(run_state, state)

        def log(step, metrics):
            if step > state["logged_step"]:
                ctx.log(run, step, metrics)
                state["logged_step"] = step
                _write_json(run_state, state)

        model = ctx.new_model()
        model.load_state_dict(torch.load(source, weights_only=True, map_location="cpu"), strict=True)
        optimizer = ctx.new_optimizer(model)
        optimizer.load_state_dict(torch.load(source_optimizer, weights_only=True, map_location="cpu"))
        teacher = None if arm == "image" else _TEACHERS[arm](Path(ctx.recipe.paths.checkpoints)).to(ctx.device)
        if teacher is not None:
            teacher.requires_grad_(False).eval()
        ds = ctx.data.dataset(validation=False)
        weight = 0.0
        calibration_summary = {}
        if teacher is not None:
            cache = folder / "calibration.json"
            if not cache.is_file():
                result = _calibrate(ctx, model, teacher, ds, started)
                _write_json(cache, {**protocol, **result})
            calibration = json.loads(cache.read_text())
            if any(calibration[key] != value for key, value in protocol.items()):
                raise ValueError(f"Stored calibration disagrees with the current protocol in {folder}")
            weight = calibration["lambda"]
            calibration_summary = {f"calibration/{k}": calibration[k] for k in ("median_ratio", "median_cosine")}
        calibration_summary["calibration/lambda"] = weight
        run.summary.update(calibration_summary)
        scores = json.loads(initial_metrics.read_text())
        log(0, {**{f"val/{k}": v for k, v in scores.items()}, **calibration_summary})

        completed = 0
        checkpoints = sorted(folder.glob("epoch[0-9][0-9][0-9].pth"))
        if checkpoints:
            saved = torch.load(checkpoints[-1], map_location="cpu", weights_only=True)
            if saved["protocol"] != protocol:
                raise ValueError(f"Epoch checkpoint disagrees with the current protocol in {folder}")
            model.load_state_dict(saved["model"])
            optimizer.load_state_dict(saved["optimizer"])
            scores, completed = saved["validation"], saved["epoch"]
            log(saved["step"], saved["metrics"])

        for relative_epoch in range(completed, epochs):
            metrics = _training_epoch(ctx, model, teacher, optimizer, weight, ds, relative_epoch,
                                      start_epoch, started, log)
            completed = relative_epoch + 1
            step = completed * cfg.steps_per_epoch
            _budget(started, cfg.max_run_seconds)
            scores = ctx.validate(model, step, folder)
            _budget(started, cfg.max_run_seconds)
            metrics.update({f"val/{k}": v for k, v in scores.items()})
            elapsed = time.time() - started
            metrics.update({"epoch": completed, "absolute_epoch": start_epoch + completed, "elapsed_seconds": elapsed})
            # Publish the plain control weights used by the late PP-OCR branch.
            if arm == "image" and start_epoch + completed == 8:
                save_tensor(ctx.root / "branch-08.pth", model.state_dict())
                save_tensor(ctx.root / "branch-08-optimizer.pt", optimizer.state_dict())
                _write_json(ctx.root / "branch-08-metrics.json", scores)
            save_tensor(folder / f"epoch{completed:03d}.pth", dict(
                model=model.state_dict(), optimizer=optimizer.state_dict(), epoch=completed, step=step,
                elapsed_seconds=elapsed, validation=scores, metrics=metrics, protocol=protocol,
            ))
            log(step, metrics)
        result = dict(status="completed", completed=True, epoch=epochs, step=epochs * cfg.steps_per_epoch,
                      absolute_epoch=start_epoch + epochs, elapsed_seconds=time.time() - started,
                      validation=scores, run_id=run.id, **{"lambda": weight})
        run.summary.update({"completed_epochs": epochs, "elapsed_seconds": result["elapsed_seconds"]})
    _write_json(folder / "last.json", result)
    return result
