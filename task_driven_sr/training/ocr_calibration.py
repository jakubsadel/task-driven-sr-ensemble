"""Measure the PARSeq-to-image gradient ratio of a Stage 2 checkpoint.

The RAMS OCR pilot set the PARSeq weight from the median ratio of the two gradient
norms on 32 effective batches. This applies the same measurement to any
architecture of the shared recipe. Each batch has the recipe's effective batch of scenes
(32 in Stage 2), drawn with sampler seed 1719. Its gradients accumulate over the model's
training microbatches, as in the training runner. No optimizer step is taken. The report
also breaks the image objective into its weighted terms: each term's gradient norm relative
to the whole image gradient and to masked L1, its cosine with masked L1 and its loss value.

    python -m task_driven_sr.training.ocr_calibration \
        --weights outputs/.../sbfburst_last.pth --output calibration.json model=sbfburst
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

import torch
from srforge import init
from srforge.data.entry import is_entry
from srforge.data.loader import DataLoaderFactory

from task_driven_sr.training.study import StudySampler
from task_driven_sr.training.train import load_config

CALIBRATION_SEED = 1719
CALIBRATION_BATCHES = 32
GRADIENT_TARGET = 0.1
# Config nodes of the Stage 2 image objective, in the order of its LossCombiner.
IMAGE_TERMS = {"masked_l1": "image_l1_shift", "sobel_mse": "sobel_shift", "sr_lr_consistency": "consistency",
               "char_l1": "char_l1"}


def calibration_indices(dataset, effective_batch: int, batches: int, seed: int) -> list[int]:
    """Draw whole mixture epochs of five batches, as the pilot did, then keep the first ``batches``."""
    steps = math.ceil(batches / 5) * 5
    sampler = StudySampler(dataset, effective_batch * steps, seed)
    sampler.set_epoch(0)
    return list(sampler)[:batches * effective_batch]


def summarize(records: list[dict], target: float, weight: float) -> dict:
    ratios = [row["ratio"] for row in records]
    median = statistics.median(ratios)
    return {
        "median_ratio": median,
        "lambda_for_target": target / median,
        "target": target,
        "configured_weight": weight,
        "share_at_configured_weight": weight * median,
        "median_cosine": statistics.median(row["cosine"] for row in records),
        "median_image_grad_norm": statistics.median(row["image_grad_norm"] for row in records),
        "median_ocr_grad_norm": statistics.median(row["ocr_grad_norm"] for row in records),
        "image_terms": {
            name: {key: statistics.median(row["terms"][name][key] for row in records)
                   for key in records[0]["terms"][name]}
            for name in records[0]["terms"]
        },
        "batches": records,
    }


def measure(cfg, weights: Path, *, batches: int, seed: int, modes: tuple[str, ...]) -> dict:
    device = torch.device(str(cfg.system.device))
    if device.type == "cuda":
        torch.cuda.set_device(0)
    resolver = init(cfg, output_dir=str(Path(cfg.output_dir).expanduser()), log_level="WARNING")
    runtime = resolver.config
    model = resolver(runtime.model).to(device)
    terms = {name: resolver(runtime[node]) for name, node in IMAGE_TERMS.items()}
    # The terms must add up to the training objective of epochs 1-5.
    combined = [str(ref) for ref in cfg.image_loss.params.losses]
    if combined != [f"%{{{node}}}" for node in IMAGE_TERMS.values()]:
        raise ValueError(f"The image objective {combined} differs from the measured terms {list(IMAGE_TERMS.values())}")
    ocr_loss = resolver(runtime.parseq_ce)
    dataset = resolver(runtime.dataset.training)

    effective = int(cfg.study.effective_batch)
    micro = int(cfg.training.batch_size)
    steps = effective // micro
    indices = calibration_indices(dataset, effective, batches, seed)
    loader = DataLoaderFactory(
        dataset, batch_size=micro, shuffle=False, sampler=indices,
        num_workers=int(cfg.training.num_workers), device=str(device), pin_memory=device.type == "cuda",
    ).get_loader()
    params = model.trainable_params()
    # The ratio compares the unweighted OCR loss with the weighted image objective.
    weight = float(cfg.parseq_ce.params.weight)
    if weight <= 0:
        raise ValueError("Calibrate with a recipe whose PARSeq weight is positive")

    results = {}
    for mode in modes:
        model.train(mode == "train")
        records, sums, values, names = [], {}, {}, []
        for index, entry in enumerate(loader):
            if index % steps == 0:
                # Edge dropout in train mode draws the same masks in every run.
                torch.manual_seed(seed + index // steps)
                sums = {name: [torch.zeros_like(p) for p in params] for name in (*terms, "ocr")}
                values = dict.fromkeys(terms, 0.0)
                names = []
            entry = entry.to(device)
            output = model(entry)
            entry = output if is_entry(output) else entry.merge_fields(output, source="model")
            losses = {name: term(entry).total_weighted().mean() / steps for name, term in terms.items()}
            losses["ocr"] = ocr_loss(entry).total_weighted().mean() / (steps * weight)
            for position, (name, loss) in enumerate(losses.items()):
                grads = torch.autograd.grad(loss, params, retain_graph=position < len(losses) - 1,
                                            allow_unused=True)
                for total, grad in zip(sums[name], grads):
                    if grad is not None:
                        total += grad
                if name in values:
                    values[name] += float(loss.detach())
            names.extend(entry.name if isinstance(entry.name, list) else [entry.name])
            if (index + 1) % steps:
                continue
            flat = {name: torch.cat([g.flatten() for g in grads]).double() for name, grads in sums.items()}
            g_image = sum(flat[name] for name in terms)
            g_ocr = flat["ocr"]
            image_norm, ocr_norm = g_image.norm(), g_ocr.norm()
            l1 = flat["masked_l1"]
            row = {"names": names, "image_grad_norm": float(image_norm), "ocr_grad_norm": float(ocr_norm),
                   "ratio": float(ocr_norm / image_norm),
                   "cosine": float(torch.dot(g_image, g_ocr) / (image_norm * ocr_norm)),
                   "terms": {name: {"loss": values[name], "grad_norm": float(flat[name].norm()),
                                    "share_of_image": float(flat[name].norm() / image_norm),
                                    "ratio_to_l1": float(flat[name].norm() / l1.norm()),
                                    "cosine_with_l1": float(torch.dot(flat[name], l1)
                                                            / (flat[name].norm() * l1.norm()))}
                             for name in terms}}
            if not all(math.isfinite(row[k]) for k in ("ratio", "cosine")) or min(image_norm, ocr_norm) <= 0:
                raise ValueError("Cannot calibrate from a zero or nonfinite gradient")
            records.append(row)
        if len(records) != batches:
            raise ValueError(f"Expected {batches} calibration batches, got {len(records)}")
        results[mode] = summarize(records, GRADIENT_TARGET, weight)
    return results


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/restore/train.yaml")
    parser.add_argument("--weights", type=Path, required=True, help="SR weights after the image-only epochs")
    parser.add_argument("--output", type=Path, required=True, help="JSON report")
    parser.add_argument("--batches", type=int, default=CALIBRATION_BATCHES)
    parser.add_argument("--seed", type=int, default=CALIBRATION_SEED)
    parser.add_argument("--modes", nargs="+", choices=("eval", "train"), default=["eval", "train"])
    parser.add_argument("overrides", nargs="*", help="model=..., variant=... and key=value overrides")
    args = parser.parse_args(argv)
    overrides = ["variant=06_full", *args.overrides, f"model.params.weights_path={args.weights.resolve()}",
                 f"output_dir={args.output.resolve().parent}"]
    cfg = load_config(args.config, overrides=overrides)
    report = {"architecture": cfg.architecture, "variant": cfg.variant.name, "weights": str(args.weights.resolve()),
              "microbatch": int(cfg.training.batch_size), "effective_batch": int(cfg.study.effective_batch),
              "seed": args.seed, **measure(cfg, args.weights, batches=args.batches, seed=args.seed,
                                           modes=tuple(args.modes))}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(args.output)
    for mode in args.modes:
        row = report[mode]
        print(f"{cfg.architecture} {mode}: median ratio {row['median_ratio']:.2f}, "
              f"10% weight {row['lambda_for_target']:.6f}, "
              f"share at {row['configured_weight']} = {100 * row['share_at_configured_weight']:.2f}%")
        for name, term in row["image_terms"].items():
            print(f"  {name}: loss {term['loss']:.4f}, {100 * term['share_of_image']:.1f}% of the image gradient, "
                  f"{term['ratio_to_l1']:.3f}x masked L1, cosine with L1 {term['cosine_with_l1']:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
