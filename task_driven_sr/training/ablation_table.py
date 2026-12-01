"""Print the RESTORE Stage 2 ablation table from the W&B runs of group restore-stage2.

Each cell shows the mean of the A and B exact match and, below it, A / B. It uses the
latest validated epoch; finished runs use epoch 50, the primary comparison. A second
table lists every run with its progress, CER, image metrics and best epoch.

    python -m task_driven_sr.training.ablation_table [--group restore-stage2] [--output table.md]
"""
from __future__ import annotations

import argparse
from pathlib import Path

ENTITY, PROJECT = "task-driven-misr", "xtreme-lpr"
MODELS = ("rams", "sbfburst", "fastmagnat")
VARIANTS = {
    "02_a_real_scratch": "A real, scratch",
    "03_a_real_pretrained": "A real, RLPRR",
    "04_ab_real": "A+B real",
    "05_real_synth": "real + LRLPR synth",
    "06_full": "full mixture",
    "07_full_no_ce": "full, no OCR loss",
    "08_full_scratch": "full, scratch",
}
KEYS = ("plate_exact_match", "plate_exact_match_A", "plate_exact_match_B", "cer", "cer_A", "cer_B",
        "psnr", "ssim", "lpips")


def run_record(run) -> dict:
    """Validation history of one run, by 0-based epoch."""
    keys = [f"validation/{key}" for key in KEYS]
    rows = [row for row in run.scan_history(keys=["_step", *keys]) if row.get(keys[0]) is not None]
    history = {int(row["_step"]): {key: row[f"validation/{key}"] for key in KEYS} for row in rows}
    config = run.config
    primary = config.get("checkpoint_hook", {}).get("params", {}).get("primary_epochs") or config["training"]["epochs"]
    reported = min(max(history, default=-1), primary - 1)
    primary_epochs = {epoch: values for epoch, values in history.items() if epoch < primary}
    best = max(primary_epochs.items(), key=lambda item: (item[1]["plate_exact_match"], -item[1]["cer"], -item[0]),
               default=(None, None))
    return {"run": run, "model": config["architecture"], "variant": config["variant"]["name"],
            "done": len(history), "total": int(config["training"]["epochs"]), "primary": int(primary),
            "reported": reported, "values": history.get(reported), "best_epoch": best[0], "best": best[1]}


def percent(value) -> str:
    return "–" if value is None else f"{100 * value:.1f}"


def render(records: list[dict]) -> str:
    latest = {}
    for record in records:  # a repeated run replaces an older one in the table
        key = (record["model"], record["variant"])
        if key not in latest or record["run"].created_at > latest[key]["run"].created_at:
            latest[key] = record
    lines = ["Exact match [%] on the 1,000 real A and 1,000 real B validation scenes: mean, then A / B. "
             "Epoch 50 for finished runs, otherwise the latest epoch (in brackets).", "",
             "| Variant | " + " | ".join(MODELS) + " |", "| --- |" + " ---: |" * len(MODELS)]
    for variant, label in VARIANTS.items():
        cells = []
        for model in MODELS:
            record = latest.get((model, variant))
            if record is None or record["values"] is None:
                cells.append("" if record is None else f"running (0/{record['primary']})")
                continue
            values = record["values"]
            epoch = record["reported"] + 1
            progress = "" if epoch == record["primary"] else f" ({epoch}/{record['primary']})"
            cells.append(f"**{percent(values['plate_exact_match'])}**{progress}<br>"
                         f"{percent(values['plate_exact_match_A'])} / {percent(values['plate_exact_match_B'])}")
        lines.append(f"| {variant[:2]} {label} | " + " | ".join(cells) + " |")
    lines += ["", "| Run | State | Epochs | CER A / B | PSNR | SSIM | LPIPS | Best exact (epoch) |",
              "| --- | --- | ---: | --- | ---: | ---: | ---: | --- |"]
    for record in sorted(latest.values(), key=lambda r: (list(VARIANTS).index(r["variant"]) if r["variant"] in VARIANTS
                                                         else 99, MODELS.index(r["model"]) if r["model"] in MODELS else 99)):
        run, values = record["run"], record["values"]
        if values is None:
            lines.append(f"| {run.name} ({run.id}) | {run.state} | 0/{record['total']} | | | | | |")
            continue
        best = record["best"]
        lines.append(
            f"| {run.name} ({run.id}) | {run.state} | {record['done']}/{record['total']} | "
            f"{values['cer_A']:.3f} / {values['cer_B']:.3f} | {values['psnr']:.2f} | {values['ssim']:.3f} | "
            f"{values['lpips']:.3f} | {percent(best['plate_exact_match'])} ({record['best_epoch'] + 1}) |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--group", default="restore-stage2")
    parser.add_argument("--output", type=Path, help="also write the Markdown here")
    args = parser.parse_args(argv)
    import wandb

    api = wandb.Api(timeout=120)
    runs = [run for run in api.runs(f"{ENTITY}/{PROJECT}", filters={"group": args.group})
            if run.state in ("running", "finished", "crashed", "failed")]
    table = render([run_record(run) for run in runs])
    print(table, end="")
    if args.output:
        args.output.write_text(table)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
