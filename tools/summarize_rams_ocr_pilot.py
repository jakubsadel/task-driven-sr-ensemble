"""Summarize paired RAMS OCR pilot validation CSVs from one experiment root."""

import argparse
import csv
from itertools import combinations
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np

from task_driven_sr.training.study_ocr import edit_distance


FORK = {"warmup": 0, "image": 5, "parseq": 5, "ppocr": 5, "fastplate": 5,
        "ppocr-branch03": 3, "ppocr-branch08": 8}
MAIN = ("image", "parseq", "ppocr", "fastplate")
PP = ("ppocr-branch03", "ppocr", "ppocr-branch08")
MEASURES = ("plate_exact_match", "cer", "mobilevit_plate_exact_match", "mobilevit_cer", "psnr", "ssim", "lpips")
REQUIRED = {"name", "scenario", "label", "cct_s_v2_read", "mobilevit_read", "psnr", "ssim", "lpips"}


def read_scenes(path):
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if not REQUIRED.issubset(reader.fieldnames or []):
            raise ValueError(f"Missing validation columns in {path}")
        rows = sorted(reader, key=lambda row: row["name"])
    keys = [(row["name"], row["scenario"], row["label"]) for row in rows]
    if (not keys or len({key[0] for key in keys}) != len(keys)
            or any(not name or group not in ("A", "B") or not label for name, group, label in keys)):
        raise ValueError(f"Invalid or duplicate validation scene in {path}")
    values = []
    for row in rows:
        label, primary, secondary = row["label"], row["cct_s_v2_read"], row["mobilevit_read"]
        values.append((primary == label, edit_distance(primary, label), secondary == label, edit_distance(secondary, label),
                       float(row["psnr"]), float(row["ssim"]), float(row["lpips"])))
    values = np.asarray(values)
    if not np.isfinite(values).all():
        raise ValueError(f"Nonfinite validation score in {path}")
    return keys, values


class PairedCohort:
    """Reuse identical cluster weights for every checkpoint, reader, scenario and metric."""

    def __init__(self, keys, repetitions, seed):
        labels = [key[2] for key in keys]
        unique, self.cluster = np.unique(labels, return_inverse=True)
        self.n = len(unique)
        groups = np.array([key[1] for key in keys])
        self.masks = [groups == scenario for scenario in ("A", "B")]
        if not all(mask.any() for mask in self.masks):
            raise ValueError("The validation cohort requires both A and B")
        # Stratify by cluster membership (A only, B only, or both). A sampled
        # shared plate receives one multiplicity applied to all its tracks.
        counts = np.zeros((self.n, 2))
        chars = np.zeros_like(counts)
        lengths = np.array(list(map(len, labels)))
        for sc, mask in enumerate(self.masks):
            np.add.at(counts[:, sc], self.cluster[mask], 1)
            np.add.at(chars[:, sc], self.cluster[mask], lengths[mask])
        membership = (counts[:, 0] > 0).astype(int) + 2 * (counts[:, 1] > 0)
        self.details = dict(scenes=len(keys), scenes_A=int(counts[:, 0].sum()), scenes_B=int(counts[:, 1].sum()),
                            unique_plates=self.n, plates_shared_across_scenarios=int((membership == 3).sum()))
        self.weights = np.ones((repetitions + 1, self.n))
        rng = np.random.default_rng(seed)
        for kind in np.unique(membership):
            members = np.flatnonzero(membership == kind)
            size = len(members)
            self.weights[1:, members] = rng.multinomial(size, np.full(size, 1 / size), size=repetitions)
        self.counts = self.weights @ counts
        self.chars = self.weights @ chars

    def scores(self, values, intervals):
        sums = np.zeros((self.n, 2, len(MEASURES)))
        for sc, mask in enumerate(self.masks):
            np.add.at(sums[:, sc], self.cluster[mask], values[mask])
        draws = slice(None) if intervals else slice(1)
        totals = (self.weights[draws] @ sums.reshape(self.n, -1)).reshape(-1, 2, len(MEASURES))
        result = {}
        for index, metric in enumerate(MEASURES):
            denominator = self.chars[draws] if metric.endswith("cer") else self.counts[draws]
            rates = totals[:, :, index] / denominator
            result[metric + "_A"], result[metric + "_B"] = rates.T
            result[metric + "_macro"] = rates.mean(1)
            result[metric] = totals[:, :, index].sum(1) / denominator.sum(1)
            if metric.endswith("exact_match"):
                result[metric] = result[metric + "_macro"]
        return result


def timing_arms(teacher):
    return {f"{teacher}-branch03": 3, teacher: 5, f"{teacher}-branch08": 8}


def planned_comparisons(steps, selected_teacher=None):
    def point(arm, epoch):
        return arm, epoch * steps

    for epoch in (5, 10):
        for arm in MAIN[1:]:
            yield "against_image", point(arm, epoch), point("image", epoch)
        for a, b in combinations(MAIN[1:], 2):
            yield "between_teachers", point(a, epoch), point(b, epoch)
    for arm in dict.fromkeys((*MAIN, *PP)):
        yield "extension", point(arm, 10), point(arm, 5)
    teachers = ["ppocr"]
    if selected_teacher and selected_teacher != "ppocr":
        teachers.append(selected_teacher)
    for teacher in teachers:
        starts = timing_arms(teacher)
        prefix = "" if teacher == "ppocr" else "selected_"
        for epoch in (10, 13):
            for a, b in combinations(starts, 2):
                yield prefix + "fixed_compute", point(a, epoch - starts[a]), point(b, epoch - starts[b])
            for arm in starts:
                yield prefix + "fixed_compute_vs_image", point(arm, epoch - starts[arm]), point("image", epoch - FORK["image"])
        for dose in (5, 10):
            for a, b in combinations(starts, 2):
                # The exploratory epoch-8 fork ends at absolute 13, after five OCR epochs.
                if prefix and dose > 5 and 8 in (starts[a], starts[b]):
                    continue
                yield prefix + "matched_ocr_dose", point(a, dose), point(b, dose)


def arm_elapsed(folder):
    """Observed cumulative wall time from this fork, including calibration and validation."""
    times = {}
    history = folder / "history.jsonl"
    if history.is_file():
        with history.open() as stream:
            for line in stream:
                if line.strip():
                    record = json.loads(line)
                    if "elapsed_seconds" in record:
                        times[int(record["global_step"])] = float(record["elapsed_seconds"])
    last = folder / "last.json"
    if last.is_file():
        record = json.loads(last.read_text())
        if "elapsed_seconds" in record and "step" in record:
            times.setdefault(int(record["step"]), float(record["elapsed_seconds"]))
    if any(not np.isfinite(value) or value < 0 for value in times.values()):
        raise ValueError(f"Invalid elapsed time in {folder}")
    return times


def point_id(point):
    arm, step = point
    return f"{arm}/step-{step:05d}"


def paired_comparison(scores, kind, left, right):
    result = dict(comparison=kind, left=point_id(left), right=point_id(right))
    missing = [point_id(p) for p in (left, right) if p not in scores]
    if missing:
        return {**result, "missing": missing}
    stats = {}
    for metric in scores[left]:
        difference = scores[left][metric] - scores[right][metric]
        lo, hi = np.quantile(difference[1:], (0.025, 0.975))
        stats[metric] = dict(delta=float(difference[0]), ci95=[float(lo), float(hi)])
    lo, hi = stats["plate_exact_match"]["ci95"]
    result["primary_evidence"] = "higher" if lo > 0 else "lower" if hi < 0 else "inconclusive"
    return {**result, "metrics": stats}


def primary_ranking(points, comparisons, epoch, steps):
    ids = [point_id((arm, epoch * steps)) for arm in MAIN]
    if any(key not in points for key in ids):
        return None
    ranked = sorted(ids, key=lambda k: points[k]["metrics"]["plate_exact_match"], reverse=True)
    leader, second = ranked[:2]
    score = points[leader]["metrics"]["plate_exact_match"]
    tied = [points[key]["arm"] for key in ranked if abs(points[key]["metrics"]["plate_exact_match"] - score) < 1e-12]
    if len(tied) > 1:
        return f"At relative epoch {epoch}, {', '.join(tied)} tied for the highest observed primary exact match ({score:.2%})."
    unresolved = []
    for other in ranked[1:]:
        pair = next(c for c in comparisons if {c["left"], c["right"]} == {leader, other})
        if pair["primary_evidence"] == "inconclusive":
            unresolved.append(points[other]["arm"])
    reading = (f"The difference from {', '.join(unresolved)} is inconclusive."
               if unresolved else "All three paired 95% intervals favor this arm.")
    return (f"At relative epoch {epoch}, {points[leader]['arm']} had the highest observed primary exact match "
            f"({score:.2%}), followed by {points[second]['arm']} ({points[second]['metrics']['plate_exact_match']:.2%}). "
            f"{reading}")


def plot_curves(checkpoints, destination):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import MaxNLocator, PercentFormatter

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharex=True, layout="constrained")
    colors = dict(zip(FORK, ("#555555", "#262626", "#a54b20", "#007b72", "#7954a5", "#257ba0", "#a16c06")))
    rows = sorted(checkpoints, key=lambda row: row["relative_step"])
    panels = (("plate_exact_match", "FastPlate CCT-S-v2 · exact match"),
              ("mobilevit_plate_exact_match", "MobileViT · exact match"),
              ("cer", "FastPlate CCT-S-v2 · CER"), ("psnr_macro", "PSNR · equal A/B mean (dB)"))
    for ax, (metric, label) in zip(axes.flat, panels, strict=True):
        for arm, color in colors.items():
            points = [row for row in rows if row["arm"] == arm]
            if points:
                ax.plot([p["absolute_epoch"] for p in points], [p["metrics"][metric] for p in points],
                        label=arm, color=color, marker=".", linestyle="--" if arm in PP[::2] else "-")
        ax.set_title(label, loc="left")
        ax.grid(alpha=.2)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        if metric != "psnr_macro":
            ax.yaxis.set_major_formatter(PercentFormatter(1))
    for ax in axes[-1]:
        ax.set_xlabel("Absolute Stage 2 epoch")
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc="outside lower center", ncol=4, frameon=False)
    fig.savefig(destination, dpi=150)
    plt.close(fig)


def plot_timing(checkpoints, selected_teacher, destination):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import MaxNLocator, PercentFormatter

    teachers = list(dict.fromkeys(("ppocr", selected_teacher)))
    fig, axes = plt.subplots(len(teachers), 2, squeeze=False, sharey=True, figsize=(10, 3.4 * len(teachers) + 0.7),
                             layout="constrained")
    ordered = sorted(checkpoints, key=lambda p: p["absolute_epoch"])
    for teacher, panels in zip(teachers, axes, strict=True):
        for arm, start in timing_arms(teacher).items():
            rows = [p for p in ordered if p["arm"] == arm]
            if not rows:
                continue
            scores = [p["metrics"]["plate_exact_match"] for p in rows]
            color, marker = {3: ("#a54b20", "o"), 5: ("#007b72", "s"), 8: ("#7954a5", "^")}[start]
            for ax, x in zip(panels, ("absolute_epoch", "ocr_epochs"), strict=True):
                ax.plot([p[x] for p in rows], scores, label=f"Start after epoch {start}",
                        color=color, marker=marker, markersize=3)
        for ax, xlabel in zip(panels, ("Absolute Stage 2 epoch", "Epochs receiving OCR loss"), strict=True):
            ax.set_title(teacher, loc="left", fontweight="bold")
            ax.set_xlabel(xlabel)
            ax.grid(alpha=.2)
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.yaxis.set_major_formatter(PercentFormatter(1))
        panels[0].set_ylabel("CCT-S-v2 macro exact match")
    legend = {}
    for ax in axes[:, 0]:
        handles, names = ax.get_legend_handles_labels()
        legend.update(zip(names, handles))
    if legend:
        fig.legend(legend.values(), legend.keys(), loc="outside lower center", ncol=3, frameon=False)
    fig.savefig(destination, dpi=150)
    plt.close(fig)


def markdown(summary):
    c = summary["cohort"]
    points = {p["id"]: p for p in summary["checkpoints"]}
    comparisons = summary["comparisons"]
    lines = ["# RAMS OCR pilot", "",
             f"Paired validation covers {c['scenes']:,} scenes ({c['scenes_A']:,} A, {c['scenes_B']:,} B) "
             f"and {c['unique_plates']:,} distinct plates. {c['plates_shared_across_scenarios']} plates appear in both scenarios.",
             "", "Primary exact match is the equal-weight mean of A and B under FastPlate CCT-S-v2. "
             "CER pools edits and ground-truth characters. Image-quality columns weight A and B equally. "
             "MobileViT reads the same SR outputs.", "", "## Main arms after the common epoch-5 fork", "",
             "| Arm | Epochs since fork | Exact macro | Exact A | Exact B | CER | MobileViT exact | MobileViT CER | PSNR | SSIM | LPIPS |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for epoch in (5, 10):
        for arm in MAIN:
            p = points.get(point_id((arm, epoch * summary["steps_per_epoch"])))
            if p is None:
                continue
            m = p["metrics"]
            lines.append(f"| {arm} | {epoch} | {m['plate_exact_match']:.2%} | {m['plate_exact_match_A']:.2%} "
                         f"| {m['plate_exact_match_B']:.2%} | {m['cer']:.2%} | {m['mobilevit_plate_exact_match']:.2%} "
                         f"| {m['mobilevit_cer']:.2%} | {m['psnr_macro']:.2f} | {m['ssim_macro']:.4f} | {m['lpips_macro']:.4f} |")
    for epoch in (5, 10):
        ranking = primary_ranking(points, comparisons, epoch, summary["steps_per_epoch"])
        if ranking:
            lines.extend(["", ranking])
    lines.extend(["", "Paired differences below are left minus right in percentage points. The 95% percentile intervals "
                  f"use {summary['bootstrap_repetitions']:,} resamples of plate labels within scenario-membership strata, "
                  "keeping all tracks of each sampled plate together. The intervals describe validation sampling for "
                  "this training seed. Multiple contrasts use unadjusted intervals."])
    sections = [
        ("against_image", "OCR arms versus image-only at equal updates", "Both arms start at absolute epoch 5."),
        ("extension", "Relative epoch 10 versus epoch 5 within each arm", "Each difference measures five further epochs."),
        ("fixed_compute", "PP-OCR start epoch at fixed total updates",
         "At absolute epoch 10, forks 3/5/8 have received 7/5/2 OCR epochs. At epoch 13, they have received 10/8/5."),
        ("matched_ocr_dose", "PP-OCR starts at equal OCR exposure",
         "The paired checkpoints have equal OCR epochs and different total Stage 2 updates."),
    ]
    selection = summary.get("timing_selection")
    if selection:
        teacher = selection["teacher"]
        lines.extend(["", f"## Timing follow-up for {teacher}", "",
                      f"The follow-up selected {teacher} among the three OCR arms at relative epoch 10 by highest "
                      "CCT-S-v2 macro exact match, breaking ties by lower corpus CER. Selection and timing evaluation "
                      "use the same validation plates and one training seed. These exploratory intervals condition on "
                      "the chosen teacher and omit uncertainty from selecting it.", "",
                      "Elapsed minutes run from each fork's launch through checkpoint validation, including OCR calibration. "
                      "A dash indicates missing timing logs.", "",
                      "| Start epoch | Absolute epoch | OCR epochs | CCT-S-v2 exact | CER | MobileViT exact | Elapsed min |",
                      "|---:|---:|---:|---:|---:|---:|---:|"])
        for epoch in (10, 13):
            for arm, start in timing_arms(teacher).items():
                p = points.get(point_id((arm, (epoch - start) * summary["steps_per_epoch"])))
                if p:
                    m = p["metrics"]
                    elapsed = f"{p['elapsed_seconds'] / 60:.1f}" if "elapsed_seconds" in p else "—"
                    lines.append(f"| {start} | {epoch} | {p['ocr_epochs']:g} | {m['plate_exact_match']:.2%} | "
                                 f"{m['cer']:.2%} | {m['mobilevit_plate_exact_match']:.2%} | {elapsed} |")
        for epoch in (10, 13):
            ids = {point_id((arm, (epoch - start) * summary["steps_per_epoch"])): start
                   for arm, start in timing_arms(teacher).items()}
            if all(key in points for key in ids):
                best = max(points[key]["metrics"]["plate_exact_match"] for key in ids)
                leaders = [key for key in ids if abs(points[key]["metrics"]["plate_exact_match"] - best) < 1e-12]
                starts = ", ".join(str(ids[key]) for key in leaders)
                finding = f"At absolute epoch {epoch}, the highest primary exact match was {best:.2%} (start epoch {starts})."
                if len(leaders) == 1:
                    unresolved = [str(ids[key]) for key in ids if key != leaders[0] and
                                  any(c["comparison"] == selection["fixed_compute_comparison"] and
                                      {c["left"], c["right"]} == {key, leaders[0]} and
                                      c["primary_evidence"] == "inconclusive" for c in comparisons)]
                    finding += (f" The difference from start epoch {', '.join(unresolved)} is inconclusive."
                                if unresolved else "Both paired 95% intervals favor that start epoch.")
                lines.extend(["", finding])
        if teacher == "ppocr":
            lines.extend(["", "The predeclared PP-OCR timing tables below also cover the selected teacher."])
        else:
            sections.extend([
                ("selected_fixed_compute", f"{teacher} start epoch at fixed total updates",
                 "At absolute epochs 10 and 13, each pair has completed the same number of optimizer updates."),
                ("selected_matched_ocr_dose", f"{teacher} starts at equal OCR exposure",
                 "All three forks reach five OCR epochs. The epoch-3 and epoch-5 forks also reach ten."),
            ])
        lines.extend(["", "[Timing curves by teacher and fork](timing_curves.png)"])
    for kind, title, description in sections:
        lines.extend(["", f"## {title}", "", description, "",
                      "| Left | Right | CCT-S-v2 Δ [95% CI] | MobileViT Δ [95% CI] | Primary interval |",
                      "|---|---|---:|---:|---|"])
        selected = [entry for entry in comparisons if entry["comparison"] == kind]
        for entry in selected:
            if "metrics" not in entry:
                continue
            def label(side):
                p = points[entry[side]]
                return f"{p['arm']} (abs {p['absolute_epoch']:g}, rel {p['relative_epoch']:g})"
            def effect(metric):
                value = entry["metrics"][metric]
                lo, hi = value["ci95"]
                return f"{value['delta']*100:+.2f} [{lo*100:+.2f}, {hi*100:+.2f}]"
            lines.append(f"| {label('left')} | {label('right')} | {effect('plate_exact_match')} | "
                         f"{effect('mobilevit_plate_exact_match')} | {entry['primary_evidence']} |")
        beyond_schedule = sum("outside_schedule" in e for e in selected)
        pending = sum("missing" in e and "outside_schedule" not in e for e in selected)
        if pending:
            lines.extend(["", f"{pending} planned comparisons in this section await validation checkpoints."])
        if beyond_schedule:
            lines.extend(["", f"{beyond_schedule} comparisons would require the epoch-8 fork to continue beyond its scheduled five OCR epochs."])
    lines.extend(["", "The JSON includes paired differences for each reader, scenario, image metric, and all "
                  "teacher-to-teacher and fixed-compute image controls. Missing checkpoints are identified per comparison.",
                  "", "[Machine-readable summary](summary.json) · [Validation curves](validation_curves.png)", ""])
    return "\n".join(lines)


def summarize(root, steps_per_epoch, repetitions, seed):
    if steps_per_epoch < 1 or repetitions < 2:
        raise ValueError("Steps per epoch must be positive and the bootstrap needs at least two replicates")
    selection_path = root / "timing-selection.json"
    selection = None
    selected_teacher = None
    starts = {}
    if selection_path.is_file():
        selection = json.loads(selection_path.read_text())
        selected_teacher = selection.get("teacher")
        if selected_teacher not in MAIN[1:]:
            raise ValueError(f"Invalid timing teacher in {selection_path}")
        starts = timing_arms(selected_teacher)
    planned = list(planned_comparisons(steps_per_epoch, selected_teacher))
    endpoints = {point for _, left, right in planned for point in (left, right)}
    cohort = None
    scores, checkpoints = {}, []
    for arm, fork in (FORK | starts).items():
        times = arm_elapsed(root / arm) if arm in starts else {}
        for path in sorted((root / arm / "validation").glob("step-*.csv")):
            match = re.fullmatch(r"step-(\d+)\.csv", path.name)
            if match is None:
                raise ValueError(f"Unexpected validation filename {path}")
            step = int(match[1])
            point = (arm, step)
            if point in scores:
                raise ValueError(f"Duplicate checkpoint {path}")
            keys, values = read_scenes(path)
            if cohort is None:
                reference = keys
                cohort = PairedCohort(keys, repetitions, seed)
            elif keys != reference:
                raise ValueError(f"Validation scenes, scenarios or ground-truth labels differ in {path}")
            metrics = scores[point] = cohort.scores(values, intervals=point in endpoints)
            relative = step / steps_per_epoch
            checkpoints.append(dict(id=point_id(point), arm=arm, csv=str(path.relative_to(root)),
                                    relative_step=step, relative_epoch=relative, absolute_epoch=fork + relative,
                                    ocr_epochs=0 if arm in ("image", "warmup") else relative,
                                    metrics={k: float(v[0]) for k, v in metrics.items()}))
            if step in times:
                checkpoints[-1]["elapsed_seconds"] = times[step]
    if cohort is None:
        raise ValueError(f"No validation step CSVs in {root}")
    summary = dict(steps_per_epoch=steps_per_epoch, bootstrap_seed=seed, bootstrap_repetitions=repetitions,
                   cohort=cohort.details, checkpoints=checkpoints,
                   comparisons=[paired_comparison(scores, *contrast) for contrast in planned])
    if selection:
        prefix = "" if selected_teacher == "ppocr" else "selected_"
        summary["timing_selection"] = {**selection, "source": selection_path.name,
                                       "fixed_compute_comparison": prefix + "fixed_compute",
                                       "matched_dose_comparison": prefix + "matched_ocr_dose",
                                       "inference": "Exploratory, same validation cohort and training seed as selection"}
        late_endpoint = point_id(("ppocr-branch08", 10 * steps_per_epoch))
        for entry in summary["comparisons"]:
            if late_endpoint in entry.get("missing", []):
                entry["outside_schedule"] = [late_endpoint]
    folder = root / "analysis"
    folder.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=folder) as directory:
        temp = Path(directory)
        (temp / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        (temp / "report.md").write_text(markdown(summary), encoding="utf-8")
        plot_curves(checkpoints, temp / "validation_curves.png")
        outputs = ["validation_curves.png", "summary.json", "report.md"]
        if selection:
            plot_timing(checkpoints, selected_teacher, temp / "timing_curves.png")
            outputs.append("timing_curves.png")
        for name in outputs:
            (temp / name).replace(folder / name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Pilot output directory containing per-arm validation CSVs")
    parser.add_argument("--steps-per-epoch", type=int, default=220)
    parser.add_argument("--bootstrap-repetitions", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    summarize(args.root, args.steps_per_epoch, args.bootstrap_repetitions, args.seed)
