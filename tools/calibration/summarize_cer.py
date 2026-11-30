"""Compare CER distributions on matched tracks for real LR and every synthetic source in the scores."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
from scipy.stats import spearmanr

def matched_scores(path):
    groups = defaultdict(dict)
    sources = ["real"]
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["source"] not in sources:
                sources.append(row["source"])
            key = (row["scene"], row["plate_text"])
            group = groups[row["scenario"]].setdefault(key, {})
            source = row["source"]
            if source in group:
                raise ValueError(f"Duplicate scene/source: {key} {source}")
            value = float(row["cer"])
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"Invalid CER: {key} {source}")
            group[source] = value

    if set(groups) != {"A", "B"}:
        raise ValueError("Expected scores for scenarios A and B")
    for scenario in ("A", "B"):
        tracks = groups[scenario]
        for key, values in tracks.items():
            if set(values) != set(sources):
                raise ValueError(f"Incomplete paired scores: {key}")
        yield scenario, {s: np.array([values[s] for values in tracks.values()]) for s in sources}


def summarize(per_scene, output):
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.6), sharex=True, sharey=True)
    colors = ("#20262b", "#007c6a", "#ce640e", "#6269ae", "#b8336a", "#7a6f12")
    styles = ("solid", "solid", "dashed", "dashdot", "solid", "dotted")
    rows = []
    max_cer = 1.0
    for ax, (scenario, scores) in zip(axes, matched_scores(per_scene), strict=True):
        real = scores["real"]
        max_cer = max(max_cer, *(np.max(x) for x in scores.values()))
        for i, (source, v) in enumerate(scores.items()):
            color, style = colors[i % len(colors)], styles[i % len(styles)]
            q1, median, q3 = np.quantile(v, [0.25, 0.5, 0.75])
            ranked = np.sort(v)
            # Equal scene weights and identical sample sizes give the exact 1D Wasserstein distance.
            w1 = np.mean(np.abs(ranked - np.sort(real)))
            rows.append(dict(scenario=scenario, source=source, scenes=len(v), mean=np.mean(v), q25=q1,
                             median=median, q75=q3, easy_count=np.count_nonzero(v < 0.20), easy_fraction=np.mean(v < 0.20),
                             wasserstein_to_real=w1, paired_mae=np.mean(np.abs(v-real)),
                             paired_spearman=spearmanr(v, real).statistic))
            label = "Rzeczywiste LR" if source == "real" else source
            ax.step(np.r_[0, ranked], np.arange(len(v)+1)/len(v), where="post", label=label, color=color,
                    linestyle=style, linewidth=2.3, alpha=0.95)
        ax.set_title(f"Scenariusz {scenario} · {len(real)} scen", loc="left", weight="semibold")
        ax.set(xlabel="CER sceny", ylim=(-0.012, 1.015))
        ax.grid(axis="both", color="#dde3e7", linewidth=0.7)
        ax.spines[["top", "right"]].set_visible(False)
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    for ax in axes:
        # Extend every ECDF plateau to the same axis limit after the last observed value.
        for line in ax.lines:
            x, y = line.get_data()
            line.set_data(np.r_[x, max_cer], np.r_[y, 1.0])
        ax.set_xlim(0, max_cer)
    axes[0].set_ylabel("Odsetek scen z CER ≤ wartości na osi X")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=6, frameon=False)
    fig.tight_layout(rect=(0.0, 0.09, 1, 1))
    with TemporaryDirectory(dir=output.parent) as temporary:
        result = Path(temporary) / "report"
        result.mkdir()
        fig.savefig(result / "cer_ecdf.png", dpi=160, bbox_inches="tight")
        plt.close(fig)
        with (result / "summary.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        result.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-scene", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summarize(args.per_scene, args.output)
