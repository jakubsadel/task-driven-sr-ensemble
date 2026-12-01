"""Register each real LRLPR HR3 target to the geometry of its LR3 reference frame.

LR and HR are separate crops of the same plate. Each is letterboxed onto its canvas, so on
the 64 x 144 HR canvas the two plates differ by about 5-10% in scale and a few pixels in
position. Pixel losses against such targets reward blur. This finds, per scene, one
axis-aligned similarity with separate horizontal and vertical scales (4 parameters) that maps
the HR canvas onto the upscaled LR3 canvas. A global transform can fix the framing; unlike
dense optical flow it cannot reshape characters to hide recognition errors.

The search maximizes the normalized cross-correlation of grayscale images at the LR canvas
resolution, so differences in brightness and contrast do not matter. A coarse grid is
followed by a finer one around the best point. Scenario A annotations give plate corners
for LR3 and HR3, which the report uses as an independent check.

    python -m task_driven_sr.training.lrlpr_registration --output ~/datasets/RESTORE_LRLPR26/registration/v1
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .data import _fit, _read_rgb
from .study_data import LRLPR_SUFFIX

LR_SIZE, HR_SIZE = (32, 72), (64, 144)
CORNERS = ("top-left", "top-right", "bottom-right", "bottom-left")
# Scenario B has no corners. Its scales stay within the corner fits of all 10,000 Scenario A
# tracks (0.5-99.5% plus margin). Its crops are less centred than A's (98% of A shifts are within
# 1.5 px, but 40% of B fits reached a 3 px bound and 7% a 12 x 8 px one), so shifts may go to 20 x 12 px.
BOUNDS = dict(sx=(0.72, 1.05), sy=(0.78, 1.10), tx=(-20.0, 20.0), ty=(-12.0, 12.0))
COARSE = dict(sx=np.arange(0.72, 1.051, 0.03), sy=np.arange(0.78, 1.101, 0.03),
              tx=np.arange(-20, 20.1, 2.0), ty=np.arange(-12, 12.1, 1.5))
FINE_STEP = dict(sx=0.0075, sy=0.0075, tx=0.25, ty=0.25)
# Scenario A: refine the corner fit only within this window, which covers the corner rounding.
CORNER_WINDOW = dict(sx=0.03, sy=0.03, tx=1.5, ty=1.5)
MIN_COVERAGE = 0.6
KEYS = ("sx", "sy", "tx", "ty")


def fit_geometry(source_hw, size):
    """Scale and offset of the letterbox placement used by the loaders (data._fit)."""
    (h, w), (th, tw) = source_hw, size
    scale = min(th / h, tw / w)
    rh, rw = max(1, min(th, round(h * scale))), max(1, min(tw, round(w * scale)))
    return np.array([rw / w, rh / h]), np.array([(tw - rw) // 2, (th - rh) // 2])


def affine_matrix(source_hw, transform, size=HR_SIZE):
    """2x3 matrix from original HR pixels to the registered HR canvas (cv2 convention)."""
    sx, sy, tx, ty = transform
    scale, offset = fit_geometry(source_hw, size)
    cx, cy = size[1] / 2, size[0] / 2
    # x_canvas = scale*(x+0.5) - 0.5 + offset; x_reg = sx*(x_canvas + 0.5 - cx) + cx - 0.5 + tx
    ax, ay = sx * scale[0], sy * scale[1]
    bx = sx * (0.5 * scale[0] + offset[0] - cx) + cx - 0.5 + tx
    by = sy * (0.5 * scale[1] + offset[1] - cy) + cy - 0.5 + ty
    return np.float32([[ax, 0, bx], [0, ay, by]])


def registered_hr(image, transform, size=HR_SIZE):
    """Registered HR canvas (uint8 RGB) and its valid mask, interpolated once from the original."""
    import cv2

    matrix = affine_matrix(image.shape[:2], transform, size)
    warped = cv2.warpAffine(image, matrix, (size[1], size[0]), flags=cv2.INTER_CUBIC,
                            borderMode=cv2.BORDER_REPLICATE)
    mask = cv2.warpAffine(np.ones(image.shape[:2], np.float32), matrix, (size[1], size[0]),
                          flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return warped, mask


def read_registration(path) -> dict[str, tuple[str | None, tuple[float, float, float, float]]]:
    """(HR frame, transform) per scene. Files without an hr_name column register HR3; a scene
    whose search did not beat the identity keeps (1, 1, 0, 0)."""
    with Path(path).expanduser().open(newline="") as stream:
        return {row["scene_relpath"]: (row.get("hr_name") or None, tuple(float(row[k]) for k in KEYS))
                for row in csv.DictReader(stream)}


class _Pairs(Dataset):
    def __init__(self, root, rows):
        self.root, self.rows = Path(root), rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        folder, suffix = self.root / row["scene_relpath"], LRLPR_SUFFIX[row["scenario"]]
        hr_name = row.get("hr_name") or f"hr-003{suffix}"
        lr, hr = _read_rgb(folder / f"lr-003{suffix}"), _read_rgb(folder / hr_name)
        to_tensor = lambda a: torch.from_numpy(np.ascontiguousarray(a)).float()
        corners = None
        annotation = folder / "annotations.json"
        if annotation.is_file():
            marks = json.loads(annotation.read_text()).get("corners") or {}
            if f"lr-003{suffix}" in marks and hr_name in marks:
                corners = (np.array([marks[f"lr-003{suffix}"][k] for k in CORNERS], float),
                           np.array([marks[hr_name][k] for k in CORNERS], float))
        return dict(index=index, lr=to_tensor(_fit(lr, LR_SIZE)).permute(2, 0, 1) / 255,
                    lr_mask=to_tensor(_fit(np.ones(lr.shape[:2], np.float32), LR_SIZE, mask=True))[None],
                    hr=to_tensor(_fit(hr, HR_SIZE)).permute(2, 0, 1) / 255,
                    hr_mask=to_tensor(_fit(np.ones(hr.shape[:2], np.float32), HR_SIZE, mask=True))[None],
                    lr_hw=np.array(lr.shape[:2]), hr_hw=np.array(hr.shape[:2]),
                    corners=corners)


def _gray(image):
    return (0.299 * image[:, 0] + 0.587 * image[:, 1] + 0.114 * image[:, 2])[:, None]


def _blur(image):
    kernel = torch.tensor([1, 4, 6, 4, 1], dtype=image.dtype, device=image.device)
    kernel = (kernel[:, None] * kernel[None]) / 256
    return F.conv2d(F.pad(image, (2, 2, 2, 2), mode="replicate"), kernel[None, None])


def _candidates(grid, device):
    mesh = torch.cartesian_prod(*(torch.as_tensor(grid[k], dtype=torch.float32) for k in ("sx", "sy", "tx", "ty")))
    return mesh.to(device)


def _score(hr, hr_mask, lr_gray, lr_mask, params, chunk=4096):
    """NCC at LR resolution and coverage of the LR valid area, for every candidate transform."""
    height, width = HR_SIZE
    scores, coverage = [], []
    for start in range(0, len(params), chunk):
        p = params[start:start + chunk]
        sx, sy, tx, ty = p.unbind(1)
        theta = torch.zeros(len(p), 2, 3, device=p.device)
        theta[:, 0, 0], theta[:, 1, 1] = 1 / sx, 1 / sy
        theta[:, 0, 2], theta[:, 1, 2] = -(2 * tx / width) / sx, -(2 * ty / height) / sy
        grid = F.affine_grid(theta, (len(p), 1, height, width), align_corners=False)
        warped = F.grid_sample(hr.expand(len(p), -1, -1, -1), grid, mode="bilinear", padding_mode="border",
                               align_corners=False)
        valid = F.grid_sample(hr_mask.expand(len(p), -1, -1, -1), grid, mode="nearest", padding_mode="zeros",
                              align_corners=False)
        warped, valid = _blur(F.avg_pool2d(warped, 2)), F.avg_pool2d(valid, 2) > 0.99
        mask = (valid & (lr_mask > 0.5)).float()
        count = mask.sum((1, 2, 3)).clamp_min(1)
        mean_a = (warped * mask).sum((1, 2, 3)) / count
        mean_b = (lr_gray * mask).sum((1, 2, 3)) / count
        da, db = (warped - mean_a[:, None, None, None]) * mask, (lr_gray - mean_b[:, None, None, None]) * mask
        ncc = (da * db).sum((1, 2, 3)) / (da.square().sum((1, 2, 3)).sqrt() * db.square().sum((1, 2, 3)).sqrt() + 1e-6)
        scores.append(ncc)
        coverage.append(count / (lr_mask > 0.5).float().sum().clamp_min(1))
    return torch.cat(scores), torch.cat(coverage)


def _canvas_corners(sample):
    """LR3 and HR3 plate corners on the HR canvas, or None without annotations."""
    if sample["corners"] is None:
        return None
    lr_corners, hr_corners = (np.asarray(c, float) for c in sample["corners"])
    lr_hw, hr_hw = (tuple(int(v) for v in sample[key]) for key in ("lr_hw", "hr_hw"))
    lr_scale, lr_offset = fit_geometry(lr_hw, LR_SIZE)
    hr_scale, hr_offset = fit_geometry(hr_hw, HR_SIZE)
    lr_canvas = ((lr_corners + 0.5) * lr_scale - 0.5 + lr_offset + 0.5) * 2 - 0.5
    hr_canvas = (hr_corners + 0.5) * hr_scale - 0.5 + hr_offset
    return lr_canvas, hr_canvas


def corner_fit(sample):
    """Least-squares (sx, sy, tx, ty) mapping the HR3 corners onto the LR3 corners."""
    corners = _canvas_corners(sample)
    if corners is None:
        return None
    lr_canvas, hr_canvas = corners
    centre = np.array([HR_SIZE[1] / 2, HR_SIZE[0] / 2])
    u = hr_canvas + 0.5 - centre
    fit = []
    for axis in (0, 1):
        design = np.stack([u[:, axis], np.ones(len(u))], 1)
        (scale, bias), *_ = np.linalg.lstsq(design, lr_canvas[:, axis], rcond=None)
        fit.append((scale, bias - centre[axis] + 0.5))
    return [fit[0][0], fit[1][0], fit[0][1], fit[1][1]]


def _best(hr, hr_mask, lr_gray, lr_mask, grid, device):
    params = _candidates(grid, device)
    ncc, cover = _score(hr, hr_mask, lr_gray, lr_mask, params)
    ncc = torch.where(cover >= MIN_COVERAGE, ncc, torch.full_like(ncc, -2))
    index = ncc.argmax()
    return params[index].tolist(), float(ncc[index]), float(cover[index])


def register(sample, device):
    """Scenario A: corner fit refined inside CORNER_WINDOW. Scenario B: bounded coarse-to-fine search."""
    hr = _gray(sample["hr"][None].to(device))
    hr_mask = sample["hr_mask"][None].to(device)
    lr_gray = _blur(_gray(sample["lr"][None].to(device)))
    lr_mask = sample["lr_mask"][None].to(device)
    start = corner_fit(sample)
    if start is None:
        method = "ncc-bounded"
        start, _, _ = _best(hr, hr_mask, lr_gray, lr_mask, COARSE, device)
        window = {key: 4 * FINE_STEP[key] for key in KEYS}
    else:
        method = "corners+ncc"
        window = CORNER_WINDOW
    grid = {}
    for value, key in zip(start, KEYS):
        low, high = BOUNDS[key] if method == "ncc-bounded" else (-np.inf, np.inf)
        grid[key] = np.clip(value + np.arange(-window[key], window[key] + 1e-9, FINE_STEP[key]), low, high)
        grid[key] = np.unique(grid[key])
    transform, ncc, cover = _best(hr, hr_mask, lr_gray, lr_mask, grid, device)
    identity, _ = _score(hr, hr_mask, lr_gray, lr_mask, torch.tensor([[1.0, 1.0, 0.0, 0.0]], device=device))
    return transform, ncc, cover, float(identity[0]), method, start


def corner_error(sample, transform):
    """Mean corner distance (HR canvas px) between registered HR3 and LR3, and before registration."""
    corners = _canvas_corners(sample)
    if corners is None:
        return None, None
    lr_canvas, hr_canvas = corners
    sx, sy, tx, ty = transform
    centre = np.array([HR_SIZE[1] / 2, HR_SIZE[0] / 2])
    moved = (hr_canvas + 0.5 - centre) * [sx, sy] + centre - 0.5 + [tx, ty]
    before = np.linalg.norm(hr_canvas - lr_canvas, axis=1).mean()
    after = np.linalg.norm(moved - lr_canvas, axis=1).mean()
    return float(before), float(after)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lrlpr", type=Path, default=Path("~/datasets/LRLPR-26").expanduser())
    parser.add_argument("--split", type=Path, default=Path("~/datasets/RESTORE_LRLPR26/splits/v1/lrlpr.csv").expanduser())
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, help="register only the first N scenes, for a preview")
    parser.add_argument("--hr-selection", type=Path,
                        help="legible_hr.csv from lrlpr_hr_selection: register its training HR frames instead of HR3")
    parser.add_argument("--min-ncc-gain", type=float, default=0.0)
    args = parser.parse_args(argv)
    with args.split.open(newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["split"] in ("train", "val")]
    if args.hr_selection:
        with args.hr_selection.open(newline="") as stream:
            chosen = {row["scene_relpath"]: row["hr_name"] for row in csv.DictReader(stream)}
        # The selection may list only some training tracks, e.g. those whose HR3 was replaced.
        rows = [{**row, "hr_name": chosen[row["scene_relpath"]]} for row in rows
                if row["split"] == "train" and row["scene_relpath"] in chosen]
    if args.limit:
        rows = rows[::max(1, len(rows) // args.limit)][:args.limit]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loader = DataLoader(_Pairs(args.lrlpr, rows), batch_size=None, num_workers=6)
    args.output.mkdir(parents=True, exist_ok=True)
    out = args.output / ("legible_hr_to_lr3.csv" if args.hr_selection else "hr3_to_lr3.csv")
    fields = ["scene_relpath", "scenario", "split", "hr_name", "method", "sx", "sy", "tx", "ty", "ncc_identity",
              "ncc_registered", "coverage", "corner_err_identity", "corner_err_corner_fit", "corner_err_registered",
              "status"]
    with out.with_suffix(".tmp").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for count, sample in enumerate(loader, 1):
            row = rows[sample["index"]]
            transform, ncc, cover, identity, method, start = register(sample, device)
            before, after = corner_error(sample, transform)
            _, fitted = corner_error(sample, start) if method == "corners+ncc" else (None, None)
            status = "ok" if ncc - identity >= args.min_ncc_gain else "identity"
            if status == "identity":
                transform = [1.0, 1.0, 0.0, 0.0]
            writer.writerow(dict(scene_relpath=row["scene_relpath"], scenario=row["scenario"], split=row["split"],
                                 hr_name=row.get("hr_name") or f"hr-003{LRLPR_SUFFIX[row['scenario']]}",
                                 method=method, corner_err_corner_fit="" if fitted is None else f"{fitted:.2f}",
                                 sx=f"{transform[0]:.4f}", sy=f"{transform[1]:.4f}", tx=f"{transform[2]:.2f}",
                                 ty=f"{transform[3]:.2f}", ncc_identity=f"{identity:.4f}", ncc_registered=f"{ncc:.4f}",
                                 coverage=f"{cover:.3f}",
                                 corner_err_identity="" if before is None else f"{before:.2f}",
                                 corner_err_registered="" if after is None else f"{after:.2f}", status=status))
            if count % 1000 == 0:
                print(f"{count}/{len(rows)}", flush=True)
    out.with_suffix(".tmp").replace(out)
    (args.output / "registration.json").write_text(json.dumps(
        {"lr_size": LR_SIZE, "hr_size": HR_SIZE, "bounds_without_corners": BOUNDS,
         "coarse": {k: [float(v[0]), float(v[-1]), float(v[1] - v[0])] for k, v in COARSE.items()},
         "fine_step": FINE_STEP, "corner_window": CORNER_WINDOW, "min_coverage": MIN_COVERAGE,
         "criterion": "grayscale NCC at LR resolution, 5-tap blur",
         "split": str(args.split), "scenes": len(rows)}, indent=2) + "\n")
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
