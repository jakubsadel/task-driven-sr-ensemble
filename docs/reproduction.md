# Reproducing inference

The released ensemble preserves the final pipeline's model architectures,
preprocessing, temporal windows, OCR models, character fusion and image selection.
The checkpoint manifest records the original files used for the comparison.

On 14 September 2026, the extracted package and the original submission code were
run on all 39 development sequences using the same RTX 4090 and environment:
Python 3.12, PyTorch 2.8.0 + CUDA 12.6, srforge 0.15.2, ONNX Runtime GPU 1.25.1,
CuPy 14.0.1 and PyTorch Geometric 2.7.0.

| Check | Result |
| --- | --- |
| Final text | Identical for 39/39 sequences |
| Selected SR source | Identical for 39/39 sequences |
| Mean wECR | 10.71794871795 |
| Exact-match accuracy | 38.46153846% |
| Character accuracy | 81.56028369% |

In the independent package comparison, 36/39 SR images were pixel-exact; the
remaining three differed in one color-channel value each, by one 8-bit level.
Repeating the unchanged original implementation also produced isolated one-level
differences in MagNAt outputs. The graph/scatter CUDA path therefore does not
promise bit-exact images across repeated runs. This did not affect any text,
selected source or evaluation metric.

The comparison validates the extraction in this environment. Development data
were also used for adaptation and calibration during method development; these
numbers are not a new held-out evaluation. The public score reported in the
paper belongs to the earlier RAMS/SBFBurst whole-text fusion submission.

The installation commands were also exercised in a fresh virtual environment,
including a complete one-sequence run on an RTX 2080. The core contract tests
passed in a separate environment with CPU-only PyTorch and without the optional
MagNAt graph dependencies. Built wheels include the third-party license texts.

The simplified training configurations demonstrate task-driven training on
user-supplied datasets. They do not reproduce the complete historical synthetic
data curriculum or MagNAt training.

Short training checks used small synthetic image fixtures: RAMS image training
on CPU, SBFBurst image training on CUDA, and the combined OCR-aware stage for
both models with PWC and frozen PARSeq. The full-size SBFBurst task model updated
its SR parameters and exported weights that loaded strictly into the inference
architecture; PWC parameters stayed unchanged. The CPU integration test also
checks epoch continuation, scheduler/optimizer learning-rate state and random
state restoration. These checks validate the training connections and file
formats; they are not full dataset training or model-quality evaluations.

## SR-Forge 0.16.3 migration

On the same RTX 4090 and release weights, versions 0.15.2 and 0.16.3 produced
identical plate text and selected the same SR source on all 39 development
sequences. Of the 39 saved images, 34 matched pixel for pixel. Each of the
other five differed by one 8-bit level in one color channel of one pixel.

In a two-epoch CPU RAMS check, resuming a 0.15.2 checkpoint and its archived
configuration under 0.16.3 reproduced the uninterrupted 0.15.2 run's final
weights, AdamW state and learning-rate schedule. Each of the four training
recipes also completed a one-batch training and validation epoch on the RTX 4090.
