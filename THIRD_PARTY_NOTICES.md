# Third-party notices

This repository combines model implementations and publication-specific training
and inference code. Upstream components retain their own notices and terms.

| Component | Origin | Included notice |
| --- | --- | --- |
| RAMS architecture | [EscVM/RAMS](https://github.com/EscVM/RAMS), adapted to RGB ×2 and PyTorch | [Apache 2.0](licenses/RAMS-Apache-2.0.txt) |
| SBFBurst architecture | [AndersonCotrim/SBFBurst](https://github.com/AndersonCotrim/SBFBurst), adapted to RGB ×2 and torchvision deformable convolution | [Upstream notice](licenses/SBFBurst-LICENSE.txt), CC BY-NC-SA 4.0 |
| PWC-Net and CUDA correlation | [sniklaus/pytorch-pwc](https://github.com/sniklaus/pytorch-pwc), via the burst-SR implementations | [GPL 3.0](licenses/PWCNet-GPL-3.0.txt) |
| MagNAt architecture | Tomasz Tarasiewicz and Michal Kawulok, graph-based multi-image SR; task-specific model supplied for this work | See the accompanying paper; no separate source/weight reuse license is specified here |
| FastMagNAt for RESTORE training | [misr-ocr FastMagNAt](https://github.com/jakubsadel/misr-ocr/blob/5aee5fc6e2a677985c2263a575d9fda431843b54/src/misr_ocr/models/fastmagnat.py), adapted for dense nine-frame RGB bursts and ×2 reconstruction | Uses SR-Forge graph layers and the PWC-Net implementation credited above |
| FastPlate models | [ankandrew/fast-plate-ocr](https://github.com/ankandrew/fast-plate-ocr) and its [model releases](https://github.com/ankandrew/cnn-ocr-lp/releases/tag/arg-plates) | Models and configuration files retain their upstream terms |
| PARSeq recognizer | [baudm/parseq](https://github.com/baudm/parseq), minimal differentiable recognizer for training | [Apache 2.0](task_driven_sr/training/PARSEQ_LICENSE) and [upstream notice](task_driven_sr/training/PARSEQ_NOTICE) |
| srforge | [SR-Forge](https://gitlab.com/tarasiewicztomasz/sr-forge) | Installed dependency; framework source is not copied here |

The PWC-Net variants retain the trained architecture and weight format. MagNAt's
PWC wrapper computes correlation with PyTorch; the SBFBurst/RAMS PWC path uses
the CUDA correlation implementation. These are attributed to the same upstream
PWC implementation.

Dataset files are not redistributed by this repository. Obtain each dataset
from its provider and follow its access conditions. Dataset links and expected
layouts are described in the README.

Checkpoint hashes identify the exact files used by the release; they do not
change the terms attached to the original pretrained models.
