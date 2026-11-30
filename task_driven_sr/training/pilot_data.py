"""Inputs shared by every arm of the RAMS OCR-loss comparison."""
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from task_driven_sr.inference.models.backends.pwc_alignment import PWCSequenceAligner
from task_driven_sr.training.data import RLPRBurstDataset
from task_driven_sr.training.study import StudySampler
from task_driven_sr.training.study_data import LRLPRMixture


def stack_scenes(entries):
    batch = dict(name=[e.name for e in entries])
    for key in ('lrs', 'hr', 'hr_valid_mask', 'lr_ref'):
        batch[key] = torch.stack([getattr(e, key) for e in entries])
    if hasattr(entries[0], 'char_mask'):
        batch.update(label=[e.label for e in entries], scenario=[e.scenario for e in entries],
                     char_mask=torch.stack([e.char_mask for e in entries]))
    return batch


def save_tensor(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    torch.save(value, tmp)
    tmp.replace(path)


def device_batch(batch, device):
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}


class PilotData:
    def __init__(self, config, recipe, directory, device):
        self.config = config
        self.recipe = recipe
        self.directory = directory
        self.device = device
        self.aligner = None

    def align(self, batch):
        if self.aligner is None:
            weights = Path(self.recipe.paths.checkpoints) / 'pwc/pwcnet-network-default.pth'
            self.aligner = PWCSequenceAligner(weights, device=str(self.device))
            if not self.aligner.available:
                raise RuntimeError(self.aligner.error)
        with torch.no_grad():
            return torch.stack([self.aligner.warp_burst(burst.to(self.device), ref_index=4).cpu()
                                for burst in batch])

    def rlprr(self, validation=False):
        paths = self.recipe.paths
        split = '10_val' if validation else '90_train'
        ds = RLPRBurstDataset(paths.rlpr, str(Path(paths.rlpr_splits) / f'rlprr_x2_random{split}_seed42.txt'))
        data = stack_scenes([ds[i] for i in range(len(ds))])
        data['lrs'] = self.align(data['lrs'])
        return ds, {k: v.to(self.device) for k, v in data.items() if torch.is_tensor(v)}

    def dataset(self, validation):
        return LRLPRMixture(self.recipe.paths,
                            {'lrlpr_a': 1, 'lrlpr_b': 1} if validation else self.recipe.data.source_weights,
                            split='val' if validation else 'train', reference_first=False,
                            lr_size=(32, 72), hr_size=(64, 144))

    def stage2(self, ds, phase, epoch=0):
        """Cache each FP32 aligned batch atomically for exact reuse across teachers."""
        cfg = self.config
        validation = phase == 'validation'
        if validation:
            indices = list(range(len(ds)))
        else:
            # Round up to a multiple of five for exact mixture quotas. Use the first 32
            # calibration batches on a separate seed, shared by all teachers.
            calibration = phase == 'calibration'
            steps = cfg.steps_per_epoch if not calibration else ((cfg.calibration_batches + 4) // 5) * 5
            sampler = StudySampler(ds, cfg.batch_size * steps, cfg.calibration_seed if calibration else cfg.seed)
            sampler.set_epoch(epoch)
            indices = list(sampler)
            if calibration:
                indices = indices[:cfg.calibration_batches * cfg.batch_size]
        folder = self.directory / 'batches' / phase / str(epoch)
        loader = None
        for start in range(0, len(indices), cfg.batch_size):
            idx = indices[start:start + cfg.batch_size]
            path = folder / f'{start // cfg.batch_size:04d}.pt'
            if path.is_file():
                if loader is not None:
                    next(loader)
                yield torch.load(path, weights_only=True)
                continue
            if loader is None:
                loader = iter(DataLoader(ds, sampler=indices[start:], batch_size=cfg.batch_size, num_workers=2,
                                         collate_fn=stack_scenes))
            batch = next(loader)
            batch['lrs'] = self.align(batch['lrs'])
            batch['brazilian'] = [ds.samples[i].source in ('lrlpr_a', 'lrlpr_b', 'lrlpr_synth')
                                  and ds.samples[i].directory.parent.name == 'Brazilian' for i in idx]
            save_tensor(path, batch)
            yield batch
