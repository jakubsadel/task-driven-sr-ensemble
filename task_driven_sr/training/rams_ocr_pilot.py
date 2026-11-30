"""Run the paired short RAMS study, using the same frozen alignment and sampled batches."""
import argparse
import uuid
import json
from pathlib import Path

import torch
import wandb
from omegaconf import OmegaConf
from srforge.metrics.regression import L1

from task_driven_sr.inference.models.architectures.rams import RAMS
from task_driven_sr.training.losses import CharacterWeightedL1, MaskedSobelLoss, SRLRConsistencyLoss
from task_driven_sr.training.pilot_data import PilotData, device_batch, save_tensor
from task_driven_sr.training.study import StudySampler
from task_driven_sr.training.study_metrics import PlateImageQuality
from task_driven_sr.training.train import load_config


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    temp.replace(path)


class Pilot:
    def __init__(self, config, output):
        self.cfg = OmegaConf.load(config)
        self.recipe = load_config(self.cfg.recipe, overrides=['model=rams', f'variant={self.cfg.variant}'])
        self.root = Path(output).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.device = torch.device('cuda:0')
        self.data = PilotData(self.cfg, self.recipe, self.root, self.device)
        self.l1 = L1()
        self.sobel = MaskedSobelLoss(squared=True)
        self.consistency = SRLRConsistencyLoss()
        self.characters = CharacterWeightedL1(boost=3.0)
        self.evaluator = None
        self.val_dataset = None

    def new_model(self):
        torch.manual_seed(self.cfg.seed)
        return RAMS(scale_factor=2, t=9, c=3, num_feature_attn_blocks=12).to(self.device)

    def new_optimizer(self, model):
        return torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)

    def tracker(self, name, job_type, extra=None):
        cfg = OmegaConf.to_container(self.cfg, resolve=True)
        cfg.update(extra or {})
        display_name = name
        if name == 'rlprr':
            stage_one = load_config(self.cfg.recipe, overrides=['model=rams', 'variant=01_rlprr'])
            cfg['group'] = stage_one.paths.tracking.group
            display_name = stage_one.paths.tracking.name
        cfg.update(architecture='RAMS', device=torch.cuda.get_device_name(), precision='fp32',
                   sources=dict(self.recipe.data.source_weights))
        run_dir = self.root / name
        run_dir.mkdir(parents=True, exist_ok=True)
        idfile = run_dir / 'wandb-id.txt'
        if not idfile.exists():
            idfile.write_text(uuid.uuid4().hex[:12])
        run = wandb.init(project=self.cfg.project, entity=self.cfg.entity, group=cfg['group'], name=display_name,
                         dir=str(run_dir), id=idfile.read_text().strip(), resume='allow', job_type=job_type,
                         config=cfg, mode='online', settings=wandb.Settings(disable_git=True, save_code=False))
        run.define_metric('global_step')
        for metric in ('train/*', 'val/*'):
            run.define_metric(metric, step_metric='global_step')
        return run

    def log(self, run, step, metrics):
        record = {'global_step': step, **metrics}
        with (self.root / run.name / 'history.jsonl').open('a') as stream:
            stream.write(json.dumps(record, allow_nan=False) + '\n')
        run.log(record)
        if any(k.startswith('val/') for k in metrics) or step % 100 == 0:
            print(run.name, step, {k: round(v, 5) for k, v in metrics.items()
                                  if k in ('train/image_loss', 'val/image_loss', 'val/plate_exact_match',
                                           'val/cer','val/psnr')}, flush=True)

    def objective(self, sr, batch):
        hr, mask = batch['hr'], batch['hr_valid_mask']
        loss = self.l1.calculate_score(sr, hr, mask) + 0.1 * self.sobel.calculate_score(sr, hr, mask)
        if 'char_mask' in batch:
            loss += 0.05 * self.consistency.calculate_score(sr, batch['lr_ref'], mask)
            loss += 0.05 * self.characters.calculate_score(sr, hr, mask, batch['char_mask'])
        return loss.mean()

    def validate(self, model, step, arm_folder):
        if self.evaluator is None:
            from task_driven_sr.training.pilot_validation import PilotValidation
            self.evaluator = PilotValidation(Path(self.recipe.paths.checkpoints), self.device)
            self.val_dataset = self.data.dataset(validation=True)
        destination = Path(arm_folder) / 'validation' / f'step-{step:05d}.csv'
        return self.evaluator.evaluate(model, self.data.stage2(self.val_dataset, 'validation'), destination)

    def pretrain(self):
        final = self.root / 'rlprr.pth'
        if final.is_file():
            return
        cfg = self.cfg
        folder = self.root / 'rlprr'
        with self.tracker('rlprr', 'pretrain') as run:
            ds, data = self.data.rlprr()
            _, val = self.data.rlprr(validation=True)
            if len(ds) != 166 or len(val['hr']) != 18:
                raise ValueError('Unexpected RLPRR partition sizes')
            quality = PlateImageQuality(str(self.device)).to(self.device)
            model = self.new_model()
            opt = self.new_optimizer(model)
            sampler = StudySampler(ds, cfg.batch_size * cfg.pretrain_steps_per_epoch, cfg.seed)
            first = self.restore(model, opt, folder)
            for epoch in range(first, cfg.pretrain_epochs):
                sampler.set_epoch(epoch)
                order = torch.tensor(list(sampler), device=self.device)
                losses = []
                model.train()
                for idx in order.split(cfg.batch_size):
                    b = {k: v[idx] for k, v in data.items()}
                    loss = self.objective(model(b['lrs']), b)
                    self.update(opt, loss)
                    losses.append(loss.detach())
                model.eval()
                with torch.no_grad():
                    metrics = []
                    for b in range(0, len(val['hr']), cfg.batch_size):
                        chunk = {k:v[b:b+cfg.batch_size] for k,v in val.items()}
                        sr = model(chunk['lrs'])
                        scores = quality.calculate_score(sr, chunk['hr'], chunk['hr_valid_mask'])
                        scores['image_loss'] = self.objective(sr, chunk).expand(len(sr))
                        metrics.append(scores)
                    vals = {'val/'+k:torch.cat([m[k] for m in metrics]).mean().item() for k in metrics[0]}
                step = (epoch+1)*cfg.pretrain_steps_per_epoch
                self.log(run, step, {'train/image_loss':torch.stack(losses).mean().item(), **vals})
                self.checkpoint(model, opt, epoch+1, folder)
            save_tensor(final, model.state_dict())

    @staticmethod
    def update(optimizer, loss):
        if not torch.isfinite(loss):
            raise FloatingPointError('Non-finite RAMS objective')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    @staticmethod
    def checkpoint(model, optimizer, epoch, folder):
        save_tensor(folder / 'state.pt', {'model':model.state_dict(),'optimizer':optimizer.state_dict(),'epoch':epoch})

    def restore(self, model, optimizer, folder):
        path = folder / 'state.pt'
        if not path.is_file():
            return 0
        state = torch.load(path, map_location=self.device, weights_only=True)
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        return state['epoch']

    def warmup(self):
        cfg = self.cfg
        if (self.root/'shared.pth').exists():
            return
        ds = self.data.dataset(validation=False)
        model = self.new_model()
        model.load_state_dict(torch.load(self.root/'rlprr.pth', map_location=self.device, weights_only=True))
        opt = self.new_optimizer(model)
        folder = self.root/'warmup'
        with self.tracker('warmup','shared-image-warmup') as run:
            first = self.restore(model, opt, folder)
            if first == 0:
                start_metrics = self.validate(model, 0, folder)
                self.log(run, 0, {'val/'+k:v for k,v in start_metrics.items()})
            for epoch in range(first, cfg.warmup_epochs):
                model.train()
                rolling = []
                for i, data in enumerate(self.data.stage2(ds, 'train', epoch), 1):
                    b = device_batch(data, self.device)
                    value = self.objective(model(b['lrs']), b)
                    self.update(opt, value)
                    rolling.append(value.detach())
                    step = epoch*cfg.steps_per_epoch + i
                    if i % 20 == 0:
                        self.log(run, step, {'train/image_loss':torch.stack(rolling).mean().item()})
                        rolling.clear()
                scores = self.validate(model, step, folder)
                self.log(run, step, {'val/'+k:v for k,v in scores.items()})
                if epoch+1 == 3:
                    save_tensor(self.root/'branch-03.pth', model.state_dict())
                    save_tensor(self.root/'branch-03-optimizer.pt', opt.state_dict())
                    save_json(self.root/'branch-03-metrics.json', scores)
                if epoch+1 == cfg.warmup_epochs:
                    save_json(self.root/'initial-metrics.json', scores)
                    save_tensor(self.root/'shared-optimizer.pt', opt.state_dict())
                    save_tensor(self.root/'shared.pth', model.state_dict())
                self.checkpoint(model, opt, epoch+1, folder)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=['cache','prepare','rlprr','warmup','image','parseq','ppocr','fastplate'])
    parser.add_argument('--config', default='configs/restore/pilot/rams_ocr.yaml')
    parser.add_argument('--output', required=True)
    parser.add_argument('--branch', type=int, choices=[3,8])
    args=parser.parse_args()
    ctx=Pilot(args.config, args.output)
    if args.phase == 'cache':
        for phase, count in [('validation', 1), ('calibration', 1), ('train', ctx.cfg.warmup_epochs + ctx.cfg.comparison_epochs)]:
            ds = ctx.data.dataset(validation=phase == 'validation')
            for epoch in range(count):
                size = sum(len(batch['name']) for batch in ctx.data.stage2(ds, phase, epoch))
                print(f'Aligned {size} {phase} scenes for epoch {epoch + 1}', flush=True)
        save_json(ctx.root/'cache-ready.json', {'epochs': ctx.cfg.warmup_epochs + ctx.cfg.comparison_epochs})
        return
    if args.phase in ('rlprr','prepare'):
        ctx.pretrain()
    if args.phase in ('warmup','prepare'):
        ctx.warmup()
    if args.phase not in ('rlprr','warmup','prepare'):
        from task_driven_sr.training.pilot_arms import run_arm
        run_arm(ctx,args.phase,start_epoch=args.branch)


if __name__ == '__main__':
    main()
