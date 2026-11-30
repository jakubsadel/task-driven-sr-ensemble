"""Launch the paired RAMS pilot in isolated processes with a wall-clock cap per arm."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from omegaconf import OmegaConf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/restore/pilot/rams_ocr.yaml')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--prepared-inputs', action='store_true',
                        help='RLPRR pretraining and frozen PWC cache already completed in this output directory')
    args = parser.parse_args()
    cfg = OmegaConf.load(args.config)
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    base = [sys.executable, '-u', '-m', 'task_driven_sr.training.rams_ocr_pilot']
    common = ['--config', args.config, '--output', str(root)]
    env = dict(os.environ, PYTHONUNBUFFERED='1')
    phases = [] if args.prepared_inputs else [('rlprr',None), ('cache',None)]
    if args.prepared_inputs and not all((root / name).is_file() for name in ('rlprr.pth','cache-ready.json')):
        parser.error('RLPRR weights and aligned cache are required for --prepared-inputs')
    phases += [('warmup',None), ('image',None), ('parseq',None), ('ppocr',None), ('fastplate',None),
               ('ppocr',3), ('ppocr',8)]
    def run_phase(phase, branch):
        name = f'{phase}-branch{branch:02}' if branch else phase
        arm = phase in ('image', 'parseq','ppocr','fastplate')
        if arm and (root/name/'last.json').is_file():
            return
        seconds = None
        if arm:
            started = root/name/'started.json'
            elapsed = time.time() - json.loads(started.read_text())['started_unix'] if started.is_file() else 0
            seconds = max(1, int(cfg.max_run_seconds - elapsed - 3))
        arguments = [*base, phase, *common]
        if branch:
            arguments += ['--branch', str(branch)]
        print(f'{time.strftime("%H:%M:%S")} running {name}', flush=True)
        with (root/f'{name}.log').open('a') as logs:
            subprocess.run(arguments, check=True, env=env, stdout=logs, stderr=subprocess.STDOUT, timeout=seconds)
    for phase, branch in phases:
        run_phase(phase, branch)
    # Follow up the strongest OCR candidate under the original, fixed-endpoint decision rule.
    endpoints = {arm: json.loads((root / arm / 'last.json').read_text())['validation']
                 for arm in ('parseq', 'ppocr', 'fastplate')}
    teacher = max(endpoints, key=lambda arm: (endpoints[arm]['plate_exact_match'], -endpoints[arm]['cer']))
    (root / 'timing-selection.json').write_text(json.dumps({
        'teacher': teacher, 'primary': 'macro exact at 10 epochs', 'tie_break': 'lower pooled CER',
        'endpoints': endpoints}, indent=2) + '\n')
    if teacher != 'ppocr':
        for branch in (3, 8):
            run_phase(teacher, branch)
    subprocess.run([sys.executable, 'tools/summarize_rams_ocr_pilot.py', str(root),
                    '--steps-per-epoch', str(cfg.steps_per_epoch)], check=True)


if __name__ == '__main__':
    main()
