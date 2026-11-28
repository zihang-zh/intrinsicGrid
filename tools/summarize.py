"""Average the test metrics of trained runs per dataset, in the columns of Tables I and II of the paper.

    python tools/summarize.py outputs/nerf_synthetic/*/seed*
    python tools/summarize.py outputs/llff/*/seed* --prefix

Every run folder needs metrics.json with test metrics (train.py writes them; evaluate.py --rule adds the Rule column).
Scenes are averaged over their seeds first, then datasets over scenes.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

COLUMNS = (
    ('PSNR', 'test_rgb_psnr', '.2f'),
    ('SSIM', 'test_rgb_ssim', '.3f'),
    ('LPIPS', 'test_rgb_lpips', '.3f'),
    ('Train', 'training_minutes', '.1f'),
    ('Raw PSNR', 'test_albedo_psnr_white_background', '.2f'),
    ('Raw SSIM', 'test_albedo_ssim_white_background', '.3f'),
    ('Raw LPIPS', 'test_albedo_lpips_white_background', '.3f'),
    ('Rule', 'rule', '.2f'),
    ('Scalar', 'test_albedo_psnr_scalar_corrected_white_background', '.2f'),
    ('Corr.', 'test_albedo_psnr_corrected_white_background', '.2f'),
)


def values(run, prefix):
    """The table values of one run (None where a metric is missing)."""
    record = json.loads((run / 'metrics.json').read_text())
    protocol = record.get('protocol', {})
    metrics = dict(protocol.get('prefix' if prefix else 'final', {}).get('metrics', {}))
    seconds = (
        record.get('details', {}).get('prefix_training_seconds')
        if prefix
        else record.get('metrics', {}).get('training_seconds')
    )
    metrics['training_minutes'] = seconds / 60 if seconds else None
    rule = protocol.get('rule', {}).get('metrics', {})
    metrics['rule'] = None if prefix else rule.get('test_albedo_psnr_white_background')
    dataset = metrics.get('dataset') or record.get('dataset', '?')
    scene = metrics.get('scene') or run.parent.name
    return dataset, scene, {key: metrics.get(key) for _, key, _ in COLUMNS}


def mean(rows):
    present = [r for r in rows if r is not None]
    return sum(present) / len(present) if present else None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('runs', nargs='+', type=Path)
    parser.add_argument(
        '--prefix', action='store_true', help='the prefix model (Ours (prefix)) instead of the final one'
    )
    options = parser.parse_args()
    scenes = defaultdict(lambda: defaultdict(list))
    for run in options.runs:
        if (run / 'metrics.json').is_file():
            dataset, scene, row = values(run, options.prefix)
            scenes[dataset][scene].append(row)
    header = ['Dataset', 'Scene', 'Seeds'] + [name for name, _, _ in COLUMNS]
    print(' | '.join(header))
    for dataset, by_scene in sorted(scenes.items()):
        averaged = {}
        for scene, rows in sorted(by_scene.items()):
            averaged[scene] = {key: mean([r[key] for r in rows]) for _, key, _ in COLUMNS}
            print(' | '.join([dataset, scene, str(len(rows))] + [cell(averaged[scene][k], f) for _, k, f in COLUMNS]))
        overall = {key: mean([a[key] for a in averaged.values()]) for _, key, _ in COLUMNS}
        print(' | '.join([dataset, 'mean', '-'] + [cell(overall[k], f) for _, k, f in COLUMNS]))


def cell(value, spec):
    return '-' if value is None else format(value, spec)


if __name__ == '__main__':
    main()
