"""Train IntrinsicGrid on one scene: density, reflectance R, shading S and residual on a sparse voxel grid.

    python train.py --dataset nerf_synthetic --scene lego --out outputs/lego
    python train.py --dataset s4r --scene hotdog --out outputs/hotdog
    python train.py --dataset llff --scene fern --out outputs/fern
    python train.py --dataset real_object --scene mug --data data/real/object/mug --out outputs/mug

Every scene of a dataset uses configs/<dataset>.conf; --set KEY=VALUE overrides one value. The run folder gets
final.npz (model), labels.npz (materials and regions), cameras.npz (test cameras for the editor), metrics.json
(configuration and timing), train.log and overview.png. --diagnose also writes prefix.npz (the prefix model, scored by
evaluate.py --prefix), the overviews of the intermediate stages, the label image and events.jsonl.
Test metrics: evaluate.py.
"""

import argparse
import sys
from pathlib import Path

DATASETS = ('nerf_synthetic', 's4r', 'llff', 'real_object', 'real_llff')  # igrid.train.pipeline.DATASETS


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dataset', required=True, choices=DATASETS)
    parser.add_argument('--scene', required=True, help='scene name (own captures: any name)')
    parser.add_argument('--data', type=Path, help='own capture: dataset folder written by capture.py')
    parser.add_argument('--out', type=Path, help='output folder (default outputs/<dataset>/<scene>/seed<SEED>)')
    parser.add_argument('--diagnose', action='store_true', help='also save the prefix model and the stage outputs')
    parser.add_argument(
        '--set', action='append', default=[], metavar='KEY=VALUE', help='override one configuration value'
    )
    parser.add_argument('--smoke', type=Path, metavar='FOLDER', help='short run of every stage into FOLDER')
    parser.add_argument('--dry-run', action='store_true', help='print the resolved configuration and exit')
    options = parser.parse_args()
    from igrid.train import pipeline

    try:
        pipeline.run(
            options.dataset,
            options.scene,
            out=options.out,
            dry_run=options.dry_run,
            smoke=options.smoke,
            overrides=tuple(options.set),
            data=options.data,
            diagnose=options.diagnose,
        )
    except ValueError as error:
        if 'needs --data' in str(error):
            sys.exit(str(error))
        raise


if __name__ == '__main__':
    main()
