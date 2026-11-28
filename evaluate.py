"""Score trained runs on their test views: RGB PSNR / SSIM / LPIPS and reflectance (raw, Scalar, Corr.).

    python evaluate.py outputs/lego                 # the final model
    python evaluate.py outputs/lego --rule          # also the shared brightness rule (Rule)
    python evaluate.py outputs/lego --prefix        # the prefix model (prefix.npz, written by train.py --diagnose)
    python evaluate.py weights/nerf_synthetic/lego --data data/nerf_synthetic_city/lego_city   # released weights

The scores go to the protocol section of RUN/metrics.json (final, prefix, rule). Rendering speed (FPS) is measured
while the test views are exported. Ground-truth albedo is read only here, never in training.
"""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('runs', nargs='+', type=Path, help='run folders with final.npz')
    parser.add_argument('--prefix', action='store_true', help='score the prefix model (RUN/prefix.npz) instead')
    parser.add_argument('--rule', action='store_true', help='also score the reflectance under the brightness rule')
    parser.add_argument('--keep-predictions', action='store_true', help='write the test-view predictions to RUN/')
    parser.add_argument('--data', type=Path, help='dataset scene folder replacing the recorded one (one run only)')
    options = parser.parse_args()
    if options.data and len(options.runs) > 1:
        parser.error('--data takes one run')
    from igrid.config import compile_extensions
    from igrid.evaluate import brightness_rule, evaluate, export, export_prefix_file

    compile_extensions()
    for run in options.runs:
        if options.prefix:
            export_prefix_file(run, files=options.keep_predictions, data=options.data)
        else:
            export(run, files=options.keep_predictions, data=options.data)
        metrics = evaluate(run, 'prefix_' if options.prefix else '', keep_predictions=options.keep_predictions)
        print(json.dumps(metrics, default=str))
        if options.rule and not options.prefix:
            print(json.dumps(brightness_rule(run, data=options.data)['metrics'], default=str))


if __name__ == '__main__':
    main()
