"""SAM 2 object alpha for the object mode (runs in the sam2 conda environment; igrid.capture.run calls it).

The frames (training-size PNG, one per image) are visited in the given order (igrid.capture.run: a nearest-neighbour
chain of the SfM camera centres starting at the prompt image, so that consecutive frames are close views) and handed
to the SAM 2 video predictor as a JPEG sequence. The prompt sits on the first frame and is propagated forward.
alpha = sigmoid(mask logits) at the frame resolution (soft over the 1-2 px of the logit transition), written as 8-bit
PNG <out>/<stem>.png.

Prompts:
  --auto-point x,y the projection of the cameras' axis convergence (the object the camera circles): SAM 2 image
                    predictor, one positive point, three masks; the largest one passing AUTO_CHECKS (area share,
                    contains the point, touches the image border little) prompts the video. None passes -> candidates.
  --candidates-only the candidates of the first frame (below) and stop.
  --pick 3,5 the union of these candidate masks (of the first frame) prompts the video.
  --box / --points a manual box / positive clicks (training-size pixels of the first frame), as before.
  --prompt JSON     {box, points, labels} on the first frame (positive and negative clicks; igrid.capture.run builds
                    it from the projected sparse points of the object box for the second pass).
Candidates: the three masks of the automatic point (part / sub-object / whole), then SAM 2 automatic masks of the first
frame (48 x 48 points, one level of zoomed crops so that small objects get points too), area CANDIDATE_AREA_MIN-AREA_MAX
of the image and not touching the image border (BORDER_MAX; background), near-duplicates (IoU > DUPLICATE_IOU) removed, at most CANDIDATES; <npz> holds them, <sheet> shows one
tile per candidate cropped to the region of all candidates (the mask bright, the rest dimmed, its number in the
corner). segment.json "status": "need_pick" = candidates written, rerun with --pick.

python -m igrid.capture.segment --frames DIR --order ORDER.json --out DIR --candidates NPZ --sheet JPG
                              (--auto-point x,y | --pick 3,5 | --candidates-only | --box x0,y0,x1,y1 | --points x,y;x,y)
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

AREA_MIN, AREA_MAX = 0.005, 0.6  # auto: mask share of the image
BORDER_MAX = 0.02  # auto: share of the image border pixels the mask may cover
CANDIDATES, DUPLICATE_IOU, CANDIDATE_AREA_MIN = 24, 0.85, 0.002


def checks(mask, point):
    """AUTO_CHECKS of one mask: (passed, record)."""
    h, w = mask.shape
    border = np.concatenate([mask[:2].ravel(), mask[-2:].ravel(), mask[:, :2].ravel(), mask[:, -2:].ravel()])
    x, y = int(round(point[0])), int(round(point[1]))
    record = dict(
        area=float(mask.mean()),
        border=float(border.mean()),
        contains_point=bool(0 <= x < w and 0 <= y < h and mask[y, x]),
    )
    passed = AREA_MIN <= record['area'] <= AREA_MAX and record['border'] <= BORDER_MAX and record['contains_point']
    return passed, record


def candidates(model, image, npz, sheet, stem, first=()):
    """`first` masks (the automatic point's) and the automatic masks of `image` -> npz (masks, frame stem) and the
    numbered contact sheet."""
    from PIL import Image, ImageDraw, ImageFont
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator

    generator = SAM2AutomaticMaskGenerator(
        model, points_per_side=48, pred_iou_thresh=0.8, stability_score_thresh=0.9, crop_n_layers=1
    )
    found = list(first) + [m['segmentation'] for m in sorted(generator.generate(image), key=lambda m: -m['area'])]
    keep = []
    for mask in found:
        if not CANDIDATE_AREA_MIN <= mask.mean() <= AREA_MAX or checks(mask, (-1, -1))[1]['border'] > BORDER_MAX:
            continue  # too small / too large, or touching the image border (background: table, wall)
        if any((mask & k).sum() / (mask | k).sum() > DUPLICATE_IOU for k in keep):
            continue
        keep.append(mask)
        if len(keep) == CANDIDATES:
            break
    if not keep:
        raise RuntimeError('SAM 2 found no candidate object in the prompt frame')
    np.savez_compressed(npz, masks=np.packbits(np.array(keep), axis=-1), shape=np.array(keep[0].shape), frame=stem)
    # tiles cropped to the region of the candidates (margin 15%), so that small objects stay legible
    ys, xs = np.nonzero(np.any(keep, 0))
    pad = 0.15 * max(np.ptp(xs), np.ptp(ys))
    x0, x1 = int(max(xs.min() - pad, 0)), int(min(xs.max() + pad, image.shape[1] - 1)) + 1
    y0, y1 = int(max(ys.min() - pad, 0)), int(min(ys.max() + pad, image.shape[0] - 1)) + 1
    image, keep = image[y0:y1, x0:x1], [k[y0:y1, x0:x1] for k in keep]
    tile_w = 300
    tile_h = int(round(image.shape[0] * tile_w / image.shape[1]))
    cols = 6
    rows = -(-len(keep) // cols)
    out = Image.new('RGB', (cols * tile_w, rows * tile_h), 'white')
    font = ImageFont.load_default(size=28)
    for i, mask in enumerate(keep):
        tile = np.where(mask[..., None], image, (image * 0.25).astype(np.uint8))
        edge = mask & ~(np.roll(mask, 1, 0) & np.roll(mask, -1, 0) & np.roll(mask, 1, 1) & np.roll(mask, -1, 1))
        tile[edge] = (255, 60, 60)
        t = Image.fromarray(tile).resize((tile_w, tile_h), Image.Resampling.LANCZOS)
        d = ImageDraw.Draw(t)
        d.rectangle((0, 0, 44, 34), fill='white')
        d.text((6, 2), str(i + 1), fill='black', font=font)
        d.rectangle((0, 0, tile_w - 1, tile_h - 1), outline='white', width=2)
        out.paste(t, ((i % cols) * tile_w, (i // cols) * tile_h))
    out.save(sheet, quality=92)
    return len(keep)


def main():
    from igrid.paths import SAM2_CHECKPOINT, SAM2_CONFIG

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--frames', type=Path, required=True)
    parser.add_argument('--order', type=Path, required=True, help='JSON list of frame stems; the first is prompted')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument(
        '--candidates', type=Path, required=True, help='npz of the numbered candidates (written / read)'
    )
    parser.add_argument('--sheet', type=Path, required=True, help='contact sheet of the candidates (jpg)')
    parser.add_argument('--auto-point', help='x,y (training-size pixels of the first frame)')
    parser.add_argument('--pick', help='candidate numbers, e.g. 3 or 3,5 (union)')
    parser.add_argument('--candidates-only', action='store_true')
    parser.add_argument('--box', help='x0,y0,x1,y1 (training-size pixels of the first frame)')
    parser.add_argument('--points', help='x,y;x,y;... positive clicks (training-size pixels of the first frame)')
    parser.add_argument('--prompt', type=Path, help='JSON {box, points, labels} on the first frame')
    parser.add_argument('--checkpoint', type=Path, default=SAM2_CHECKPOINT)
    parser.add_argument('--config', default=SAM2_CONFIG)
    o = parser.parse_args()
    import torch
    from PIL import Image
    from sam2.build_sam import build_sam2, build_sam2_video_predictor

    order = json.loads(o.order.read_text())
    first = np.asarray(Image.open(o.frames / f'{order[0]}.png').convert('RGB'))
    o.out.mkdir(parents=True, exist_ok=True)
    prompt = json.loads(o.prompt.read_text()) if o.prompt else None
    record = dict(checkpoint=str(o.checkpoint), config=o.config, order=order, prompt_frame=order[0], prompt=prompt)
    mask = None
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        if (o.candidates_only or o.auto_point) and not prompt:
            model = build_sam2(o.config, str(o.checkpoint), device='cuda', apply_postprocessing=False)
            masks = []
            if o.auto_point:
                from sam2.sam2_image_predictor import SAM2ImagePredictor

                point = [float(v) for v in o.auto_point.split(',')]
                predictor = SAM2ImagePredictor(model)
                predictor.set_image(first)
                masks, scores, _ = predictor.predict(
                    point_coords=np.array([point], np.float32),
                    point_labels=np.array([1], np.int32),
                    multimask_output=True,
                )
                tried = []
                for m, score in zip(masks.astype(bool), scores):
                    passed, info = checks(m, point)
                    tried.append(dict(info, score=float(score), passed=passed))
                    if passed and (mask is None or m.sum() > mask.sum()) and not o.candidates_only:
                        mask = m
                record['auto'] = dict(
                    point=point,
                    masks=tried,
                    chosen=None if mask is None else int(np.argmax([t['area'] if t['passed'] else -1 for t in tried])),
                )
                print(json.dumps(dict(auto=record['auto'])), flush=True)
            if mask is None:
                count = candidates(
                    model,
                    first,
                    o.candidates,
                    o.sheet,
                    order[0],
                    sorted(masks.astype(bool), key=lambda m: -m.sum()) if len(masks) else (),
                )
                (o.out.parent / 'segment.json').write_text(
                    json.dumps(dict(record, status='need_pick', candidates=count), indent=1) + '\n'
                )
                print(f'need pick: {count} candidates of frame {order[0]} in {o.sheet}', flush=True)
                return
            del model
            torch.cuda.empty_cache()
        if o.pick and not prompt:
            data = np.load(o.candidates)
            if str(data['frame']) != order[0]:
                raise SystemExit(f'the candidates belong to frame {data["frame"]}, not to the prompt frame {order[0]}')
            masks = np.unpackbits(data['masks'], axis=-1)[..., : int(data['shape'][1])].astype(bool)
            picked = [int(v) for v in o.pick.split(',')]
            if not all(1 <= v <= len(masks) for v in picked):
                raise SystemExit(f'--pick {o.pick}: candidates are numbered 1-{len(masks)}')
            mask = masks[[v - 1 for v in picked]].any(0)
            record['pick'] = picked
        sequence = o.out.parent / (o.out.name + '_jpeg')  # the video predictor reads <index>.jpg
        shutil.rmtree(sequence, ignore_errors=True)
        sequence.mkdir(parents=True)
        for i, stem in enumerate(order):
            Image.open(o.frames / f'{stem}.png').convert('RGB').save(sequence / f'{i:05d}.jpg', quality=95)
        predictor = build_sam2_video_predictor(o.config, str(o.checkpoint), device='cuda')
        state = predictor.init_state(video_path=str(sequence), offload_video_to_cpu=True)
        if prompt:
            predictor.add_new_points_or_box(
                inference_state=state,
                frame_idx=0,
                obj_id=1,
                box=np.array(prompt['box'], np.float32),
                points=np.array(prompt['points'], np.float32),
                labels=np.array(prompt['labels'], np.int32),
            )
        elif mask is not None:
            predictor.add_new_mask(inference_state=state, frame_idx=0, obj_id=1, mask=mask)
        else:
            if not (o.box or o.points):
                raise SystemExit('no prompt: --auto-point, --pick, --box or --points')
            box = np.array([float(v) for v in o.box.split(',')], np.float32) if o.box else None
            points = (
                np.array([[float(v) for v in p.split(',')] for p in o.points.split(';')], np.float32)
                if o.points
                else None
            )
            predictor.add_new_points_or_box(
                inference_state=state,
                frame_idx=0,
                obj_id=1,
                box=box,
                points=points,
                labels=None if points is None else np.ones(len(points), np.int32),
            )
        coverage = {}
        for index, _, logits in predictor.propagate_in_video(state):
            alpha = torch.sigmoid(logits[0, 0].float()).cpu().numpy()
            stem = order[index]
            Image.fromarray(np.round(alpha * 255).astype(np.uint8)).save(o.out / f'{stem}.png')
            coverage[stem] = float((alpha > 0.5).mean())
    shutil.rmtree(sequence)
    missing = [s for s in order if s not in coverage]
    if missing:
        raise RuntimeError(f'SAM 2 produced no mask for {missing[:5]}')
    (o.out.parent / 'segment.json').write_text(
        json.dumps(dict(record, status='done', box=o.box, points=o.points, coverage=coverage), indent=1) + '\n'
    )


if __name__ == '__main__':
    main()
