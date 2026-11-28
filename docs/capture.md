# Your own captures

Photos or a video → camera poses (COLMAP) → object mask (SAM 2, object mode only) → training.

| Mode | Scene type | Train flag |
|---|---|---|
| `object` | 360° capture around an object | `--dataset real_object` |
| `llff` | Forward-facing scene | `--dataset real_llff` |


## Capture Guidelines

- **Camera settings**: Lock exposure, white balance, focus, and use the main lens (`1×`). Turn off HDR, flash, filters, and video stabilization.
- **Lighting & scene**: Use static white lighting. Avoid strong color casts, mirrors, moving objects, and casting your own shadow.
- **Coverage**:
  - *Object*: 100–200 views circling the object at 2–3 heights (on a textured surface for reliable tracking).
  - *Forward-facing*: 20–60 views moving laterally across a plane facing the scene (< 15° rotation).
  - *Video*: Move slowly to avoid motion blur; `capture.py` automatically extracts the sharpest frames.

## Tools (once)

```bash
conda create -y -n colmap -c conda-forge "colmap=4.2.1=cuda*"
conda create -y -n sam2 python=3.11
conda run -n sam2 pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
git clone https://github.com/facebookresearch/sam2.git ~/projects/sam2/sam2
conda run -n sam2 bash -c "cd ~/projects/sam2/sam2 && pip install -e ."
mkdir -p ~/projects/sam2/checkpoints ~/projects/colmap
curl -L -o ~/projects/sam2/checkpoints/sam2.1_hiera_large.pt \
  https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt
curl -L -o ~/projects/colmap/vocab_tree_faiss_flickr100K_words256K.bin \
  https://github.com/colmap/colmap/releases/download/3.11.1/vocab_tree_faiss_flickr100K_words256K.bin
```

`capture.py` runs in the `igrid` environment and calls `colmap` and the `sam2` Python from their environments
directly. Other locations: `IGRID_COLMAP`, `IGRID_COLMAP_VOCAB_TREE`, `IGRID_SAM2_PYTHON`, `IGRID_SAM2_CHECKPOINT`.

## Dataset

```bash
python capture.py --mode object --images ~/photos/mug --scene mug
python capture.py --mode object --images ~/videos/mug.MOV --frames 200 --long-side 1024 --scene mug
python capture.py --mode llff --images ~/videos/desk.MOV --frames 200 --scene desk
```

Outputs are saved to `data/real/<mode>/<scene>/` (override root via `IGRID_REAL_ROOT`). By default, COLMAP uses sequential + loop-closure matching; add `--matcher exhaustive` for unordered photo collections.

Inspect `check/cameras.png`, `check/masks.jpg`, and any warnings in `capture.json` before training. If SAM 2 selects the wrong foreground object in `object` mode, inspect and pick the target mask IDs manually:

```bash
python capture.py --mode object --scene mug --stages segment --candidates              # writes check/candidates.jpg
python capture.py --mode object --scene mug --stages segment,convert,check --pick 1,4  # the numbers of your object
```

## Train, render, edit

```bash
python train.py --dataset real_object --scene mug --data data/real/object/mug --out outputs/mug
python train.py --dataset real_llff --scene desk --data data/real/llff/desk --out outputs/desk
python render.py outputs/mug
python editor.py --run outputs/mug
```

In `object` mode, training composites foreground objects over random backgrounds using the SAM 2 masks (pass `--set ALPHA_MASK=off` to train on a white background instead).
