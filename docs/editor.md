# Editor

```bash
python editor.py --run outputs/lego     # open http://localhost:8080
ssh -L 8080:localhost:8080 <server> 'cd <repo> && python editor.py --run <run>'   # remote GPU
```

The editor runs directly from a trained folder (`final.npz`, `labels.npz`, `cameras.npz`) without needing the training images. Edits are saved as sessions under `<run>/editor/` (reopen with `--session <name>`, or load another checkpoint via `--checkpoint`).

*Tip: For offline viewing on another machine, prebuild a portable bundle with `python -m igrid.edit.session <run>` and open it with `--bundle <folder>`.*


## Selecting

Click in the viewport to select by **voxel**, connected **region**, **material** (fine `H` or coarse `2H`), or similar **appearance** (keys `1`–`4`). Use **Polygon** or **Cut** to split a selection, assign it as a new material, isolate it, or delete it. Selections can also be saved as named groups.

## Editing

| Edit | Effect |
|---|---|
| Recolour | sets reflectance **R** (*Keep texture* scales per-voxel brightness; *Flat colour* applies a uniform colour and neutralizes chromatic residuals) |
| Image | maps an image (`assets/paintings/` or an upload) onto the selection from the current view or its main plane |
| Shading | scales or sets S |
| Density | removes selected voxels or scales their density |
| Voxel | writes R, S or density of single voxels |
| Correct | transfers darkness from shading **S** to reflectance **R** while preserving rendered RGB (useful for fixing local shadow/material ambiguities) |

Every edit is a layer that can be hidden, renamed or deleted; undo and redo work across layers. **Export** writes the
edited model as `final.npz` with its `labels.npz`, which `render.py` and `evaluate.py` read like a training run.

## Minecraft

```bash
python tools/minecraft/export.py outputs/lego --blocks 64 128 --out outputs/minecraft/lego
```

Writes a Sponge `.schem` per size with a preview PNG. Blocks are coloured by material (`--mode voxel`: per block)
using the nearest concrete colour (`--family` adds other block families).
