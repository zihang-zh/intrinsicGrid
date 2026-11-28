<h1 align="center">IntrinsicGrid: Fast Material-Aware 3D Intrinsic Decomposition and Editing on Sparse Voxel Grids</h1>

<p align="center">
  Zihang Zhang and Fumihiko Ino<br>
  The University of Osaka
</p>

<p align="center">
  <a href="https://www.zihangzh.com/igrid">Project page</a>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;|&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
  <a href="https://drive.google.com/drive/folders/1f6UJZ1I9KxbLNMNj2XPp-uDmhYdPZ-af?usp=drive_link">Datasets</a>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;|&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
  <a href="https://drive.google.com/drive/folders/1crjVYJsAynd81TDx6WOg8DT7q6A-WnLU?usp=drive_link">Trained models</a>
</p>

<p align="center">
  <img src="assets/readme/overview.png" alt="IntrinsicGrid overview" width="100%">
</p>

Official implementation of **IntrinsicGrid** (journal extension of our ICASSP 2026 paper). IntrinsicGrid decomposes posed multi-view RGB images into density, RGB reflectance, scalar shading, and a view-dependent residual on a sparse voxel grid **without neural networks or pretrained predictors**. It trains in **4–9 minutes** and supports interactive editing across voxels, 3D regions, and materials without retraining.

<!-- Editing videos: upload the mp4 files in the GitHub web editor and paste the generated links here. -->

## Install

```bash
conda env create -f environment.yml && conda activate igrid
pip install -e . --no-build-isolation      # compiles the CUDA kernels for the GPU of this machine
```

## Data

[Download](https://drive.google.com/drive/folders/1f6UJZ1I9KxbLNMNj2XPp-uDmhYdPZ-af?usp=drive_link) the datasets and
put them under `data/` (or set the variable):

| Dataset | Folder | Variable |
|---|---|---|
| NeRF-Synthetic, re-rendered under the "city" light | `data/nerf_synthetic_city/<scene>_city` | `IGRID_NERF_SYNTHETIC_ROOT` |
| Synthetic4Relight | `data/Synthetic4Relight/<scene>` | `IGRID_S4R_ROOT` |
| LLFF | `data/nerf_llff_data/<scene>` | `IGRID_LLFF_ROOT` |

## Trained models

[Download](https://drive.google.com/drive/folders/1crjVYJsAynd81TDx6WOg8DT7q6A-WnLU?usp=drive_link) the trained models
and extract them into `weights/` (keep the `weights/<dataset>/<scene>/` layout) for evaluation, rendering and editing.
See [Train](#train) to train from scratch.

```bash
python evaluate.py weights/nerf_synthetic/lego --data data/nerf_synthetic_city/lego_city --rule
python render.py weights/llff/fern --data data/nerf_llff_data/fern
python editor.py --run weights/s4r/hotdog
```

## Train

```bash
python train.py --dataset nerf_synthetic --scene lego --out outputs/lego   # chair drums ficus lego materials mic ship
python train.py --dataset s4r --scene hotdog --out outputs/hotdog          # air_baloons chair hotdog jugs
python train.py --dataset llff --scene fern --out outputs/fern             # fern flower fortress horns leaves orchids room trex
```

Checkpoints, material/region labels, and visual overviews are saved to `--out` (add `--diagnose` to also save intermediate stage outputs and `prefix.npz`). Use `--set KEY=VALUE` to override any config option in `configs/<dataset>.conf` or `igrid/config.py`.

> **GPU Memory:** Training uses 7–8 GiB on object scenes and 14–21 GiB on LLFF. To reduce memory usage, pass `--set ADAM_STATE_DTYPE=bf16` or lower `MAX_GRID_ELEMENTS`.

## Evaluate

```bash
python evaluate.py outputs/lego --rule      # final model; --rule adds the brightness-rule column
python evaluate.py outputs/lego --prefix    # prefix model (needs train.py --diagnose)
```

Writes NVS and reflectance metrics (`Raw`, `Rule`, `Scalar`, and `Corr.`, matching Tables I–II in the paper) to `metrics.json`. Summarize multiple runs with:

```bash
python tools/summarize.py outputs/*              # final models
python tools/summarize.py outputs/* --prefix     # prefix models
```


## Render

```bash
python render.py outputs/lego
```

Writes orbit videos and test-view images of RGB, reflectance, shading, residual and materials to `outputs/lego/render/`.

## Edit

```bash
python editor.py --run outputs/lego    # then open http://localhost:8080
```

Select voxels, connected regions or materials, then recolour, map an image, scale shading, delete density or correct
a decomposition error; export to Minecraft. See [docs/editor.md](docs/editor.md).

## Your own captures scenes

See [docs/capture.md](docs/capture.md) to process custom photos or videos (via COLMAP + SAM 2) for training and editing.

## Citation

If you find this code useful, please cite our work (journal BibTeX to be updated upon publication):

```bibtex
@inproceedings{zhang2026intrinsicgrid,
  title     = {IntrinsicGrid: Grid-based Intrinsic Decomposition for Fast {3D} Scene Reconstruction},
  author    = {Zhang, Zihang and Ino, Fumihiko},
  booktitle = {Proc. IEEE Int. Conf. Acoust., Speech Signal Process. (ICASSP)},
  pages     = {9132--9136},
  year      = {2026}
}
```

## Acknowledgements

Our sparse voxel representation and CUDA renderer build upon [Plenoxels (`svox2`)](https://github.com/sxyu/svox2), and our problem formulation is inspired by [IntrinsicNeRF](https://github.com/zju3dv/IntrinsicNeRF)'s pioneering work on 3D intrinsic decomposition. We thank the authors for their great work and open-source contributions.


## License

Released under the [MIT License](LICENSE). Third-party code derived from Plenoxels is subject to its original BSD-2-Clause license ([THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).
