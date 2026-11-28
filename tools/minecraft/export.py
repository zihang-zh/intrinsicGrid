"""Export an IntrinsicGrid run (final.npz + labels.npz) to a Minecraft Java schematic (.schem, Sponge v2).

    python tools/minecraft/export.py RUN_FOLDER --blocks 64 128 --out RUN_FOLDER/minecraft

Pipeline: decode density (relu) and reflectance (exp_clamp of the log storage, sRGB working space) ->
pool k^3 voxels into one block (k = 512 / blocks) -> a block is solid when the mean axis-column opacity inside it
exceeds --occupancy -> drop small floating components -> keep the surface shell -> colour each block by its
majority material (labels.npz, mean reflectance of the material) or by its own opacity-weighted reflectance
(--mode voxel) -> nearest block colour in CIELAB among the chosen block families (--family, default concrete)
-> rotate Z-up to Minecraft Y-up -> .schem + preview PNG.

Needs numpy, pillow; scipy for the component filter (skipped without it). No CUDA.
"""

import argparse
import gzip
import io
import struct
import zipfile
from pathlib import Path

import numpy as np

# Approximate average texture colours (sRGB) of opaque full blocks; --jar replaces them with values computed from
# the textures of your installed version.
PALETTE = {
    'white_concrete': (207, 213, 214),
    'orange_concrete': (224, 97, 0),
    'magenta_concrete': (169, 48, 159),
    'light_blue_concrete': (35, 137, 198),
    'yellow_concrete': (240, 175, 21),
    'lime_concrete': (94, 168, 24),
    'pink_concrete': (213, 101, 142),
    'gray_concrete': (54, 57, 61),
    'light_gray_concrete': (125, 125, 115),
    'cyan_concrete': (21, 119, 136),
    'purple_concrete': (100, 31, 156),
    'blue_concrete': (44, 46, 143),
    'brown_concrete': (96, 59, 31),
    'green_concrete': (73, 91, 36),
    'red_concrete': (142, 32, 32),
    'black_concrete': (8, 10, 15),
    'white_wool': (233, 236, 236),
    'orange_wool': (240, 118, 19),
    'magenta_wool': (189, 68, 179),
    'light_blue_wool': (58, 175, 217),
    'yellow_wool': (248, 197, 39),
    'lime_wool': (112, 185, 25),
    'pink_wool': (237, 141, 172),
    'gray_wool': (62, 68, 71),
    'light_gray_wool': (142, 142, 134),
    'cyan_wool': (21, 137, 145),
    'purple_wool': (121, 42, 172),
    'blue_wool': (53, 57, 157),
    'brown_wool': (114, 71, 40),
    'green_wool': (84, 109, 27),
    'red_wool': (160, 39, 34),
    'black_wool': (20, 21, 25),
    'terracotta': (152, 94, 67),
    'white_terracotta': (209, 178, 161),
    'orange_terracotta': (161, 83, 37),
    'magenta_terracotta': (149, 88, 108),
    'light_blue_terracotta': (113, 108, 137),
    'yellow_terracotta': (186, 133, 35),
    'lime_terracotta': (103, 117, 52),
    'pink_terracotta': (161, 78, 78),
    'gray_terracotta': (57, 42, 35),
    'light_gray_terracotta': (135, 106, 97),
    'cyan_terracotta': (86, 91, 91),
    'purple_terracotta': (118, 70, 86),
    'blue_terracotta': (74, 59, 91),
    'brown_terracotta': (77, 51, 35),
    'green_terracotta': (76, 83, 42),
    'red_terracotta': (143, 61, 46),
    'black_terracotta': (37, 22, 16),
    'stone': (125, 125, 125),
    'smooth_stone': (158, 158, 158),
    'andesite': (136, 136, 136),
    'polished_andesite': (132, 134, 133),
    'deepslate': (80, 80, 82),
    'polished_blackstone': (53, 48, 56),
    'iron_block': (220, 220, 220),
    'gold_block': (246, 208, 61),
    'quartz_block': (235, 229, 222),
    'snow_block': (249, 254, 254),
    'oak_planks': (162, 130, 78),
    'spruce_planks': (114, 84, 48),
    'birch_planks': (192, 175, 121),
    'dark_oak_planks': (66, 43, 20),
    'sandstone': (216, 203, 155),
}
FAMILIES = ('concrete', 'terracotta', 'wool', 'misc')


def family(block):
    for f in FAMILIES[:3]:
        if block.endswith(f):
            return f
    return 'misc'


DATA_VERSION = 3465  # 1.20.1; WorldEdit upgrades older data versions on load


# ---------------------------------------------------------------- colour
def srgb_to_linear(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c):
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)


def srgb_to_lab(c):
    lin = srgb_to_linear(np.clip(c, 0.0, 1.0))
    m = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = lin @ m.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def palette_from_jar(jar):
    """Mean colour of each palette block's texture in a Minecraft client .jar (side texture if the block has one)."""
    from PIL import Image

    out = {}
    with zipfile.ZipFile(jar) as z:
        names = set(z.namelist())
        for block in PALETTE:
            for stem in (block, f'{block}_side', block.replace('_block', '')):
                path = f'assets/minecraft/textures/block/{stem}.png'
                if path in names:
                    img = np.asarray(Image.open(io.BytesIO(z.read(path))).convert('RGBA'), np.float64) / 255
                    img = img[: img.shape[1]]  # animated textures: first frame
                    lin = srgb_to_linear(img[..., :3]).reshape(-1, 3).mean(0)
                    out[block] = tuple(np.round(linear_to_srgb(lin) * 255).astype(int))
                    break
            else:
                out[block] = PALETTE[block]
    return out


# ---------------------------------------------------------------- NBT / schematic
def _nbt_str(s):
    b = s.encode('utf-8')
    return struct.pack('>H', len(b)) + b


def _nbt_payload(tag, value):
    if tag == 2:
        return struct.pack('>h', value)
    if tag == 3:
        return struct.pack('>i', value)
    if tag == 7:
        return struct.pack('>i', len(value)) + bytes(value)
    if tag == 8:
        return _nbt_str(value)
    if tag == 11:
        return struct.pack('>i', len(value)) + struct.pack(f'>{len(value)}i', *value)
    if tag == 10:
        return b''.join(bytes([t]) + _nbt_str(k) + _nbt_payload(t, v) for k, (t, v) in value.items()) + b'\x00'
    raise ValueError(tag)


def _varints(values):
    out = bytearray()
    for v in values.tolist():
        while v >= 0x80:
            out.append((v & 0x7F) | 0x80)
            v >>= 7
        out.append(v)
    return out


def write_schem(path, ids, names):
    """ids: (W, H, L) int indices into names (MC x, y, z); names[0] must be air."""
    w, h, l = ids.shape
    data = _varints(ids.transpose(1, 2, 0).reshape(-1))  # index = x + z*W + y*W*L
    root = {
        'Version': (3, 2),
        'DataVersion': (3, DATA_VERSION),
        'Width': (2, w),
        'Height': (2, h),
        'Length': (2, l),
        'Offset': (11, [0, 0, 0]),
        'PaletteMax': (3, len(names)),
        'Palette': (10, {f'minecraft:{n}': (3, i) for i, n in enumerate(names)}),
        'BlockData': (7, data),
    }
    with gzip.open(path, 'wb') as f:
        f.write(b'\x0a' + _nbt_str('Schematic') + _nbt_payload(10, root))


# ---------------------------------------------------------------- grid
def load_run(run):
    with np.load(run / 'final.npz') as z:
        assert str(z['albedo_storage']) == 'rho_log_rgb' and str(z['albedo_activation']) == 'exp_clamp'
        assert str(z['density_activation']) == 'relu'
        assert str(z.get('working_rgb_space', 'srgb')) == 'srgb'
        lo, hi = float(z['log_component_min']), float(z['log_component_max'])
        links = z['links']
        reso = links.shape
        xyz = np.argwhere(links >= 0).astype(np.int32)
        rows = links[tuple(xyz.T)]
        del links
        coords = np.empty_like(xyz)
        coords[rows] = xyz
        del xyz, rows
        sigma = np.maximum(z['density_data'][:, 0], 0).astype(np.float32)
        albedo = np.clip(np.exp(np.clip(z['albedo_data'], lo, hi)), 0, 1).astype(np.float32)
        radius = z['radius'].astype(np.float64)
    material = np.full(len(sigma), -1, np.int64)
    labels = run / 'labels.npz'
    if labels.exists():
        with np.load(labels) as z:
            material[z['rows']] = z['material_1']
    voxel = 2 * radius / np.array(reso)
    return dict(coords=coords, sigma=sigma, albedo=albedo, material=material, reso=reso, voxel=voxel)


def block_occupancy(g, k, nb):
    """Mean opacity of the k*k axis-aligned columns crossing each block, max over the three axes."""
    c = g['coords']
    blk = c // k
    intra = c % k
    bid = (blk[:, 0].astype(np.int64) * nb + blk[:, 1]) * nb + blk[:, 2]
    occ = np.zeros(nb**3, np.float32)
    for a in range(3):
        o = [i for i in range(3) if i != a]
        col = bid * k * k + intra[:, o[0]] * k + intra[:, o[1]]
        tau = np.bincount(col, weights=g['sigma'] * g['voxel'][a], minlength=nb**3 * k * k)
        alpha = (1 - np.exp(-tau)).reshape(nb**3, k * k).mean(1)
        np.maximum(occ, alpha.astype(np.float32), out=occ)
        del tau, alpha
    return occ.reshape(nb, nb, nb), bid


def keep_components(solid, min_frac):
    try:
        from scipy import ndimage
    except ImportError:
        return solid
    lab, n = ndimage.label(solid, structure=ndimage.generate_binary_structure(3, 3))
    if n == 0:
        return solid
    size = np.bincount(lab.ravel())
    size[0] = 0
    keep = size >= min_frac * size.max()
    return keep[lab]


def surface(solid):
    p = np.pad(solid, 1)
    inner = (
        p[2:, 1:-1, 1:-1]
        & p[:-2, 1:-1, 1:-1]
        & p[1:-1, 2:, 1:-1]
        & p[1:-1, :-2, 1:-1]
        & p[1:-1, 1:-1, 2:]
        & p[1:-1, 1:-1, :-2]
    )
    return solid & ~inner


def block_colours(g, bid, nb, mode):
    alpha = 1 - np.exp(-g['sigma'] * g['voxel'].mean())
    lin = srgb_to_linear(g['albedo'])
    n = nb**3
    wsum = np.bincount(bid, weights=alpha, minlength=n)
    col = np.stack([np.bincount(bid, weights=alpha * lin[:, i], minlength=n) for i in range(3)], 1)
    col = col / np.maximum(wsum, 1e-12)[:, None]
    if mode == 'material':
        mat = g['material']
        lab = mat >= 0
        nm = int(mat.max()) + 1
        mw = np.bincount(mat[lab], weights=alpha[lab], minlength=nm)
        mcol = np.stack([np.bincount(mat[lab], weights=(alpha * lin[:, i])[lab], minlength=nm) for i in range(3)], 1)
        mcol = mcol / np.maximum(mw, 1e-12)[:, None]
        # majority material per block, opacity weighted
        key = bid[lab] * nm + mat[lab]
        uk, inv = np.unique(key, return_inverse=True)
        kw = np.bincount(inv, weights=alpha[lab])
        kb, km = uk // nm, uk % nm
        order = np.lexsort((-kw, kb))
        first = order[np.r_[True, kb[order][1:] != kb[order][:-1]]]
        col[kb[first]] = mcol[km[first]]
    return linear_to_srgb(col).reshape(nb, nb, nb, 3)


def quantise(colours, palette):
    names = list(palette)
    pal_lab = srgb_to_lab(np.array([palette[n] for n in names], np.float64) / 255)
    lab = srgb_to_lab(colours)
    d = ((lab[:, None, :] - pal_lab[None]) ** 2).sum(-1)
    return d.argmin(1), names


def preview(ids, rgb, path):
    """Front / side / top orthographic views (first solid block along the view axis, darker with depth)."""
    from PIL import Image

    views = []
    for axis, flip in ((2, False), (0, False), (1, True)):  # MC: look along +z, +x, -y
        v = np.moveaxis(ids, axis, 0)
        c = np.moveaxis(rgb, axis, 0)
        if flip:
            v, c = v[::-1], c[::-1]
        hit = v > 0
        first = hit.argmax(0)
        any_ = hit.any(0)
        img = np.take_along_axis(c, first[None, ..., None], 0)[0]
        shade = 1 - 0.5 * first / max(v.shape[0] - 1, 1)
        img = np.where(any_[..., None], img * shade[..., None], 1.0)
        if axis == 2:
            img = np.swapaxes(img, 0, 1)  # (x, y) -> rows y
        if axis != 1:
            img = img[::-1]  # y up; top view: rows x, cols z
        views.append((np.clip(img, 0, 1) * 255).astype(np.uint8))
    h = max(v.shape[0] for v in views)
    pad = [np.pad(v, ((0, h - v.shape[0]), (0, 4), (0, 0)), constant_values=255) for v in views]
    im = Image.fromarray(np.concatenate(pad, 1))
    scale = max(1, 768 // im.width)
    im.resize((im.width * scale, im.height * scale), Image.NEAREST).save(path)


def export(g, nb, args, palette, out):
    reso = g['reso'][0]
    assert all(r == reso for r in g['reso']) and reso % nb == 0, 'blocks must divide the grid resolution'
    k = reso // nb
    occ, bid = block_occupancy(g, k, nb)
    solid = keep_components(occ > args.occupancy, args.min_component)
    shell = surface(solid)
    rgb = block_colours(g, bid, nb, args.mode)
    flat = np.flatnonzero(shell)
    pidx, names = quantise(rgb.reshape(-1, 3)[flat], palette)
    ids = np.zeros(nb**3, np.int32)
    ids[flat] = pidx + 1
    ids = ids.reshape(nb, nb, nb)
    names = ['air'] + names
    # grid (x, y, z) Z-up -> Minecraft (X, Y, Z) = (x, z, -y); crop to the occupied box
    ids = np.transpose(ids, (0, 2, 1))[:, :, ::-1]
    qrgb = np.array([(255, 255, 255)] + [palette[n] for n in names[1:]], np.float64)[ids] / 255
    nz = np.argwhere(ids > 0)
    lo, hi = nz.min(0), nz.max(0) + 1
    ids, qrgb = ids[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]], qrgb[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]]
    used = np.unique(ids)
    remap = np.zeros(len(names), np.int32)
    remap[used] = np.arange(len(used))
    ids, names = remap[ids], [names[i] for i in used]
    stem = out / f'{args.name}_{nb}_{args.mode}_{"+".join(args.family)}'
    write_schem(stem.with_suffix('.schem'), ids, names)
    preview(ids, qrgb, stem.with_name(stem.name + '_preview.png'))
    counts = np.bincount(ids.ravel(), minlength=len(names))
    top = sorted(zip(counts[1:], names[1:]), reverse=True)[:8]
    print(
        f'{nb}^3 (k={k}): size {ids.shape} (X,Y,Z), {int((ids > 0).sum())} blocks, solid {int(solid.sum())}, '
        f'{len(names) - 1} block types -> {stem}.schem'
    )
    print('   ', ', '.join(f'{n} {c}' for c, n in top))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('run', type=Path, help='folder with final.npz (and labels.npz)')
    p.add_argument('--blocks', type=int, nargs='+', default=[64, 128], help='blocks along each grid side')
    p.add_argument('--mode', choices=['material', 'voxel'], default='material')
    p.add_argument('--occupancy', type=float, default=0.5, help='mean column opacity for a solid block')
    p.add_argument('--min-component', type=float, default=0.01, help='drop components below this share of the largest')
    p.add_argument(
        '--family',
        nargs='+',
        choices=FAMILIES + ('all',),
        default=['concrete'],
        help='block families to use (concrete: flat, untextured; terracotta: matte, muted; '
        'wool: woven texture; misc: stone, planks, metals; all: every family)',
    )
    p.add_argument('--jar', type=Path, help='Minecraft client .jar to compute the block colours from')
    p.add_argument('--out', type=Path)
    p.add_argument('--name', help='file name stem (default: run folder name)')
    args = p.parse_args()
    args.name = args.name or args.run.resolve().name
    out = args.out or args.run / 'minecraft'
    out.mkdir(parents=True, exist_ok=True)
    if 'all' in args.family:
        args.family = list(FAMILIES)
    palette = palette_from_jar(args.jar) if args.jar else PALETTE
    palette = {k: v for k, v in palette.items() if family(k) in args.family}
    g = load_run(args.run)
    for nb in args.blocks:
        export(g, nb, args, palette, out)


if __name__ == '__main__':
    main()
