"""frames of a video for the ingest stage (ffmpeg / ffprobe on PATH; scripts/env.sh puts the igrid ones first).

The video is cut into `count` equal windows of consecutive frames and the sharpest frame of each window (variance of
the Laplacian on a 480-px-wide grey copy) is kept, so motion-blurred frames are avoided. Frames are decoded in display
orientation (ffmpeg applies the rotation metadata) and written as PNG <video stem>_<frame index>.png, which sorts in
time order. Camera settings are read from the container tags (Blackmagic Camera: ISO, shutter, white balance, lens);
they describe the clip start only, so changes during the clip cannot be detected. HDR clips (HLG / PQ) are tone mapped
to sRGB; the sharpness score is computed on the decoded grey frames either way. The colour conversions of the capture inputs to sRGB."""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np

# --- colour conversions ---

P3_TO_SRGB = np.array(
    [[1.22494018, -0.22494018, 0.0], [-0.04205695, 1.04205695, 0.0], [-0.01963755, -0.07863605, 1.09827360]]
)
BT2020_TO_BT709 = np.array(
    [
        [1.66049100, -0.58764114, -0.07284986],
        [-0.12455047, 1.13289990, -0.00834942],
        [-0.01815076, -0.10057890, 1.11872966],
    ]
)
HLG_A, HLG_B, HLG_C = 0.17883277, 0.28466892, 0.55991073
HLG_WHITE = 0.75  # HLG reference white signal level (BT.2408)
PQ_WHITE = 203.0  # PQ reference white, cd/m^2 (BT.2408)
KNEE = 0.8  # linear level (x reference white) where the highlight roll-off starts


def srgb_decode(x):
    x = np.asarray(x, np.float64)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def srgb_encode(x):
    x = np.clip(np.asarray(x, np.float64), 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)


def p3_to_srgb(rgb):
    """Display P3 encoded RGB in [0, 1] -> sRGB encoded RGB in [0, 1]."""
    return srgb_encode(srgb_decode(rgb) @ P3_TO_SRGB.T)


def hlg_inverse_oetf(e):
    """BT.2100 HLG signal E' in [0, 1] -> normalised scene light E in [0, 1]."""
    e = np.clip(np.asarray(e, np.float64), 0.0, 1.0)
    return np.where(e <= 0.5, e * e / 3, (np.exp((e - HLG_C) / HLG_A) + HLG_B) / 12)


def pq_eotf(e):
    """SMPTE ST 2084 signal E' in [0, 1] -> display light in cd/m^2."""
    m1, m2, c1, c2, c3 = 2610 / 16384, 2523 / 4096 * 128, 3424 / 4096, 2413 / 4096 * 32, 2392 / 4096 * 32
    p = np.clip(np.asarray(e, np.float64), 0.0, 1.0) ** (1 / m2)
    return 10000 * (np.maximum(p - c1, 0) / (c2 - c3 * p)) ** (1 / m1)


def compress_highlights(linear, knee=KNEE):
    """Soft knee on the max channel m (hue kept): m for m <= knee, else knee + (1-knee) t / (t + 1-knee), t = m - knee
    (slope 1 at the knee, 1 approached slowly: 1 -> 0.9, 2 -> 0.97, 4 -> 0.99)."""
    m = linear.max(-1, keepdims=True)
    t = np.maximum(m - knee, 0.0)
    out = np.where(m > knee, knee + (1 - knee) * t / (t + 1 - knee), m)
    return linear * np.where(m > 0, out / np.maximum(m, 1e-12), 1.0)


def hdr_to_srgb(rgb, transfer):
    """Full-range non-linear BT.2020 R'G'B' in [0, 1] of an HLG / PQ video -> sRGB encoded RGB in [0, 1]."""
    if transfer == 'arib-std-b67':
        linear = hlg_inverse_oetf(rgb) / hlg_inverse_oetf(HLG_WHITE)
    elif transfer == 'smpte2084':
        linear = pq_eotf(rgb) / PQ_WHITE
    else:
        raise ValueError(f'not an HDR transfer: {transfer}')
    return srgb_encode(compress_highlights(np.maximum(linear @ BT2020_TO_BT709.T, 0.0)))


HDR_TRANSFERS = ('arib-std-b67', 'smpte2084')


# --- video frames ---

TAGS = {
    'com.blackmagic-design.camera.iso': 'ISO',
    'com.blackmagic-design.shutterSpeed': 'shutter',
    'com.blackmagic-design.camera.whiteBalanceKelvin': 'white_balance_kelvin',
    'com.blackmagic-design.camera.whiteBalanceTint': 'white_balance_tint',
    'com.blackmagic-design.camera.lensType': 'lens',
    'com.apple.quicktime.model': 'model',
    'com.apple.quicktime.software': 'software',
}
SHARPNESS_WIDTH = 480


def tool(name):
    path = shutil.which(name)
    if path is None:
        raise RuntimeError(f'{name} not found on PATH (the igrid environment provides it)')
    return path


def probe(path):
    out = subprocess.run(
        [
            tool('ffprobe'),
            '-v',
            'error',
            '-select_streams',
            'v:0',
            '-show_entries',
            'stream=width,height,nb_frames,avg_frame_rate,codec_name,color_transfer,color_range:stream_side_data='
            'rotation:format=duration:format_tags',
            '-of',
            'json',
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    info = json.loads(out)
    stream, tags = info['streams'][0], info['format'].get('tags', {})
    rotation = next((int(d['rotation']) for d in stream.get('side_data_list', []) if 'rotation' in d), 0)
    width, height = int(stream['width']), int(stream['height'])
    if rotation % 180:
        width, height = height, width
    num, den = map(int, stream['avg_frame_rate'].split('/'))
    return dict(
        width=width,
        height=height,
        frames=int(stream['nb_frames']),
        fps=num / den,
        rotation=rotation,
        codec=stream['codec_name'],
        transfer=stream.get('color_transfer'),
        range=stream.get('color_range'),
        duration=float(info['format']['duration']),
        settings={name: tags[key] for key, name in TAGS.items() if key in tags},
    )


def sharpness(path, info):
    """Laplacian variance of every frame (grey, SHARPNESS_WIDTH wide), streamed from ffmpeg."""
    w = SHARPNESS_WIDTH
    h = 2 * round(info['height'] * w / info['width'] / 2)
    process = subprocess.Popen(
        [tool('ffmpeg'), '-v', 'error', '-i', str(path), '-vf', f'scale={w}:{h},format=gray', '-f', 'rawvideo', '-'],
        stdout=subprocess.PIPE,
    )
    scores = []
    while True:
        buffer = process.stdout.read(w * h)
        if len(buffer) < w * h:
            break
        gray = np.frombuffer(buffer, np.uint8).reshape(h, w).astype(np.float32)
        laplacian = gray[1:-1, :-2] + gray[1:-1, 2:] + gray[:-2, 1:-1] + gray[2:, 1:-1] - 4 * gray[1:-1, 1:-1]
        scores.append(float(laplacian.var()))
    if process.wait():
        raise RuntimeError(f'ffmpeg failed while decoding {path}')
    return np.array(scores)


def frames(path, folder, count):
    """Write the sharpest frame of each of `count` windows to folder; returns (rows, info)."""
    path, folder = Path(path), Path(folder)
    info = probe(path)
    scores = sharpness(path, info)
    if len(scores) < count:
        raise ValueError(f'{path.name}: {len(scores)} frames, fewer than the {count} requested')
    edges = np.linspace(0, len(scores), count + 1).round().astype(int)
    chosen = [int(a + np.argmax(scores[a:b])) for a, b in zip(edges[:-1], edges[1:])]
    selection = '+'.join(f'eq(n\\,{i})' for i in chosen)
    temporary = folder / '_decoded'
    temporary.mkdir(parents=True)
    hdr = info['transfer'] in HDR_TRANSFERS
    if hdr:
        # HDR (HLG / PQ) frames are decoded to 16-bit full-range R'G'B' with the BT.2020 matrix (raw pipe:
        # PIL cannot hold 16-bit RGB) and tone mapped to sRGB (igrid.capture.video.hdr_to_srgb)
        from PIL import Image

        w, h = info['width'], info['height']
        process = subprocess.Popen(
            [
                tool('ffmpeg'),
                '-v',
                'error',
                '-i',
                str(path),
                '-vf',
                f"select='{selection}',"
                f"scale=in_color_matrix=bt2020:in_range={'pc' if info['range'] == 'pc' else 'tv'}:"
                'out_range=pc',
                '-fps_mode',
                'passthrough',
                '-f',
                'rawvideo',
                '-pix_fmt',
                'rgb48le',
                '-',
            ],
            stdout=subprocess.PIPE,
        )
        for k in range(count):
            buffer = process.stdout.read(w * h * 6)
            if len(buffer) < w * h * 6:
                break
            rgb = np.frombuffer(buffer, '<u2').reshape(h, w, 3) / 65535.0
            Image.fromarray(np.round(hdr_to_srgb(rgb, info['transfer']) * 255).astype(np.uint8)).save(
                temporary / f'{k + 1:05d}.png'
            )
        if process.wait():
            raise RuntimeError(f'ffmpeg failed while decoding {path}')
    else:
        subprocess.run(
            [
                tool('ffmpeg'),
                '-v',
                'error',
                '-i',
                str(path),
                '-vf',
                f"select='{selection}'",
                '-fps_mode',
                'passthrough',
                str(temporary / '%05d.png'),
            ],
            check=True,
        )
    decoded = sorted(temporary.iterdir())
    if len(decoded) != count:
        raise RuntimeError(f'ffmpeg wrote {len(decoded)} of {count} selected frames')
    rows = []
    for index, file in zip(chosen, decoded):
        name = f'{path.stem}_{index:05d}.png'
        file.rename(folder / name)
        rows.append(
            dict(
                name=name,
                file=name,
                frame=index,
                time=index / info['fps'],
                size=[info['width'], info['height']],
                sharpness=scores[index],
                window_median_sharpness=None,
            )
        )
    temporary.rmdir()
    window = [float(np.median(scores[a:b])) for a, b in zip(edges[:-1], edges[1:])]
    for row, median in zip(rows, window):
        row['window_median_sharpness'] = median
    return rows, dict(info, sharpness_all=dict(median=float(np.median(scores)), p10=float(np.percentile(scores, 10))))
