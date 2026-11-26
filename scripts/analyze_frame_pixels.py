"""Measure red/blue cable-like pixel regions in Corridors v2 candidate frames.

Hazards&Robots cables are red/blue; debris, screws and warning tape are not
(tapes are red-white, so red detection is reported separately from blue).
No third-party imaging library: JPEG is decoded with `sips` to BMP, then the
BMP is parsed in pure Python.

The bottom band (y > 440 of 512) holds the robot's own orange body in this
dataset's frames; it is masked out by default so it is not counted as a red
target.  Disable with --mask-bottom 0 when measuring other datasets.

Usage:
    python3 scripts/analyze_frame_pixels.py DIR_WITH_JPGS... [--csv OUT.csv]
"""
import argparse
import csv
import subprocess
import sys
import tempfile
from pathlib import Path


def decode_bmp(path):
    data = path.read_bytes()
    if data[:2] != b'BM':
        raise ValueError(f'not a BMP: {path}')
    pixel_offset = int.from_bytes(data[10:14], 'little')
    width = int.from_bytes(data[18:22], 'little', signed=True)
    height = int.from_bytes(data[22:26], 'little', signed=True)
    bpp = int.from_bytes(data[28:30], 'little')
    if bpp != 24:
        raise ValueError(f'unsupported bpp {bpp}')
    top_down = height < 0
    height = abs(height)
    row_size = (width * 3 + 3) // 4 * 4
    pixels = []
    for y in range(height):
        row_start = pixel_offset + y * row_size
        row = data[row_start:row_start + width * 3]
        pixels.append([tuple(row[x * 3:x * 3 + 3]) for x in range(width)])
    if not top_down:
        pixels.reverse()
    return pixels  # list of rows of (b, g, r)


def bbox(points):
    if not points:
        return None
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return min(xs), min(ys), max(xs), max(ys)


def measure(jpg, mask_bottom=0):
    with tempfile.TemporaryDirectory() as tmp:
        bmp = Path(tmp) / 'frame.bmp'
        subprocess.run(['sips', '-s', 'format', 'bmp', str(jpg), '--out', str(bmp)],
                       check=True, capture_output=True)
        pixels = decode_bmp(bmp)
    height, width = len(pixels), len(pixels[0])
    total = width * height
    red, blue = [], []
    for y, row in enumerate(pixels):
        if mask_bottom and y >= height - mask_bottom:
            continue
        for x, (b, g, r) in enumerate(row):
            if r > 110 and r > g * 2.0 and r > b * 2.0:
                red.append((x, y))
            if b > 110 and b > g * 2.0 and b > r * 2.0:
                blue.append((x, y))
    red_box = bbox(red)
    blue_box = bbox(blue)
    return {
        'width': width, 'height': height, 'total_px': total,
        'red_px': len(red), 'red_frac': round(len(red) / total, 5),
        'blue_px': len(blue), 'blue_frac': round(len(blue) / total, 5),
        'red_bbox': red_box, 'blue_bbox': blue_box,
    }


def describe(metrics):
    parts = []
    for color, box in (('red', metrics['red_bbox']), ('blue', metrics['blue_bbox'])):
        count = metrics[f'{color}_px']
        if count < 8:
            parts.append(f'{color}: none')
            continue
        x0, y0, x1, y1 = box
        w, h = x1 - x0 + 1, y1 - y0 + 1
        parts.append(
            f"{color}: {count}px ({metrics[f'{color}_frac']:.2%}) "
            f"bbox {w}x{h} at ({x0},{y0})"
        )
    return '; '.join(parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('images', nargs='+', type=Path)
    parser.add_argument('--csv', type=Path)
    parser.add_argument('--mask-bottom', type=int, default=72,
                        help='忽略画面底部 N 行像素。默认 72 行，等价于只统计 y<440 的区域'
                             '（512 高的画面底部是机器人自身橙色机身）。用 0 关闭。'
                             '注意：传 440 会把 y>=72 全部屏蔽，几乎得不到任何信号。')
    args = parser.parse_args()
    jpgs = []
    for item in args.images:
        jpgs.extend(sorted(item.glob('*.jpg')) if item.is_dir() else [item])
    rows = []
    for jpg in jpgs:
        try:
            metrics = measure(jpg, args.mask_bottom)
        except (ValueError, subprocess.CalledProcessError) as exc:
            print(f'FAIL {jpg}: {exc}', file=sys.stderr)
            continue
        rows.append((jpg.name, metrics))
        print(f'{jpg.name:45s} {describe(metrics)}')
    if args.csv:
        with args.csv.open('w', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['image', 'width', 'height', 'red_px', 'red_frac',
                             'blue_px', 'blue_frac', 'red_bbox', 'blue_bbox'])
            for name, m in rows:
                writer.writerow([name, m['width'], m['height'], m['red_px'],
                                 m['red_frac'], m['blue_px'], m['blue_frac'],
                                 m['red_bbox'], m['blue_bbox']])


if __name__ == '__main__':
    sys.exit(main())
