"""Freeze VisA pcb4 development, reference and evaluation samples."""
import argparse
import csv
import json
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage


SEED = 20261124
CONSTRAINT = re.compile(r'\b(?:missing|extra|wrong place)\b', re.I)
APPEARANCE = re.compile(r'\b(?:burnt|scratch(?:es)?|damage[d]?|dirt[y]?)\b', re.I)


def read_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def inspect(root, row, annotation, max_edge):
    with Image.open(root / row['image']) as image:
        image.load()
        width, height = image.size
    scale = min(1, max_edge / max(width, height))
    sent_width, sent_height = round(width * scale), round(height * scale)
    label = annotation['label'].strip()
    mask = annotation['mask']
    if row['mask'] != mask:
        raise ValueError(f"Conflicting mask paths for {row['image']}")
    group, boxes, area = 'normal', [], 0.0
    if row['label'] == 'anomaly':
        constraint, appearance = CONSTRAINT.search(label), APPEARANCE.search(label)
        group = 'other'
        if constraint and not appearance:
            group = 'constraint'
        elif appearance and not constraint:
            group = 'appearance'
        with Image.open(root / mask) as source:
            pixels = np.asarray(source.convert('L')) > 0
        if pixels.shape != (height, width) or not pixels.any():
            raise ValueError(f'Invalid mask: {mask}')
        area = float(pixels.mean())
        components, _ = ndimage.label(pixels, structure=np.ones((3, 3)))
        for box in ndimage.find_objects(components):
            ys, xs = box
            w, h = xs.stop - xs.start, ys.stop - ys.start
            x, y = xs.start, ys.start
            boxes.append({
                'original_xywh': [x, y, w, h],
                'sent_xywh': [round(value * ratio, 2) for value, ratio in
                              zip((x, y, w, h), (sent_width / width, sent_height / height,
                                                 sent_width / width, sent_height / height))],
            })
    elif mask or label.lower() != 'normal':
        raise ValueError(f"Conflicting normal label for {row['image']}")
    return dict(row, category=label, group=group, width=width, height=height,
                sent_width=sent_width, sent_height=sent_height, mask_fraction=area,
                boxes=boxes)


def stratify(rows, count, rng):
    if len(rows) <= count:
        return rows[:]
    ordered = sorted(rows, key=lambda row: row['mask_fraction'])
    return [rng.choice(ordered[i * len(rows) // count:(i + 1) * len(rows) // count])
            for i in range(count)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path, help='Directory containing extracted pcb4/')
    parser.add_argument('split', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--max-edge', type=int, required=True, help='Provisional input size')
    args = parser.parse_args()
    if args.max_edge <= 0:
        parser.error('--max-edge must be positive')
    rows = [r for r in read_rows(args.split) if r['object'] == 'pcb4']
    annotations = {r['image']: r for r in read_rows(args.root / 'pcb4/image_anno.csv')}
    if not rows or len(rows) != len(annotations) or {r['image'] for r in rows} != annotations.keys():
        raise ValueError('Official split and pcb4 annotation inventories do not match')
    inventory = [inspect(args.root, row, annotations[row['image']], args.max_edge)
                 for row in rows]
    rng = random.Random(SEED)
    test = [row for row in inventory if row['split'] == 'test']
    normal = [row for row in test if row['group'] == 'normal']
    reference = rng.choice(normal)
    evaluation = rng.sample([row for row in normal if row != reference], 10)
    for group in ('appearance', 'constraint'):
        evaluation.extend(stratify([row for row in test if row['group'] == group], 10, rng))
    excluded = {row['image'] for row in [reference, *evaluation]}
    development = rng.sample([row for row in inventory if row['split'] == 'train'], 4)
    for group in ('appearance', 'constraint'):
        candidates = [row for row in test if row['group'] == group and row['image'] not in excluded]
        development.extend(stratify(candidates, 2, rng))
    frozen = [(role, row) for role, rows in
              [('development', development), ('reference', [reference]), ('evaluation', evaluation)]
              for row in rows]
    assert len({row['image'] for _, row in frozen}) == len(frozen)
    args.output.mkdir(parents=True, exist_ok=True)
    records = []
    for i, (role, row) in enumerate(frozen, 1):
        records.append(dict(sample_id=f'pcb4-{i:03}', role=role, seed=SEED,
                            **{**row, 'boxes': json.dumps(row['boxes'])}))
    counts = dict(
        max_edge=args.max_edge,
        inventory=dict(Counter(f"{r['split']}/{r['category']}" for r in inventory)),
        selection=dict(Counter(f"{role}/{r['group']}" for role, r in frozen)),
    )
    with (args.output / 'manifest.csv').open('x', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    with (args.output / 'inventory.json').open('x', encoding='utf-8') as stream:
        json.dump(counts, stream, indent=2)
    print(json.dumps(counts['selection'], indent=2))


if __name__ == '__main__':
    main()
