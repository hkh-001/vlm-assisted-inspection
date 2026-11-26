#!/usr/bin/env python3
"""pcb4 子集清点：按官方掩膜统计异常类别、缺陷尺寸，供分层抽样与漏报归因。"""
import csv
import os
import statistics
from collections import Counter, defaultdict

import numpy as np
from PIL import Image

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "数据", "VisA")
SUBSET = "pcb4"
ROOT = os.path.join(BASE, SUBSET)

# 官方 id2class.py 中 pcb4 的映射
ID2CLASS = {1: "Burnt", 2: "Scratch", 3: "Missing", 4: "Damage", 5: "Extra", 6: "Wrong Place", 7: "Dirt"}
CONSTRAINT = {"Missing", "Extra", "Wrong Place"}  # 约束型：缺件 / 多件 / 错位

LONG_EDGE = 1024  # 假定送模长边，用于换算缺陷在缩放后的等效像素


def main():
    with open(os.path.join(ROOT, "image_anno.csv"), newline="") as f:
        rows = list(csv.DictReader(f))

    per_class = defaultdict(list)          # class -> [(bbox_long_edge, area_ratio)]
    multi_class = 0
    no_mask = 0
    dims = Counter()
    out = []

    for r in rows:
        img_rel = r["image"].strip()
        ann = r["label"].strip()
        mask_rel = (r.get("mask") or "").strip()
        img_path = os.path.join(BASE, img_rel)
        w, h = Image.open(img_path).size
        dims[(w, h)] += 1
        rec = {"image": img_rel, "label": ann, "w": w, "h": h}

        if ann == "normal":
            out.append(rec)
            continue

        if not mask_rel:
            no_mask += 1
            out.append(rec)
            continue

        m = np.array(Image.open(os.path.join(BASE, mask_rel)))
        vals = [int(v) for v in np.unique(m) if int(v) != 0]
        if not vals:
            no_mask += 1
            out.append(rec)
            continue
        if len(vals) > 1:
            multi_class += 1

        total = m.shape[0] * m.shape[1]
        best = None
        for v in vals:
            ys, xs = np.nonzero(m == v)
            bw, bh = int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)
            area = int(len(xs))
            name = ID2CLASS.get(v, f"id{v}")
            per_class[name].append((max(bw, bh), area / total))
            if best is None or area > best[2]:
                best = (v, max(bw, bh), area, name)
        v, bl, area, name = best
        scale = LONG_EDGE / max(w, h)
        rec.update({
            "class": name,
            "classes_all": "|".join(ID2CLASS.get(v, str(v)) for v in vals),
            "defect_long_edge_px": bl,
            "defect_area_ratio": round(area / total, 5),
            "scaled_long_edge_px": round(bl * scale, 1),
            "all_classes": len(vals),
        })
        out.append(rec)

    # ---- 输出清单 ----
    fields = ["image", "label", "class", "classes_all", "w", "h", "defect_long_edge_px",
              "defect_area_ratio", "scaled_long_edge_px", "all_classes"]
    with open(os.path.join(BASE, "pcb4_inventory.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        wr.writeheader()
        for rec in out:
            wr.writerow(rec)

    # ---- 汇总 ----
    n_normal = sum(1 for r in rows if r["label"].strip() == "normal")
    n_anom = len(rows) - n_normal
    print(f"pcb4: normal={n_normal} anomaly={n_anom} rows={len(rows)}")
    print(f"多类掩膜样本={multi_class}  无掩膜异常={no_mask}")
    print(f"图像尺寸种类={len(dims)}  最常见={dims.most_common(3)}")
    print()
    print(f"{'类别':<12}{'张数':>5}{'桶':>8}{'缺陷边长中位':>14}{'面积占比中位':>14}{'送模后等效边长中位':>20}")
    for name in ["Burnt", "Scratch", "Dirt", "Damage", "Missing", "Extra", "Wrong Place"]:
        items = per_class.get(name, [])
        if not items:
            print(f"{name:<12}{0:>5}{'-':>8}{'-':>14}{'-':>14}{'-':>20}")
            continue
        longs = [x[0] for x in items]
        ratios = [x[1] for x in items]
        scale_med = statistics.median([max(r_["w"], r_["h"]) for r_ in out if r_.get("class") == name])
        sc = LONG_EDGE / statistics.median([max(r_["w"], r_["h"]) for r_ in out if r_.get("class") == name])
        bucket = "约束型" if name in CONSTRAINT else "表面型"
        print(f"{name:<12}{len(items):>5}{bucket:>8}{statistics.median(longs):>14.0f}"
              f"{statistics.median(ratios):>14.4f}{statistics.median(longs) * sc:>20.1f}")

    surf = [x for n in per_class if n not in CONSTRAINT for x in per_class[n]]
    cons = [x for n in per_class if n in CONSTRAINT for x in per_class[n]]
    print()
    for label, items in (("表面型", surf), ("约束型", cons)):
        if items:
            longs = [x[0] for x in items]
            print(f"{label}: 样本{len(items)} 缺陷边长中位{statistics.median(longs):.0f}px "
                  f"最小{min(longs)}px 最大{max(longs)}px")
    tiny = sum(1 for n in per_class for (bl, _) in per_class[n] if bl * LONG_EDGE / 1024 < 20)
    print(f"\n清单已写: 数据/VisA/pcb4_inventory.csv")


if __name__ == "__main__":
    main()
