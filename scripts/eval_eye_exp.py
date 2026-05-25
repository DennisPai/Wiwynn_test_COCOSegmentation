"""Evaluate 16 ablation combos against human GT.

Metrics per combo:
- Per-eye Euclidean error (px) — matched 1-1 to GT eyes via Hungarian
- PCK@10 — % of predictions within 10 px of nearest GT
- PCK@30
- In-bbox rate
- L/R hit rate (only for detectors that output side; not for D8 frontal cat)
- Recall: % of GT eyes that have a matching prediction within 30 px

Output:
- outputs/eye_exp/_eval/ranking.md
- outputs/eye_exp/_eval/metrics.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

GT_DIR = Path("samples/cat_dog_10/gt_human")
EXP_DIR = Path("outputs/eye_exp")
OUT_DIR = EXP_DIR / "_eval"
OUT_DIR.mkdir(parents=True, exist_ok=True)

COMBOS = []
for d in ["D1", "D2", "D3", "D4", "D5", "D6", "D7", "D8"]:
    for s in ["S1", "S2"]:
        COMBOS.append(f"{d}_{s}")


def euclidean(p1, p2):
    return float(np.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2))


def load_gt() -> dict:
    """image_id -> list of {animal_idx, side, centroid}."""
    gt = {}
    for f in sorted(GT_DIR.glob("*.json")):
        with open(f) as fh:
            data = json.load(fh)
        gt[data["image_id"]] = data["eyes"]
    return gt


def evaluate_combo(combo: str, gt: dict) -> dict:
    pred_path = EXP_DIR / combo / "predictions.json"
    if not pred_path.exists():
        return {"combo": combo, "error": "no predictions"}
    with open(pred_path) as f:
        preds = json.load(f)

    # Match predictions to GT via Hungarian per image
    results = {
        "combo": combo,
        "per_image": [],
        "total_gt": 0,
        "total_pred": 0,
        "matched_errors_px": [],
        "lr_hits": 0,
        "lr_total": 0,
    }

    for r in preds:
        img_id = r["image_id"]
        if img_id not in gt:
            continue
        gt_eyes = gt[img_id]
        pred_eyes = r["predictions"]
        results["total_gt"] += len(gt_eyes)
        results["total_pred"] += len(pred_eyes)

        if not gt_eyes or not pred_eyes:
            continue

        # Cost matrix: Euclidean distance
        cost = np.zeros((len(pred_eyes), len(gt_eyes)))
        for i, p in enumerate(pred_eyes):
            for j, g in enumerate(gt_eyes):
                cost[i][j] = euclidean(p["centroid"], g["centroid"])
        row_ind, col_ind = linear_sum_assignment(cost)

        img_record = {"image_id": img_id, "matches": []}
        for ri, ci in zip(row_ind, col_ind):
            err = float(cost[ri][ci])
            p = pred_eyes[ri]
            g = gt_eyes[ci]
            results["matched_errors_px"].append(err)
            if g["side"] in ("left", "right") and p["side"] in ("left", "right"):
                results["lr_total"] += 1
                if p["side"] == g["side"]:
                    results["lr_hits"] += 1
            img_record["matches"].append({
                "pred_side": p["side"],
                "gt_side": g["side"],
                "pred": p["centroid"],
                "gt": g["centroid"],
                "error_px": err,
            })
        results["per_image"].append(img_record)

    # Aggregate metrics
    errors = results["matched_errors_px"]
    if errors:
        results["mean_error_px"] = float(np.mean(errors))
        results["median_error_px"] = float(np.median(errors))
        results["pck_10"] = sum(1 for e in errors if e <= 10) / len(errors)
        results["pck_30"] = sum(1 for e in errors if e <= 30) / len(errors)
    else:
        results["mean_error_px"] = float("inf")
        results["median_error_px"] = float("inf")
        results["pck_10"] = 0.0
        results["pck_30"] = 0.0
    results["lr_hit_rate"] = (results["lr_hits"] / results["lr_total"]) if results["lr_total"] else None
    results["recall_within_30px"] = sum(1 for e in errors if e <= 30) / max(results["total_gt"], 1)

    return results


def main():
    gt = load_gt()
    print(f"Loaded GT for {len(gt)} images: {list(gt.keys())}")

    all_results = []
    for combo in COMBOS:
        r = evaluate_combo(combo, gt)
        all_results.append(r)
        if "error" not in r:
            lr_str = f"{r['lr_hit_rate']:.0%}" if r['lr_hit_rate'] is not None else "n/a"
            print(f"  {combo}: pck@10={r['pck_10']:.0%} pck@30={r['pck_30']:.0%} "
                  f"mean_err={r['mean_error_px']:.1f}px L/R hit={lr_str} "
                  f"pred={r['total_pred']}/GT={r['total_gt']}")
        else:
            print(f"  {combo}: {r['error']}")

    # Save JSON
    with open(OUT_DIR / "metrics.json", "w") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    # Markdown ranking sorted by PCK@10 desc
    valid = [r for r in all_results if "error" not in r]
    valid.sort(key=lambda x: (-x["pck_10"], x["mean_error_px"]))
    with open(OUT_DIR / "ranking.md", "w") as f:
        f.write("# Eye Detection Ablation — 16 Combo Ranking\n\n")
        f.write(f"**GT**: {len(gt)} images, {sum(len(v) for v in gt.values())} eye centroids\n\n")
        f.write("**Note**: PCK@10 = 預測 centroid 距 GT ≤ 10 px 的比率（matched via Hungarian）。L/R hit rate 只對輸出左右標籤的 detector 算。\n\n")
        f.write("## 排名表（按 PCK@10 降序）\n\n")
        f.write("| Rank | Combo | PCK@10 | PCK@30 | mean err (px) | median err (px) | L/R hit | preds/GT | recall@30 |\n")
        f.write("|---|---|---|---|---|---|---|---|---|\n")
        for i, r in enumerate(valid, 1):
            lr_str = f"{r['lr_hit_rate']:.0%}" if r['lr_hit_rate'] is not None else "n/a"
            f.write(f"| {i} | {r['combo']} | {r['pck_10']:.0%} | {r['pck_30']:.0%} | "
                    f"{r['mean_error_px']:.1f} | {r['median_error_px']:.1f} | {lr_str} | "
                    f"{r['total_pred']}/{r['total_gt']} | {r['recall_within_30px']:.0%} |\n")

        f.write("\n## 判定（PCK@10 ≥ 50% 為 PASS）\n\n")
        passing = [r for r in valid if r["pck_10"] >= 0.5]
        f.write(f"**Passing combos**: {len(passing)}/16\n\n")
        if passing:
            for r in passing:
                f.write(f"- ✅ {r['combo']} (PCK@10 = {r['pck_10']:.0%})\n")
        else:
            f.write("⚠️ 沒有任何 combo 達到 PCK@10 ≥ 50%。建議進入「先 face 再 eye」階段。\n")

        f.write("\n## Per-image 詳細\n\n")
        for r in valid[:3]:  # top 3
            f.write(f"### {r['combo']}\n\n")
            for img_rec in r["per_image"]:
                f.write(f"**{img_rec['image_id']}**\n\n")
                if not img_rec["matches"]:
                    f.write("- (no matches)\n")
                    continue
                f.write("| pred side | gt side | pred (x,y) | gt (x,y) | error (px) |\n")
                f.write("|---|---|---|---|---|\n")
                for m in img_rec["matches"]:
                    f.write(f"| {m['pred_side']} | {m['gt_side']} | "
                            f"({m['pred'][0]:.0f},{m['pred'][1]:.0f}) | "
                            f"({m['gt'][0]:.0f},{m['gt'][1]:.0f}) | {m['error_px']:.1f} |\n")
                f.write("\n")

    print(f"\n✓ {OUT_DIR}/ranking.md")
    print(f"✓ {OUT_DIR}/metrics.json")


if __name__ == "__main__":
    main()
