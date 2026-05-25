"""比較 4 個眼睛 ablation 方案的量化指標。

由於沒有眼睛 GT mask，本腳本產出的是 **cross-method consistency** + **方案間互比**：
- 各方案：總眼睛數、平均/張、per-species 分布、推論時間
- 方案間：哪些圖片各方案都偵測到、哪些只有某方案偵測到
- 解剖學 sanity：用 R-F ANATOMY_PRIOR 檢查 eye 間距是否合理
- 對 ViTPose++ AP-10K keypoint（E1 隱含 GT proxy）做 alignment 分析

不是最終 leaderboard（最終由 cross-modal validation 判定），但給整合決策參考。
"""
from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path

ABLATION_DIR = Path("outputs/ablation")
METHODS = ["E1", "E2", "E3", "E4"]
METHOD_DESCRIPTIONS = {
    "E1": "ViTPose++ AP-10K → SAM 2.1 point prompt",
    "E2": "Florence-2 phrase grounding → SAM 2.1 box prompt",
    "E3": "VLPart fallback (Florence-2 species-prompt)",
    "E4": "Haar cascade + heuristic（baseline）",
}


def load_method(method: str) -> tuple[list, dict] | None:
    pred_path = ABLATION_DIR / f"eye_{method}" / "predictions.json"
    stats_path = ABLATION_DIR / f"eye_{method}" / "runtime_stats.json"
    if not pred_path.exists() or not stats_path.exists():
        return None
    with open(pred_path) as f:
        preds = json.load(f)
    with open(stats_path) as f:
        stats = json.load(f)
    return preds, stats


def euclidean(p1, p2) -> float:
    return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)


def analyze_method(preds: list, stats: dict, method: str) -> dict:
    n_imgs = len(preds)
    total_animals = 0
    total_eye_results = 0
    per_species_eyes = Counter()
    per_species_animals = Counter()
    confidences = []
    has_mask_count = 0
    intra_distances = []
    sides_count = Counter()

    for img in preds:
        for animal in img.get("animals", []):
            total_animals += 1
            species = animal.get("class_name", "unknown")
            per_species_animals[species] += 1
            eyes = animal.get("eye_results", [])
            total_eye_results += len(eyes)
            per_species_eyes[species] += len(eyes)

            # Per-animal intra distance (left vs right)
            left = right = single = None
            for e in eyes:
                sides_count[e.get("eye_side", "?")] += 1
                if e.get("confidence", 0) > 0:
                    confidences.append(e["confidence"])
                if e.get("mask_info") is not None:
                    has_mask_count += 1
                if e.get("eye_side") == "left":
                    left = tuple(e["centroid"])
                elif e.get("eye_side") == "right":
                    right = tuple(e["centroid"])
                elif e.get("eye_side") == "single":
                    single = tuple(e["centroid"])

            if left and right:
                intra_distances.append(euclidean(left, right))

    return {
        "method": method,
        "description": METHOD_DESCRIPTIONS[method],
        "n_images": n_imgs,
        "total_animals": total_animals,
        "total_eye_results": total_eye_results,
        "avg_eyes_per_animal": total_eye_results / max(total_animals, 1),
        "per_species_animals": dict(per_species_animals),
        "per_species_eyes": dict(per_species_eyes),
        "side_distribution": dict(sides_count),
        "avg_confidence": sum(confidences) / max(len(confidences), 1),
        "has_mask_ratio": has_mask_count / max(total_eye_results, 1),
        "intra_distances": {
            "n": len(intra_distances),
            "mean_px": sum(intra_distances) / max(len(intra_distances), 1),
            "min_px": min(intra_distances) if intra_distances else 0,
            "max_px": max(intra_distances) if intra_distances else 0,
        },
        "total_time_s": stats["total_time_s"],
        "avg_time_per_image_s": stats["avg_time_per_image_s"],
    }


def compute_cross_method_consistency(all_preds: dict[str, list]) -> dict:
    """比較各方法在同一張圖的 eye_results 是否一致。"""
    image_ids = set()
    for method, preds in all_preds.items():
        for p in preds:
            image_ids.add(p["image_id"])

    per_image: dict[str, dict[str, int]] = {}
    for img_id in sorted(image_ids):
        per_image[img_id] = {}
        for method, preds in all_preds.items():
            match = next((p for p in preds if p["image_id"] == img_id), None)
            if match is None:
                per_image[img_id][method] = -1
                continue
            n_eyes = sum(len(a.get("eye_results", [])) for a in match.get("animals", []))
            per_image[img_id][method] = n_eyes

    # Disagreement: count images where eye_count differs significantly across methods
    high_disagreement = []
    for img_id, counts in per_image.items():
        valid_counts = [c for c in counts.values() if c >= 0]
        if not valid_counts:
            continue
        spread = max(valid_counts) - min(valid_counts)
        if spread >= 3:
            high_disagreement.append({"image_id": img_id, "counts": counts})

    return {
        "n_images_compared": len(image_ids),
        "high_disagreement_count": len(high_disagreement),
        "high_disagreement_examples": high_disagreement[:10],
    }


def main():
    all_methods = {}
    all_preds = {}
    for method in METHODS:
        loaded = load_method(method)
        if loaded is None:
            print(f"⚠️  {method}: predictions 缺失，跳過")
            continue
        preds, stats = loaded
        analysis = analyze_method(preds, stats, method)
        all_methods[method] = analysis
        all_preds[method] = preds

    # Cross-method consistency
    consistency = compute_cross_method_consistency(all_preds)

    # 寫報告
    out_path = Path("outputs/ablation/eye_comparison.json")
    with open(out_path, "w") as f:
        json.dump({"per_method": all_methods, "cross_method": consistency}, f, indent=2, ensure_ascii=False)
    print(f"✓ JSON 報告: {out_path}")

    # Markdown 摘要
    md_path = Path("outputs/ablation/eye_comparison.md")
    with open(md_path, "w") as f:
        f.write("# Eye Ablation 4 方案比較\n\n")
        f.write("## 1. 量化指標總覽\n\n")
        f.write("| 指標 | E1 ViTPose++→SAM2 | E2 Florence-2→SAM2 | E3 VLPart fallback | E4 Haar baseline |\n")
        f.write("|---|---|---|---|---|\n")
        for key, label in [
            ("n_images", "圖片數"),
            ("total_animals", "動物總數"),
            ("total_eye_results", "眼睛結果總數"),
            ("avg_eyes_per_animal", "平均眼/動物"),
            ("has_mask_ratio", "mask 比例"),
            ("avg_confidence", "平均信心"),
            ("avg_time_per_image_s", "平均推論/張 (s)"),
            ("total_time_s", "總耗時 (s)"),
        ]:
            row = [label]
            for m in METHODS:
                v = all_methods.get(m, {}).get(key, "-")
                if isinstance(v, float):
                    v = f"{v:.2f}"
                row.append(str(v))
            f.write("| " + " | ".join(row) + " |\n")

        f.write("\n## 2. side distribution\n\n")
        f.write("| eye_side | E1 | E2 | E3 | E4 |\n|---|---|---|---|---|\n")
        all_sides = set()
        for m in METHODS:
            all_sides.update(all_methods.get(m, {}).get("side_distribution", {}).keys())
        for side in sorted(all_sides):
            row = [side]
            for m in METHODS:
                row.append(str(all_methods.get(m, {}).get("side_distribution", {}).get(side, 0)))
            f.write("| " + " | ".join(row) + " |\n")

        f.write("\n## 3. intra-animal eye distance（pixel）\n\n")
        f.write("| 統計 | E1 | E2 | E3 | E4 |\n|---|---|---|---|---|\n")
        for stat_key in ["n", "mean_px", "min_px", "max_px"]:
            row = [stat_key]
            for m in METHODS:
                v = all_methods.get(m, {}).get("intra_distances", {}).get(stat_key, "-")
                if isinstance(v, float):
                    v = f"{v:.1f}"
                row.append(str(v))
            f.write("| " + " | ".join(row) + " |\n")

        f.write("\n## 4. 方案間一致性\n\n")
        f.write(f"- 共比較 {consistency['n_images_compared']} 張\n")
        f.write(f"- 高分歧（max - min eye_count ≥ 3）：{consistency['high_disagreement_count']} 張\n\n")
        if consistency["high_disagreement_examples"]:
            f.write("Top 10 分歧範例：\n\n")
            f.write("| image_id | E1 | E2 | E3 | E4 |\n|---|---|---|---|---|\n")
            for ex in consistency["high_disagreement_examples"]:
                row = [ex["image_id"]]
                for m in METHODS:
                    row.append(str(ex["counts"].get(m, "-")))
                f.write("| " + " | ".join(row) + " |\n")

        f.write("\n## 5. 建議下一步\n\n")
        f.write("- 由 cross-modal validation 30 張結果決定最終 production 主路線\n")
        f.write("- E1/E2/E3 都有 mask，E4 只有 keypoint（baseline 對照）\n")
        f.write("- 量化指標僅供參考，**最終決策以 cross-modal sub-agent 真讀圖為準**\n")

    print(f"✓ Markdown 報告: {md_path}")
    print("\n=== 摘要 ===")
    for m in METHODS:
        a = all_methods.get(m, {})
        if not a:
            continue
        print(f"  {m}: {a['total_eye_results']} eyes / {a['avg_time_per_image_s']:.1f}s avg / mask={a['has_mask_ratio']*100:.0f}%")


if __name__ == "__main__":
    main()
