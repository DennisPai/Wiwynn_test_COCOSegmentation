"""
Markdown 報告產生器。

為每次 `cli run` 產生：
1. 整體摘要（動物數、偵測方法分佈、驗證通過率）
2. 每張圖的量測結果表格
3. 解剖學驗證結果
4. fallback 統計（heuristic vs haar_cascade）
"""
from __future__ import annotations

import datetime
from pathlib import Path
from typing import Dict, List, Optional

from src.metrology.validator import validation_summary


def generate_run_report(
    image_paths: List[Path],
    all_detections: Dict[str, List],
    all_eye_results: Dict[str, List],
    all_distances: Dict[str, List],
    all_validations: Dict[str, List],
    output_path: Optional[Path] = None,
    scale_ref_cm_per_px: Optional[float] = None,
) -> str:
    """
    產生完整的 Markdown 報告。

    參數
    ----
    image_paths : List[Path]
        處理過的圖片路徑列表
    all_detections : Dict[str, List[AnimalDetection]]
        key = file_name，value = detection 列表
    all_eye_results : Dict[str, List[AnimalEyeResult]]
        key = file_name，value = eye result 列表
    all_distances : Dict[str, List[Dict]]
        key = file_name，value = distance record 列表
    all_validations : Dict[str, List[ValidationResult]]
        key = file_name，value = validation result 列表
    output_path : Path, optional
        若指定則將報告寫入此路徑
    scale_ref_cm_per_px : float, optional
        尺度換算比例

    回傳
    ----
    str
        Markdown 格式報告字串
    """
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    unit = "cm" if scale_ref_cm_per_px else "px"

    lines: List[str] = []

    # ── 標題 ──────────────────────────────────────────────────────────────────
    lines.append("# COCO Animal Eye Metrology — 執行報告")
    lines.append("")
    lines.append(f"**執行時間**：{now}")
    lines.append(f"**量測單位**：{unit}")
    if scale_ref_cm_per_px:
        lines.append(f"**尺度換算**：1px = {scale_ref_cm_per_px:.4f} cm")
    lines.append("")

    # ── 摘要統計 ──────────────────────────────────────────────────────────────
    total_images = len(image_paths)
    total_animals = sum(len(v) for v in all_detections.values())
    total_haar = sum(
        sum(1 for r in v if r.get("method") == "haar_cascade")
        for v in all_eye_results.values()
    )
    total_heuristic = sum(
        sum(1 for r in v if r.get("method") == "heuristic")
        for v in all_eye_results.values()
    )
    total_eye_results = total_haar + total_heuristic
    total_valid = sum(
        sum(1 for vr in v if vr.get("is_valid", False))
        for v in all_validations.values()
    )
    total_validations = sum(len(v) for v in all_validations.values())

    lines.append("## 整體摘要")
    lines.append("")
    lines.append(f"| 項目 | 數值 |")
    lines.append(f"|---|---|")
    lines.append(f"| 處理圖片數 | {total_images} |")
    lines.append(f"| 偵測動物總數 | {total_animals} |")
    lines.append(f"| Haar cascade 偵測 | {total_haar} |")
    lines.append(f"| Heuristic fallback | {total_heuristic} |")
    if total_eye_results > 0:
        fallback_pct = 100.0 * total_heuristic / total_eye_results
        lines.append(f"| Fallback 比例 | {fallback_pct:.1f}% |")
    lines.append(f"| 解剖學驗證通過 | {total_valid} / {total_validations} |")
    # 使用 validation_summary 計算整體通過率
    all_vr_list = [vr for vr_list in all_validations.values() for vr in vr_list]
    if all_vr_list and isinstance(all_vr_list[0], dict):
        # 把 dict 轉成輕量結構
        class _VR:
            def __init__(self, d):
                self.is_valid = d.get("is_valid", False)
                self.anatomical_ok = d.get("anatomical_ok", False)
                self.symmetry_ok = d.get("symmetry_ok", False)
        vr_objs = [_VR(v) for v in all_vr_list]
        summary = validation_summary(vr_objs)  # type: ignore[arg-type]
        lines.append(f"| 解剖學通過率 | {summary['pass_rate']:.1%} |")
    lines.append("")

    # ── 逐圖結果 ──────────────────────────────────────────────────────────────
    lines.append("## 逐圖量測結果")
    lines.append("")

    for img_path in image_paths:
        file_name = img_path.name
        detections = all_detections.get(file_name, [])
        eye_results = all_eye_results.get(file_name, [])
        distances = all_distances.get(file_name, [])
        validations = all_validations.get(file_name, [])

        lines.append(f"### {file_name}")
        lines.append("")
        lines.append(f"- 偵測動物數：{len(detections)}")
        lines.append(f"- 眼睛偵測結果：{len(eye_results)} 隻")
        lines.append("")

        # 動物偵測摘要
        if detections:
            lines.append("**動物偵測**")
            lines.append("")
            lines.append("| 序號 | 類別 | 信心 | 方法 |")
            lines.append("|---|---|---|---|")
            for det in detections:
                if isinstance(det, dict):
                    idx = det.get("idx", "?")
                    class_name = det.get("class_name", "?")
                    conf = det.get("confidence", 0)
                else:
                    idx = det.idx
                    class_name = det.class_name
                    conf = det.confidence
                # 取對應的眼睛偵測方法
                eye_method = "N/A"
                for er in eye_results:
                    if isinstance(er, dict):
                        if er.get("animal_idx") == idx:
                            eye_method = er.get("method", "?")
                    else:
                        if er.animal_idx == idx:
                            eye_method = er.method
                lines.append(f"| {idx} | {class_name} | {conf:.2f} | {eye_method} |")
            lines.append("")

        # 距離量測結果
        intra_records = [r for r in distances if r.get("type") == "intra"]
        inter_records = [r for r in distances if r.get("type") == "inter"]

        if intra_records:
            lines.append("**雙眼距離（同一動物）**")
            lines.append("")
            lines.append(f"| 動物 | 類別 | 距離（{unit}） | 左眼方法 | 右眼方法 | 左眼信心 | 右眼信心 |")
            lines.append("|---|---|---|---|---|---|---|")
            for rec in intra_records:
                dist_val = rec.get("distance_cm") if unit == "cm" else rec.get("distance_px")
                lines.append(
                    f"| #{rec.get('animal_idx')} | {rec.get('class_name')} "
                    f"| {dist_val:.2f} "
                    f"| {rec.get('left_eye_method')} "
                    f"| {rec.get('right_eye_method')} "
                    f"| {rec.get('left_eye_confidence', 0):.2f} "
                    f"| {rec.get('right_eye_confidence', 0):.2f} |"
                )
            lines.append("")

        if inter_records:
            lines.append("**跨動物右眼距離**")
            lines.append("")
            lines.append(f"| 動物 i | 動物 j | 距離（{unit}） |")
            lines.append("|---|---|---|")
            for rec in inter_records:
                dist_val = rec.get("distance_cm") if unit == "cm" else rec.get("distance_px")
                lines.append(
                    f"| #{rec.get('animal_i')} ({rec.get('class_i')}) "
                    f"| #{rec.get('animal_j')} ({rec.get('class_j')}) "
                    f"| {dist_val:.2f} |"
                )
            lines.append("")

        # 驗證結果
        if validations:
            lines.append("**解剖學驗證**")
            lines.append("")
            lines.append("| 動物 | 解剖學 | 對稱性 | 整體通過 |")
            lines.append("|---|---|---|---|")
            for vr in validations:
                if isinstance(vr, dict):
                    idx = vr.get("animal_idx")
                    anat = "✓" if vr.get("anatomical_ok") else "✗"
                    sym = "✓" if vr.get("symmetry_ok") else "✗"
                    valid = "✓" if vr.get("is_valid") else "✗"
                else:
                    idx = vr.animal_idx
                    anat = "✓" if vr.anatomical_ok else "✗"
                    sym = "✓" if vr.symmetry_ok else "✗"
                    valid = "✓" if vr.is_valid else "✗"
                lines.append(f"| #{idx} | {anat} | {sym} | {valid} |")
            lines.append("")

    # ── heuristic 注意事項 ────────────────────────────────────────────────────
    heuristic_animals = []
    for file_name, vr_list in all_validations.items():
        for vr in vr_list:
            note = vr.get("note") if isinstance(vr, dict) else getattr(vr, "note", None)
            if note:
                idx = vr.get("animal_idx") if isinstance(vr, dict) else getattr(vr, "animal_idx", "?")
                cls = vr.get("class_name") if isinstance(vr, dict) else getattr(vr, "class_name", "?")
                heuristic_animals.append(f"{file_name} → #{idx} {cls}")

    if heuristic_animals:
        lines.append("---")
        lines.append("")
        lines.append("## ⚠️ 注意事項")
        lines.append("")
        lines.append(
            "以下動物的眼睛位置全部採用 **heuristic 估算**（非真實偵測），"
            "解剖學驗證結果僅作相對參考，不代表物理意義準確："
        )
        lines.append("")
        for item in heuristic_animals:
            lines.append(f"- {item}")
        lines.append("")
        lines.append(
            "> 原因：Haar cascade 僅對貓狗有效；其他物種（horse / sheep / cow / bird 等）"
            "均 fallback 到 heuristic。眼睛座標由 head bbox 的 (1/3, 1/2) 與 (2/3, 1/2) 推算。"
        )
        lines.append("")

    # ── 通用注意事項 ──────────────────────────────────────────────────────────
    lines.append("---")
    lines.append("")
    lines.append("## 注意事項")
    lines.append("")
    lines.append("- 量測單位：pixel（除非指定 `--scale-ref`）")
    lines.append("- Heuristic fallback 用於 Haar cascade 無法偵測的動物（非貓非狗）")
    lines.append("- 解剖學驗證閾值：雙眼距離 < 0.5 × 頭部 bbox 對角線")
    lines.append("- 對稱性驗證閾值：左右眼 y 差 < 0.1 × bbox 高度")
    lines.append("- 眼睛在 mask 內部驗證：雙眼座標必須落在對應動物的分割 mask 區域內")
    lines.append("")

    report_str = "\n".join(lines)

    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(report_str, encoding="utf-8")

    return report_str
