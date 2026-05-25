"""Cross-modal validation：派 sub-agent 用 multimodal Read 真讀圖驗證 ablation 結果。

依據 R-D research/validation_methods.md §5：
- 30 張 stratified validation set
- 每張一個 general-purpose sub-agent，input：原圖 + overlay + predictions JSON snippet + rubric
- 4 軸 × 3 分 = 12 分制（≥ 9 PASS, < 6 critical fail）
- 8 種 failure mode taxonomy
- 全域 feedback_separate_implement_verify_agents.md：驗證 sub-agent ≠ 實作 sub-agent
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


RUBRIC_TEXT = """\
## Rubric（4 軸 × 3 分 = 12 分滿分）

| 軸 | 0 分（FAIL）| 1 分（PARTIAL）| 2 分（PASS）|
|---|---|---|---|
| **animal_count_match** 動物數量正確 | 數錯（漏抓 / 多抓）| 抓對但 bbox 邊界錯很多 | 數量正確且 bbox 邊界貼合 |
| **eye_position_correct** 眼睛位置正確 | 標到鼻子/耳朵/背景 | 大致在眼睛區域但偏移 >10px | 精確在眼睛中心（±3px） |
| **distance_reasonable** 距離合理 | 距離 < 5px 或 > bbox 對角線 | 距離數字存在但跟視覺感不符 | 距離數字符合視覺感和解剖學 |
| **instance_separation_correct** Instance 分離正確 | 兩隻動物的 mask / 眼睛混在一起 | 大致分開但有少量混淆 pixel | 完全分開，每隻動物獨立有左眼+右眼 |

## 通過標準
- 單張 ≥ 9/12 = PASS
- 單張 6-8/12 = MARGINAL
- 單張 < 6/12 = critical FAIL（必須回頭修 model）

## Failure Mode Taxonomy（8 類，發現問題必選一個）

| Mode | 描述 |
|---|---|
| `EYE_MISSED` | 沒偵測到眼睛 |
| `EYE_DUPLICATED` | 同一隻動物偵測到 >2 個眼睛 |
| `EYE_WRONG_LOCATION` | 眼睛標到別處（鼻子/耳朵）|
| `LEFT_RIGHT_SWAPPED` | 左右眼標反 |
| `CROSS_ANIMAL_CONFUSION` | 把動物 A 的眼睛算成動物 B 的 |
| `MASK_LEAKAGE` | mask 邊界外溢到背景 |
| `DISTANCE_OUTLIER` | 距離數字超出解剖學範圍 |
| `OCCLUSION_FAIL` | 遮擋下沒處理好 |

## 輸出 JSON Schema（必嚴格遵守）

```json
{
  "image_id": "<填>",
  "scores": {
    "animal_count_match": 0|1|2,
    "eye_position_correct": 0|1|2,
    "distance_reasonable": 0|1|2,
    "instance_separation_correct": 0|1|2
  },
  "total": <總分 0-12>,
  "verdict": "PASS" | "MARGINAL" | "FAIL",
  "failure_modes": ["EYE_MISSED", ...],  // 若 total >= 9 可空陣列
  "comment": "<不超過 100 字，描述發現的關鍵問題或讚美點>"
}
```
"""


def build_validation_prompt(
    image_id: str,
    original_image_path: Path,
    overlay_image_path: Path,
    predictions_snippet: dict,
    eye_method: str,
) -> str:
    """產生單張圖的 cross-modal validation 提示給 sub-agent。"""
    prompt = f"""\
你是 Wiwynn COCO Animal Eye Metrology 專案的 **獨立 cross-modal validator**。任務：用 multimodal Read 真讀圖、按 rubric 評分這張圖的預測結果。

## 重要規則

1. 你**只**負責看圖打分。不要修任何 code、不要建議 fix。
2. 你拿到的是 ablation **{eye_method}** 方法的預測，不知道是哪個方法寫的（這是設計上的盲評，避免 bias）。
3. 嚴格按 rubric 0/1/2 打分，**不要替模型找藉口**。
4. 你的輸出**必須是 valid JSON**，main session 會 parse。

---

## Step 1：用 Read tool 讀原圖

```
Read("{original_image_path}")
```

仔細看：
- 共有幾隻動物？什麼物種？
- 每隻動物的眼睛在哪？側面眼物種（cow/sheep/horse/zebra/giraffe/elephant/bird）通常只見一隻。
- 動物彼此有遮擋嗎？

## Step 2：用 Read tool 讀 overlay（預測結果視覺化）

```
Read("{overlay_image_path}")
```

對照原圖，逐點檢查：
- 動物 bbox 包對沒？
- 眼睛 mask centroid（綠/紅點）在實際眼睛位置嗎？
- 距離線段視覺合理嗎？

## Step 3：對照預測 JSON

```json
{json.dumps(predictions_snippet, ensure_ascii=False, indent=2)}
```

注意 `centroid` 座標、`mask_info.nonzero_pixels`、`confidence`。

## Step 4：套用 Rubric 打分

{RUBRIC_TEXT}

## Step 5：產出最終 JSON（這個是你唯一要輸出的東西）

請在你的最後回應裡輸出 valid JSON，**用 ```json 包起來**：

```json
{{
  "image_id": "{image_id}",
  "scores": {{
    "animal_count_match": 0,
    "eye_position_correct": 0,
    "distance_reasonable": 0,
    "instance_separation_correct": 0
  }},
  "total": 0,
  "verdict": "PASS",
  "failure_modes": [],
  "comment": ""
}}
```

不要寫多餘的分析文字 — main session 只要 JSON。
"""
    return prompt


def parse_validator_output(raw_output: str) -> dict[str, Any]:
    """從 sub-agent 的回應萃取 JSON。"""
    import re
    # 找最後一個 ```json...``` 塊
    matches = re.findall(r"```json\s*(\{.*?\})\s*```", raw_output, re.DOTALL)
    if not matches:
        # fallback：直接找 { ... }
        matches = re.findall(r"\{[\s\S]*?\"image_id\"[\s\S]*?\"comment\"[\s\S]*?\}", raw_output)
    if not matches:
        return {"_parse_error": "no JSON found"}
    try:
        return json.loads(matches[-1])
    except json.JSONDecodeError as e:
        return {"_parse_error": str(e), "_raw": matches[-1][:500]}


def aggregate_reports(reports: list[dict]) -> dict:
    """彙整 30 份 validator 報告，產出總體指標 + failure mode 分布。"""
    n = len(reports)
    if n == 0:
        return {"_error": "no reports"}

    total_scores = []
    verdicts = Counter()
    axis_scores = defaultdict(list)
    all_failures = Counter()
    parse_errors = []

    for r in reports:
        if "_parse_error" in r:
            parse_errors.append(r)
            continue
        total_scores.append(r["total"])
        verdicts[r["verdict"]] += 1
        for axis, score in r["scores"].items():
            axis_scores[axis].append(score)
        for fm in r.get("failure_modes", []):
            all_failures[fm] += 1

    pass_rate = verdicts["PASS"] / n
    critical_fail_count = sum(1 for s in total_scores if s < 6)

    summary = {
        "n_total": n,
        "n_parse_errors": len(parse_errors),
        "pass_rate": pass_rate,
        "verdicts": dict(verdicts),
        "total_score_mean": sum(total_scores) / max(len(total_scores), 1),
        "axis_means": {axis: sum(scores) / max(len(scores), 1) for axis, scores in axis_scores.items()},
        "failure_mode_distribution": dict(all_failures.most_common()),
        "critical_fail_count": critical_fail_count,
        "verdict": (
            "VALIDATION_PASS" if pass_rate >= 0.8 and critical_fail_count == 0
            else "VALIDATION_FAIL"
        ),
    }
    return summary
