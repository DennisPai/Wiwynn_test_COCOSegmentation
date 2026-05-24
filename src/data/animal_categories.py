"""
COCO 動物類別定義。
supercategory=animal 的 10 個類別（category_id 16-25）。
"""
from __future__ import annotations

from typing import Dict

# COCO category_id → 中文名稱對照表
# 來源：COCO 2017 官方標注（supercategory=animal）
ANIMAL_IDS: Dict[int, str] = {
    16: "bird",       # 鳥
    17: "cat",        # 貓
    18: "dog",        # 狗
    19: "horse",      # 馬
    20: "sheep",      # 羊
    21: "cow",        # 牛
    22: "elephant",   # 象
    23: "bear",       # 熊
    24: "zebra",      # 斑馬
    25: "giraffe",    # 長頸鹿
}

# category_id 集合（供篩選用）
ANIMAL_ID_SET: frozenset = frozenset(ANIMAL_IDS.keys())

# COCO 類別 ID → YOLO class index 對應（YOLOv8 COCO 80 類預訓練）
# YOLO class 14=bird, 15=cat, 16=dog, 17=horse, 18=sheep, 19=cow,
# 20=elephant, 21=bear, 22=zebra, 23=giraffe
YOLO_ANIMAL_CLASS_IDS: frozenset = frozenset(range(14, 24))

# YOLO class index → 中文名稱
YOLO_CLASS_NAMES: Dict[int, str] = {
    14: "bird",
    15: "cat",
    16: "dog",
    17: "horse",
    18: "sheep",
    19: "cow",
    20: "elephant",
    21: "bear",
    22: "zebra",
    23: "giraffe",
}

# Haar cascade 可辨識的動物類別（cat + dog，其他回退 heuristic）
HAAR_CAPABLE_CATEGORIES: frozenset = frozenset(["cat", "dog"])


def coco_id_to_name(category_id: int) -> str:
    """將 COCO category_id 轉為英文類別名稱。"""
    return ANIMAL_IDS.get(category_id, f"unknown_{category_id}")


def yolo_class_to_name(class_id: int) -> str:
    """將 YOLO class index 轉為英文類別名稱。"""
    return YOLO_CLASS_NAMES.get(class_id, f"unknown_{class_id}")
