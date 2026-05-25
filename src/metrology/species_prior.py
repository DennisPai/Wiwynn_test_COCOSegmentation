"""動物物種解剖學先驗（IPD min/max + eye-to-head 比例）。

來源：R-F research/anatomy_and_tooling.md Part A.1
用途：M3 量測策略 — pixel × scale_ref → cm，落在 (IPD_min, IPD_max) 才合理，
      否則丟 `anatomy_outlier` 旗標。
"""
from __future__ import annotations

from typing import Optional


# species: (IPD_min_cm, IPD_max_cm, eye_to_head_ratio_min, eye_to_head_ratio_max)
ANATOMY_PRIOR: dict[str, tuple[float, float, float, float]] = {
    "bird":     (0.5,   8.0,  0.10, 0.50),  # 鳴禽到鷹差距大
    "cat":      (2.5,   5.5,  0.08, 0.18),
    "dog":      (3.0,   8.0,  0.06, 0.20),  # 品種差異大
    "horse":    (12.0, 22.0,  0.06, 0.15),
    "sheep":    (8.0,  14.0,  0.10, 0.20),
    "cow":      (15.0, 28.0,  0.06, 0.15),
    "elephant": (40.0, 70.0,  0.005, 0.02),  # 眼超小
    "bear":     (5.0,  14.0,  0.08, 0.18),
    "zebra":    (12.0, 22.0,  0.06, 0.15),
    "giraffe":  (15.0, 28.0,  0.06, 0.15),
}


def species_ipd_range(species: str) -> Optional[tuple[float, float]]:
    """回傳該物種的 (IPD_min_cm, IPD_max_cm)，未知物種回 None。"""
    if species in ANATOMY_PRIOR:
        return ANATOMY_PRIOR[species][:2]
    return None


def is_ipd_outlier(species: str, distance_cm: float) -> tuple[bool, str]:
    """判斷量測到的 IPD（cm）是否落在物種解剖先驗範圍內。

    回傳 (is_outlier, reason)
    """
    rng = species_ipd_range(species)
    if rng is None:
        return False, "unknown_species"
    lo, hi = rng
    if distance_cm < lo:
        return True, f"below_min ({distance_cm:.1f} < {lo:.1f} cm)"
    if distance_cm > hi:
        return True, f"above_max ({distance_cm:.1f} > {hi:.1f} cm)"
    return False, "ok"


SIDE_VIEW_SPECIES = frozenset({"bird", "sheep", "cow", "horse", "zebra", "giraffe", "elephant"})
"""側面眼物種（左右眼分布在頭兩側、單張圖通常只見一隻眼）。R-F Part A.2 整理。"""


def is_side_view_species(species: str) -> bool:
    return species in SIDE_VIEW_SPECIES
