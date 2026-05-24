"""
全域設定管理（pydantic-settings）。
從環境變數或 .env 檔讀取，優先級：環境變數 > .env > 預設值。
"""
from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """應用程式設定。"""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # 推論裝置
    device: Literal["cpu", "cuda", "mps"] = Field(
        default="cpu",
        description="推論裝置：cpu / cuda / mps",
    )

    # COCO 資料目錄
    coco_data_dir: Path = Field(
        default=Path("data/coco"),
        description="COCO 資料根目錄（存放 val2017/ + annotations/）",
    )

    # 模型權重目錄
    weights_dir: Path = Field(
        default=Path("weights"),
        description="模型權重存放目錄",
    )

    # 輸出目錄
    outputs_dir: Path = Field(
        default=Path("outputs"),
        description="視覺化輸出目錄",
    )

    # 報告目錄
    reports_dir: Path = Field(
        default=Path("reports"),
        description="Markdown 報告輸出目錄",
    )

    # 信心閾值
    confidence_threshold: float = Field(
        default=0.25,
        ge=0.0,
        le=1.0,
        description="分割模型信心閾值",
    )

    # API 埠號
    api_port: int = Field(
        default=8000,
        ge=1024,
        le=65535,
        description="FastAPI 服務埠號",
    )

    # YOLOv8 模型名稱
    yolo_model: str = Field(
        default="yolov8x-seg.pt",
        description="Ultralytics 模型名稱或路徑",
    )

    # 量測尺度（pixel → cm）
    scale_ref_cm_per_px: float | None = Field(
        default=None,
        description="真實世界換算比例（cm/px），None 表示保持 pixel 單位",
    )

    # Haar cascade 目錄（None = 使用 OpenCV 預設）
    haar_cascade_dir: Path | None = Field(
        default=None,
        description="Haar cascade XML 檔目錄，None 使用 OpenCV 內建",
    )


# 全域設定實例（整個應用程式共用）
settings = Settings()
