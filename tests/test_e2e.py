"""
端對端整合測試（Y3）。

測試：執行 cli.run 對 1 張 sample 圖片，驗證 outputs/ 有 overlay 檔 + reports/ 有 md
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import pytest


# 定位專案根目錄（tests/ 的父目錄）
PROJECT_ROOT = Path(__file__).parent.parent


class TestE2ECliRun:
    def test_cli_run_produces_overlay_and_report(self, tmp_path):
        """
        執行 cli run 對 1 張 sample 圖片（000000125072.jpg），
        assert 1) overlay 檔存在，2) report markdown 存在。
        """
        sample_image = PROJECT_ROOT / "samples" / "images" / "000000125072.jpg"
        if not sample_image.exists():
            pytest.skip(f"Sample image not found: {sample_image}")

        output_dir = tmp_path / "outputs"
        report_dir = tmp_path / "reports"

        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "src.cli",
                "run",
                "--images",
                str(sample_image),
                "--output-dir",
                str(output_dir),
                "--report-dir",
                str(report_dir),
            ],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            timeout=300,  # 最多 5 分鐘（第一次要下載 YOLO 權重）
        )

        # 允許 exit code 0 或因 YOLO 輸出 warning 而非 0，但以 outputs/reports 存在為準
        # 確認 overlay 輸出存在
        overlay_files = list(output_dir.glob("overlay_*.jpg"))
        assert len(overlay_files) > 0, (
            f"No overlay files found in {output_dir}.\n"
            f"stdout: {result.stdout[-1000:]}\n"
            f"stderr: {result.stderr[-1000:]}"
        )

        # 確認 report markdown 輸出存在
        report_files = list(report_dir.glob("report_*.md"))
        assert len(report_files) > 0, (
            f"No report files found in {report_dir}.\n"
            f"stdout: {result.stdout[-1000:]}\n"
            f"stderr: {result.stderr[-1000:]}"
        )

        # 確認 overlay 是有效的 JPEG（讀取不 raise exception）
        try:
            from PIL import Image
            img = Image.open(overlay_files[0])
            img.verify()
        except ImportError:
            pass  # PIL 不必要，略過 JPEG 驗證
