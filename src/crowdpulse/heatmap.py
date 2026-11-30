"""Crowd-density heatmap accumulation and Matplotlib/OpenCV visualization."""

from __future__ import annotations

from collections import deque

import cv2
import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from crowdpulse.analytics import Detection

matplotlib.use("Agg")


class HeatmapGenerator:
    """Accumulates bounding-box centers into a spatial grid over a sliding time window."""

    def __init__(
        self,
        grid_rows: int = 36,
        grid_cols: int = 48,
        window_size: int = 30,
    ) -> None:
        self.grid_rows = grid_rows
        self.grid_cols = grid_cols
        self.window_size = window_size
        self._history: deque[np.ndarray] = deque(maxlen=window_size)

    def reset(self) -> None:
        """Clear accumulated heatmap history."""
        self._history.clear()

    def update(
        self,
        detections: list[Detection],
        frame_width: int,
        frame_height: int,
    ) -> np.ndarray:
        """Accumulate bounding-box centers for the current frame and return smoothed grid."""
        frame_grid = np.zeros((self.grid_rows, self.grid_cols), dtype=np.float32)

        for det in detections:
            xc, yc = det.center
            col = int(np.clip((xc / max(frame_width, 1)) * self.grid_cols, 0, self.grid_cols - 1))
            row = int(np.clip((yc / max(frame_height, 1)) * self.grid_rows, 0, self.grid_rows - 1))
            frame_grid[row, col] += 1.0

        self._history.append(frame_grid)
        accumulated = np.sum(self._history, axis=0)
        smoothed = cv2.GaussianBlur(accumulated, (5, 5), sigmaX=1.2, sigmaY=1.2)
        return smoothed

    @staticmethod
    def render_figure(grid: np.ndarray, title: str = "Crowd Density Heatmap") -> plt.Figure:
        """Render the accumulated grid using Matplotlib."""
        fig, ax = plt.subplots(figsize=(6, 4), dpi=120)
        im = ax.imshow(grid, cmap="inferno", interpolation="bilinear", aspect="auto")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Horizontal Grid Cell")
        ax.set_ylabel("Vertical Grid Cell")
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("Accumulated Detections")
        fig.tight_layout()
        return fig

    @staticmethod
    def render_overlay(
        frame_bgr: np.ndarray,
        grid: np.ndarray,
        alpha: float = 0.45,
    ) -> np.ndarray:
        """Overlay a colorized heatmap onto a BGR CCTV frame."""
        max_val = float(np.max(grid))
        if max_val <= 1e-6:
            return frame_bgr.copy()

        norm = np.clip((grid / max_val) * 255.0, 0, 255).astype(np.uint8)
        resized = cv2.resize(
            norm, (frame_bgr.shape[1], frame_height := frame_bgr.shape[0]), interpolation=cv2.INTER_CUBIC
        )
        colored = cv2.applyColorMap(resized, cv2.COLORMAP_INFERNO)

        # Blend more strongly where density is higher
        mask = (resized.astype(np.float32) / 255.0) * alpha
        mask_3c = np.repeat(mask[:, :, np.newaxis], 3, axis=2)
        blended = (
            frame_bgr.astype(np.float32) * (1.0 - mask_3c)
            + colored.astype(np.float32) * mask_3c
        )
        return np.clip(blended, 0, 255).astype(np.uint8)
