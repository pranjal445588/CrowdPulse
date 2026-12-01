"""Human detection, tracking, and synthetic CCTV crowd simulation."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass

import cv2
import numpy as np

from crowdpulse.analytics import Detection


def _assign_centroid_ids(
    raw_boxes: list[tuple[tuple[float, float, float, float], float]],
    prev_centers: dict[int, tuple[float, float]],
    next_id: int,
    max_match_dist: float = 65.0,
) -> tuple[list[Detection], dict[int, tuple[float, float]], int]:
    """Assign persistent tracking IDs to raw bounding boxes via nearest-centroid matching."""
    assigned: list[Detection] = []
    new_centers: dict[int, tuple[float, float]] = {}
    used_ids: set[int] = set()

    for bbox, conf in raw_boxes:
        cx = (bbox[0] + bbox[2]) / 2.0
        cy = (bbox[1] + bbox[3]) / 2.0
        best_id: int | None = None
        best_dist = max_match_dist

        for tid, (px, py) in prev_centers.items():
            if tid in used_ids:
                continue
            dist = math.hypot(cx - px, cy - py)
            if dist < best_dist:
                best_dist = dist
                best_id = tid

        if best_id is None:
            best_id = next_id
            next_id += 1

        used_ids.add(best_id)
        new_centers[best_id] = (cx, cy)
        assigned.append(Detection(track_id=best_id, bbox=bbox, confidence=min(conf, 1.0)))

    return assigned, new_centers, next_id


class BaseDetector(ABC):
    """Interface for human detection and tracking on CCTV frames."""

    def reset(self) -> None:
        """Reset any temporal tracker state between videos."""

    @abstractmethod
    def detect_and_track(self, frame_bgr: np.ndarray) -> list[Detection]:
        """Detect humans and assign persistent tracking IDs."""


class UltralyticsDetector(BaseDetector):
    """YOLOv8 + built-in multi-object tracker for human detection (COCO class 0)."""

    def __init__(
        self,
        model_name: str = "yolov8n.pt",
        conf: float = 0.30,
        imgsz: int = 480,
    ) -> None:
        self.model_name = model_name
        self.conf = conf
        self.imgsz = imgsz
        self._model = None
        self._fallback_centers: dict[int, tuple[float, float]] = {}
        self._fallback_next_id = 1

    def _ensure_model(self) -> None:
        if self._model is None:
            from ultralytics import YOLO

            self._model = YOLO(self.model_name)

    def reset(self) -> None:
        if self._model is not None and getattr(self._model, "predictor", None) is not None:
            self._model.predictor = None
        self._fallback_centers.clear()
        self._fallback_next_id = 1

    def detect_and_track(self, frame_bgr: np.ndarray) -> list[Detection]:
        self._ensure_model()
        try:
            results = self._model.track(
                frame_bgr,
                persist=True,
                classes=[0],
                conf=self.conf,
                imgsz=self.imgsz,
                verbose=False,
            )
            use_fallback_ids = False
        except (ImportError, ModuleNotFoundError):
            results = self._model.predict(
                frame_bgr,
                classes=[0],
                conf=self.conf,
                imgsz=self.imgsz,
                verbose=False,
            )
            use_fallback_ids = True

        if not results or results[0].boxes is None:
            return []

        boxes = results[0].boxes
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy() if boxes.conf is not None else np.ones(len(xyxy))

        if use_fallback_ids or boxes.id is None:
            raw_boxes = [
                ((float(b[0]), float(b[1]), float(b[2]), float(b[3])), float(c))
                for b, c in zip(xyxy, confs)
            ]
            assigned, self._fallback_centers, self._fallback_next_id = _assign_centroid_ids(
                raw_boxes, self._fallback_centers, self._fallback_next_id
            )
            return assigned

        ids = boxes.id.int().cpu().numpy()
        return [
            Detection(
                track_id=int(track_id),
                bbox=(float(box[0]), float(box[1]), float(box[2]), float(box[3])),
                confidence=float(conf),
            )
            for box, track_id, conf in zip(xyxy, ids, confs)
        ]


class OpenCVHOGDetector(BaseDetector):
    """Lightweight OpenCV HOG person detector with nearest-centroid ID tracking."""

    def __init__(self, max_match_dist: float = 60.0) -> None:
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        self.max_match_dist = max_match_dist
        self._next_id = 1
        self._prev_centers: dict[int, tuple[float, float]] = {}

    def reset(self) -> None:
        self._prev_centers.clear()
        self._next_id = 1

    def detect_and_track(self, frame_bgr: np.ndarray) -> list[Detection]:
        rects, weights = self.hog.detectMultiScale(
            frame_bgr, winStride=(8, 8), padding=(8, 8), scale=1.05
        )
        raw_boxes = [
            ((float(x), float(y), float(x + w), float(y + h)), float(weight))
            for (x, y, w, h), weight in zip(rects, weights)
        ]
        assigned, self._prev_centers, self._next_id = _assign_centroid_ids(
            raw_boxes, self._prev_centers, self._next_id, self.max_match_dist
        )
        return assigned


@dataclass
class _SimAgent:
    track_id: int
    x: float
    y: float
    vx: float
    vy: float
    radius: int = 12


class SyntheticCrowdSimulator:
    """Generates realistic synthetic CCTV frames and tracked detections for demo & testing."""

    def __init__(
        self,
        width: int = 960,
        height: int = 540,
        scenario: str = "surge",
        seed: int = 42,
    ) -> None:
        self.width = width
        self.height = height
        self.scenario = scenario
        self.rng = np.random.default_rng(seed)
        self._next_id = 1
        self._frame_idx = 0
        self._agents: list[_SimAgent] = []
        self._init_agents()

    def _spawn_agent(self, x: float, y: float, vx: float, vy: float) -> _SimAgent:
        agent = _SimAgent(track_id=self._next_id, x=x, y=y, vx=vx, vy=vy)
        self._next_id += 1
        return agent

    def _init_agents(self) -> None:
        initial_count = 14 if self.scenario == "normal" else 18
        for _ in range(initial_count):
            x = float(self.rng.uniform(40, self.width - 40))
            y = float(self.rng.uniform(40, self.height - 40))
            angle = float(self.rng.uniform(0, 2 * math.pi))
            speed = float(self.rng.uniform(1.5, 3.0))
            self._agents.append(
                self._spawn_agent(x, y, speed * math.cos(angle), speed * math.sin(angle))
            )

    def step(self, dt: float = 0.2) -> tuple[np.ndarray, list[Detection]]:
        """Advance simulation by one frame and return (frame_bgr, detections)."""
        self._frame_idx += 1

        if self.scenario == "buildup" and self._frame_idx % 2 == 0 and len(self._agents) < 85:
            for _ in range(2):
                x = float(self.rng.uniform(30, self.width * 0.48))
                y = float(self.rng.uniform(self.height * 0.52, self.height - 30))
                self._agents.append(
                    self._spawn_agent(
                        x, y, float(self.rng.uniform(-1.5, 1.5)), float(self.rng.uniform(-1.5, 1.5))
                    )
                )
        elif self.scenario == "surge":
            if self._frame_idx <= 45 and len(self._agents) < 120:
                spawn_n = 3 if self._frame_idx > 10 else 2
                for _ in range(spawn_n):
                    x = float(self.rng.uniform(40, self.width * 0.45))
                    y = float(self.rng.uniform(self.height * 0.55, self.height - 35))
                    self._agents.append(
                        self._spawn_agent(
                            x,
                            y,
                            float(self.rng.uniform(-2.0, 2.0)),
                            float(self.rng.uniform(-2.0, 2.0)),
                        )
                    )

        cx_bottleneck = self.width * 0.25
        cy_bottleneck = self.height * 0.75

        for agent in self._agents:
            if self.scenario == "surge" and self._frame_idx > 15:
                in_zone_c = agent.x < self.width * 0.5 and agent.y > self.height * 0.5
                if in_zone_c:
                    dx_c = cx_bottleneck - agent.x
                    dy_c = cy_bottleneck - agent.y
                    dist_c = max(math.hypot(dx_c, dy_c), 1.0)
                    agent.vx = (
                        0.6 * agent.vx + 0.35 * (dx_c / dist_c) + float(self.rng.normal(0, 1.4))
                    )
                    agent.vy = (
                        0.6 * agent.vy + 0.35 * (dy_c / dist_c) + float(self.rng.normal(0, 1.4))
                    )
                    spd = math.hypot(agent.vx, agent.vy)
                    if spd > 2.2:
                        agent.vx *= 2.2 / spd
                        agent.vy *= 2.2 / spd
                else:
                    agent.vx += float(self.rng.normal(-0.15, 0.3))
                    agent.vy += float(self.rng.normal(0.15, 0.3))
            else:
                agent.vx += float(self.rng.normal(0, 0.25))
                agent.vy += float(self.rng.normal(0, 0.25))
                spd = math.hypot(agent.vx, agent.vy)
                if spd > 3.5:
                    agent.vx *= 3.5 / spd
                    agent.vy *= 3.5 / spd

            agent.x += agent.vx * (dt * 15.0)
            agent.y += agent.vy * (dt * 15.0)

            if agent.x < 20 or agent.x > self.width - 20:
                agent.vx *= -1
                agent.x = float(np.clip(agent.x, 20, self.width - 20))
            if agent.y < 25 or agent.y > self.height - 25:
                agent.vy *= -1
                agent.y = float(np.clip(agent.y, 25, self.height - 25))

        frame = np.full((self.height, self.width, 3), (32, 36, 42), dtype=np.uint8)
        for gx in range(0, self.width, 60):
            cv2.line(frame, (gx, 0), (gx, self.height), (44, 49, 58), 1)
        for gy in range(0, self.height, 60):
            cv2.line(frame, (0, gy), (self.width, gy), (44, 49, 58), 1)

        cv2.rectangle(
            frame,
            (int(self.width * 0.02), int(self.height * 0.52)),
            (int(self.width * 0.48), int(self.height * 0.98)),
            (55, 62, 74),
            2,
        )

        detections: list[Detection] = []
        for agent in self._agents:
            x1 = agent.x - 12
            y1 = agent.y - 22
            x2 = agent.x + 12
            y2 = agent.y + 22
            cv2.ellipse(frame, (int(agent.x), int(y2)), (10, 4), 0, 0, 360, (20, 22, 26), -1)
            cv2.rectangle(
                frame, (int(x1 + 4), int(y1 + 10)), (int(x2 - 4), int(y2)), (165, 185, 210), -1
            )
            cv2.circle(frame, (int(agent.x), int(y1 + 6)), 6, (215, 225, 235), -1)

            detections.append(
                Detection(
                    track_id=agent.track_id,
                    bbox=(x1, y1, x2, y2),
                    confidence=0.92,
                )
            )

        return frame, detections
