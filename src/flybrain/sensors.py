from __future__ import annotations

from dataclasses import dataclass, replace
from math import atan2, cos, exp, hypot, pi, sin
from typing import Any, Mapping

import numpy as np

from .contracts import BodyTelemetry, SensoryFrame, StimulusSettings


@dataclass
class EnvironmentState:
    settings: StimulusSettings
    elapsed_s: float = 0.0

    LIVE_FIELDS = {
        "odor_type",
        "odor_x_mm",
        "odor_y_mm",
        "odor_radius_mm",
        "odor_intensity",
        "odor_diffusion",
        "odor_decay",
        "threat_size_deg",
        "threat_speed_mm_s",
        "threat_trajectory",
        "temperature_c",
    }

    def advance(self, seconds: float) -> None:
        self.elapsed_s += float(seconds)

    def patch(self, values: Mapping[str, Any]) -> dict[str, Any]:
        unknown = set(values) - self.LIVE_FIELDS
        if unknown:
            raise ValueError(
                f"structural or unknown environment fields require a new run: {sorted(unknown)}"
            )
        before = self.as_dict()
        self.settings = replace(self.settings, **dict(values))
        return {
            "type": "environment_change",
            "time_s": self.elapsed_s,
            "before": {key: before[key] for key in values},
            "after": {key: self.as_dict()[key] for key in values},
        }

    def threat_position(self, body: BodyTelemetry) -> tuple[float, float]:
        speed = self.settings.threat_speed_mm_s
        if self.settings.threat_trajectory == "approach":
            distance = 30.0 - (self.elapsed_s * speed) % 27.0
            return (
                body.x_mm + distance * cos(body.heading_rad),
                body.y_mm + distance * sin(body.heading_rad),
            )
        if self.settings.threat_trajectory == "orbit":
            angle = self.elapsed_s * speed / 10.0
            return body.x_mm + 12.0 * cos(angle), body.y_mm + 12.0 * sin(angle)
        return 12.0, -20.0 + (self.elapsed_s * speed) % 40.0

    def odor_at(self, x_mm: float, y_mm: float) -> float:
        distance = hypot(
            x_mm - self.settings.odor_x_mm, y_mm - self.settings.odor_y_mm
        )
        radius = self.settings.odor_radius_mm * self.settings.odor_diffusion
        spatial = exp(-0.5 * (distance / max(radius, 0.1)) ** 2)
        temporal = exp(-self.settings.odor_decay * self.elapsed_s)
        return float(np.clip(self.settings.odor_intensity * spatial * temporal, 0, 1))

    def bilateral_odor(self, body: BodyTelemetry) -> tuple[float, float]:
        lateral_x = -sin(body.heading_rad) * 0.25
        lateral_y = cos(body.heading_rad) * 0.25
        left = self.odor_at(body.x_mm + lateral_x, body.y_mm + lateral_y)
        right = self.odor_at(body.x_mm - lateral_x, body.y_mm - lateral_y)
        return left, right

    def as_dict(self, body: BodyTelemetry | None = None) -> dict[str, Any]:
        values = {
            "odor_type": self.settings.odor_type,
            "odor_x_mm": self.settings.odor_x_mm,
            "odor_y_mm": self.settings.odor_y_mm,
            "odor_radius_mm": self.settings.odor_radius_mm,
            "odor_intensity": self.settings.odor_intensity,
            "odor_diffusion": self.settings.odor_diffusion,
            "odor_decay": self.settings.odor_decay,
            "threat_size_deg": self.settings.threat_size_deg,
            "threat_speed_mm_s": self.settings.threat_speed_mm_s,
            "threat_trajectory": self.settings.threat_trajectory,
            "temperature_c": self.settings.temperature_c,
        }
        if body is not None:
            threat_x, threat_y = self.threat_position(body)
            values.update({"threat_x_mm": threat_x, "threat_y_mm": threat_y})
        return values


class CompoundEyeSensor:
    """Small CPU compound-eye image and pixel-only looming extractor."""

    def __init__(self, rows: int = 24, columns: int = 32) -> None:
        self.rows = int(rows)
        self.columns = int(columns)
        self._previous = np.zeros((self.rows, self.columns), dtype=np.float32)
        self._previous_area = 0.0
        self._previous_centroid: tuple[float, float] | None = None
        self._previous_camera = np.zeros((self.rows, self.columns * 2), dtype=np.float32)
        self._previous_dark_area = 0.0
        self._camera_source_shape: tuple[int, int] | None = None
        self._camera_y_index = np.empty(0, dtype=np.intp)
        self._camera_x_index = np.empty(0, dtype=np.intp)
        self._camera_yy, self._camera_xx = np.mgrid[
            : self.rows, : self.columns * 2
        ]

    def render(
        self,
        environment: EnvironmentState,
        body: BodyTelemetry,
        *,
        blank: bool = False,
    ) -> np.ndarray:
        pixels = np.zeros((self.rows, self.columns), dtype=np.float32)
        if blank:
            return pixels
        threat_x, threat_y = environment.threat_position(body)
        dx = threat_x - body.x_mm
        dy = threat_y - body.y_mm
        forward = cos(body.heading_rad) * dx + sin(body.heading_rad) * dy
        lateral = -sin(body.heading_rad) * dx + cos(body.heading_rad) * dy
        azimuth = atan2(lateral, forward)
        if abs(azimuth) > pi / 2:
            return pixels
        distance = max(0.2, hypot(dx, dy))
        base_radius = environment.settings.threat_size_deg * pi / 180.0 / 2.0
        angular_radius = min(pi / 3, base_radius + atan2(0.8, distance))
        center_x = (azimuth / pi + 0.5) * (self.columns - 1)
        center_y = 0.5 * (self.rows - 1)
        radius_x = max(0.7, angular_radius / pi * self.columns)
        radius_y = max(0.7, angular_radius / (pi / 2) * self.rows)
        yy, xx = np.mgrid[: self.rows, : self.columns]
        disk = ((xx - center_x) / radius_x) ** 2 + ((yy - center_y) / radius_y) ** 2 <= 1
        pixels[disk] = 1.0
        return pixels

    def extract(self, pixels: np.ndarray) -> tuple[float, float, float, float]:
        pixels = np.asarray(pixels, dtype=np.float32)
        if pixels.shape != self._previous.shape:
            raise ValueError("compound-eye pixel shape changed during a run")
        luminance = float(np.clip(pixels.mean() * 8.0, 0, 1))
        change = float(np.clip(np.abs(pixels - self._previous).mean() * 8.0, 0, 1))
        total = float(pixels.sum())
        area = float(np.count_nonzero(pixels > 0.5) / pixels.size)
        if total:
            yy, xx = np.mgrid[: self.rows, : self.columns]
            centroid = (float((xx * pixels).sum() / total), float((yy * pixels).sum() / total))
        else:
            centroid = None
        if centroid is not None and self._previous_centroid is not None:
            motion = hypot(
                centroid[0] - self._previous_centroid[0],
                centroid[1] - self._previous_centroid[1],
            ) / hypot(self.columns, self.rows)
        else:
            motion = 0.0
        looming = max(0.0, area - self._previous_area) * 40.0
        self._previous = pixels.copy()
        self._previous_area = area
        self._previous_centroid = centroid
        return (
            luminance,
            change,
            float(np.clip(motion * 10.0, 0, 1)),
            float(np.clip(looming, 0, 1)),
        )

    def observe(
        self,
        environment: EnvironmentState,
        body: BodyTelemetry,
        *,
        blank: bool = False,
    ) -> SensoryFrame:
        pixels = self.render(environment, body, blank=blank)
        if blank:
            self._previous = pixels.copy()
            self._previous_area = 0.0
            self._previous_centroid = None
            luminance = change = motion = looming = 0.0
        else:
            luminance, change, motion, looming = self.extract(pixels)
        odor_left, odor_right = environment.bilateral_odor(body)
        temperature = environment.settings.temperature_c
        return SensoryFrame(
            time_s=environment.elapsed_s,
            visual_luminance=luminance,
            threat_luminance=change,
            visual_motion=motion,
            looming_expansion=looming,
            odor_concentration=(odor_left + odor_right) / 2,
            odor_left=odor_left,
            odor_right=odor_right,
            temperature_c=temperature,
            temperature_warm_drive=float(np.clip((temperature - 25.0) / 10.0, 0, 1)),
            temperature_cool_drive=float(np.clip((25.0 - temperature) / 10.0, 0, 1)),
        )

    def observe_camera(
        self,
        environment: EnvironmentState,
        body: BodyTelemetry,
        camera_rgb: np.ndarray,
        *,
        blank: bool = False,
    ) -> SensoryFrame:
        """Extract features from FlyGym's bilateral eye-camera pixels."""

        raw = np.asarray(camera_rgb)
        if raw.ndim != 4 or raw.shape[0] != 2 or raw.shape[-1] != 3:
            raise ValueError("expected two RGB compound-eye camera frames")
        if blank:
            reduced = np.zeros_like(self._previous_camera)
        else:
            source_shape = (int(raw.shape[1]), int(raw.shape[2]))
            if source_shape != self._camera_source_shape:
                if source_shape[0] < self.rows or source_shape[1] < self.columns:
                    raise ValueError("camera frames are smaller than the feature grid")
                self._camera_y_index = np.linspace(
                    0, source_shape[0] - 1, self.rows
                ).astype(np.intp)
                self._camera_x_index = np.linspace(
                    0, source_shape[1] - 1, self.columns
                ).astype(np.intp)
                self._camera_source_shape = source_shape
            # Select the 24x32 feature grid before converting RGB to float.
            # This is numerically equivalent to converting the full frame first,
            # while avoiding work and allocation for discarded pixels.
            sampled = raw[
                :,
                self._camera_y_index[:, None],
                self._camera_x_index[None, :],
                :,
            ]
            gray = sampled.mean(axis=-1, dtype=np.float32) / np.float32(255.0)
            reduced = np.concatenate((gray[0], gray[1]), axis=1)
        difference = np.abs(reduced - self._previous_camera)
        luminance = float(np.clip(reduced.mean(), 0, 1))
        change = float(np.clip(difference.mean() * 8.0, 0, 1))
        total = float(difference.sum())
        if total:
            center_x = float((self._camera_xx * difference).sum() / total)
            center_y = float((self._camera_yy * difference).sum() / total)
            if self._previous_centroid is None:
                motion = 0.0
            else:
                motion = hypot(
                    center_x - self._previous_centroid[0],
                    center_y - self._previous_centroid[1],
                ) / hypot(*reduced.shape[::-1])
            self._previous_centroid = (center_x, center_y)
        else:
            motion = 0.0
            self._previous_centroid = None
        dark_area = float(np.count_nonzero(reduced < 0.18) / reduced.size)
        looming = max(0.0, dark_area - self._previous_dark_area) * 16.0
        self._previous_camera = reduced.copy()
        self._previous_dark_area = dark_area
        if blank:
            luminance = change = motion = looming = 0.0
        odor_left, odor_right = environment.bilateral_odor(body)
        temperature = environment.settings.temperature_c
        return SensoryFrame(
            time_s=environment.elapsed_s,
            visual_luminance=luminance,
            threat_luminance=change,
            visual_motion=float(np.clip(motion * 10.0, 0, 1)),
            looming_expansion=float(np.clip(looming, 0, 1)),
            odor_concentration=(odor_left + odor_right) / 2,
            odor_left=odor_left,
            odor_right=odor_right,
            temperature_c=temperature,
            temperature_warm_drive=float(np.clip((temperature - 25.0) / 10.0, 0, 1)),
            temperature_cool_drive=float(np.clip((25.0 - temperature) / 10.0, 0, 1)),
        )
