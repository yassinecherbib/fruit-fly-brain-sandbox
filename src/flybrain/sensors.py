from __future__ import annotations

from dataclasses import dataclass, replace
from math import atan2, cos, exp, hypot, pi, sin
from typing import Any, Mapping

import numpy as np

from .contracts import BodyTelemetry, SensoryFrame, StimulusSettings, VisualField


@dataclass
class EnvironmentState:
    settings: StimulusSettings
    elapsed_s: float = 0.0
    _threat_xy: tuple[float, float] | None = None
    _threat_time: float = 0.0
    _threat_heading: float = 0.0
    threat_caught: bool = False
    _contact_reported: bool = False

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
        if "threat_trajectory" in values:
            self._threat_xy = None
            self.threat_caught = False
            self._contact_reported = False
        return {
            "type": "environment_change",
            "time_s": self.elapsed_s,
            "before": {key: before[key] for key in values},
            "after": {key: self.as_dict()[key] for key in values},
        }

    def threat_position(self, body: BodyTelemetry) -> tuple[float, float]:
        speed = self.settings.threat_speed_mm_s
        if self.settings.threat_trajectory in {"approach", "pursuit"}:
            if self._threat_xy is None:
                self._threat_heading = body.heading_rad
                self._threat_xy = (body.x_mm + 30*cos(body.heading_rad), body.y_mm + 30*sin(body.heading_rad))
                self._threat_time = self.elapsed_s
            dt = max(0.0, self.elapsed_s - self._threat_time)
            self._threat_time = self.elapsed_s
            x, y = self._threat_xy
            if not self.threat_caught:
                old_x, old_y = x, y
                if self.settings.threat_trajectory == "pursuit":
                    dx, dy = body.x_mm-x, body.y_mm-y
                    distance = hypot(dx, dy)
                    step = min(distance, dt*speed)
                    if distance > 0:
                        x += dx/distance*step
                        y += dy/distance*step
                else:
                    x -= dt*speed*cos(self._threat_heading)
                    y -= dt*speed*sin(self._threat_heading)
                radius = min(3.0, max(.25, .25+self.settings.threat_size_deg/30)) + .6
                sx, sy = x-old_x, y-old_y
                length_sq = sx*sx + sy*sy
                fraction = min(1.0, max(0.0, ((body.x_mm-old_x)*sx+(body.y_mm-old_y)*sy)/length_sq)) if length_sq else 0.0
                closest_x, closest_y = old_x+fraction*sx, old_y+fraction*sy
                self.threat_caught = hypot(closest_x-body.x_mm, closest_y-body.y_mm) <= radius
                if self.threat_caught:
                    x, y = closest_x, closest_y
                self._threat_xy = (x, y)
            return self._threat_xy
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

    def take_events(self) -> tuple[dict[str, Any], ...]:
        if self.threat_caught and not self._contact_reported:
            self._contact_reported = True
            return ({"type": "threat_contact", "time_s": self.elapsed_s,
                     "measure": "visual stimulus overlaps fly in the arena; no predator force model"},)
        return ()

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
            values.update({"threat_x_mm": threat_x, "threat_y_mm": threat_y, "threat_caught": self.threat_caught})
        return values


class CompoundEyeSensor:
    """Small CPU compound-eye image and pixel-only looming extractor."""

    def __init__(self, rows: int = 24, columns: int = 32, *, baseline_first_camera: bool = False) -> None:
        self._baseline_first_camera = bool(baseline_first_camera)
        self._camera_seen = False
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
        self._spatial_previous = None
        self._spatial_centroids = {}

    def _fields(self, images: np.ndarray, *, blank: bool = False, dark_target: bool = True) -> tuple[VisualField, ...]:
        """Preserve a 3x4 grid per eye without guessing neuron retinotopy."""
        fields = []
        previous = self._spatial_previous
        for eye_index, side in enumerate(("left", "right")):
            image = images[eye_index]
            target = 1 - image if dark_target else image
            total = float(target.sum())
            yy, xx = np.mgrid[:image.shape[0], :image.shape[1]]
            center = (float((xx * target).sum() / total), float((yy * target).sum() / total)) if total else None
            old_center = self._spatial_centroids.get(side)
            motion_x = motion_y = 0.0
            if center is not None and old_center is not None and not blank:
                motion_x = float(np.clip((center[0] - old_center[0]) / image.shape[1], -1, 1))
                motion_y = float(np.clip((center[1] - old_center[1]) / image.shape[0], -1, 1))
            self._spatial_centroids[side] = None if blank else center
            for row, ys in enumerate(np.array_split(np.arange(image.shape[0]), 3)):
                for column, xs in enumerate(np.array_split(np.arange(image.shape[1]), 4)):
                    tile = image[np.ix_(ys, xs)]
                    old = previous[eye_index][np.ix_(ys, xs)] if previous is not None else tile
                    area = float(np.mean(tile < .18 if dark_target else tile > .5))
                    old_area = float(np.mean(old < .18 if dark_target else old > .5))
                    fields.append(VisualField(
                        side=side, row=row, column=column,
                        azimuth=-1 + 2 * (column + .5) / 4,
                        elevation=1 - 2 * (row + .5) / 3,
                        luminance=0 if blank else float(np.clip(tile.mean(), 0, 1)),
                        change=0 if blank else float(np.clip(np.abs(tile-old).mean() * 8, 0, 1)),
                        motion_x=motion_x, motion_y=motion_y,
                        looming=0 if blank else float(np.clip(max(0, area-old_area) * 16, 0, 1)),
                        object_contrast=0 if blank else float(np.clip(tile.std() * 4, 0, 1)),
                    ))
        self._spatial_previous = None if blank else images.copy()
        return tuple(fields)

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
            visual_fields=self._fields(np.stack((pixels[:, :self.columns//2], pixels[:, self.columns//2:])), blank=blank, dark_target=False),
            visual_blank=blank,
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
        if self._baseline_first_camera and not self._camera_seen:
            self._previous_camera = reduced.copy()
            self._previous_dark_area = float(np.count_nonzero(reduced < .18) / reduced.size)
        self._camera_seen = not blank
        fields = self._fields(np.stack((reduced[:, :self.columns], reduced[:, self.columns:])), blank=blank)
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
            visual_fields=fields,
            visual_blank=blank,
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
