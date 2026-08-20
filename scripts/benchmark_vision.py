from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from flybrain.body import FlyGymVNCProxy  # noqa: E402
from flybrain.contracts import StimulusSettings  # noqa: E402
from flybrain.sensors import CompoundEyeSensor, EnvironmentState  # noqa: E402


FEATURE_NAMES = (
    "visual_luminance",
    "threat_luminance",
    "visual_motion",
    "looming_expansion",
)


def _benchmark_feature_reduction(iterations: int, seed: int) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    raw = rng.integers(0, 256, size=(2, 512, 450, 3), dtype=np.uint8)
    y_index = np.linspace(0, raw.shape[1] - 1, 24).astype(np.intp)
    x_index = np.linspace(0, raw.shape[2] - 1, 32).astype(np.intp)

    def previous() -> np.ndarray:
        gray = raw.astype(np.float32).mean(axis=-1) / np.float32(255.0)
        return np.concatenate(
            (
                gray[0][np.ix_(y_index, x_index)],
                gray[1][np.ix_(y_index, x_index)],
            ),
            axis=1,
        )

    def optimized() -> np.ndarray:
        sampled = raw[:, y_index[:, None], x_index[None, :], :]
        gray = sampled.mean(axis=-1, dtype=np.float32) / np.float32(255.0)
        return np.concatenate((gray[0], gray[1]), axis=1)

    expected = previous()
    actual = optimized()
    if not np.array_equal(expected, actual):
        raise RuntimeError("optimized camera reduction changed sampled values")
    timings: dict[str, dict[str, float]] = {}
    for name, function in (("previous", previous), ("optimized", optimized)):
        values: list[float] = []
        for _ in range(iterations):
            started = time.perf_counter()
            function()
            values.append(time.perf_counter() - started)
        timings[name] = _summary(values)
    timings["speedup"] = {
        "factor": timings["previous"]["mean_ms"]
        / max(timings["optimized"]["mean_ms"], 1e-12),
        "saved_ms_per_frame": timings["previous"]["mean_ms"]
        - timings["optimized"]["mean_ms"],
    }
    return {"iterations": iterations, "pixel_exact": True, **timings}


def _summary(values: list[float]) -> dict[str, float]:
    return {
        "mean_ms": statistics.fmean(values) * 1000,
        "std_ms": statistics.pstdev(values) * 1000 if len(values) > 1 else 0.0,
        "max_ms": max(values) * 1000,
    }


def _run_resolution(
    height: int | None,
    width: int | None,
    *,
    frames: int,
    seed: int,
    sparse_fisheye: bool,
) -> dict[str, object]:
    body = FlyGymVNCProxy(
        seed=seed,
        vision_render_height_px=height,
        vision_render_width_px=width,
        allow_experimental_vision_resolution=height is not None,
    )
    eye = CompoundEyeSensor()
    environment = EnvironmentState(
        StimulusSettings(threat_trajectory="crossing", threat_speed_mm_s=6.0)
    )
    body_state = body.telemetry()
    times: list[float] = []
    features: list[list[float]] = []
    try:
        # Warm renderer creation, graphics buffers, and FlyGym's fisheye kernel.
        threat_x, threat_y = environment.threat_position(body_state)
        capture = (
            body.capture_compound_eye_grid
            if sparse_fisheye
            else body.capture_compound_eye
        )
        pixels = capture(threat_x, threat_y, 12.0)
        eye.observe_camera(environment, body_state, pixels)
        for index in range(frames):
            environment.elapsed_s = (index + 1) * 0.05
            threat_x, threat_y = environment.threat_position(body_state)
            started = time.perf_counter()
            pixels = capture(
                threat_x,
                threat_y,
                8.0 + 16.0 * (index / max(frames - 1, 1)),
            )
            frame = eye.observe_camera(environment, body_state, pixels)
            times.append(time.perf_counter() - started)
            features.append([float(getattr(frame, name)) for name in FEATURE_NAMES])
        return {
            "pipeline": "sparse-fisheye-grid" if sparse_fisheye else "full-fisheye-frame",
            "requested_shape": [height, width] if height is not None else "native",
            "actual_shape": list(pixels.shape[1:3]),
            "capture_and_features": _summary(times),
            "features": features,
        }
    finally:
        body.close()


def _fidelity(candidate: np.ndarray, baseline: np.ndarray) -> dict[str, object]:
    result: dict[str, object] = {}
    for column, name in enumerate(FEATURE_NAMES):
        expected = baseline[:, column]
        actual = candidate[:, column]
        if np.std(expected) > 1e-12 and np.std(actual) > 1e-12:
            correlation = float(np.corrcoef(expected, actual)[0, 1])
        else:
            correlation = 1.0 if np.allclose(expected, actual) else 0.0
        result[name] = {
            "mean_absolute_error": float(np.mean(np.abs(actual - expected))),
            "max_absolute_error": float(np.max(np.abs(actual - expected))),
            "correlation": correlation,
        }
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", type=int, default=40)
    parser.add_argument("--seed", type=int, default=783)
    parser.add_argument("--feature-iterations", type=int, default=200)
    parser.add_argument(
        "--resolutions",
        nargs="+",
        default=("128x112", "96x84", "64x56"),
        help="height x width candidate eye-render resolutions",
    )
    args = parser.parse_args()
    if args.frames < 4:
        raise ValueError("at least four frames are required")

    results = [
        _run_resolution(
            None, None, frames=args.frames, seed=args.seed, sparse_fisheye=False
        )
    ]
    baseline = np.asarray(results[0].pop("features"), dtype=float)
    sparse_native = _run_resolution(
        None, None, frames=args.frames, seed=args.seed, sparse_fisheye=True
    )
    sparse_features = np.asarray(sparse_native.pop("features"), dtype=float)
    sparse_native["fidelity_vs_native"] = _fidelity(sparse_features, baseline)
    results.append(sparse_native)
    for value in args.resolutions:
        height_text, width_text = value.lower().split("x", 1)
        row = _run_resolution(
            int(height_text),
            int(width_text),
            frames=args.frames,
            seed=args.seed,
            sparse_fisheye=True,
        )
        candidate = np.asarray(row.pop("features"), dtype=float)
        row["fidelity_vs_native"] = _fidelity(candidate, baseline)
        results.append(row)

    payload = {
        "schema_version": "1.0",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "frames": args.frames,
        "seed": args.seed,
        "feature_grid_per_eye": [24, 32],
        "feature_reduction_microbenchmark": _benchmark_feature_reduction(
            args.feature_iterations, args.seed
        ),
        "results": results,
    }
    output = ROOT / "config" / "vision_benchmark.json"
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
