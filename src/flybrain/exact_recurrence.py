"""Shared parameters for the exact Brian2/PyGeNN recurrence."""

from __future__ import annotations

from hashlib import sha256
import json
from math import exp
from typing import Mapping


DT_MS = 0.1
CONTROL_WINDOW_MS = 50.0
CONTROL_WINDOW_STEPS = int(round(CONTROL_WINDOW_MS / DT_MS))
REST_MV = -52.0
RESET_MV = -52.0
THRESHOLD_MV = -45.0
TAU_M_MS = 20.0
TAU_S_MS = 5.0
REFRACTORY_MS = 2.2
RECURRENT_DELAY_MS = 1.8
REFRACTORY_STEPS = int(round(REFRACTORY_MS / DT_MS))
RECURRENT_DELAY_STEPS = int(round(RECURRENT_DELAY_MS / DT_MS))
SYNAPSE_WEIGHT_MV = 0.275
EXTERNAL_EVENT_MV = 68.75
BACKGROUND_RATE_HZ = 2.0


def coefficients(dt_ms: float = DT_MS) -> tuple[float, float, float]:
    """Closed-form membrane, conductance, and coupling coefficients."""
    exp_m = exp(-float(dt_ms) / TAU_M_MS)
    exp_s = exp(-float(dt_ms) / TAU_S_MS)
    return exp_m, exp_s, (exp_m - exp_s) / (TAU_M_MS / TAU_S_MS - 1.0)


def manifest() -> Mapping[str, float | int | str]:
    return {
        "dt_ms": DT_MS,
        "control_window_ms": CONTROL_WINDOW_MS,
        "rest_mv": REST_MV,
        "reset_mv": RESET_MV,
        "threshold_mv": THRESHOLD_MV,
        "tau_m_ms": TAU_M_MS,
        "tau_s_ms": TAU_S_MS,
        "refractory_ms": REFRACTORY_MS,
        "refractory_steps": REFRACTORY_STEPS,
        "recurrent_delay_ms": RECURRENT_DELAY_MS,
        "recurrent_delay_steps": RECURRENT_DELAY_STEPS,
        "synapse_weight_mv_per_count": SYNAPSE_WEIGHT_MV,
        "external_event_mv": EXTERNAL_EVENT_MV,
        "background_rate_hz": BACKGROUND_RATE_HZ,
        "refractory_input_policy": "discard",
        "boundary_state_phase": "post_integration_pre_synaptic_delivery",
        "precision": "float64",
    }


def manifest_hash() -> str:
    return sha256(json.dumps(manifest(), sort_keys=True, separators=(",", ":")).encode()).hexdigest()
