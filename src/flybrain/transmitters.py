"""Explicit transmitter-sign approximation, including uncertain/unknown effects."""
from dataclasses import dataclass


@dataclass(frozen=True)
class TransmitterEffect:
    category: str
    sign: int
    approximation: str


def transmitter_effect(label: str, *, unknown_policy: str = "error") -> TransmitterEffect:
    if unknown_policy not in {"error", "legacy_zero", "excitatory", "inhibitory"}:
        raise ValueError("unsupported unknown transmitter policy")
    label = str(label).strip().upper()
    if label in {"ACH", "ACETYLCHOLINE"}:
        return TransmitterEffect("excitatory", 1, "presynaptic transmitter approximation; receptors are not modeled")
    if label in {"GABA", "GLUT", "GLUTAMATE", "HIST", "HISTAMINE"}:
        return TransmitterEffect("inhibitory", -1, "presynaptic transmitter approximation; receptors are not modeled")
    if label in {"DA", "DOPAMINE", "OCT", "OCTOPAMINE", "SER", "SEROTONIN"}:
        return TransmitterEffect("modulatory_uncertain", 1, "legacy excitatory approximation retained explicitly; modulation is not modeled")
    if unknown_policy == "error":
        raise ValueError(f"unknown transmitter {label!r}; select an explicit policy")
    sign = {"legacy_zero": 0, "excitatory": 1, "inhibitory": -1}[unknown_policy]
    return TransmitterEffect("unknown", sign, f"explicit {unknown_policy} approximation")
