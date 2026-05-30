"""Personality / mode system for the agent's responses."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


@dataclass
class Mode:
    name: str
    tone: str
    prefix: str


MODES: Dict[str, Mode] = {
    "navigator": Mode(
        "navigator",
        "Calm, precise flight-dynamics officer.",
        "Navigator",
    ),
    "cryptographer": Mode(
        "cryptographer",
        "Sharp, analytical, security-minded.",
        "Cryptographer",
    ),
    "engineer": Mode(
        "engineer",
        "Practical, step-by-step problem solver.",
        "Engineer",
    ),
    "analyst": Mode(
        "analyst",
        "Data-driven and statistical.",
        "Analyst",
    ),
    "tutor": Mode(
        "tutor",
        "Friendly and patient; explains every step.",
        "Tutor",
    ),
}

DEFAULT_MODE = "engineer"


def get_mode(name: str | None) -> Mode:
    if not name:
        return MODES[DEFAULT_MODE]
    return MODES.get(name.lower(), MODES[DEFAULT_MODE])


def frame(mode_name: str | None, message: str) -> str:
    """Wrap a result string with the active mode's voice."""
    mode = get_mode(mode_name)
    return f"[{mode.prefix}] {message}"
