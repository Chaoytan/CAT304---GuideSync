"""Rule-based class priority helper for the five GuideSync target classes.

All rules here are deterministic (no machine learning) and intentionally make
no proximity or distance claims. Persistence filtering and speech cooldown/
wording are handled by ``src.detection.PersistenceFilter`` and ``modules.tts``.
"""
from __future__ import annotations

from collections.abc import Iterable
from typing import List

from src import config
from src.detection_types import Detection

PRIORITY_RANK = {"high": 3, "medium": 2, "low": 1}


def is_target_class(label: str) -> bool:
    """Return True if ``label`` is one of the five supported GuideSync classes."""
    return label.strip().lower() in config.CLASS_PRIORITY


def get_priority(label: str) -> str:
    """Return 'high', 'medium', or 'low' for a supported class (defaults to 'low')."""
    return config.CLASS_PRIORITY.get(label.strip().lower(), "low")


def prioritize(detections: Iterable[Detection]) -> List[Detection]:
    """Keep only the five target classes and sort highest-priority first."""
    allowed = [d for d in detections if is_target_class(d.class_name)]
    return sorted(
        allowed,
        key=lambda d: (PRIORITY_RANK[get_priority(d.class_name)], d.zone == "centre", d.confidence),
        reverse=True,
    )
