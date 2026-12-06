"""Activity labels: what recordings are labelled with, and the model classes.

Shared contract (docs/interfaces.md section 2). Change only with the whole team.

Recordings use fine-grained labels so the class set can be revised later
without re-recording. Models train on CLASSES (SRS 1.6.2), or on occupancy.
"""
from __future__ import annotations

# Model classes, in this order (SRS 1.6.2).
CLASSES = ("empty", "enter_leave", "walk_stand", "sit_stand", "fall", "fall_like")

FALL_TYPES = ("fall_forward", "fall_backward", "fall_sideways", "fall_seated")
FALL_LIKE = ("sit_quick", "bend_pick_up", "drop_object")

# Recording label -> model class. None means not yet mapped (open decision D1
# in AGENTS.md: the SRS classes have no class for a person sitting still).
RECORDING_LABELS: dict[str, str | None] = {
    "empty": "empty",
    "enter": "enter_leave",
    "leave": "enter_leave",
    "walk": "walk_stand",
    "stand_still": "walk_stand",
    "sit_down": "sit_stand",
    "stand_up": "sit_stand",
    "sit_still": None,
    **{label: "fall" for label in FALL_TYPES},
    **{label: "fall_like" for label in FALL_LIKE},
}


def to_class(label: str) -> str | None:
    """Model class for a recording label; None if the label is not mapped yet."""
    if label not in RECORDING_LABELS:
        raise ValueError(f"unknown recording label {label!r}")
    return RECORDING_LABELS[label]


def is_occupied(label: str) -> bool:
    """Whether a recording label (or class) means someone is in the room."""
    if label not in RECORDING_LABELS and label not in CLASSES:
        raise ValueError(f"unknown label {label!r}")
    return label != "empty"
