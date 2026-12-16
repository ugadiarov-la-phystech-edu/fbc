"""Probe registry.

A probe is a deterministic function that exercises one behaviour and returns a nested
dict of arrays. The reference run stores the result as a golden; the port is compared
against it. Some probes take *inputs* (e.g. simulator states) that only the reference
can generate; those are stored as separate ``inputs__*`` goldens.
"""
from dataclasses import dataclass
from typing import Callable, Optional

PROBES = {}
INPUT_GENERATORS = {}


@dataclass
class Probe:
    name: str
    category: str
    fn: Callable[[], dict]
    compare: Optional[Callable] = None  # custom comparison: (actual_flat, golden_flat, policy) -> [KeyResult]
    reference_only: bool = False         # behaviour that only exists in mujoco-py (skipped on the port)


def register(name, category, fn, compare=None, reference_only=False):
    if name in PROBES:
        raise ValueError(f"duplicate probe {name}")
    PROBES[name] = Probe(name, category, fn, compare, reference_only)
    return PROBES[name]


def register_inputs(name, fn):
    """Register a generator for reference-only inputs, stored as golden ``inputs__<name>``."""
    INPUT_GENERATORS[name] = fn


def names(category):
    return [p.name for p in PROBES.values() if p.category == category]


def load_all():
    """Import every probe module so the registry is complete."""
    from fbc_testlib import (probes_pure, probes_model, probes_kinematics,  # noqa: F401
                             probes_dynamics, probes_render, probes_api)
    return PROBES
