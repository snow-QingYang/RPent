# Copyright 2026 The RPent Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Stable scene sampling and initialization fingerprints for RoboCasa."""

from __future__ import annotations

import hashlib
import inspect
import json
import random
from functools import wraps
from pathlib import Path

import numpy as np

SCENE_PROTOCOL = "robocasa-stable-regions-v1"
STATE_DECIMALS = 6


def seed_global_randomness(seed: int) -> None:
    """Cover legacy samplers as well as the environment's separate Generator."""
    random.seed(seed)
    np.random.seed(seed % (2**32))


def _canonical_regions(regions: dict) -> dict:
    # Counter returns synthetic geom_N names. The upstream implementation builds
    # these from a set of XML Elements, whose identity hashes vary by process.
    # Order by physical geometry and regenerate the synthetic names together;
    # changing dict iteration alone would leave a name bound to a different side.
    if any(not key.startswith("geom_") for key in regions):
        raise RuntimeError("Unsupported RoboCasa counter reset-region schema")
    ordered = sorted(
        regions.values(),
        key=lambda region: (
            tuple(float(v) for v in region["offset"]),
            tuple(float(v) for v in region["size"]),
        ),
    )
    return {f"geom_{index}": region for index, region in enumerate(ordered)}


def install_stable_counter_regions() -> None:
    """Adapt the imported dependency in this process; never edit shared files."""
    from robocasa.models.fixtures.counter import Counter

    original = Counter.get_reset_regions
    if (
        getattr(original, "_rpent_scene_protocol", None) == SCENE_PROTOCOL
        or getattr(original, "_workbench_scene_protocol", None) == SCENE_PROTOCOL
    ):
        return

    @wraps(original)
    def stable_regions(self, *args, **kwargs):
        return _canonical_regions(original(self, *args, **kwargs))

    stable_regions._rpent_scene_protocol = SCENE_PROTOCOL
    Counter.get_reset_regions = stable_regions


def _normalized(value):
    if isinstance(value, np.ndarray):
        return _normalized(value.tolist())
    if isinstance(value, np.generic):
        return _normalized(value.item())
    if isinstance(value, dict):
        return {str(k): _normalized(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_normalized(v) for v in value]
    if isinstance(value, float):
        if not np.isfinite(value):
            raise ValueError("Nonfinite initialization state")
        rounded = round(value, STATE_DECIMALS)
        return 0.0 if rounded == 0 else rounded
    return value


def _digest(value) -> str:
    encoded = json.dumps(
        _normalized(value), sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def _counter_source_digest() -> str:
    from robocasa.models.fixtures.counter import Counter

    source = Path(inspect.getsourcefile(inspect.unwrap(Counter.get_reset_regions)))
    return hashlib.sha256(source.read_bytes()).hexdigest()


def initialization_record(env, *, seed: int, reset_index: int) -> dict:
    """Hash simulator scene metadata and initial physical state."""
    meta = env.get_ep_meta()
    scene = {
        "layout": meta["layout_id"],
        "style": meta["style_id"],
        "fixture_refs": meta["fixture_refs"],
        "objects": [
            {
                "name": cfg["name"],
                "asset": cfg.get("info", {}).get("mjcf_path"),
                "scale": cfg.get("object_scale"),
            }
            for cfg in meta["object_cfgs"]
        ],
        "placements": {
            name: (pos, quat) for name, (pos, quat, _) in env.object_placements.items()
        },
        "fixtures": {
            name: {
                "position": fixture.pos,
                "orientation": {
                    key: fixture._obj.get(key) for key in ("euler", "quat")
                },
                "size": fixture.size,
            }
            for name, fixture in env.fixtures.items()
        },
        "base_pos": meta["init_robot_base_pos"],
        "base_ori": meta["init_robot_base_ori"],
        "cameras": meta.get("cam_configs"),
        "language": meta.get("lang"),
    }
    state = {
        name: np.asarray(getattr(env.sim.data, name)).copy()
        for name in ("qpos", "qvel", "act", "ctrl")
    }
    return {
        "schema_version": 1,
        "scene_protocol": SCENE_PROTOCOL,
        "task_name": type(env).__name__,
        "object_split": getattr(env, "obj_instance_split", None),
        "seed": seed,
        "reset_index": reset_index,
        "layout_id": meta["layout_id"],
        "style_id": meta["style_id"],
        "scene_sha256": _digest(scene),
        "state_sha256": _digest(state),
        "state_decimals": STATE_DECIMALS,
        "counter_source_sha256": _counter_source_digest(),
    }
