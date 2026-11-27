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

"""Scene sampling protocol shared with the archived MobiAgent2 baselines."""

import random
from functools import wraps

import numpy as np

SCENE_PROTOCOL = "robocasa-stable-regions-v1"


def seed_global_randomness(seed: int) -> None:
    """Seed the global generators used by legacy RoboCasa samplers."""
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
    if getattr(original, "_workbench_scene_protocol", None) == SCENE_PROTOCOL:
        return

    @wraps(original)
    def stable_regions(self, *args, **kwargs):
        return _canonical_regions(original(self, *args, **kwargs))

    stable_regions._workbench_scene_protocol = SCENE_PROTOCOL
    Counter.get_reset_regions = stable_regions
