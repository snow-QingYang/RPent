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

"""Offline contracts for deterministic RoboCasa scene generation."""

from __future__ import annotations

import random
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from robots.robocasa import env_server, reproducibility, robot_spec


def test_canonical_regions_sorts_by_geometry_regardless_of_input_order():
    r_right = {"offset": [0.5, 0.0, 0.45], "size": [0.4, 0.3]}
    r_left = {"offset": [-0.5, 0.0, 0.45], "size": [0.4, 0.3]}
    r_narrow = {"offset": [-0.5, 0.0, 0.45], "size": [0.2, 0.3]}

    first = reproducibility._canonical_regions(
        {"geom_2": r_right, "geom_0": r_left, "geom_1": r_narrow}
    )
    second = reproducibility._canonical_regions(
        {"geom_0": r_narrow, "geom_1": r_right, "geom_2": r_left}
    )

    assert first == second == {
        "geom_0": r_narrow,
        "geom_1": r_left,
        "geom_2": r_right,
    }


def test_canonical_regions_rejects_unexpected_keys():
    with pytest.raises(RuntimeError, match="Unsupported RoboCasa counter reset-region"):
        reproducibility._canonical_regions(
            {"side_0": {"offset": [0.0, 0.0, 0.0], "size": [0.2, 0.2]}}
        )


def test_install_stable_counter_regions_patches_once_and_is_idempotent(monkeypatch):
    class FakeCounter:
        def get_reset_regions(self, *args, **kwargs):
            del args, kwargs
            return {
                "geom_0": {"offset": [1.0, 0.0, 0.4], "size": [0.3, 0.3]},
                "geom_1": {"offset": [-1.0, 0.0, 0.4], "size": [0.3, 0.3]},
            }

    fake_counter_mod = ModuleType("robocasa.models.fixtures.counter")
    fake_counter_mod.Counter = FakeCounter
    monkeypatch.setitem(sys.modules, "robocasa", ModuleType("robocasa"))
    monkeypatch.setitem(sys.modules, "robocasa.models", ModuleType("robocasa.models"))
    monkeypatch.setitem(
        sys.modules, "robocasa.models.fixtures", ModuleType("robocasa.models.fixtures")
    )
    monkeypatch.setitem(sys.modules, "robocasa.models.fixtures.counter", fake_counter_mod)

    reproducibility.install_stable_counter_regions()
    patched = FakeCounter.get_reset_regions
    assert getattr(patched, "_rpent_scene_protocol") == reproducibility.SCENE_PROTOCOL

    reproducibility.install_stable_counter_regions()
    assert FakeCounter.get_reset_regions is patched

    regions = FakeCounter().get_reset_regions()
    assert list(regions) == ["geom_0", "geom_1"]
    assert regions["geom_0"]["offset"][0] == -1.0
    assert regions["geom_1"]["offset"][0] == 1.0


def _install_fake_sim_modules(monkeypatch, calls: list):
    class FakeEnv:
        def __init__(self, seed):
            self.seed = seed
            self.rng = np.random.default_rng(seed)

        def reset(self):
            calls.append(
                (
                    "env.reset",
                    random.random(),
                    float(np.random.random()),
                    self.seed,
                )
            )
            return {"obs": True}

    def fake_make(**kwargs):
        calls.append(
            ("robosuite.make", kwargs["seed"], random.random(), float(np.random.random()))
        )
        return FakeEnv(kwargs["seed"])

    fake_robocasa = ModuleType("robocasa")
    fake_robosuite = ModuleType("robosuite")
    fake_robosuite.make = fake_make
    fake_controllers = ModuleType("robosuite.controllers")
    fake_controllers.load_composite_controller_config = (
        lambda controller=None, robot=None: {"controller": controller, "robot": robot}
    )

    monkeypatch.setitem(sys.modules, "robocasa", fake_robocasa)
    monkeypatch.setitem(sys.modules, "robosuite", fake_robosuite)
    monkeypatch.setitem(sys.modules, "robosuite.controllers", fake_controllers)


def test_env_facade_seeds_before_make_and_each_reset(monkeypatch):
    calls: list = []
    _install_fake_sim_modules(monkeypatch, calls)
    patched: list[bool] = []
    monkeypatch.setattr(
        env_server, "install_stable_counter_regions", lambda: patched.append(True)
    )
    seeded: list[int] = []
    orig_seed = env_server.seed_global_randomness

    def spy_seed(seed: int) -> None:
        seeded.append(seed)
        orig_seed(seed)

    monkeypatch.setattr(env_server, "seed_global_randomness", spy_seed)
    monkeypatch.delenv("RLDX_RESET_SEED", raising=False)

    facade = env_server.RoboCasaEnvFacade("OpenDrawer", split="target", seed=5)
    assert patched == [True]
    assert seeded == [5]
    assert calls[0][0] == "robosuite.make"

    facade.reset()
    facade.reset()
    facade.reset()

    assert seeded == [5, 5, 6, 7]

    calls_second: list = []
    _install_fake_sim_modules(monkeypatch, calls_second)
    facade_second = env_server.RoboCasaEnvFacade("OpenDrawer", split="target", seed=5)
    facade_second.reset()
    facade_second.reset()
    facade_second.reset()

    assert calls == calls_second


def test_env_facade_respects_reset_seed_override_and_none_seed(monkeypatch):
    calls: list = []
    _install_fake_sim_modules(monkeypatch, calls)
    monkeypatch.setattr(env_server, "install_stable_counter_regions", lambda: None)

    seeded: list[int] = []
    monkeypatch.setattr(env_server, "seed_global_randomness", seeded.append)

    monkeypatch.setenv("RLDX_RESET_SEED", "99")
    facade = env_server.RoboCasaEnvFacade("OpenDrawer", split="target", seed=5)
    facade.reset()
    assert seeded == [5]
    assert facade.env.seed == 99

    monkeypatch.delenv("RLDX_RESET_SEED", raising=False)
    facade_unseeded = env_server.RoboCasaEnvFacade("OpenDrawer", split="target", seed=None)
    facade_unseeded.reset()
    assert seeded == [5]


def test_spawned_env_server_sets_pythonhashseed_zero(tmp_path, monkeypatch):
    captured = {}

    class FakeDaemon:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def start(self):
            captured["started"] = True

    monkeypatch.setattr(robot_spec, "ProcessDaemon", FakeDaemon)
    monkeypatch.setattr(robot_spec, "pick_free_port", lambda: 43211)
    monkeypatch.setattr(robot_spec, "HttpRpcClient", lambda url: url)
    args = SimpleNamespace(
        env_endpoint=None,
        task_name="PrepareCoffee",
        split="target",
        seed=1,
        cuda_device=0,
    )

    robot_spec._spawn_env_server(args, tmp_path)

    assert captured["env_overrides"]["PYTHONHASHSEED"] == "0"
    assert captured["env_overrides"]["RLDX_RESET_SEED"] == ""


def test_pure_vla_make_recorded_env_uses_stable_regions_and_two_resets(
    tmp_path, monkeypatch
):
    from robots.robocasa.eval import pure_vla

    calls: list = []
    patched: list[bool] = []
    seeded: list[int] = []

    monkeypatch.setattr(
        pure_vla, "install_stable_counter_regions", lambda: patched.append(True)
    )
    orig_seed = reproducibility.seed_global_randomness

    def spy_seed(seed: int) -> None:
        seeded.append(seed)
        orig_seed(seed)

    monkeypatch.setattr(pure_vla, "seed_global_randomness", spy_seed)

    class FakeNativeEnv:
        def __init__(self):
            self.control_freq = 20.0
            self.sim = SimpleNamespace(
                get_state=lambda: SimpleNamespace(flatten=lambda: np.zeros(4)),
                model=SimpleNamespace(get_xml=lambda: "<mujoco/>"),
            )

        def reset(self):
            calls.append((random.random(), float(np.random.random())))
            return {"reset_idx": np.array([len(calls)], dtype=np.float32)}

        def get_ep_meta(self):
            return {"layout_id": 4, "style_id": 4}

        def close(self):
            pass

    class FakeGymEnv:
        def __init__(self, **kwargs):
            del kwargs
            self.env = fake_gym_wrapper.create_env()
            self.env.reset()

        def get_observation(self, raw):
            return {
                **{key: np.zeros((256, 256, 3), dtype=np.uint8) for key in pure_vla.VIDEO_KEYS},
                **{key: np.zeros((dim,), dtype=np.float32) for key, dim in pure_vla.STATE_DIMS.items()},
                pure_vla.LANGUAGE_KEY: f"reset {int(raw['reset_idx'][0])}",
            }

        def close(self):
            self.env.close()

    fake_gym = ModuleType("gymnasium")
    fake_gym.Env = object

    class FakeWrapper:
        def __init__(self, env):
            self.env = env

    fake_gym.Wrapper = FakeWrapper

    fake_robocasa = ModuleType("robocasa")
    fake_robocasa_wrappers = ModuleType("robocasa.wrappers")
    fake_gym_wrapper = ModuleType("robocasa.wrappers.gym_wrapper")
    fake_gym_wrapper.create_env = lambda **kwargs: FakeNativeEnv()
    fake_gym_wrapper.RoboCasaGymEnv = FakeGymEnv
    fake_robocasa_wrappers.gym_wrapper = fake_gym_wrapper

    from pathlib import Path

    fake_imageio = ModuleType("imageio")
    fake_imageio_v2 = ModuleType("imageio.v2")
    fake_imageio_v2.imwrite = lambda path, *args, **kwargs: Path(path).write_bytes(b"png")
    fake_imageio.v2 = fake_imageio_v2

    monkeypatch.setitem(sys.modules, "gymnasium", fake_gym)
    monkeypatch.setitem(sys.modules, "robocasa", fake_robocasa)
    monkeypatch.setitem(sys.modules, "robocasa.wrappers", fake_robocasa_wrappers)
    monkeypatch.setitem(sys.modules, "robocasa.wrappers.gym_wrapper", fake_gym_wrapper)
    monkeypatch.setitem(sys.modules, "imageio", fake_imageio)
    monkeypatch.setitem(sys.modules, "imageio.v2", fake_imageio_v2)

    record = pure_vla.EpisodeRecord(tmp_path, horizon=16)
    wrapped = pure_vla._make_recorded_env(record, "PrepareCoffee", seed=7)
    try:
        assert patched == [True]
        assert seeded == [7, 7, 8]
        assert record.native_reset_calls == 2
        assert record.initial["task_language"] == "reset 2"
    finally:
        wrapped.close()
