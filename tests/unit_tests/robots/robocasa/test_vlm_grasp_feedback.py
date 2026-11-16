# Copyright 2026 The RPent Authors.
"""RGB-only grasp estimation, uncertainty, and production tool/history wiring."""

from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
from openai import APIConnectionError, APIStatusError, APITimeoutError

from robots.robocasa import tools
from robots.robocasa.grasp_feedback import (
    CAMERAS,
    GraspConfig,
    VisualGrasp,
    VLMGraspEstimator,
    sample_images,
)
from robots.robocasa.toolkit import RoboCasaToolkit
from rpent.dashboard.events import NullDashboardEventSink
from rpent.memory import MemoryManager
from rpent.session import EnvState
from rpent.tools import Toolkit
from tests.unit_tests.robots.robocasa.test_no_contact_feedback import (
    execution as execution,
)


def _judgment(current="no", previous="yes", frame=2):
    def item(state, at):
        return {
            "state": state,
            "evidence": [
                {
                    "frame": at,
                    "camera": "eye_in_hand",
                    "description": "Visible fingers and object.",
                }
            ],
        }

    return {
        "contact_now": item(current, frame),
        "holding_now": item(current, frame),
        "held_during_call": item(previous, 1),
        "object_name": "yellow sponge" if previous == "yes" else None,
        "uncertainties": [],
    }


class FakeClient:
    def __init__(self, judgment=None, error=None, errors=()):
        self.judgment = judgment or _judgment()
        self.error = error
        self.errors = list(errors)
        self.requests = []
        self.responses = self
        self.closed = False

    def parse(self, **kwargs):
        self.requests.append(kwargs)
        if self.errors:
            raise self.errors.pop(0)
        if self.error:
            raise self.error
        return SimpleNamespace(
            output_parsed=self.judgment, id="offline-response", usage=None
        )

    def close(self):
        self.closed = True


def _images(count=2):
    return sample_images(
        [
            {cam: np.full((4, 4, 3), i, dtype=np.uint8) for cam in CAMERAS}
            for i in range(count)
        ],
        max_frames=8,
    )


def test_rgb_request_and_distinct_current_and_historical_grasp():
    client = FakeClient()
    estimator = VLMGraspEstimator(GraspConfig(), client=client)
    payload, audit = estimator.estimate(_images())

    assert payload["grasped"] is False
    assert payload["grasp_contact"] is False
    assert payload["grasp_detected"] is True
    assert payload["grasp_obj"] == "yellow sponge"
    request = client.requests[0]
    assert request["text_format"] is VisualGrasp
    assert request["store"] is False
    content = request["input"][1]["content"]
    assert len([x for x in content if x["type"] == "input_image"]) == 6
    for x in content:
        if x["type"] == "input_text":
            assert x["text"].startswith("frame=")
            assert ", camera=" in x["text"]
    assert "task_progress" not in json.dumps(audit)
    assert audit["feedback"] == payload
    estimator.close()
    assert client.closed


def test_current_visual_grasp_is_reported_as_current_and_historical():
    client = FakeClient(_judgment("yes", "yes"))
    payload, _ = VLMGraspEstimator(GraspConfig(), client=client).estimate(_images())
    assert payload["grasp_contact"] is True
    assert payload["grasped"] is True
    assert payload["grasp_detected"] is True
    assert payload["grasp_obj"] == "yellow sponge"


def test_vlm_can_use_a_provider_independent_of_the_planner(monkeypatch):
    from robots.robocasa.grasp_feedback import _client_options

    monkeypatch.setenv("OPENAI_API_KEY", "fake-planner-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:9999/v1")
    monkeypatch.setenv("RPENT_GRASP_API_KEY", "fake-vision-key")
    monkeypatch.setenv("RPENT_GRASP_BASE_URL", "https://vision.example.test/v1")
    options = _client_options(GraspConfig())
    assert options["api_key"] == "fake-vision-key"
    assert options["base_url"] == "https://vision.example.test/v1"
    assert options["max_retries"] == 0


@pytest.mark.parametrize("error", [TimeoutError("secret"), RuntimeError("secret")])
def test_unavailable_returns_unknown_and_redacts_exception(error, monkeypatch):
    monkeypatch.setattr("robots.robocasa.grasp_feedback.time.sleep", lambda _: None)
    payload, audit = VLMGraspEstimator(
        GraspConfig(), client=FakeClient(error=error)
    ).estimate(_images())
    assert payload["grasp_feedback"]["status"] == "unavailable"
    assert all(
        payload[k] is None
        for k in ("grasped", "grasp_contact", "grasp_detected", "grasp_obj")
    )
    assert "secret" not in json.dumps(audit)


def _api_error(status):
    return APIStatusError(
        "secret provider error",
        response=httpx.Response(
            status, request=httpx.Request("POST", "https://example.test/v1/responses")
        ),
        body=None,
    )


@pytest.mark.parametrize("status", [408, 409, 429, 500, 502, 503, 504])
def test_transient_http_error_retries_same_rgb_then_returns_available(
    status, monkeypatch
):
    delays = []
    monkeypatch.setattr("robots.robocasa.grasp_feedback.time.sleep", delays.append)
    client = FakeClient(errors=[_api_error(status), _api_error(status)])
    payload, audit = VLMGraspEstimator(GraspConfig(), client=client).estimate(_images())
    assert payload["grasp_feedback"]["status"] == "ok"
    assert client.requests[0] == client.requests[1] == client.requests[2]
    assert delays == [1, 2]
    assert [x["status"] for x in audit["attempts"]] == ["error", "error", "ok"]
    assert [x["http_status"] for x in audit["attempts"][:2]] == [status, status]
    assert "error_type" not in audit  # A recovered request is a usable judgment.
    assert "secret" not in json.dumps(audit)


@pytest.mark.parametrize("kind", [APIConnectionError, APITimeoutError])
def test_transport_failure_is_retried(kind, monkeypatch):
    monkeypatch.setattr("robots.robocasa.grasp_feedback.time.sleep", lambda _: None)
    client = FakeClient(
        errors=[kind(request=httpx.Request("POST", "https://example.test"))]
    )
    payload, _ = VLMGraspEstimator(GraspConfig(), client=client).estimate(_images())
    assert len(client.requests) == 2
    assert payload["grasp_feedback"]["status"] == "ok"


@pytest.mark.parametrize("status,attempts", [(502, 3), (400, 1), (401, 1), (403, 1)])
def test_exhausted_or_permanent_error_stays_unknown(status, attempts, monkeypatch):
    delays = []
    monkeypatch.setattr("robots.robocasa.grasp_feedback.time.sleep", delays.append)
    client = FakeClient(error=_api_error(status))
    payload, audit = VLMGraspEstimator(GraspConfig(), client=client).estimate(_images())
    assert len(client.requests) == attempts
    assert len(delays) == attempts - 1
    assert audit["http_status"] == status
    assert payload["grasp_feedback"]["status"] == "unavailable"
    assert payload["grasped"] is None
    assert "secret" not in json.dumps(audit)


def test_missing_rgb_does_not_contact_api():
    client = FakeClient()
    payload, audit = VLMGraspEstimator(GraspConfig(), client=client).estimate([])
    assert client.requests == []
    assert payload["grasped"] is None
    assert audit["feedback"] == payload


@pytest.mark.parametrize(
    "fault",
    ["unknown", "bad_reference", "stale_current", "contradiction", "unsupported_name"],
)
def test_uncertain_or_invalid_estimates_never_become_false_contact(fault):
    value = _judgment()
    if fault == "unknown":
        value = _judgment("unknown", "unknown")
    elif fault == "bad_reference":
        value["contact_now"]["evidence"][0]["frame"] = 100
    elif fault == "stale_current":
        value["holding_now"]["evidence"][0]["frame"] = 1
    elif fault == "contradiction":
        value["holding_now"]["state"] = "yes"
    else:
        value["held_during_call"]["state"] = "no"
    payload, _ = VLMGraspEstimator(GraspConfig(), client=FakeClient(value)).estimate(
        _images()
    )
    assert payload["grasped"] is None
    assert payload["grasp_contact"] is None
    assert payload["grasp_obj"] is None
    assert payload["grasp_feedback"]["status"] == (
        "ok" if fault == "unknown" else "unavailable"
    )


def test_sampling_keeps_last_frame_and_bounds_request_size():
    images = _images(40)
    assert len(images) == 24
    assert {im.frame for im in images} == {1, 6, 12, 17, 23, 28, 34, 40}
    assert all(im.data.startswith(b"\x89PNG") for im in images)


@pytest.mark.parametrize("method", ["rldx_skill", "rldx_arm"])
def test_production_dispatch_preserves_progress_success_and_history(
    execution, tmp_path, method, monkeypatch
):
    monkeypatch.setattr("robots.robocasa.grasp_feedback.time.sleep", lambda _: None)
    primitives, env, vla = execution
    env.success_after = 1
    env.progress["grasped"] = "native_progress_must_stay"
    state = EnvState(tmp_path / "run")
    toolkit = RoboCasaToolkit.__new__(RoboCasaToolkit)
    Toolkit.__init__(
        toolkit,
        dashboard_events=NullDashboardEventSink(),
        state=state,
        memory=MemoryManager(tmp_path / "memory"),
    )
    toolkit._mode = "evaluation"
    toolkit._primitives = primitives
    toolkit._action_frame_cursor = 0
    client = FakeClient(
        _judgment("unknown", "unknown", frame=1), errors=[_api_error(502)]
    )
    toolkit._grasp_estimator = VLMGraspEstimator(GraspConfig(), client=client)
    toolkit._register_robocasa_tools()
    tools.dump_state(primitives, state)

    first = toolkit.execute_tool(
        method,
        {
            "prompt": "ignored override",
            "max_chunks": 5,
            "n_action_steps": 1,
            "settle_patience": 999,
        },
    ).data
    assert "error" not in first
    result = first["log"]["result"]
    assert result["status"] == "success"  # Native early stop, not five chunks.
    assert result["steps_applied"] == 1
    assert result["held_apart"] is True  # Must not turn the visual unknown into yes.
    assert result["grasped"] is None
    assert first["task_progress"] == env.progress
    assert first["success"] is True
    assert len(env.actions) == len(vla.calls) == 1
    assert len(client.requests) == 2  # Retry the images, not the VLA action.
    assert client.requests[0] == client.requests[1]

    second = toolkit.execute_tool(
        method,
        {
            "prompt": "ignored override",
            "max_chunks": 1,
            "n_action_steps": 1,
            "settle_patience": 999,
        },
    ).data
    assert "error" not in second
    assert vla.calls[1][1] == {"reset_memory": [False]}
    assert len(primitives._rldx.grasp_rgb_frames) == 1  # Only this call, not both.
    assert primitives._rldx.grasp_rgb_frames[0]["eye_in_hand"][0, 0, 0] == 2
    previous = toolkit.execute_tool("view_env_state", {"step": 1}).data
    assert previous["log"]["result"] == result
    assert len(client.requests) == 3  # Reading history must not run the VLM again.
    saved = json.loads((tmp_path / "run" / "states.json").read_text())
    assert saved["steps"][1]["result"] == result
    assert state.load("vlm_grasp.json", step=1)["feedback"]["grasped"] is None
    for im in state.load("vlm_grasp.json", step=1)["images"]:
        assert state.exists(im["artifact"], step=1)
    toolkit.close()
    assert client.closed
