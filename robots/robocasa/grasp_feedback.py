# Copyright 2026 The RPent Authors.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy at http://www.apache.org/licenses/LICENSE-2.0
"""RGB-only replacement for the VLA's simulator contact/grasp reports."""

from __future__ import annotations

import base64
import hashlib
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import imageio.v2 as imageio
import numpy as np
from pydantic import BaseModel, ConfigDict, Field

CAMERAS = ("agentview_left", "agentview_right", "eye_in_hand")
PROMPT_VERSION = "robocasa-visual-grasp-v1"
MAX_REQUEST_ATTEMPTS = 3
SYSTEM_PROMPT = """Judge a robot gripper's contact and grasp from the supplied RGB
sequence only. The three synchronized views at each frame are ordered in time
within ONE VLA call. The last frame is the end of that call. Frames are sampled;
brief events between them may be missed. You have no tools or simulator readings.

contact_now: whether BOTH opposing fingers visibly contact the same object or
fixture handle at the LAST frame. Mere image overlap or proximity is insufficient.
holding_now: whether the gripper visibly holds an object or handle at the LAST
frame. Enclosure, support, and consistent motion across views/frames are evidence;
closed-looking fingers alone are not proof of holding anything.
held_during_call: whether holding is visually supported at ANY supplied frame,
including the last. An object may have been grasped and subsequently released.
Use yes, no, or unknown for each judgment. Use unknown for occlusion or ambiguity;
do not turn missing evidence into no. A definite answer must cite a supplied
frame and camera and describe the visible evidence. Current judgments must cite
the last frame. holding_now=yes implies contact_now=yes and held_during_call=yes.
object_name: a short visual description of the currently held object, or the last
visibly held object if it has been released. Use null if identity is uncertain or
no grasp is supported. Never invent simulator instance IDs or hidden contacts.
Return only the requested structured judgment. Do not assess task completion.
"""


@dataclass(frozen=True)
class GraspConfig:
    """Independent VLM configuration; no change to the planner or VLA model."""

    model: str = "gpt-6.1-terra"
    reasoning_effort: str = "medium"
    timeout_s: float = 60.0
    max_frames: int = 8

    def __post_init__(self) -> None:
        if not self.model.strip():
            raise ValueError("VLM grasp model must not be empty")
        if self.reasoning_effort not in {"none", "low", "medium", "high", "xhigh"}:
            raise ValueError("unsupported VLM grasp reasoning effort")
        if not math.isfinite(self.timeout_s) or self.timeout_s <= 0:
            raise ValueError("VLM grasp timeout must be positive and finite")
        if not 2 <= self.max_frames <= 16:
            raise ValueError("VLM grasp max_frames must be between 2 and 16")

    @classmethod
    def from_env(cls) -> GraspConfig:
        return cls(
            model=os.environ.get("RPENT_GRASP_MODEL", cls.model),
            reasoning_effort=os.environ.get("RPENT_GRASP_EFFORT", cls.reasoning_effort),
            timeout_s=float(os.environ.get("RPENT_GRASP_TIMEOUT_S", cls.timeout_s)),
            max_frames=int(os.environ.get("RPENT_GRASP_MAX_FRAMES", cls.max_frames)),
        )


def _client_options(config: GraspConfig) -> dict[str, Any]:
    """Use API environment settings or the configured Codex API provider."""
    options: dict[str, Any] = {"timeout": config.timeout_s, "max_retries": 0}
    endpoint_override = os.environ.get("RPENT_GRASP_BASE_URL")
    if os.environ.get("RPENT_GRASP_API_KEY"):
        return {
            **options,
            "api_key": os.environ["RPENT_GRASP_API_KEY"],
            "base_url": endpoint_override or os.environ.get("OPENAI_BASE_URL"),
        }
    if os.environ.get("OPENAI_API_KEY"):
        if endpoint_override:
            options["base_url"] = endpoint_override
        return options
    try:
        import tomllib
    except ImportError:
        import tomli as tomllib
    import json

    root = Path(
        os.environ.get("RPENT_EVAL_CODEX_DIR")
        or os.environ.get("CODEX_HOME")
        or Path.home() / ".codex"
    )
    try:
        settings = tomllib.loads((root / "config.toml").read_text())
        provider = settings.get("model_providers", {}).get(
            settings.get("model_provider", "openai"), {}
        )
        endpoint = provider.get("base_url") or "https://api.openai.com/v1"
        requested = endpoint_override or os.environ.get("OPENAI_BASE_URL") or endpoint
        if requested.rstrip("/") != endpoint.rstrip("/"):
            raise ValueError("endpoint mismatch")
        key_name = provider.get("env_key")
        key = os.environ.get(key_name) if key_name else None
        if not key:
            key = json.loads((root / "auth.json").read_text()).get("OPENAI_API_KEY")
        if not isinstance(key, str) or not key.strip():
            raise ValueError("no API key")
    except (OSError, ValueError, TypeError):
        raise ValueError(
            "VLM grasp needs OPENAI_API_KEY (and optionally OPENAI_BASE_URL), "
            "or a Codex static API key configured for the same endpoint."
        ) from None
    return {**options, "api_key": key, "base_url": endpoint}


class Evidence(BaseModel):
    """A reference to RGB actually supplied in this request."""

    model_config = ConfigDict(extra="forbid")
    frame: int = Field(ge=1)
    camera: Literal["agentview_left", "agentview_right", "eye_in_hand"]
    description: str = Field(min_length=1, max_length=800)


class Judgment(BaseModel):
    """A visual estimate, explicitly permitting uncertainty."""

    model_config = ConfigDict(extra="forbid")
    state: Literal["yes", "no", "unknown"]
    evidence: list[Evidence] = Field(max_length=8)


class VisualGrasp(BaseModel):
    """Current contact/holding and observed holding during this VLA call."""

    model_config = ConfigDict(extra="forbid")
    contact_now: Judgment
    holding_now: Judgment
    held_during_call: Judgment
    object_name: str | None = Field(max_length=120)
    uncertainties: list[str] = Field(max_length=8)


@dataclass(frozen=True)
class GraspImage:
    """Only RGB bytes, camera labels and frame order cross the model boundary."""

    frame: int
    camera: str
    data: bytes

    @property
    def artifact(self) -> str:
        return f"vlm_grasp_f{self.frame:03d}_{self.camera}.png"


def sample_images(
    frames: list[dict[str, np.ndarray]], max_frames: int
) -> list[GraspImage]:
    """Uniformly sample chunk-end RGB, always retaining the first and last."""
    indices = np.linspace(0, len(frames) - 1, min(len(frames), max_frames), dtype=int)
    return [
        GraspImage(
            frame=int(index) + 1,
            camera=camera,
            data=imageio.imwrite("<bytes>", frames[index][camera], format="png"),
        )
        for index in indices
        for camera in CAMERAS
    ]


def unavailable(reason: str) -> dict[str, Any]:
    """Missing visual evidence never falls back to simulator or gripper state."""
    return {
        "grasp_contact": None,
        "grasped": None,
        "grasp_detected": None,
        "grasp_obj": None,
        "grasp_feedback": {
            "source": "vlm",
            "status": "unavailable",
            "uncertainties": [reason],
        },
    }


class VLMGraspEstimator:
    """Estimate from fixed RGB with at most three API attempts per VLA call."""

    def __init__(self, config: GraspConfig, *, client: Any = None) -> None:
        self.config = config
        self.client = client

    def estimate(
        self, images: list[GraspImage]
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Return planner feedback and an audit without credentials or GT values."""
        audit: dict[str, Any] = {
            "config": asdict(self.config),
            "prompt_version": PROMPT_VERSION,
            "system_prompt": SYSTEM_PROMPT,
            "images": [
                {
                    "frame": im.frame,
                    "camera": im.camera,
                    "artifact": im.artifact,
                    "sha256": hashlib.sha256(im.data).hexdigest(),
                }
                for im in images
            ],
        }
        if not images:
            payload = unavailable("rgb_missing")
            audit["feedback"] = payload
            return payload, audit
        content: list[dict[str, Any]] = []
        for im in images:
            content.extend(
                [
                    {
                        "type": "input_text",
                        "text": f"frame={im.frame}, camera={im.camera}",
                    },
                    {
                        "type": "input_image",
                        "detail": "high",
                        "image_url": "data:image/png;base64,"
                        + base64.b64encode(im.data).decode("ascii"),
                    },
                ]
            )
        started = time.monotonic()
        try:
            if self.client is None:
                from openai import OpenAI

                self.client = OpenAI(**_client_options(self.config))
            from openai import APIConnectionError

            audit["attempts"] = []
            for attempt in range(1, MAX_REQUEST_ATTEMPTS + 1):
                attempt_started = time.monotonic()
                record: dict[str, Any] = {"attempt": attempt}
                audit["attempts"].append(record)
                try:
                    response = self.client.responses.parse(
                        model=self.config.model,
                        reasoning={"effort": self.config.reasoning_effort},
                        input=[
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": content},
                        ],
                        text_format=VisualGrasp,
                        max_output_tokens=4096,
                        store=False,
                    )
                except Exception as exc:
                    status = getattr(exc, "status_code", None)
                    transient = isinstance(
                        exc, (APIConnectionError, TimeoutError, ConnectionError)
                    ) or (
                        isinstance(status, int)
                        and (status in {408, 409, 429} or 500 <= status < 600)
                    )
                    record.update(
                        status="error",
                        error_type=type(exc).__name__,
                        http_status=status,
                        retryable=transient,
                        elapsed_s=round(time.monotonic() - attempt_started, 3),
                    )
                    if not transient or attempt == MAX_REQUEST_ATTEMPTS:
                        raise
                    record["retry_delay_s"] = 2 ** (attempt - 1)
                    time.sleep(record["retry_delay_s"])
                else:
                    record.update(
                        status="ok",
                        elapsed_s=round(time.monotonic() - attempt_started, 3),
                    )
                    break
            judgment = VisualGrasp.model_validate(response.output_parsed)
            references = {(im.frame, im.camera) for im in images}
            last_frame = max(im.frame for im in images)
            for name in ("contact_now", "holding_now", "held_during_call"):
                item = getattr(judgment, name)
                if item.state != "unknown" and not item.evidence:
                    raise ValueError("definite judgment needs image evidence")
                if any((e.frame, e.camera) not in references for e in item.evidence):
                    raise ValueError("evidence refers to an image not supplied")
                if name != "held_during_call" and item.state != "unknown":
                    if not any(e.frame == last_frame for e in item.evidence):
                        raise ValueError("current judgment needs final-frame evidence")
            if judgment.holding_now.state == "yes" and (
                judgment.contact_now.state != "yes"
                or judgment.held_during_call.state != "yes"
            ):
                raise ValueError("inconsistent current and historical grasp judgments")
            if judgment.object_name and judgment.held_during_call.state != "yes":
                raise ValueError("named held object without visual grasp evidence")
            boolean = {"yes": True, "no": False, "unknown": None}
            payload = {
                "grasp_contact": boolean[judgment.contact_now.state],
                "grasped": boolean[judgment.holding_now.state],
                "grasp_detected": boolean[judgment.held_during_call.state],
                "grasp_obj": judgment.object_name,
                "grasp_feedback": {
                    "source": "vlm",
                    "status": "ok",
                    "model": self.config.model,
                    **judgment.model_dump(),
                },
            }
            audit["response_id"] = response.id
            audit["usage"] = response.usage.model_dump() if response.usage else None
        except Exception as exc:
            # Provider exception text can contain URLs/credentials or echoed inputs.
            payload = unavailable(type(exc).__name__)
            audit["error_type"] = type(exc).__name__
            audit["http_status"] = getattr(exc, "status_code", None)
        audit["elapsed_s"] = round(time.monotonic() - started, 3)
        audit["feedback"] = payload
        return payload, audit

    def close(self) -> None:
        if self.client is not None:
            self.client.close()
            self.client = None
