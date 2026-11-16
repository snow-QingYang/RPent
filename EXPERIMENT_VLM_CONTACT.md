# VLM contact and grasp feedback

Branch: `vlm_contact_feedback`.
Base: corrected E04 `no_contact_gt`, commit
`092d8b8d344a7a0b2f8b6d5dd3bfae6a81342804`.

This experiment replaces the VLA's simulator contact/grasp reports with visual
estimates. It is independent of the combined removal experiments E08/E09.

## Behavior

After `rldx_skill` or `rldx_arm`, a VLM estimates:

| Returned field | Meaning | Source |
| --- | --- | --- |
| `grasp_contact` | Both fingers appear to contact the same object or handle at the end | RGB estimate |
| `grasped` | The gripper appears to hold an object or handle at the end | RGB estimate |
| `grasp_detected` | Holding was visible at some sampled point during this call | RGB sequence estimate |
| `grasp_obj` | Visual description of the current or last observed held object | RGB estimate, not a simulator instance ID |

Booleans can be `null` (unknown). The accompanying `grasp_feedback` contains
`source="vlm"`, status, image evidence, and uncertainty. An API failure, invalid
judgment or missing RGB produces `status="unavailable"` and unknown fields. It
never substitutes simulator contact or the `held_apart` heuristic.

Transient HTTP errors (408, 409, 429, 5xx), connection failures and timeouts retry
the same RGB request, with at most three attempts and delays of one and two
seconds. Retrying does not rerun the VLA or advance the simulator. A recovered
request returns the normal visual judgment; an exhausted request remains
unavailable. Authentication errors and invalid judgments are not retried.
The timeout applies to each attempt; SDK retries are disabled to avoid nesting
two retry loops.

The VLA already renders left/right agent views and the wrist camera at 256×256.
The implementation copies those RGB frames at chunk boundaries, then samples at
most eight times, including the first and last chunk. One request therefore has
at most 24 images. This adds no simulator render calls or action steps. The VLM
receives only RGB, camera labels and frame order: no task progress, success flag,
gripper width, robot pose, depth, world map, object table, memory or task source.
Sampling can miss brief grasps; visual contact is an estimate, not a measurement.

The estimate is added before state persistence. Current tool responses,
`view_env_state` history and `states.json` therefore contain the same judgment.
Reading a past state does not rerun the VLM. Other action tools retain their
existing outputs; they did not return these four simulator grasp fields.

## Preserved baseline behavior

- Full native `task_progress`, including contact-related predicates and counters.
- Simulator success, final scoring and the VLA's success-triggered early stop.
- Memory, success-criteria reading, geometry tools, robot pose and gripper width.
- `held_apart`, which remains a width-based heuristic and is not used by the VLM.
- VLA task instruction, action conversion, frame history, budgets and controller.
- Original RoboCasa, RLinf and simulator service code.

This replaces the explicit VLA contact reports; it does not remove every possible
contact-derived fact from the baseline. In particular, native task progress is
intentionally retained, matching corrected E04.

## Configuration and execution

Use the normal RoboCasa environment, checkpoint, memory and `rpent` command.
The existing OpenAI SDK dependency handles the VLM request; no extra local GPU
model is loaded.

| Variable | Default |
| --- | --- |
| `RPENT_GRASP_MODEL` | `gpt-6.1-terra` (same model as E10) |
| `RPENT_GRASP_EFFORT` | `medium` |
| `RPENT_GRASP_TIMEOUT_S` | `60` |
| `RPENT_GRASP_MAX_FRAMES` | `8` |

Credentials: optional `RPENT_GRASP_API_KEY` / `RPENT_GRASP_BASE_URL` for an
independent VLM provider; otherwise `OPENAI_API_KEY` / `OPENAI_BASE_URL`, then
the static API key in the selected Codex profile (`RPENT_EVAL_CODEX_DIR`,
`CODEX_HOME`, or `~/.codex`). Codex credentials are not reused with a different
endpoint. Keep credentials out of scripts, commits and result artifacts.

Example after environment, checkpoint and memory setup:

```bash
RLDX_MAX_CHUNKS=40 RLDX_ACTION_STEPS_PER_CHUNK=8 RLDX_SETTLE_PATIENCE=999 \
rpent --robot robocasa --task-name ScrubCuttingBoard --split target --seed 1 \
  --vla-model-path ./checkpoints/rldx-1-ft-rc365 --cuda-device 0 \
  --planner codex --model gpt-6-astra --reasoning-effort xhigh \
  --max-turns 100 --planner-timeout-s 3600 --memory-profile local \
  --memory-dir ./memory/target50/robocasa/GPT_6_astra_high \
  --output-dir ./runs/vlm-contact/ScrubCuttingBoard_s1
```

Use 16 Seen + 16 Unseen tasks × seeds 1–5 for the eventual 160-episode comparison.
Do not mix smoke-test results with that evaluation.

## Audit and validation

For each VLA call, `vlm_grasp.json/<step>.json` records the exact VLM prompt,
model/settings, image references and SHA-256 hashes, response ID, usage, elapsed
time, request attempts and returned judgment. Attempt records contain error types,
HTTP status codes and retry delays. Corresponding `vlm_grasp_f*_*.png/<step>.png` files
retain the RGB evidence. The schema is defined by `VisualGrasp` in
`robots/robocasa/grasp_feedback.py`. Credentials and raw provider error text are
not logged. Review unavailable judgments separately when reporting results.

CPU regression suite:

```bash
python -m pytest tests/unit_tests/robots/robocasa -q
```

It checks uncertainty/error handling, current versus historical grasp, the RGB-only
request boundary, bounded temporal sampling, real tool dispatch and state replay,
native success early stop, preserved task progress, and continuous VLA history.
The fake simulator raises if the VLA requests simulator contact.

Retry regression validation: all 164 RoboCasa unit tests passed. Injected HTTP
502/503, rate limits, timeouts and connection failures recover using identical
image payloads. The production tool-dispatch tests also inject a 502 and verify
that recovery adds no VLA calls or simulator actions. Exhausted retries remain
unknown, and permanent API errors make only one request.

Real-component smoke evidence and its limitations are recorded separately from
benchmark task success. GPU scheduling scripts and local environment paths are
not part of this branch.

Validation on 2026-11-16: all 151 RoboCasa unit tests passed. A bounded
`ScrubCuttingBoard`, target seed 1, smoke used the official CLI and scripted
planner with real RoboCasa, CUDA RLDX and the real VLM API. Both `rldx_skill` and
`rldx_arm` executed two chunks × eight actions, with one VLM request each
(6.74 s and 7.10 s). Seven current/historical observations matched persisted
results and retained native task progress. An assertion replacing the client's
simulator grasp-contact query was never triggered. The scripted planner called
`finish`, and owned simulator/VLA processes exited cleanly.

Both visual judgments were negative, consistent with the saved RGB: the gripper
had not yet picked up the sponge. This validates integration and feedback routing,
not grasp-classification accuracy or benchmark success. Native task success was
false in this deliberately short smoke.
