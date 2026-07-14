---
name: atomic-perception-locate-object-3d
description: Use when configuring, running, debugging, or extending the RealSense D435i RGB-D object localization project in this repository, including config.yaml, RealSense serial selection, OpenRouter VLM detection, Grounding DINO plus SAM segmentation, depth-to-3D projection, sample bottle position and orientation, debug images, and JSON result interpretation.
---

# Atomic Perception Locate Object 3D

## Overview

Use this skill to operate the `atomic_skills/object_locator` project that estimates an object's 3D position relative to a RealSense D435i color optical frame. The project combines RGB detection, depth sampling, and camera intrinsics; it supports local color detection, OpenRouter VLM bounding boxes, and Grounding DINO plus SAM for sample bottles and other open-vocabulary targets.

If this skill is stored inside the repository at `skills/atomic-perception-locate-object-3d`, the project root is normally two directories above the skill directory. If the repository has been moved, locate the root by finding `pyproject.toml`, `config.yaml`, and `src/object_locator/`.

## Core Workflow

1. Inspect `config.yaml` before running or changing behavior.
2. Use `object-locator --config config.yaml` for human-readable output.
3. Use `object-locator --config config.yaml --json` for machine-readable output.
4. Use `output.result_json: "runs/results/{run_id}.json"` and `output.history_dir` for non-overwriting saved results; avoid redirecting repeated runs to `runs/latest_result.json`.
5. Inspect `runs/latest_panel.jpg`, `runs/latest_rgb.jpg`, `runs/latest_depth.jpg`, and `runs/latest_vlm_response.json` when localization looks wrong.
6. Run lightweight validation after code changes: `PYTHONPATH=src python3 -m unittest discover` and `python3 -m compileall src tests setup.py`.

Do not store API keys, `.env`, downloaded model weights, `.venv`, or `runs/` artifacts in the skill. Use `.env.example` and project installation docs for environment setup.

## Task Guide

For configuration questions, read `references/config-schema.md`.

For incorrect detections, sparse depth, SAM mask problems, OpenRouter errors, or RealSense setup problems, read `references/debugging.md`.

For JSON fields, coordinate frame definitions, and result interpretation, read `references/output-format.md`.

For a portable run helper, inspect or execute `scripts/run_once.sh`. It runs from the repository root inferred from the skill location and can optionally write JSON to a file.

## Resetting the RealSense Camera

Camera reset is opt-in. Normal `object-locator` runs open and close the RealSense pipeline, but they do not hardware-reset the camera. Use a hardware reset only when the camera is stuck, another process was killed while holding it, or frame capture repeatedly times out.

For a one-time reset before opening the streams, run:

```bash
object-locator --config config.yaml --reset-realsense
```

Add `--json` when machine-readable output is required:

```bash
object-locator --config config.yaml --json --reset-realsense
```

To enable reset for every run using a particular config, set:

```yaml
realsense:
  reset_on_start: true
  reset_wait_s: 5.0
```

`reset_on_start` calls the RealSense device's `hardware_reset()` before starting the RGB/depth streams. The device temporarily disappears from USB, and `reset_wait_s` controls how long the locator waits for it to reconnect. Prefer the one-time `--reset-realsense` flag for recovery instead of leaving `reset_on_start: true` in normal task configs. Close `realsense-viewer` and other camera consumers before retrying. If more than one RealSense is connected, verify `realsense.serial_number` so the intended device is reset.

Frame capture retries do not reset the camera. `capture_retries` only retries waiting for frames, so a stuck USB or firmware state still requires `--reset-realsense` or `reset_on_start: true`.

## Project-Specific Rules

- Treat `position.x_m`, `position.y_m`, and `position.z_m` as meters in the RealSense color optical frame: x right, y down, z forward from the camera.
- Treat `position_base.x_m`, `position_base.y_m`, and `position_base.z_m` as meters in the robot base frame only when `position_base.available` is true.
- Use `calibration/extrinsics.yaml` for static extrinsics. Head cameras use `base_T_camera`; wrist cameras use `base_T_flange * flange_T_camera`.
- Treat `detection.bbox` as pixel coordinates in the aligned color image.
- For sample bottles, treat `head_px` as the black cap/head center and `tail_px` as the opposite transparent body end. The direction is `tail_px -> head_px`.
- Use `depth.position_anchor: "tail"` when the requested position is the transparent tube/body end. Warn that RealSense depth can be missing on transparent material.
- Prefer `depth.position_anchor: "head"` or `"auto"` when reliability matters more than locating the transparent end, because the black cap usually has more reliable depth than the transparent body.
- Use `detector.mode: "grounded_sam"` for multiple sample bottles or open-vocabulary local segmentation.
- Use `detector.mode: "color"` or `"auto"` for simple colored blocks, especially red/green/blue cubes.
- Use `detector.mode: "vlm"` when local detectors cannot describe the target well, keep `openrouter.use_json_schema: true` unless the provider rejects structured output, and set `detector.refine_vlm_with_sam: true`. Repository VLM configs must use the VLM bounding box as the SAM prompt and refine the detected mask before downstream geometry uses it.
- For test tubes and sample bottles detected in VLM mode, `head_px` and `tail_px` must be the endpoints recomputed from the SAM-refined mask, not the original VLM endpoint estimates. The refinement replaces the VLM endpoints using the mask principal axis plus `grounded_sam.cap_endpoint_rule`; verify that both refined endpoints are non-null before using orientation or `tail_to_head_*` grasp points.

## Migration

To make this skill available on another computer after copying the repository, copy the skill folder into Codex's skill directory:

```bash
mkdir -p "${CODEX_HOME:-$HOME/.codex}/skills"
cp -a skills/atomic-perception-locate-object-3d "${CODEX_HOME:-$HOME/.codex}/skills/"
```

Then start a new Codex session so the skill metadata is discovered.
