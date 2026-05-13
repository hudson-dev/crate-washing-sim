"""Minimal standalone viewer for the crate-washing MuJoCo scene.

Loads ``scenes/crate_washing.xml``, resets to the ``home`` keyframe so the
two Franka Pandas appear in their canonical ready pose, then opens the
official MuJoCo passive viewer. A small stepping loop drives ``data.ctrl``
at the keyframe's actuator targets every tick so the arms actively hold
that pose under gravity (rather than slumping toward qpos=0).

Usage:
    python run.py

Controls (passive viewer):
    - Left-drag    : orbit camera
    - Right-drag   : pan camera
    - Scroll       : zoom
    - SPACE        : pause / resume physics
    - Close window : exit

Dependencies: ``mujoco>=3.1``, ``numpy`` (transitive via mujoco).
"""
from __future__ import annotations

import time
from pathlib import Path

import mujoco
import mujoco.viewer

SCENE_XML = Path(__file__).resolve().parent / "scenes" / "crate_washing.xml"
HOME_KEY = "home"


def main() -> None:
    if not SCENE_XML.exists():
        raise SystemExit(f"Scene XML not found: {SCENE_XML}")

    model = mujoco.MjModel.from_xml_path(str(SCENE_XML))
    data = mujoco.MjData(model)

    home_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, HOME_KEY)
    if home_id < 0:
        raise SystemExit(
            f"Keyframe {HOME_KEY!r} missing from scene — needed to seed the "
            f"Panda ready pose."
        )
    mujoco.mj_resetDataKeyframe(model, data, home_id)

    # Snapshot the keyframe's ctrl vector once; the stepping loop re-writes
    # it every tick so the position-controlled Panda actuators keep holding
    # the ready pose instead of letting gravity drag the arms down.
    home_ctrl = model.key_ctrl[home_id].copy()
    data.ctrl[:] = home_ctrl

    print(f"Loaded: {SCENE_XML}")
    print(
        f"  nbody={model.nbody}  njnt={model.njnt}  nu={model.nu}  "
        f"timestep={model.opt.timestep:.4f}s"
    )
    print("Opening passive viewer — close the window to exit.")

    timestep = float(model.opt.timestep)
    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            step_start = time.perf_counter()
            data.ctrl[:] = home_ctrl
            mujoco.mj_step(model, data)
            viewer.sync()
            # Wall-clock pacing so the sim runs at real-time speed.
            sleep_left = timestep - (time.perf_counter() - step_start)
            if sleep_left > 0:
                time.sleep(sleep_left)


if __name__ == "__main__":
    main()
