# crate_washing_sim

Standalone MuJoCo simulation of the LIBERO-YAM `crate_washing` scene: a
clean white industrial room with a Bosch-style crate washing machine, a
stack of 11 lay-flat plastic crate boxes, and a two-arm Franka Panda
workstation in the canonical "ready" pose. Lifted from the LIBERO-YAM
benchmark with just enough scaffolding to load and step the scene
without the BDDL / `scene_compose` machinery that the parent repo uses.

## Layout

```
crate_washing_sim/
├── README.md                         this file
├── requirements.txt                  pip dependencies (viser block optional)
├── run.py                            minimal MuJoCo passive viewer (default)
├── view_viser.py                     optional browser viewer + yaw GUI
├── mujoco_viser.py                   MuJoCo geom -> trimesh helpers
├── scenes/
│   └── crate_washing.xml             MuJoCo scene XML
└── sim_models/
    ├── i2rt_yam/assets/              empty anchor for the relative meshdir
    ├── crate_washing/                crate machine + crate box meshes
    └── franka_emika_panda/           Panda meshes (mujoco_menagerie)
```

The XML's `<compiler meshdir="../sim_models/i2rt_yam/assets" .../>` makes
every relative mesh path inside the XML resolve naturally against
`sim_models/`. No Python-side path rewriting is needed.

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The required block (`mujoco`, `numpy`) is enough for `run.py`. The viser
block (`viser`, `trimesh`, `Pillow`) is only consumed by `view_viser.py`
— skip it if you don't need the browser viewer.

## Default viewer: `run.py`

```bash
python run.py
```

What it does:

1. Loads `scenes/crate_washing.xml` with `mujoco.MjModel.from_xml_path`.
2. Resets to the `home` keyframe so the two Pandas appear in the
   canonical ready pose (forearm folded forward, wrist bent so the
   grippers point down toward the crate stack).
3. Opens the official MuJoCo passive viewer
   (`mujoco.viewer.launch_passive`).
4. Runs a stepping loop at the scene's native `0.5 ms` timestep,
   re-writing the keyframe `ctrl` vector every tick so the
   position-controlled actuators actively hold the ready pose under
   gravity.

Controls:

- Left-drag: orbit camera
- Right-drag: pan
- Scroll: zoom
- Space: pause / resume physics
- Close window: exit

## Optional browser viewer: `view_viser.py`

A direct port of the `scripts/view_crate_washing.py` viewer from the
parent LIBERO-YAM repo, simplified to load the XML directly (no BDDL,
no scene composition). It serves the scene as a static viser scene with
a small GUI that re-samples a small yaw perturbation per crate (so each
of the 11 crates in the stack gets a slightly different orientation,
making the pile look hand-stacked rather than machine-aligned).

```bash
# On the headless host where the scene runs:
python view_viser.py --port 8080
# Or fix a seed for reproducibility:
python view_viser.py --port 8080 --seed 12345
```

```bash
# On your laptop:
ssh -L 8080:localhost:8080 <remote-host>
open http://localhost:8080
```

The GUI exposes:

- **Seed** — RNG seed for the per-crate yaw draw.
- **Yaw range (deg)** — half-width of the uniform yaw window.
- **Re-randomize** — samples a fresh seed.

Note: this viewer does not step physics; it pushes a single static snapshot
of the scene into viser. If you need actively-held arms with stepped
physics, use `run.py`.

## Scene contents

- **Room** — 27 ft x 22.5 ft x 9 ft (8.23 x 6.86 x 2.74 m) white interior
  with floor, ceiling, four walls (visual-only, no collision).
- **Wall signage** — one Bosch logo plane per wall, flush with each
  wall's interior face.
- **Crate washing machine** — single-mesh visual prop at the world
  origin (~2.31 x 1.01 x 1.60 m).
- **Crate stack** — 11 thin (~0.075 m) plastic crate boxes lying flat,
  stacked next to the machine.
- **Robot platform** — 0.525 x 0.775 x 0.76 m pedestal at `(1.87, 0, 0.38)`.
- **Left + right Panda arms** — full kinematic chains (`left_panda_*`,
  `right_panda_*`), each with 7 position-controlled joint actuators and
  a tendon-coupled gripper actuator.
- **`home` keyframe** — Franka "ready" pose per arm:
  `qpos = (0, 0, 0, -π/2, 0, π/2, -π/4, 0.04, 0.04)`, ctrl driving the
  same target with the gripper open at ~0.04 m.
- **Top camera** — at `(0, 0, 2.4)` looking straight down (FOV 58°).

## Attribution

- The two Panda arms and all associated meshes are vendored from
  `mujoco_menagerie/franka_emika_panda`. See
  `sim_models/franka_emika_panda/LICENSE`.
- The crate machine and crate box meshes (`sim_models/crate_washing/`)
  come from the LIBERO-YAM benchmark. `crate_machine_flat.obj` is a
  flattened version of the original `crate_machine.obj`: MuJoCo's OBJ
  loader treats each `o <name>` directive as a hard mesh boundary and
  only ingests the first object, so the multi-object source had to be
  stripped of all but the first `o` directive.
- The Bosch logo texture is used as a wall decal.
