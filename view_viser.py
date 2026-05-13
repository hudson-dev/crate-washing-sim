"""Stream the crate-washing scene to a browser via viser.

Loads ``scenes/crate_washing.xml`` directly with raw MuJoCo (no BDDL,
no scene composition — the standalone bakes the necessary ``meshdir``
rewrite into the XML on disk). Mirrors the layout of
``scripts/view_crate_washing.py`` from the parent LIBERO-YAM repo, including
the crate-yaw randomization GUI: a uniform yaw is sampled per crate and
composed against the crate's authored lay-flat quat.

Usage (remote host):
    python view_viser.py
    python view_viser.py --port 8080

Client (laptop):
    ssh -L 8080:localhost:8080 <remote-host>
    open http://localhost:8080
"""
from __future__ import annotations

import argparse
import os
import socket
import time
from pathlib import Path

# viser handles rendering on the browser side; this process never touches GL,
# so disabling MuJoCo's GL backend avoids the EGL/OSMesa import dance on
# headless boxes. Must be set before ``import mujoco``.
os.environ.setdefault("MUJOCO_GL", "disable")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import viser  # noqa: E402
import viser.transforms as vtf  # noqa: E402

from mujoco_viser import (  # noqa: E402
    _get_body_name,
    _is_fixed_body,
    _merge_geoms,
)


SCENE_XML = Path(__file__).resolve().parent / "scenes" / "crate_washing.xml"
VISIBLE_GROUPS = (1, 2)  # keep visual geoms, drop collision
CRATE_BODY_NAMES = tuple(f"crate_box_{i}" for i in range(1, 12))  # 11 crates
DEFAULT_YAW_RANGE_DEG = 5.0


def randomize_crate_yaws(
    model,
    data,
    body_ids: list[int],
    base_quats: list[np.ndarray],
    handles: dict[int, object],
    seed: int,
    yaw_range_deg: float = DEFAULT_YAW_RANGE_DEG,
) -> list[float]:
    """Sample a uniform yaw in [-yaw_range_deg, +yaw_range_deg] for each crate.

    The yaw is applied in the world frame *after* each crate's original
    lay-flat rotation (``q_new = q_yaw @ q_base``). Writes the result into
    ``model.body_quat``, runs ``mj_forward`` so ``data.xquat`` reflects the
    new poses, then pushes the new wxyz into each viser mesh handle in
    ``handles``. Returns the list of sampled angles (degrees) for logging.
    """
    rng = np.random.default_rng(seed)
    angles_deg = rng.uniform(-yaw_range_deg, yaw_range_deg, size=len(body_ids))
    for body_id, base_quat, theta_deg in zip(body_ids, base_quats, angles_deg):
        q_yaw = vtf.SO3.from_z_radians(float(np.deg2rad(theta_deg)))
        q_new = (q_yaw @ vtf.SO3(np.asarray(base_quat, dtype=np.float64))).wxyz
        model.body_quat[body_id] = q_new
    mujoco.mj_forward(model, data)
    for body_id in body_ids:
        handle = handles.get(body_id)
        if handle is not None:
            handle.position = tuple(data.xpos[body_id])
            handle.wxyz = tuple(data.xquat[body_id])
    return [float(a) for a in angles_deg]


def build_scene(
    server: viser.ViserServer,
    model,
    data,
    fixed_body_ids_to_track: set[int] | None = None,
) -> tuple[dict[int, object], dict[int, object]]:
    """Push every visible geom into the viser scene.

    Ground planes (planes whose normal points roughly +Z) become viser
    grids, fixed bodies become a single merged mesh under ``/fixed/<name>``,
    and movable bodies get a per-body handle returned so the caller can
    update poses each frame. Non-ground planes (e.g. wall-mounted decals)
    fall through the regular mesh path so their textures render properly.

    Returns ``(mesh_handles, fixed_handles)``. ``mesh_handles`` holds
    movable bodies (driven by joints). ``fixed_handles`` holds the per-body
    mesh handle for any welded body whose id is in
    ``fixed_body_ids_to_track`` — callers use this to relocate
    visually-static bodies live (e.g. re-randomizing crate yaws without
    rebuilding the scene).

    Caller must run ``mj_forward`` before this so ``data.xpos`` /
    ``data.xquat`` hold world poses for fixed bodies.
    """
    tracked: set[int] = set(fixed_body_ids_to_track or ())
    body_visual: dict[int, list[int]] = {}
    for gid in range(model.ngeom):
        if int(model.geom_group[gid]) in VISIBLE_GROUPS:
            body_visual.setdefault(int(model.geom_bodyid[gid]), []).append(gid)

    mesh_handles: dict[int, object] = {}
    fixed_handles: dict[int, object] = {}
    server.scene.add_frame("/fixed", show_axes=False)

    for body_id, geom_ids in body_visual.items():
        body_name = _get_body_name(model, body_id)

        if _is_fixed_body(model, body_id):
            # Split planes by orientation: only ground-facing planes (normal
            # ~ +Z) become viser grids. Wall/ceiling decal planes are added
            # as their own per-geom textured meshes (separate from the
            # body's merged geometry) so their textures don't get dropped
            # when trimesh concatenates them with non-textured walls.
            ground_plane_ids: list[int] = []
            decal_plane_ids: list[int] = []
            for g in geom_ids:
                if model.geom_type[g] != mujoco.mjtGeom.mjGEOM_PLANE:
                    continue
                normal = vtf.SO3(model.geom_quat[g]).as_matrix() @ np.array([0.0, 0.0, 1.0])
                if normal[2] > 0.9:
                    ground_plane_ids.append(g)
                else:
                    decal_plane_ids.append(g)
            nonplane_ids = [g for g in geom_ids if model.geom_type[g] != mujoco.mjtGeom.mjGEOM_PLANE]
            for gid in ground_plane_ids:
                gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or f"geom_{gid}"
                server.scene.add_grid(
                    f"/fixed/{body_name}/{gname}",
                    width=20.0,
                    height=20.0,
                    position=model.geom_pos[gid],
                    wxyz=model.geom_quat[gid],
                )
            for gid in decal_plane_ids:
                gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or f"geom_{gid}"
                decal = _merge_geoms(model, [gid])
                server.scene.add_mesh_trimesh(
                    f"/fixed/{body_name}/{gname}",
                    decal,
                    position=tuple(data.xpos[body_id]),
                    wxyz=tuple(data.xquat[body_id]),
                )
            if nonplane_ids:
                merged = _merge_geoms(model, nonplane_ids)
                fixed_handle = server.scene.add_mesh_trimesh(
                    f"/fixed/{body_name}",
                    merged,
                    position=tuple(data.xpos[body_id]),
                    wxyz=tuple(data.xquat[body_id]),
                )
                if body_id in tracked:
                    fixed_handles[body_id] = fixed_handle
        else:
            merged = _merge_geoms(model, geom_ids)
            handle = server.scene.add_mesh_trimesh(f"/bodies/{body_name}", merged)
            mesh_handles[body_id] = handle

    return mesh_handles, fixed_handles


def main():
    ap = argparse.ArgumentParser(description="Viser-streamed crate-washing scene viewer")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument(
        "--seed",
        type=int,
        default=None,
        help=(
            "Seed for the per-crate yaw randomization. Omit to sample a fresh "
            "seed each run (the chosen seed is printed and shown in the GUI)."
        ),
    )
    args = ap.parse_args()

    if args.seed is None:
        current_seed = int(np.random.SeedSequence().entropy & 0xFFFFFFFF)
    else:
        current_seed = int(args.seed)
    print(f"Initial crate-yaw seed: {current_seed}")

    if not SCENE_XML.exists():
        raise SystemExit(f"Scene XML not found: {SCENE_XML}")
    print(f"Loading scene XML: {SCENE_XML}")

    model = mujoco.MjModel.from_xml_path(str(SCENE_XML))
    data = mujoco.MjData(model)

    # Resolve crate body ids once and snapshot each body's authored quat so
    # the yaw randomization always composes against the original lay-flat
    # orientation rather than chasing whatever the previous draw landed on.
    crate_body_ids: list[int] = []
    base_quats: list[np.ndarray] = []
    for name in CRATE_BODY_NAMES:
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        if body_id < 0:
            raise SystemExit(f"Expected body '{name}' not found in scene")
        crate_body_ids.append(int(body_id))
        base_quats.append(model.body_quat[body_id].copy())

    # Reset to the scene's "home" keyframe if one is shipped. crate_washing
    # ships a Franka ready-pose keyframe so the two Pandas appear folded
    # forward instead of as vertical poles at qpos=0.
    home_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
    if home_id >= 0:
        mujoco.mj_resetDataKeyframe(model, data, home_id)

    # Apply the initial yaw randomization to ``model.body_quat`` *before*
    # ``build_scene`` reads ``data.xquat``, so the very first mesh upload to
    # viser already carries the randomized poses. The helper runs
    # ``mj_forward`` internally, so we don't need a separate one here.
    # Pass an empty handles dict — there are no viser handles yet to update.
    randomize_crate_yaws(
        model, data, crate_body_ids, base_quats, handles={},
        seed=current_seed, yaw_range_deg=DEFAULT_YAW_RANGE_DEG,
    )
    print(f"  model: nbody={model.nbody} ngeom={model.ngeom} nmesh={model.nmesh}")

    # Bail early if the requested port is taken — viser silently auto-bumps
    # to the next free port, which leads to confusing port-forward debugging.
    probe_host = "127.0.0.1" if args.host in ("0.0.0.0", "") else args.host
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as _s:
            _s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            _s.bind((probe_host, args.port))
    except OSError as e:
        raise SystemExit(
            f"Port {args.port} is in use ({e}). Pass --port <N> to pick a "
            f"different port, or free {args.port}: lsof -i :{args.port}  /  kill <pid>."
        )

    print("Starting viser ...")
    server = viser.ViserServer(host=args.host, port=args.port)
    print(f"  (forward port {args.port} to your laptop and open http://localhost:{args.port})")

    print("Building scene ...")
    mesh_handles, crate_handles = build_scene(
        server, model, data, fixed_body_ids_to_track=set(crate_body_ids),
    )
    print(f"  {len(mesh_handles)} movable bodies, {len(crate_handles)} tracked crates")

    # build_scene adds movable (non-welded) bodies at the world origin and
    # returns handles so the caller can place them. The Panda arms have
    # joints, so every link past link0 (the welded base) comes back as a
    # movable body — without this loop they all render at (0, 0, 0), bundled
    # inside the crate machine.
    for body_id, handle in mesh_handles.items():
        handle.position = tuple(data.xpos[body_id])
        handle.wxyz = tuple(data.xquat[body_id])

    target = (0.0, 0.0, 0.9)
    cam_pos = (4.0, 2.0, 1.6)
    print(f"  camera target {target}, pos {cam_pos}")

    @server.on_client_connect
    def _set_camera(client):
        client.camera.position = cam_pos
        client.camera.look_at = target
        client.camera.up_direction = (0.0, 0.0, 1.0)

    with server.gui.add_folder("Crate randomization"):
        gui_seed = server.gui.add_number(
            "Seed", initial_value=int(current_seed), step=1,
        )
        gui_yaw_range = server.gui.add_number(
            "Yaw range (deg)",
            initial_value=DEFAULT_YAW_RANGE_DEG,
            min=0.0,
            max=90.0,
            step=1.0,
        )
        btn_rerandomize = server.gui.add_button("Re-randomize")

    def _apply():
        angles = randomize_crate_yaws(
            model, data, crate_body_ids, base_quats, crate_handles,
            seed=int(gui_seed.value),
            yaw_range_deg=float(gui_yaw_range.value),
        )
        print(
            f"  yaw seed={int(gui_seed.value)} range=±{float(gui_yaw_range.value):.1f}° "
            f"angles=[{', '.join(f'{a:+.1f}' for a in angles)}]"
        )

    @btn_rerandomize.on_click
    def _(_):
        gui_seed.value = int(np.random.SeedSequence().entropy & 0xFFFFFFFF)

    @gui_seed.on_update
    def _(_):
        _apply()

    @gui_yaw_range.on_update
    def _(_):
        _apply()

    print("Idle — scene is static. Ctrl+C to quit.")
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("\nShutting down.")


if __name__ == "__main__":
    main()
