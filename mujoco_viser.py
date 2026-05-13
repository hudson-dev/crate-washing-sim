"""MuJoCo geom -> trimesh helpers for viser visualization.

Vendored from cap-x/third_party/robots_realtime/.../runtime/sim/_mujoco_viser.py
(only the symbols the LIBERO-YAM viser demo uses, plus their internal deps).
Keep behavior identical to the upstream copy so changes are easy to compare.
"""
from __future__ import annotations

from typing import Any

import mujoco
import numpy as np


# ---------------------------------------------------------------------------
# Geom color helpers
# ---------------------------------------------------------------------------


def _get_geom_rgba(model: Any, geom_id: int) -> np.ndarray:
    matid = model.geom_matid[geom_id]
    if matid >= 0:
        return model.mat_rgba[matid].copy()
    rgba = model.geom_rgba[geom_id].copy()
    if np.all(rgba == 0):
        rgba = np.array([0.5, 0.5, 0.5, 1.0])
    return rgba


# ---------------------------------------------------------------------------
# MuJoCo geom -> trimesh
# ---------------------------------------------------------------------------


def _create_primitive_mesh(model: Any, geom_id: int) -> Any:
    """Convert a MuJoCo primitive geom to trimesh (with texture support)."""
    import trimesh
    import trimesh.visual
    import trimesh.visual.material
    from PIL import Image

    size = model.geom_size[geom_id]
    geom_type = model.geom_type[geom_id]
    rgba = _get_geom_rgba(model, geom_id)
    rgba_uint8 = (np.clip(rgba, 0, 1) * 255).astype(np.uint8)

    if geom_type == mujoco.mjtGeom.mjGEOM_SPHERE:
        mesh = trimesh.creation.icosphere(radius=size[0], subdivisions=2)
    elif geom_type == mujoco.mjtGeom.mjGEOM_BOX:
        mesh = trimesh.creation.box(extents=2.0 * size)
    elif geom_type == mujoco.mjtGeom.mjGEOM_CAPSULE:
        mesh = trimesh.creation.capsule(radius=size[0], height=2.0 * size[1])
    elif geom_type == mujoco.mjtGeom.mjGEOM_CYLINDER:
        mesh = trimesh.creation.cylinder(radius=size[0], height=2.0 * size[1])
    elif geom_type == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
        mesh = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
        mesh.apply_scale(size)
    elif geom_type == mujoco.mjtGeom.mjGEOM_PLANE:
        plane_x = 2.0 * size[0] if size[0] > 0 else 20.0
        plane_y = 2.0 * size[1] if size[1] > 0 else 20.0
        mesh = trimesh.creation.box((plane_x, plane_y, 0.001))
    else:
        return None

    matid = model.geom_matid[geom_id]
    has_texture = False
    image: Any = None
    mat_rgba = None
    texrepeat = None
    if matid >= 0 and matid < model.nmat:
        texid = int(model.mat_texid[matid, int(mujoco.mjtTextureRole.mjTEXROLE_RGB)])
        if texid < 0:
            texid = int(model.mat_texid[matid, int(mujoco.mjtTextureRole.mjTEXROLE_RGBA)])
        if texid >= 0 and texid < model.ntex:
            has_texture = True
            mat_rgba = model.mat_rgba[matid]
            tex_w = model.tex_width[texid]
            tex_h = model.tex_height[texid]
            tex_nc = model.tex_nchannel[texid]
            tex_adr = model.tex_adr[texid]
            tex_data = model.tex_data[tex_adr:tex_adr + tex_w * tex_h * tex_nc]
            texrepeat = model.mat_texrepeat[matid]
            # No flips: the per-vertex UV computation below maps local +X to
            # U=0..1 and local +Y to V=0..1, which matches MuJoCo's own
            # renderer for primitive geoms. The originally-shipped flipud
            # turned out to flip V on top of an already-correct orientation
            # (probably copied from the mesh-geom path, where OBJ texcoords
            # need it). Symmetric textures like the groundplane checker
            # don't reveal the bug; asymmetric textures like a logo do.
            if tex_nc == 3:
                image = Image.fromarray(tex_data.reshape(tex_h, tex_w, 3).astype(np.uint8), mode="RGB")
            elif tex_nc == 4:
                image = Image.fromarray(tex_data.reshape(tex_h, tex_w, 4).astype(np.uint8), mode="RGBA")
            elif tex_nc == 1:
                image = Image.fromarray(tex_data.reshape(tex_h, tex_w).astype(np.uint8), mode="L")
            else:
                has_texture = False

    if has_texture and image is not None:
        verts = mesh.vertices
        uv = np.zeros((len(verts), 2))
        bb_min = verts.min(axis=0)
        bb_max = verts.max(axis=0)
        bb_range = bb_max - bb_min
        bb_range[bb_range == 0] = 1
        uv[:, 0] = (verts[:, 0] - bb_min[0]) / bb_range[0] * texrepeat[0]
        uv[:, 1] = (verts[:, 1] - bb_min[1]) / bb_range[1] * texrepeat[1]
        material = trimesh.visual.material.PBRMaterial(
            baseColorFactor=mat_rgba,
            baseColorTexture=image,
            metallicFactor=0.0,
            roughnessFactor=1.0,
        )
        mesh.visual = trimesh.visual.TextureVisuals(uv=uv, material=material)
    else:
        vertex_colors = np.tile(rgba_uint8, (len(mesh.vertices), 1))
        mesh.visual = trimesh.visual.ColorVisuals(mesh=mesh, vertex_colors=vertex_colors)

    return mesh


def _mujoco_mesh_to_trimesh(model: Any, geom_id: int) -> Any:
    """Convert a MuJoCo mesh geom to trimesh (with texture support)."""
    import trimesh
    import trimesh.visual
    import trimesh.visual.material
    from PIL import Image

    mesh_id = model.geom_dataid[geom_id]
    vert_start = int(model.mesh_vertadr[mesh_id])
    vert_count = int(model.mesh_vertnum[mesh_id])
    face_start = int(model.mesh_faceadr[mesh_id])
    face_count = int(model.mesh_facenum[mesh_id])

    vertices = model.mesh_vert[vert_start:vert_start + vert_count]
    faces = model.mesh_face[face_start:face_start + face_count]

    texcoord_adr = model.mesh_texcoordadr[mesh_id]
    texcoord_num = model.mesh_texcoordnum[mesh_id]

    if texcoord_num > 0:
        texcoords = model.mesh_texcoord[texcoord_adr:texcoord_adr + texcoord_num]
        face_texcoord_idx = model.mesh_facetexcoord[face_start:face_start + face_count]
        new_vertices = vertices[faces.flatten()]
        new_uvs = texcoords[face_texcoord_idx.flatten()]
        new_faces = np.arange(face_count * 3).reshape(-1, 3)
        mesh = trimesh.Trimesh(vertices=new_vertices, faces=new_faces, process=False)

        matid = model.geom_matid[geom_id]
        if matid >= 0 and matid < model.nmat:
            rgba = model.mat_rgba[matid]
            texid = int(model.mat_texid[matid, int(mujoco.mjtTextureRole.mjTEXROLE_RGB)])
            if texid < 0:
                texid = int(model.mat_texid[matid, int(mujoco.mjtTextureRole.mjTEXROLE_RGBA)])
            if texid >= 0 and texid < model.ntex:
                tex_w = model.tex_width[texid]
                tex_h = model.tex_height[texid]
                tex_nc = model.tex_nchannel[texid]
                tex_adr = model.tex_adr[texid]
                tex_data = model.tex_data[tex_adr:tex_adr + tex_w * tex_h * tex_nc]
                image = None
                if tex_nc == 1:
                    image = Image.fromarray(np.flipud(tex_data.reshape(tex_h, tex_w)).astype(np.uint8), mode="L")
                elif tex_nc == 3:
                    image = Image.fromarray(np.flipud(tex_data.reshape(tex_h, tex_w, 3)).astype(np.uint8), mode="RGB")
                elif tex_nc == 4:
                    image = Image.fromarray(np.flipud(tex_data.reshape(tex_h, tex_w, 4)).astype(np.uint8), mode="RGBA")
                if image is not None:
                    material = trimesh.visual.material.PBRMaterial(
                        baseColorFactor=rgba,
                        baseColorTexture=image,
                        metallicFactor=0.0,
                        roughnessFactor=1.0,
                    )
                    mesh.visual = trimesh.visual.TextureVisuals(uv=new_uvs, material=material)
                else:
                    rgba_255 = (rgba * 255).astype(np.uint8)
                    mesh.visual = trimesh.visual.ColorVisuals(vertex_colors=np.tile(rgba_255, (len(new_vertices), 1)))
            else:
                rgba_255 = (rgba * 255).astype(np.uint8)
                mesh.visual = trimesh.visual.ColorVisuals(vertex_colors=np.tile(rgba_255, (len(new_vertices), 1)))
        else:
            rgba = _get_geom_rgba(model, geom_id)
            rgba_255 = (np.clip(rgba, 0, 1) * 255).astype(np.uint8)
            mesh.visual = trimesh.visual.ColorVisuals(vertex_colors=np.tile(rgba_255, (len(new_vertices), 1)))
    else:
        mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
        rgba = _get_geom_rgba(model, geom_id)
        rgba_255 = (np.clip(rgba, 0, 1) * 255).astype(np.uint8)
        mesh.visual = trimesh.visual.ColorVisuals(vertex_colors=np.tile(rgba_255, (len(mesh.vertices), 1)))

    return mesh


# ---------------------------------------------------------------------------
# Viser scene helpers
# ---------------------------------------------------------------------------


def _merge_geoms(model: Any, geom_ids: list[int]) -> Any:
    """Merge multiple geoms into a single trimesh, applying local transforms."""
    import trimesh
    import viser.transforms as vtf

    meshes = []
    for geom_id in geom_ids:
        geom_type = model.geom_type[geom_id]
        if geom_type == mujoco.mjtGeom.mjGEOM_MESH:
            mesh = _mujoco_mesh_to_trimesh(model, geom_id)
        else:
            mesh = _create_primitive_mesh(model, geom_id)
        if mesh is None:
            continue
        pos = model.geom_pos[geom_id]
        quat = model.geom_quat[geom_id]
        transform = np.eye(4)
        transform[:3, :3] = vtf.SO3(quat).as_matrix()
        transform[:3, 3] = pos
        mesh.apply_transform(transform)
        meshes.append(mesh)

    if not meshes:
        import trimesh as _trimesh
        return _trimesh.Trimesh()
    if len(meshes) == 1:
        return meshes[0]
    return trimesh.util.concatenate(meshes)


def _is_fixed_body(model: Any, body_id: int) -> bool:
    """Check if a body is fixed (welded to world, not mocap)."""
    is_weld = model.body_weldid[body_id] == 0
    root_id = model.body_rootid[body_id]
    root_is_mocap = model.body_mocapid[root_id] >= 0
    return is_weld and not root_is_mocap


def _get_body_name(model: Any, body_id: int) -> str:
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id)
    return name if name else f"body_{body_id}"
