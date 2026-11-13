"""Generate demo-only render meshes; requires trimesh==5.2.1 and fast-simplification==0.2.0."""

import sys
from pathlib import Path

import mujoco
import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).absolute().parents[2]))
from env import HERE, SCENE_FILE, build_model

model = build_model(HERE / SCENE_FILE, HERE)
assets = {"mujoco_version": np.array(mujoco.__version__)}
original_faces = simplified_faces = 0
for mesh_id in range(model.nmesh):
    users = np.flatnonzero((model.geom_type == mujoco.mjtGeom.mjGEOM_MESH) & (model.geom_dataid == mesh_id))
    if not len(users) or np.any(model.geom_contype[users] | model.geom_conaffinity[users]):
        continue
    vertices = model.mesh_vert[model.mesh_vertadr[mesh_id] :][: model.mesh_vertnum[mesh_id]].copy()
    faces = model.mesh_face[model.mesh_faceadr[mesh_id] :][: model.mesh_facenum[mesh_id]].copy()
    target = max(200, min(2000, len(faces) // 15))
    if len(faces) <= target:
        continue
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    low = mesh.simplify_quadric_decimation(face_count=target)
    key = model.mesh(mesh_id).name
    assets[f"{key}:vertices"] = np.asarray(low.vertices, dtype=np.float32)
    normals = np.zeros_like(low.vertices)
    triangles = low.vertices[low.faces]
    face_normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    for corner in range(3):
        np.add.at(normals, low.faces[:, corner], face_normals)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    assets[f"{key}:normals"] = normals.astype(np.float32)
    assets[f"{key}:faces"] = np.asarray(low.faces, dtype=np.int32)
    original_faces += len(faces)
    simplified_faces += len(low.faces)
np.savez_compressed(HERE / "demo" / "assets" / "visual_meshes.npz", **assets)
print(f"Visual triangles: {original_faces:,} -> {simplified_faces:,}. Collision meshes excluded.")
