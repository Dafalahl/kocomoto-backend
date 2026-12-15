import io
import os
import sys
import numpy as np
from PIL import Image


_TSR_MODEL = None
_TSR_DEVICE = None


def _get_tsr_model():
    global _TSR_MODEL, _TSR_DEVICE
    if _TSR_MODEL is not None:
        return _TSR_MODEL, _TSR_DEVICE

    triposr_dir = os.path.join(os.path.dirname(__file__), "TripoSR")
    if not os.path.isdir(triposr_dir):
        raise ValueError(
            "TripoSR belum terinstall. Jalankan sel opsional TripoSR di notebook Colab terlebih dahulu."
        )

    if triposr_dir not in sys.path:
        sys.path.insert(0, triposr_dir)

    import torch
    from tsr.system import TSR

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = TSR.from_pretrained(
        "stabilityai/TripoSR",
        config_name="config.yaml",
        weight_name="model.ckpt",
    )
    model.renderer.set_chunk_size(8192)
    model.to(device)
    _TSR_MODEL = model
    _TSR_DEVICE = device
    return _TSR_MODEL, _TSR_DEVICE


def generate_ai(front_rgba: Image.Image, dims: dict) -> tuple[bytes, list[str]]:
    """
    Generate 3D mesh from front_rgba using TripoSR (must be cloned in ./TripoSR).
    Scales output to frame_width_mm (X) and temple_length_mm (Z).
    """
    import torch
    import trimesh

    model, device = _get_tsr_model()

    with torch.no_grad():
        scene_codes = model([front_rgba.convert("RGB")], device=device)
        meshes = model.extract_mesh(scene_codes, has_vertex_color=True)

    mesh = meshes[0]
    bounds = mesh.bounds
    size = bounds[1] - bounds[0]
    sx = float(dims["frame_width_mm"]) / max(float(size[0]), 1e-4)
    sz = float(dims["temple_length_mm"]) / max(float(size[2]), 1e-4)
    sy = sx

    mesh.apply_scale([sx, sy, sz])
    # Center X/Y, place front face at Z = 0
    new_bounds = mesh.bounds
    cx = (new_bounds[0][0] + new_bounds[1][0]) / 2.0
    cy = (new_bounds[0][1] + new_bounds[1][1]) / 2.0
    max_z = new_bounds[1][2]
    mesh.apply_translation([-cx, -cy, -max_z])

    scene = trimesh.Scene()
    scene.add_geometry(mesh, node_name="frame", geom_name="frame")
    buf = io.BytesIO()
    scene.export(buf, file_type="glb")
    return buf.getvalue(), ["Mode AI: lensa tidak terpisah"]
