import io
import os
import sys
from PIL import Image

_TSR_MODEL = None
_TSR_DEVICE = None
_HY3D_PIPE = None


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


def _get_hy3d_pipeline():
    global _HY3D_PIPE
    if _HY3D_PIPE is not None:
        return _HY3D_PIPE

    import gc
    from generator import release_session

    # Free BiRefNet from RAM before loading Hunyuan3D-2mv to avoid 12.7GB Colab OOM
    release_session()
    gc.collect()

    hy_dir = os.path.join(os.path.dirname(__file__), "Hunyuan3D-2")
    if os.path.isdir(hy_dir) and hy_dir not in sys.path:
        sys.path.insert(0, hy_dir)

    try:
        import torch
        from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline
    except Exception:
        raise ValueError(
            "Hunyuan3D-2mv belum terinstall. Jalankan sel opsional Hunyuan3D-2mv di notebook Colab terlebih dahulu."
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.empty_cache()
    dtype = torch.float16 if device == "cuda" else torch.float32
    pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
        "tencent/Hunyuan3D-2mv",
        subfolder="hunyuan3d-dit-v2-mv",
        variant="fp16" if device == "cuda" else None,
        torch_dtype=dtype,
    )
    pipe.to(device)
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    _HY3D_PIPE = pipe
    return _HY3D_PIPE


def _normalize_mesh_to_glb(mesh, dims: dict, warning_msg: str) -> tuple[bytes, list[str]]:
    import trimesh

    if isinstance(mesh, trimesh.Scene):
        mesh = mesh.dump(concatenate=True)

    bounds = mesh.bounds
    size = bounds[1] - bounds[0]
    sx = float(dims["frame_width_mm"]) / max(float(size[0]), 1e-4)
    sz = float(dims["temple_length_mm"]) / max(float(size[2]), 1e-4)
    sy = sx

    mesh.apply_scale([sx, sy, sz])
    new_bounds = mesh.bounds
    cx = (new_bounds[0][0] + new_bounds[1][0]) / 2.0
    cy = (new_bounds[0][1] + new_bounds[1][1]) / 2.0
    max_z = new_bounds[1][2]
    mesh.apply_translation([-cx, -cy, -max_z])

    scene = trimesh.Scene()
    scene.add_geometry(mesh, node_name="frame", geom_name="frame")
    buf = io.BytesIO()
    scene.export(buf, file_type="glb")
    return buf.getvalue(), [warning_msg]


def generate_ai(front_rgba: Image.Image, dims: dict) -> tuple[bytes, list[str]]:
    """
    Generate 3D mesh from front_rgba using TripoSR (must be cloned in ./TripoSR).
    """
    import torch

    model, device = _get_tsr_model()
    with torch.no_grad():
        scene_codes = model([front_rgba.convert("RGB")], device=device)
        meshes = model.extract_mesh(scene_codes, has_vertex_color=True)

    return _normalize_mesh_to_glb(meshes[0], dims, "Mode AI (TripoSR): lensa tidak terpisah")


def generate_multiview_ai(
    front_rgba: Image.Image,
    side_rgba: Image.Image,
    extra_rgbas: list[Image.Image],
    dims: dict,
) -> tuple[bytes, list[str]]:
    """
    Generate 3D mesh from multiple views (front, side, plus optional extra angles)
    using Hunyuan3D-2mv on Colab T4 GPU.
    """
    import torch

    pipe = _get_hy3d_pipeline()
    views: dict[str, Image.Image] = {
        "front": front_rgba.convert("RGBA"),
        "left": side_rgba.convert("RGBA"),
    }
    if len(extra_rgbas) >= 1:
        views["right"] = extra_rgbas[0].convert("RGBA")
    if len(extra_rgbas) >= 2:
        views["back"] = extra_rgbas[1].convert("RGBA")

    with torch.no_grad():
        result = pipe(image=views, num_inference_steps=30)
        mesh = result[0] if isinstance(result, (list, tuple)) else result

    return _normalize_mesh_to_glb(
        mesh,
        dims,
        f"Mode AI Multi-View ({len(views)} sudut): lensa tidak terpisah otomatis; gunakan tombol Material Frame di Try-On jika perlu.",
    )
