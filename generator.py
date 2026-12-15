import cv2
import numpy as np
from PIL import Image

_SESSION = None


def get_session():
    global _SESSION
    if _SESSION is None:
        from rembg import new_session

        _SESSION = new_session("isnet-general-use")
    return _SESSION


def resize_max(img: Image.Image, max_side: int = 1600) -> Image.Image:
    w, h = img.size
    longest = max(w, h)
    if longest <= max_side:
        return img
    scale = max_side / longest
    return img.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)


def remove_bg(img: Image.Image) -> Image.Image:
    """Return RGBA. Skip rembg if image already has meaningful transparency (>5% pixels alpha < 10)."""
    img = resize_max(img)
    if img.mode == "RGBA":
        alpha = np.array(img)[:, :, 3]
        transparent_ratio = np.mean(alpha < 10)
        if transparent_ratio > 0.05:
            return img

    from rembg import remove

    return remove(img.convert("RGB"), session=get_session()).convert("RGBA")


def get_mask(rgba: Image.Image) -> np.ndarray:
    """Alpha > 127 -> uint8 0/255, followed by morphology close (5x5) and open (3x3)."""
    alpha = np.array(rgba.convert("RGBA"))[:, :, 3]
    mask = np.where(alpha > 127, 255, 0).astype(np.uint8)
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open)
    return mask


def crop_to_mask(
    rgba: Image.Image, mask: np.ndarray, pad: int = 4
) -> tuple[Image.Image, np.ndarray]:
    """Crop image and mask to the bounding box of the mask (+padding)."""
    ys, xs = np.where(mask > 0)
    if len(xs) == 0 or len(ys) == 0:
        return rgba, mask
    h, w = mask.shape
    x0 = max(0, int(xs.min()) - pad)
    y0 = max(0, int(ys.min()) - pad)
    x1 = min(w, int(xs.max()) + 1 + pad)
    y1 = min(h, int(ys.max()) + 1 + pad)
    return rgba.crop((x0, y0, x1, y1)), mask[y0:y1, x0:x1]


FRAME_THICKNESS_MM = 4.0
LENS_THICKNESS_MM = 1.5
TEMPLE_THICKNESS_MM = 3.0


def _contour_to_mm(cnt: np.ndarray, cx: float, cy: float, scale: float) -> list[tuple[float, float]]:
    approx = cv2.approxPolyDP(cnt, 1.0, True)
    pts = approx.reshape(-1, 2)
    return [((float(x) - cx) * scale, -(float(y) - cy) * scale) for x, y in pts]


def build_front(mask_front: np.ndarray, dims: dict, warnings: list[str]) -> dict:
    import trimesh
    from shapely.geometry import Point, Polygon
    from shapely.ops import unary_union
    from shapely import affinity

    contours, hierarchy = cv2.findContours(mask_front, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if not contours or hierarchy is None:
        raise ValueError("Tidak dapat menemukan bentuk kacamata pada foto depan.")

    hier = hierarchy[0]
    outer_idx = max(
        (i for i in range(len(contours)) if hier[i][3] == -1),
        key=lambda i: cv2.contourArea(contours[i]),
        default=None,
    )
    if outer_idx is None:
        raise ValueError("Kontur luar kacamata tidak ditemukan.")

    outer_cnt = contours[outer_idx]
    outer_area = cv2.contourArea(outer_cnt)
    x_px, y_px, w_px, h_px = cv2.boundingRect(outer_cnt)
    if w_px <= 0:
        raise ValueError("Lebar frame pada foto depan tidak valid.")

    scale = float(dims["frame_width_mm"]) / float(w_px)
    cx = x_px + w_px / 2.0
    cy = y_px + h_px / 2.0

    outer_pts = _contour_to_mm(outer_cnt, cx, cy, scale)
    outer_poly = Polygon(outer_pts).buffer(0)

    # Find inner holes belonging to outer_idx
    hole_indices = [
        i
        for i in range(len(contours))
        if hier[i][3] == outer_idx and cv2.contourArea(contours[i]) > 0.03 * outer_area
    ]
    hole_indices.sort(key=lambda i: cv2.contourArea(contours[i]), reverse=True)
    hole_indices = hole_indices[:2]

    lens_polys: list[Polygon] = []
    if len(hole_indices) == 2:
        for i in hole_indices:
            pts = _contour_to_mm(contours[i], cx, cy, scale)
            p = Polygon(pts).buffer(0)
            if not p.is_empty and p.area > 0:
                lens_polys.append(p)
        lens_polys.sort(key=lambda p: p.centroid.x)

    if len(lens_polys) < 2:
        warnings.append("Lubang lensa tidak terdeteksi, memakai bentuk elips dari ukuran.")
        lw = float(dims["lens_width_mm"])
        lh = float(dims["lens_height_mm"])
        bw = float(dims["bridge_width_mm"])
        cx_l = -(bw / 2.0 + lw / 2.0)
        cx_r = bw / 2.0 + lw / 2.0
        lens_polys = [
            affinity.scale(Point(cx_l, 0).buffer(1), lw / 2.0, lh / 2.0),
            affinity.scale(Point(cx_r, 0).buffer(1), lw / 2.0, lh / 2.0),
        ]
    else:
        for lp in lens_polys:
            minx, _, maxx, _ = lp.bounds
            detected_lw = maxx - minx
            if abs(detected_lw - float(dims["lens_width_mm"])) / float(dims["lens_width_mm"]) > 0.15:
                warnings.append("Lebar lensa terdeteksi berbeda >15% dari input ukuran.")
                break

    frame_poly = outer_poly.difference(unary_union(lens_polys)).buffer(0)
    if frame_poly.is_empty:
        frame_poly = outer_poly

    # Shift Y origin to average lens center Y
    avg_lens_y = float(np.mean([p.centroid.y for p in lens_polys]))
    frame_poly = affinity.translate(frame_poly, yoff=-avg_lens_y)
    lens_polys = [affinity.translate(p, yoff=-avg_lens_y) for p in lens_polys]

    # Handle MultiPolygon by taking largest or unioning meshes
    def _extrude(poly, height: float):
        if poly.geom_type == "MultiPolygon":
            meshes = [trimesh.creation.extrude_polygon(g, height) for g in poly.geoms if g.area > 1.0]
            return trimesh.util.concatenate(meshes)
        return trimesh.creation.extrude_polygon(poly, height)

    frame_mesh = _extrude(frame_poly, FRAME_THICKNESS_MM)
    frame_mesh.apply_translation([0, 0, -FRAME_THICKNESS_MM])

    lens_left = _extrude(lens_polys[0], LENS_THICKNESS_MM)
    lens_left.apply_translation([0, 0, -FRAME_THICKNESS_MM / 2.0 - LENS_THICKNESS_MM / 2.0])

    lens_right = _extrude(lens_polys[1], LENS_THICKNESS_MM)
    lens_right.apply_translation([0, 0, -FRAME_THICKNESS_MM / 2.0 - LENS_THICKNESS_MM / 2.0])

    top_y = float(frame_poly.bounds[3])

    return {
        "frame": frame_mesh,
        "lens_left": lens_left,
        "lens_right": lens_right,
        "meta": {
            "scale": scale,
            "top_y": top_y,
            "bbox_px": (x_px, y_px, w_px, h_px),
        },
    }


def build_temples(
    mask_side: np.ndarray, dims: dict, front_meta: dict, warnings: list[str]
) -> tuple[dict, bool]:
    import trimesh
    from shapely.geometry import Polygon

    contours, _ = cv2.findContours(mask_side, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        raise ValueError("Tidak dapat menemukan bentuk gagang pada foto samping.")

    cnt = max(contours, key=cv2.contourArea)
    approx = cv2.approxPolyDP(cnt, 1.0, True)
    x_px, y_px, w_px, h_px = cv2.boundingRect(cnt)
    if w_px <= 0:
        raise ValueError("Lebar gagang pada foto samping tidak valid.")

    if float(h_px) / float(w_px) > 0.6:
        warnings.append("Foto samping mungkin bukan tampak samping.")

    # Determine which end is the front (hinge) by comparing max height in left 15% vs right 15%
    slice_w = max(1, int(w_px * 0.15))
    left_slice = mask_side[y_px : y_px + h_px, x_px : x_px + slice_w]
    right_slice = mask_side[y_px : y_px + h_px, x_px + w_px - slice_w : x_px + w_px]

    left_h = int(np.sum(np.any(left_slice > 0, axis=1)))
    right_h = int(np.sum(np.any(right_slice > 0, axis=1)))
    flipped = right_h > left_h

    pts_px = approx.reshape(-1, 2).astype(float)
    if flipped:
        pts_px[:, 0] = (x_px + w_px) - (pts_px[:, 0] - x_px)

    scale = float(dims["temple_length_mm"]) / float(w_px)
    x_front = float(x_px)
    y_top_px = float(y_px)
    top_y = float(front_meta["top_y"])

    pts_mm = [
        ((float(px) - x_front) * scale, -(float(py) - y_top_px) * scale + top_y)
        for px, py in pts_px
    ]
    poly = Polygon(pts_mm).buffer(0)
    if poly.geom_type == "MultiPolygon":
        poly = max(poly.geoms, key=lambda g: g.area)

    mesh = trimesh.creation.extrude_polygon(poly, TEMPLE_THICKNESS_MM)
    rot = trimesh.transformations.rotation_matrix(np.pi / 2.0, [0, 1, 0])
    mesh.apply_transform(rot)

    fw = float(dims["frame_width_mm"])
    temple_right = mesh.copy()
    temple_right.apply_translation([fw / 2.0 - TEMPLE_THICKNESS_MM, 0, -FRAME_THICKNESS_MM * 0.5])

    temple_left = mesh.copy()
    temple_left.apply_translation([-fw / 2.0, 0, -FRAME_THICKNESS_MM * 0.5])

    return {"temple_left": temple_left, "temple_right": temple_right}, flipped


def planar_uv(mesh, axis_u: int, axis_v: int, flip_v: bool = True) -> np.ndarray:
    verts = mesh.vertices
    u = verts[:, axis_u]
    v = verts[:, axis_v]
    u_min, u_max = u.min(), u.max()
    v_min, v_max = v.min(), v.max()
    u_norm = (u - u_min) / max(u_max - u_min, 1e-6)
    v_norm = (v - v_min) / max(v_max - v_min, 1e-6)
    if flip_v:
        v_norm = 1.0 - v_norm
    return np.column_stack([u_norm, v_norm])


def _fill_bg_with_dominant(rgba: Image.Image, mask: np.ndarray) -> Image.Image:
    arr = np.array(rgba.convert("RGBA"))
    fg = arr[mask > 0][:, :3]
    if len(fg) > 0:
        dom = np.median(fg, axis=0).astype(np.uint8)
    else:
        dom = np.array([30, 30, 30], dtype=np.uint8)
    rgb = arr[:, :, :3].copy()
    rgb[mask == 0] = dom
    return Image.fromarray(rgb, mode="RGB")


def apply_texture(mesh, image_rgb: Image.Image, axis_u: int, axis_v: int):
    import trimesh

    uv = planar_uv(mesh, axis_u, axis_v)
    mat = trimesh.visual.material.PBRMaterial(
        baseColorTexture=image_rgb, metallicFactor=0.1, roughnessFactor=0.5
    )
    mesh.visual = trimesh.visual.TextureVisuals(uv=uv, material=mat)


def apply_lens_material(mesh):
    import trimesh

    uv = planar_uv(mesh, 0, 1)
    mat = trimesh.visual.material.PBRMaterial(
        baseColorFactor=[220, 230, 255, 50],
        alphaMode="BLEND",
        metallicFactor=0.0,
        roughnessFactor=0.05,
    )
    mesh.visual = trimesh.visual.TextureVisuals(uv=uv, material=mat)


def generate_glb(
    front_img: Image.Image,
    side_img: Image.Image,
    dims: dict,
    mode: str = "extrusion",
) -> tuple[bytes, list[str]]:
    import trimesh

    if mode == "ai":
        from ai_mode import generate_ai

        front_rgba = remove_bg(front_img)
        return generate_ai(front_rgba, dims)

    if mode != "extrusion":
        raise ValueError("Mode tidak dikenal")

    warnings: list[str] = []

    front_rgba = remove_bg(front_img)
    front_mask = get_mask(front_rgba)
    front_rgba, front_mask = crop_to_mask(front_rgba, front_mask)
    front_rgb = _fill_bg_with_dominant(front_rgba, front_mask)

    side_rgba = remove_bg(side_img)
    side_mask = get_mask(side_rgba)
    side_rgba, side_mask = crop_to_mask(side_rgba, side_mask)

    front_parts = build_front(front_mask, dims, warnings)
    temple_parts, flipped = build_temples(side_mask, dims, front_parts["meta"], warnings)

    if flipped:
        side_rgba = side_rgba.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        side_mask = np.fliplr(side_mask)
    side_rgb = _fill_bg_with_dominant(side_rgba, side_mask)

    apply_texture(front_parts["frame"], front_rgb, 0, 1)
    apply_lens_material(front_parts["lens_left"])
    apply_lens_material(front_parts["lens_right"])
    apply_texture(temple_parts["temple_left"], side_rgb, 2, 1)
    apply_texture(temple_parts["temple_right"], side_rgb, 2, 1)

    scene = trimesh.Scene()
    for name in ("frame", "lens_left", "lens_right"):
        scene.add_geometry(front_parts[name], node_name=name, geom_name=name)
    for name in ("temple_left", "temple_right"):
        scene.add_geometry(temple_parts[name], node_name=name, geom_name=name)

    return scene.export(file_type="glb"), warnings
