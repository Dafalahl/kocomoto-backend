import cv2
import numpy as np
from PIL import Image, ImageOps

_SESSION = None


def get_session():
    global _SESSION
    if _SESSION is None:
        from rembg import new_session

        # isnet-general-use (~176MB) is fast and safe on Colab's 12.7GB RAM limit
        _SESSION = new_session("isnet-general-use")
    return _SESSION


def resize_max(img: Image.Image, max_side: int = 1024) -> Image.Image:
    w, h = img.size
    longest = max(w, h)
    if longest <= max_side:
        return img
    scale = max_side / longest
    return img.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)


def remove_bg(img: Image.Image) -> Image.Image:
    """Return RGBA. Respects EXIF orientation and skips rembg if transparency already exists."""
    img = ImageOps.exif_transpose(img)
    img = resize_max(img)
    has_alpha = img.mode in ("RGBA", "LA") or (
        img.mode == "P" and "transparency" in img.info
    )
    if has_alpha:
        rgba = img.convert("RGBA")
        alpha = np.array(rgba)[:, :, 3]
        if float(np.mean(alpha < 10)) > 0.05:
            return rgba

    from rembg import remove

    return remove(img.convert("RGB"), session=get_session()).convert("RGBA")


def get_mask(rgba: Image.Image) -> np.ndarray:
    """Alpha > 127 -> uint8 0/255, with morphological cleanup and edge smoothing."""
    alpha = np.array(rgba.convert("RGBA"))[:, :, 3]
    mask = np.where(alpha > 127, 255, 0).astype(np.uint8)
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open)
    # Light Gaussian blur + re-threshold to smooth jagged pixel staircases
    mask = cv2.GaussianBlur(mask, (5, 5), 0)
    mask = np.where(mask > 127, 255, 0).astype(np.uint8)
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


def _contour_to_mm(
    cnt: np.ndarray, cx: float, cy: float, scale: float
) -> list[tuple[float, float]]:
    approx = cv2.approxPolyDP(cnt, 1.0, True)
    pts = approx.reshape(-1, 2)
    return [((float(x) - cx) * scale, -(float(y) - cy) * scale) for x, y in pts]


def build_front(mask_front: np.ndarray, dims: dict, warnings: list[str]) -> dict:
    import trimesh
    from shapely import affinity
    from shapely.geometry import Point, Polygon
    from shapely.ops import unary_union

    contours, hierarchy = cv2.findContours(
        mask_front, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE
    )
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
                # Use convex hull so temple tips visible behind clear lenses are cleanly cut out
                hull = p.convex_hull
                if hull.geom_type == "Polygon" and hull.area > 0:
                    lens_polys.append(hull)
                else:
                    lens_polys.append(p)
        lens_polys.sort(key=lambda p: p.centroid.x)

    if len(lens_polys) < 2:
        warnings.append(
            "Lubang lensa tidak terdeteksi, memakai bentuk elips dari ukuran."
        )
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
            if (
                abs(detected_lw - float(dims["lens_width_mm"]))
                / float(dims["lens_width_mm"])
                > 0.15
            ):
                warnings.append("Lebar lensa terdeteksi berbeda >15% dari input ukuran.")
                break

    frame_poly = outer_poly.difference(unary_union(lens_polys)).buffer(0)
    if frame_poly.is_empty:
        frame_poly = outer_poly

    avg_lens_y = float(np.mean([p.centroid.y for p in lens_polys]))
    frame_poly = affinity.translate(frame_poly, yoff=-avg_lens_y)
    lens_polys = [affinity.translate(p, yoff=-avg_lens_y) for p in lens_polys]

    def _extrude(poly, height: float):
        if poly.geom_type == "MultiPolygon":
            geoms = [g for g in poly.geoms if g.area > 1.0]
            if not geoms:
                geoms = [max(poly.geoms, key=lambda g: g.area)]
            meshes = [trimesh.creation.extrude_polygon(g, height) for g in geoms]
            return trimesh.util.concatenate(meshes)
        return trimesh.creation.extrude_polygon(poly, height)

    frame_mesh = _extrude(frame_poly, FRAME_THICKNESS_MM)
    frame_mesh.apply_translation([0, 0, -FRAME_THICKNESS_MM])

    lens_left = _extrude(lens_polys[0], LENS_THICKNESS_MM)
    lens_left.apply_translation(
        [0, 0, -FRAME_THICKNESS_MM / 2.0 - LENS_THICKNESS_MM / 2.0]
    )

    lens_right = _extrude(lens_polys[1], LENS_THICKNESS_MM)
    lens_right.apply_translation(
        [0, 0, -FRAME_THICKNESS_MM / 2.0 - LENS_THICKNESS_MM / 2.0]
    )

    top_y = float(frame_poly.bounds[3])

    # Detect actual hinge/endpiece height from outermost 8% left & right frame vertices
    verts = frame_mesh.vertices
    half_w = float(dims["frame_width_mm"]) / 2.0
    outer_mask = np.abs(verts[:, 0]) >= (half_w * 0.92)
    if np.any(outer_mask):
        hinge_y = float(np.max(verts[outer_mask, 1]))
    else:
        hinge_y = top_y - 6.0

    return {
        "frame": frame_mesh,
        "lens_left": lens_left,
        "lens_right": lens_right,
        "meta": {
            "scale": scale,
            "top_y": top_y,
            "hinge_y": hinge_y,
            "bbox_px": (x_px, y_px, w_px, h_px),
        },
    }


def _smooth_1d(arr: np.ndarray, med_win: int, avg_win: int) -> np.ndarray:
    """Rolling median followed by moving average to remove notches/steps cleanly."""
    n = len(arr)
    if n < 3:
        return arr.copy()

    # Rolling median (odd window)
    mw = max(3, min(n if n % 2 == 1 else n - 1, med_win | 1))
    pad = mw // 2
    padded = np.pad(arr, (pad, pad), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, mw)
    med = np.median(windows, axis=1)

    # Moving average smoothing
    aw = max(3, min(n if n % 2 == 1 else n - 1, avg_win | 1))
    ap = aw // 2
    padded2 = np.pad(med, (ap, ap), mode="edge")
    kernel = np.ones(aw, dtype=np.float64) / aw
    return np.convolve(padded2, kernel, mode="valid")


def _clean_temple_mask(mask_side: np.ndarray) -> tuple[np.ndarray, bool, tuple[int, int, int, int]]:
    """
    Normalize side mask so the front hinge is on the left, strip the tall vertical
    front rim and any lower second-temple overlap, smooth the upper & thickness curves,
    and return (clean_mask, flipped, crop_bbox).
    """
    ys, xs = np.where(mask_side > 0)
    if len(xs) == 0:
        raise ValueError("Tidak dapat menemukan bentuk gagang pada foto samping.")

    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    w, h = x1 - x0, y1 - y0
    if w <= 0 or h <= 0:
        raise ValueError("Lebar gagang pada foto samping tidak valid.")

    slice_w = max(1, int(w * 0.15))
    left_slice = mask_side[y0:y1, x0 : x0 + slice_w]
    right_slice = mask_side[y0:y1, x1 - slice_w : x1]
    left_h = int(np.sum(np.any(left_slice > 0, axis=1)))
    right_h = int(np.sum(np.any(right_slice > 0, axis=1)))
    flipped = right_h > left_h

    oriented = np.fliplr(mask_side) if flipped else mask_side.copy()
    ys, xs = np.where(oriented > 0)
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    sub = oriented[y0:y1, x0:x1]
    sh, sw = sub.shape

    # Track the NEAR/OUTER temple backwards from right (ear tip) to left (front hinge).
    # In product side photos showing both temples, the far (inner) temple sits higher and
    # ends earlier, while the near (outer) temple extends furthest right to the ear tip.
    raw_tops = np.full(sw, np.nan, dtype=np.float64)
    raw_thick = np.full(sw, np.nan, dtype=np.float64)
    mid_heights: list[int] = []
    hinge_tops: list[int] = []

    prev_center: float | None = None
    for col in range(sw - 1, -1, -1):
        col_ys = np.where(sub[:, col] > 0)[0]
        if len(col_ys) == 0:
            continue
        splits = np.where(np.diff(col_ys) > 2)[0]
        starts = np.concatenate(([0], splits + 1))
        ends = np.concatenate((splits, [len(col_ys) - 1]))
        runs = [(int(col_ys[s]), int(col_ys[e])) for s, e in zip(starts, ends)]

        if prev_center is None:
            # Start at the rightmost column (near ear tip); pick lowest run if multiple
            chosen = runs[-1]
        else:
            # Pick the run whose center is closest to the previously tracked near temple
            chosen = min(runs, key=lambda r: abs((r[0] + r[1]) * 0.5 - prev_center))

        r_top, r_bot = chosen
        prev_center = (r_top + r_bot) * 0.5
        raw_tops[col] = float(r_top)
        raw_thick[col] = float(r_bot - r_top + 1)
        if int(sw * 0.20) <= col <= int(sw * 0.80):
            mid_heights.append(r_bot - r_top + 1)
        if int(sw * 0.16) <= col <= int(sw * 0.30):
            hinge_tops.append(r_top)

    valid_cols = np.where(~np.isnan(raw_tops))[0]
    if len(valid_cols) < 2:
        return sub, flipped, (x0, y0, sw, sh)

    raw_arm_h = float(np.median(mid_heights)) if mid_heights else float(sh * 0.12)
    arm_h = float(np.clip(raw_arm_h, max(3.0, sh * 0.04), max(8.0, sh * 0.22)))
    hinge_y = float(np.median(hinge_tops)) if hinge_tops else float(np.nanmedian(raw_tops))

    # Interpolate any missing columns
    all_cols = np.arange(sw, dtype=np.float64)
    interp_tops = np.interp(all_cols, valid_cols, raw_tops[valid_cols])
    interp_thick = np.interp(all_cols, valid_cols, raw_thick[valid_cols])

    # Clamp front rim zone (first 18%) down to hinge height & clamp thickness outliers
    front_zone = int(sw * 0.18)
    interp_tops[:front_zone] = np.maximum(interp_tops[:front_zone], hinge_y - arm_h * 0.2)
    interp_thick = np.clip(interp_thick, arm_h * 0.6, arm_h * 1.35)

    # Smooth curves to eliminate notches/steps from angled/far-temple overlap
    med_win = max(5, int(sw * 0.07))
    avg_win = max(5, int(sw * 0.05))
    smooth_tops = _smooth_1d(interp_tops, med_win, avg_win)
    smooth_thick = _smooth_1d(interp_thick, med_win, avg_win)

    clean = np.zeros_like(sub)
    # Trim the very front ~6% belonging to the vertical front frame rim
    trim_front = int(sw * 0.06)
    for col in range(trim_front, sw):
        top = int(round(smooth_tops[col]))
        bot = int(round(smooth_tops[col] + smooth_thick[col]))
        top = max(0, min(sh - 1, top))
        bot = max(top + 1, min(sh - 1, bot))
        clean[top : bot + 1, col] = 255

    # Re-crop tightly around the cleaned temple
    c_ys, c_xs = np.where(clean > 0)
    if len(c_xs) > 0:
        cx0, cx1 = int(c_xs.min()), int(c_xs.max()) + 1
        cy0, cy1 = int(c_ys.min()), int(c_ys.max()) + 1
        clean = clean[cy0:cy1, cx0:cx1]
        bbox = (x0 + cx0, y0 + cy0, cx1 - cx0, cy1 - cy0)
    else:
        bbox = (x0, y0, sw, sh)

    return clean, flipped, bbox


def build_temples(
    mask_side: np.ndarray, dims: dict, front_meta: dict, warnings: list[str]
) -> tuple[dict, bool, tuple[int, int, int, int], np.ndarray]:
    import trimesh
    from shapely.geometry import Polygon

    clean_mask, flipped, crop_bbox = _clean_temple_mask(mask_side)
    contours, _ = cv2.findContours(clean_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        raise ValueError("Tidak dapat menemukan bentuk gagang pada foto samping.")

    cnt = max(contours, key=cv2.contourArea)
    approx = cv2.approxPolyDP(cnt, 1.0, True)
    x_px, y_px, w_px, h_px = cv2.boundingRect(cnt)
    if w_px <= 0:
        raise ValueError("Lebar gagang pada foto samping tidak valid.")

    if float(h_px) / float(w_px) > 0.6:
        warnings.append("Foto samping mungkin bukan tampak samping.")

    pts_px = approx.reshape(-1, 2).astype(float)
    scale = float(dims["temple_length_mm"]) / float(w_px)
    x_front = float(x_px)
    y_top_px = float(y_px)
    # Align temple top directly to the detected front endpiece/hinge height
    top_y = float(front_meta.get("hinge_y", float(front_meta["top_y"]) - 5.0))

    pts_mm = [
        ((float(px) - x_front) * scale, -(float(py) - y_top_px) * scale + top_y)
        for px, py in pts_px
    ]
    if len(pts_mm) < 3:
        raise ValueError("Bentuk gagang pada foto samping terlalu kecil/tidak valid.")
    poly = Polygon(pts_mm).buffer(0)
    if poly.geom_type == "MultiPolygon":
        poly = max(poly.geoms, key=lambda g: g.area)
    if poly.is_empty or poly.area <= 0:
        raise ValueError("Gagal membentuk geometri gagang dari foto samping.")

    mesh = trimesh.creation.extrude_polygon(poly, TEMPLE_THICKNESS_MM)
    rot = trimesh.transformations.rotation_matrix(np.pi / 2.0, [0, 1, 0])
    mesh.apply_transform(rot)

    fw = float(dims["frame_width_mm"])
    temple_right = mesh.copy()
    temple_right.apply_translation(
        [fw / 2.0 - TEMPLE_THICKNESS_MM, 0, -FRAME_THICKNESS_MM * 0.5]
    )

    temple_left = mesh.copy()
    temple_left.apply_translation([-fw / 2.0, 0, -FRAME_THICKNESS_MM * 0.5])

    return (
        {"temple_left": temple_left, "temple_right": temple_right},
        flipped,
        crop_bbox,
        clean_mask,
    )


def planar_uv(
    mesh, axis_u: int, axis_v: int, flip_u: bool = False, flip_v: bool = False
) -> np.ndarray:
    verts = mesh.vertices
    u = verts[:, axis_u]
    v = verts[:, axis_v]
    u_min, u_max = u.min(), u.max()
    v_min, v_max = v.min(), v.max()
    u_norm = (u - u_min) / max(u_max - u_min, 1e-6)
    v_norm = (v - v_min) / max(v_max - v_min, 1e-6)
    if flip_u:
        u_norm = 1.0 - u_norm
    if flip_v:
        v_norm = 1.0 - v_norm
    return np.column_stack([u_norm, v_norm])


def _punch_white_lens_holes(rgba: Image.Image, mask: np.ndarray) -> np.ndarray:
    """
    If a front PNG has transparent background outside but solid white/near-white pixels
    inside the lenses (common in studio product PNGs), punch out interior near-white
    regions so findContours detects the exact lens hole shapes (e.g. square lenses).
    """
    contours, hierarchy = cv2.findContours(
        mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE
    )
    if contours and hierarchy is not None:
        hier = hierarchy[0]
        outer_idx = max(
            (i for i in range(len(contours)) if hier[i][3] == -1),
            key=lambda i: cv2.contourArea(contours[i]),
            default=None,
        )
        if outer_idx is not None:
            outer_area = cv2.contourArea(contours[outer_idx])
            existing_holes = [
                i
                for i in range(len(contours))
                if hier[i][3] == outer_idx
                and cv2.contourArea(contours[i]) > 0.03 * outer_area
            ]
            if len(existing_holes) >= 2:
                return mask

    arr = np.array(rgba.convert("RGBA"))
    rgb = arr[:, :, :3]
    # Near-white low-saturation pixels inside the foreground mask are lens glass / studio backdrop
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    near_white = (hsv[:, :, 2] >= 225) & (hsv[:, :, 1] <= 30) & (mask > 0)
    candidate = mask.copy()
    candidate[near_white] = 0
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    candidate = cv2.morphologyEx(candidate, cv2.MORPH_CLOSE, kernel)

    c2, h2 = cv2.findContours(candidate, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if c2 and h2 is not None:
        hier2 = h2[0]
        o2 = max(
            (i for i in range(len(c2)) if hier2[i][3] == -1),
            key=lambda i: cv2.contourArea(c2[i]),
            default=None,
        )
        if o2 is not None:
            o2_area = cv2.contourArea(c2[o2])
            holes2 = [
                i
                for i in range(len(c2))
                if hier2[i][3] == o2 and cv2.contourArea(c2[i]) > 0.03 * o2_area
            ]
            if len(holes2) >= 2:
                return candidate
    return mask


def _is_clear_frame(rgba: Image.Image, mask: np.ndarray) -> bool:
    """Detect crystal/clear/transparent acetate frame (high brightness + low saturation)."""
    arr = np.array(rgba.convert("RGBA"))
    fg_rgb = arr[mask > 0][:, :3]
    if len(fg_rgb) == 0:
        return False
    hsv = cv2.cvtColor(fg_rgb.reshape(-1, 1, 3), cv2.COLOR_RGB2HSV).reshape(-1, 3)
    med_s = float(np.median(hsv[:, 1]))
    med_v = float(np.median(hsv[:, 2]))
    p25_v = float(np.percentile(hsv[:, 2], 25))
    return med_v >= 175.0 and p25_v >= 130.0 and med_s <= 42.0


def _fill_bg_with_dominant(
    rgba: Image.Image, mask: np.ndarray, translucent: bool = False
) -> Image.Image:
    arr = np.array(rgba.convert("RGBA"))
    fg = arr[mask > 0][:, :3]
    if len(fg) > 0:
        dom = np.median(fg, axis=0).astype(np.uint8)
    else:
        dom = np.array([30, 30, 30], dtype=np.uint8)
    rgb = arr[:, :, :3].copy()
    rgb[mask == 0] = dom

    if not translucent:
        return Image.fromarray(rgb, mode="RGB")

    # Crystal-clear acetate look: bright plastic body stays very clear (~20-35% alpha),
    # while darker metal hinges & rim contours stay crisp & visible like real clear glasses.
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    alpha = np.where(
        gray < 0.55,
        np.clip((1.0 - gray) * 240.0, 140.0, 215.0),
        np.clip((1.0 - gray * 0.72) * 185.0, 48.0, 115.0),
    ).astype(np.uint8)
    rgba_out = np.dstack([rgb, alpha])
    return Image.fromarray(rgba_out, mode="RGBA")


def apply_texture(
    mesh,
    image: Image.Image,
    axis_u: int,
    axis_v: int,
    flip_u: bool = False,
    flip_v: bool = False,
    translucent: bool = False,
):
    import trimesh

    uv = planar_uv(mesh, axis_u, axis_v, flip_u=flip_u, flip_v=flip_v)
    if translucent:
        mat = trimesh.visual.material.PBRMaterial(
            baseColorTexture=image,
            alphaMode="BLEND",
            metallicFactor=0.05,
            roughnessFactor=0.12,
        )
    else:
        mat = trimesh.visual.material.PBRMaterial(
            baseColorTexture=image, metallicFactor=0.1, roughnessFactor=0.45
        )
    mesh.visual = trimesh.visual.TextureVisuals(uv=uv, material=mat)


def apply_lens_material(mesh):
    import trimesh

    uv = planar_uv(mesh, 0, 1, flip_u=False, flip_v=False)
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

    if mode != "extrusion":
        raise ValueError("Hanya mode presisi (extrusion) yang didukung.")

    warnings: list[str] = []

    front_rgba = remove_bg(front_img)
    front_mask = get_mask(front_rgba)
    front_rgba, front_mask = crop_to_mask(front_rgba, front_mask)
    # Punch out opaque white studio lens interiors BEFORE measuring frame color or building contours
    front_mask = _punch_white_lens_holes(front_rgba, front_mask)
    front_is_clear = _is_clear_frame(front_rgba, front_mask)
    front_tex = _fill_bg_with_dominant(
        front_rgba, front_mask, translucent=front_is_clear
    )

    side_rgba = remove_bg(side_img)
    side_mask = get_mask(side_rgba)

    front_parts = build_front(front_mask, dims, warnings)
    temple_parts, flipped, side_bbox, clean_side_mask = build_temples(
        side_mask, dims, front_parts["meta"], warnings
    )

    oriented_side_rgba = (
        side_rgba.transpose(Image.Transpose.FLIP_LEFT_RIGHT) if flipped else side_rgba
    )
    sx, sy, sw, sh = side_bbox
    cropped_side_rgba = oriented_side_rgba.crop((sx, sy, sx + sw, sy + sh))
    side_is_clear = _is_clear_frame(cropped_side_rgba, clean_side_mask)
    side_tex = _fill_bg_with_dominant(
        cropped_side_rgba, clean_side_mask, translucent=side_is_clear
    )

    apply_texture(
        front_parts["frame"],
        front_tex,
        axis_u=0,
        axis_v=1,
        flip_u=False,
        flip_v=False,
        translucent=front_is_clear,
    )
    apply_lens_material(front_parts["lens_left"])
    apply_lens_material(front_parts["lens_right"])
    apply_texture(
        temple_parts["temple_left"],
        side_tex,
        axis_u=2,
        axis_v=1,
        flip_u=True,
        flip_v=False,
        translucent=side_is_clear,
    )
    apply_texture(
        temple_parts["temple_right"],
        side_tex,
        axis_u=2,
        axis_v=1,
        flip_u=True,
        flip_v=False,
        translucent=side_is_clear,
    )

    scene = trimesh.Scene()
    for name in ("frame", "lens_left", "lens_right"):
        scene.add_geometry(front_parts[name], node_name=name, geom_name=name)
    for name in ("temple_left", "temple_right"):
        scene.add_geometry(temple_parts[name], node_name=name, geom_name=name)

    return scene.export(file_type="glb"), warnings
