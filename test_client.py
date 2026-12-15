import argparse
import json
import time
import requests


def main():
    parser = argparse.ArgumentParser(description="Test client untuk Kocomoto 3D backend")
    parser.add_argument("--url", required=True, help="Base URL backend (misal https://xxx.trycloudflare.com)")
    parser.add_argument("--front", required=True, help="Path foto tampak depan")
    parser.add_argument("--side", required=True, help="Path foto tampak samping")
    parser.add_argument("--fw", type=float, default=140.0, help="Frame width (mm)")
    parser.add_argument("--lw", type=float, default=52.0, help="Lens width (mm)")
    parser.add_argument("--lh", type=float, default=42.0, help="Lens height (mm)")
    parser.add_argument("--bw", type=float, default=18.0, help="Bridge width (mm)")
    parser.add_argument("--tl", type=float, default=145.0, help="Temple length (mm)")
    parser.add_argument("--mode", default="extrusion", choices=["extrusion", "ai"])
    parser.add_argument("--out", default="output.glb", help="Output file .glb")
    args = parser.parse_args()

    url = args.url.rstrip("/") + "/generate-3d"
    t0 = time.time()
    with open(args.front, "rb") as f_front, open(args.side, "rb") as f_side:
        resp = requests.post(
            url,
            files={
                "front_image": ("front.jpg", f_front, "image/jpeg"),
                "side_image": ("side.jpg", f_side, "image/jpeg"),
            },
            data={
                "frame_width_mm": str(args.fw),
                "lens_width_mm": str(args.lw),
                "lens_height_mm": str(args.lh),
                "bridge_width_mm": str(args.bw),
                "temple_length_mm": str(args.tl),
                "mode": args.mode,
            },
            timeout=180,
        )

    elapsed = time.time() - t0
    if not resp.ok:
        print(f"ERROR {resp.status_code}: {resp.text}")
        return

    with open(args.out, "wb") as f:
        f.write(resp.content)

    warnings = json.loads(resp.headers.get("X-Kocomoto-Warnings", "[]"))
    print(f"Sukses! Disimpan ke {args.out} ({len(resp.content)} bytes) dalam {elapsed:.2f}s")
    if warnings:
        print("Warnings:", warnings)


if __name__ == "__main__":
    main()
