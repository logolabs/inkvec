"""Does the silhouette cleaner bring real Inkvec traces closer to the artist's outlines?

    python cleaner_real_test.py trace <logos.zip|folder> <out.pkl> --exe inkvec.exe [--soft 128] [--limit 150]
    python cleaner_real_test.py score <out.pkl> [<checkpoint.pt> ...]

trace: every drawing is painted from its own shapes (384 px, edges antialiased by painting at
four times the size), optionally made soft first (painted small and enlarged, as an upscaled
picture), and traced by Inkvec. Each traced region that is one artist shape seen whole or in
part (overlap at least 0.9 with the artist's visible region) is kept with that region.

score: distance between the traced outline and the artist's, both ways (trace points to the
artist's outline, artist's points to the trace), in pixels of the 384 frame; then the same after
each cleaner. A constant shift between the tracer's frame and the artist's is taken out first.
"""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import Polygon

import outline1d as O

SIZE = 384


def painted(shapes, paints, soft, native=False):
    from PIL import Image, ImageDraw

    big = SIZE * 4
    canvas = Image.new("RGB", (big, big), (255, 255, 255))
    for shape, paint in zip(shapes, paints):
        mask = Image.new("1", (big, big), 0)                   # holes (a letter's counter) stay open
        draw = ImageDraw.Draw(mask)
        for part in getattr(shape, "geoms", [shape]):
            draw.polygon([(x * 4, y * 4) for x, y in np.asarray(part.exterior.coords)[:, :2]], fill=1)
            for hole in part.interiors:
                draw.polygon([(x * 4, y * 4) for x, y in np.asarray(hole.coords)[:, :2]], fill=0)
        canvas.paste(tuple(int(c) for c in paint[:3]), mask=mask)
    picture = canvas.resize((SIZE, SIZE), Image.BOX)
    if soft:
        picture = canvas.resize((soft, soft), Image.BOX)
        if not native:                                         # enlarged, as an upscaled picture arrives
            picture = picture.resize((SIZE, SIZE), Image.BICUBIC)
    return picture


def traced_map(exe, image, flags):
    """Inkvec's map dump for a picture, with extra command-line flags (`inkvec_graph.trace_map` takes none)."""
    import os
    import subprocess

    dump = Path(image).with_suffix(".map.bin")
    dump.unlink(missing_ok=True)
    run = subprocess.run([str(exe), str(image), "--mode", "quality", *flags, "-o", str(Path(image).with_suffix(".trace.svg"))],
                         env={**os.environ, "INKVEC_DUMP_MAP": str(dump)}, capture_output=True, timeout=180)
    if os.environ.get("SHOW_INKVEC"):
        print(run.stderr.decode(errors="replace")[-600:], flush=True)
    if not dump.exists():
        raise RuntimeError("Inkvec wrote no map")
    data = dump.read_bytes()
    dump.unlink()
    return data


def trace(args):
    from lxml import etree

    import amodal_inkvec as A
    import outline_logo_test as L
    from inkvec_graph import graph_from_map, trace_map
    from prepare_svgs import local_tag
    from render_labels import compute_letterbox_transform
    from svg_vector_graph import paint_shapes

    rows, files = [], 0
    for name, text in L.texts_of(args.source, 0):
        if files >= args.limit:
            break
        try:
            root = etree.fromstring(text.encode("utf-8"), etree.XMLParser(resolve_entities=False, no_network=True))
            if local_tag(root.tag) != "svg":
                continue
            transform = compute_letterbox_transform(root, target_size=SIZE)
            root.set("viewBox", f"{transform.vb_x} {transform.vb_y} {transform.vb_w} {transform.vb_h}")
            _, shapes, paints = paint_shapes(root, transform.content_w, transform.content_h, 0.05, 0.05 / 32)
        except Exception:
            continue
        shapes = [s for s in shapes]
        if not 1 <= len(shapes) <= 40:
            continue
        seen = []
        for k, shape in enumerate(shapes):                       # the artist's visible regions
            later = [s for s in shapes[k + 1:] if s.intersects(shape)]
            try:
                seen.append(shape.difference(shapely.union_all(later)) if later else shape)
            except Exception:
                seen.append(None)
        picture = Path(args.out).with_suffix(f".{files}.png")
        painted(shapes, paints, args.soft, args.native).save(picture)
        try:
            rgb = np.asarray(painted(shapes, paints, args.soft, args.native))
            graph = graph_from_map(traced_map(args.exe, picture, args.flags.split()), np.dstack([rgb, np.full(rgb.shape[:2], 255, np.uint8)]), frame=rgb.shape[0])
            regions = A.region_polygons(graph)
            if args.native and args.soft:                      # traced small, the outlines enlarged afterwards
                from shapely import affinity

                regions = [affinity.scale(r, SIZE / args.soft, SIZE / args.soft, origin=(0, 0)) for r in regions]
        except Exception:
            regions = []
        picture.unlink(missing_ok=True)
        files += 1
        for region in regions:
            if region is None or region.is_empty or region.geom_type != "Polygon" or region.area < 150:
                continue
            for k, artist in enumerate(seen):
                if artist is None or artist.is_empty or artist.geom_type != "Polygon":
                    continue
                if abs(artist.area - region.area) > 0.15 * artist.area:
                    continue
                try:
                    overlap = artist.intersection(region).area / artist.union(region).area
                except Exception:
                    continue
                if overlap >= 0.9:
                    rows.append((f"{name}|{k}", np.asarray(region.exterior.coords)[:-1], np.asarray(artist.exterior.coords)[:-1]))
                    break
    Path(args.out).write_bytes(pickle.dumps(rows))
    print(f"[TRACE] {files} drawings traced, {len(rows)} traced outlines matched to an artist region -> {args.out}")


def both_ways(trace_ring, artist_ring):
    """Mean and worst distance, trace -> artist and artist -> trace."""
    out = []
    for a, b in ((trace_ring, artist_ring), (artist_ring, trace_ring)):
        line = shapely.LinearRing(b)
        d = shapely.distance(shapely.points(O.resample_ring(a, 512)), line)
        out += [float(d.mean()), float(np.percentile(d, 95))]
    return out


def cleaner(path):
    import torch

    import train_outline_flow as F

    saved = torch.load(path, map_location="cpu", weights_only=False)
    made = saved["args"]
    model = F.FlowNet(width=made["width"], middle=made["middle"], outer=made["outer"], layers=made["layers"], heads=made["heads"],
                      channels=F.CHANNELS + (F.ROOM if made.get("room") else 0))
    model.load_state_dict({k.removeprefix("module.").removeprefix("_orig_mod."): v for k, v in saved["average"].items()})
    model.eval()

    @torch.inference_mode()
    def run(rings):
        xy = torch.from_numpy(np.stack(rings)).float()
        batch = {"xy": xy, "flag": torch.ones(xy.shape[:2]), "t": torch.zeros(xy.shape[:2]), "chord": xy}
        if made.get("room"):
            batch["room"] = torch.zeros(*xy.shape[:2], F.ROOM)
        base, guess, _ = F.inputs(batch, bool(made.get("room")))
        answer = model(F.flow_input(base, torch.zeros_like(guess), torch.zeros(len(xy))))[1].transpose(1, 2)
        low, high = xy.amin(1, keepdim=True), xy.amax(1, keepdim=True)
        centre, scale = (low + high) / 2, ((high - low).amax(2, keepdim=True) / 2).clamp_min(1e-3)
        return ((guess + answer) * scale + centre).numpy()

    return run


def score(args):
    rows = pickle.loads(Path(args.traces).read_bytes())
    rings = [O.resample_ring(trace_ring, O.POINTS) for _, trace_ring, _ in rows]
    # A constant shift between the two frames, from every trace point's nearest artist point.
    shifts = []
    for ring, (_, _, artist) in zip(rings, rows):
        line = shapely.LinearRing(artist)
        points = shapely.points(ring[::8])
        near = shapely.get_coordinates(shapely.line_interpolate_point(line, shapely.line_locate_point(line, points)))
        shifts.append((near - ring[::8]).mean(0))
    shift = np.median(np.array(shifts), 0)
    rings = [ring + shift for ring in rings]
    print(f"[SCORE] {len(rows)} traced outlines; frame shift taken out: {shift.round(3)} px")
    sizes = np.array([np.ptp(ring, axis=0).max() for ring in rings])

    def table(label, cleaned):
        d = np.array([both_ways(ring, artist) for ring, (_, _, artist) in zip(cleaned, rows)])
        moved = np.mean([np.linalg.norm(c - r, axis=1).mean() for c, r in zip(cleaned, rings)])
        print(f"  {label:26s} trace->artist mean {d[:, 0].mean():.3f} px (95th {d[:, 1].mean():.3f}) | artist->trace mean {d[:, 2].mean():.3f} px "
              f"(95th {d[:, 3].mean():.3f}) | points moved {moved:.3f} px")
        return d

    before = table("Inkvec trace", rings)
    for path in args.checkpoints:
        after = table(Path(path).parent.name[-14:] + "/" + Path(path).stem, list(cleaner(path)(rings)))
        both_b, both_a = (before[:, 0] + before[:, 2]) / 2, (after[:, 0] + after[:, 2]) / 2
        print(f"     per outline: better by over 0.02 px {np.mean(both_a < both_b - 0.02):.0%}, worse by over 0.02 px {np.mean(both_a > both_b + 0.02):.0%}; "
              f"small shapes (under 60 px) {both_b[sizes < 60].mean():.3f} -> {both_a[sizes < 60].mean():.3f}, large {both_b[sizes >= 60].mean():.3f} -> {both_a[sizes >= 60].mean():.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("trace")
    one.add_argument("source")
    one.add_argument("out")
    one.add_argument("--exe", required=True)
    one.add_argument("--soft", type=int, default=0)
    one.add_argument("--limit", type=int, default=150)
    one.add_argument("--flags", default="", help="extra Inkvec flags, in one string")
    one.add_argument("--native", action="store_true", help="with --soft: trace the small picture itself and enlarge the outlines")
    two = sub.add_parser("score")
    two.add_argument("traces")
    two.add_argument("checkpoints", nargs="*")
    args = parser.parse_args()
    {"trace": trace, "score": score}[args.command](args)


if __name__ == "__main__":
    main()
