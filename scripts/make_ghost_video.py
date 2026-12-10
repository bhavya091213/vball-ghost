"""Render the ghost-digger video reel, per-clip mp4s and a GIF preview.

    .venv\\Scripts\\python.exe scripts\\make_ghost_video.py [--radius 1.0] [--n-clips 8]
        [--clips 53:19490,13:48565] [--no-gap-label] [--out paper\\video\\ghost_reel.mp4]
        [--ghosts <parquet>] [--clip-list <csv with vid, clip, ...>]

Missed-ball (hindsight) reel:
    ... --ghosts D:/Data/vball-ghost-defender/derived/results/ghosts_hindsight.parquet
        --clip-list D:/Data/vball-ghost-defender/derived/results/miss_clips.csv --n-clips 8
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

from vbghost import config
from vbghost.viz import video as vv
from vbghost.viz import video_export as ve
from vbghost.viz.summaries import example_tiers, radius_key
from vbghost.viz.video_scene import ARC_QUALITIES, build_scene

log = logging.getLogger("make_ghost_video")
REPO = Path(__file__).resolve().parents[1]
TITLE_FRAMES = 15  # 1.5 s
LEGEND_FRAMES = 50  # 5 s


def parse_clips(text: str | None) -> list[tuple[int, int]] | None:
    if not text:
        return None
    try:
        return [(int(a), int(b)) for a, b in (p.split(":") for p in text.split(",") if p.strip())]
    except ValueError as exc:
        raise SystemExit(f"--clips must look like vid:clip,vid:clip ({exc})") from exc


ARC_BONUS = 0.01  # selection tie-break for clips with a drawable (good / approx) arc fit


def select_clips(g: pd.DataFrame, r: str, n: int, arcs: pd.DataFrame | None = None
                 ) -> pd.DataFrame:
    """Tier-0 clips (court_score >= 0.6, good arrival, deepest digger >= 4 m), round-robin
    over (zone, attack direction) by model-internal gain (+ARC_BONUS when the 3-D arc fit
    is good / approx, so a landing zone can be drawn), one per video."""
    q = g.assign(_tier=example_tiers(g)).query("_tier == 0").dropna(subset=[f"improve_{r}"])
    fitted = set()
    if arcs is not None and "quality" in arcs:
        ok = arcs[arcs["quality"].isin(ARC_QUALITIES)]
        fitted = set(zip(ok["vid"].astype(int), ok["clip"].astype(int)))
    bonus = [ARC_BONUS if (int(v), int(c)) in fitted else 0.0 for v, c in zip(q["vid"], q["clip"])]
    q = q.assign(_rank=q[f"improve_{r}"] + bonus).sort_values("_rank", ascending=False)
    groups = [grp for _, grp in q.groupby(["zone", "attack_from"], sort=False)]
    picked, used_vid = [], set()
    while len(picked) < n and any(len(grp) for grp in groups):
        for i, grp in enumerate(groups):
            grp = grp[~grp["vid"].isin(used_vid)]
            groups[i] = grp.iloc[1:]
            if len(grp) and len(picked) < n:
                picked.append(grp.iloc[0])
                used_vid.add(grp.iloc[0]["vid"])
    if len(picked) < n:
        log.warning("only %d tier-0 clips available", len(picked))
    out = pd.DataFrame(picked)
    if out.empty:
        return out
    out = out.sort_values("_rank", ascending=False)
    return out.drop(columns=["_tier", "_rank"]).reset_index(drop=True)


def order_clip_list(cl: pd.DataFrame) -> pd.DataFrame:
    """Candidate order for a --clip-list: reliable landings first (``reliable_landing``,
    if present), then within each tier a round-robin over (zone, attack_from) groups in
    file order, preferring one clip per video (repeats of a video go last)."""
    cl = cl.reset_index(drop=True)
    rel = cl["reliable_landing"].astype(bool) if "reliable_landing" in cl else pd.Series(True, cl.index)
    keys = [c for c in ("zone", "attack_from") if c in cl]
    order, used_vid, later = [], set(), []
    for tier in (cl[rel], cl[~rel]):
        groups = [list(gr.index) for _, gr in tier.groupby(keys, sort=False)] if keys else [list(tier.index)]
        while any(groups):
            for grp in groups:
                while grp:
                    i = grp.pop(0)
                    if int(cl.at[i, "vid"]) in used_vid:
                        later.append(i)
                        continue
                    order.append(i)
                    used_vid.add(int(cl.at[i, "vid"]))
                    break
    return cl.loc[order + later].reset_index(drop=True)


def _renders_cleanly(sc) -> str | None:
    """Reason a scene is unfit for the reel, or None."""
    if sc.kind == "hindsight":
        if sc.arrival is None:
            return "no floor landing"
        moving = [j for j, m in enumerate(sc.ghost_moves) if m]
        if not moving:
            return "no ghost moves"
        if all(m is None for j in moving for m in sc.masks[j]):
            return "no silhouette for the moving digger"
    return None


def load_arcs() -> pd.DataFrame | None:
    path = config.derived_dir() / "arrival3d.parquet"
    if not path.is_file():
        log.warning("%s not found: predicted ball arcs not drawn", path)
        return None
    return pd.read_parquet(path)


def _row(df: pd.DataFrame | None, vid: int, clip: int) -> pd.Series | None:
    if df is None:
        return None
    hit = df[(df["vid"] == vid) & (df["clip"] == clip)]
    return hit.iloc[0] if len(hit) else None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--radius", default="1.0")
    ap.add_argument("--n-clips", type=int, default=8)
    ap.add_argument("--clips", default=None)
    ap.add_argument("--no-gap-label", action="store_true",
                    help="omit the in-frame gap label at the landing (the editor adds its own)")
    ap.add_argument("--arrow-thick", type=int, default=2,
                    help="real->ghost shift line thickness in px; > 2 adds an arrowhead")
    ap.add_argument("--out", type=Path, default=REPO / "paper" / "video" / "ghost_reel.mp4")
    ap.add_argument("--ghosts", type=Path, default=None,
                    help="ghost parquet (default derived/results/ghosts.parquet)")
    ap.add_argument("--clip-list", type=Path, default=None,
                    help="csv with vid, clip (...); the first --n-clips that render cleanly")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    r = radius_key(args.radius)
    g = pd.read_parquet(args.ghosts or config.derived_dir() / "results" / "ghosts.parquet")
    samples = pd.read_parquet(config.derived_dir() / "samples.parquet")
    vv.GAP_LABEL = not args.no_gap_label
    vv.SHIFT_ARROW_THICK = max(1, args.arrow_thick)
    wanted, arcs = parse_clips(args.clips), load_arcs()
    if args.clip_list is not None:
        cl = order_clip_list(pd.read_csv(args.clip_list))
        rows = pd.DataFrame([_row(g, int(v), int(c)) for v, c in zip(cl["vid"], cl["clip"])
                             if _row(g, int(v), int(c)) is not None])
        if not rows.empty:
            extra = [c for c in ("outcome", "reliable_landing") if c in cl and c not in rows]
            rows = rows.merge(cl[["vid", "clip", *extra]], on=["vid", "clip"], how="left", sort=False)
        log.info("%d clip-list candidates found in %s", len(rows), args.ghosts)
    elif wanted:
        rows = pd.DataFrame([_row(g, v, c) for v, c in wanted if _row(g, v, c) is not None])
        if len(rows) < len(wanted):
            log.warning("some --clips are not in ghosts.parquet; rendering %d", len(rows))
    else:
        rows = select_clips(g, r, args.n_clips, arcs)
    if rows.empty:
        raise SystemExit("no clips to render")
    raw_root = config.find_raw_root()
    clip_dir = args.out.parent / "clips"
    reel, gif_frames, n_done = None, [], 0
    limit = args.n_clips if args.clip_list is not None else len(rows)
    for _, row in rows.reset_index(drop=True).iterrows():
        if n_done >= limit:
            break
        vid, clip = int(row["vid"]), int(row["clip"])
        sample = _row(samples, vid, clip)
        if sample is None:
            log.error("vid %d clip %d missing from samples.parquet; skipped", vid, clip)
            continue
        try:
            sc = build_scene(row, sample, r, raw_root, _row(arcs, vid, clip))
        except (FileNotFoundError, ValueError) as exc:
            log.error("vid %d clip %d skipped: %s", vid, clip, exc)
            continue
        why = _renders_cleanly(sc)
        if why:
            log.warning("vid %d clip %d skipped: %s", vid, clip, why)
            continue
        title = f"Match {vid} · clip {clip}"
        imp = row.get(f"improve_{r}")
        if sc.kind == "hindsight":
            outcome = str(row.get("outcome", "") or "").replace("_", " ")
            near = row.get("near_role", "?")
            gain = (f"{outcome + ' · ' if outcome and outcome != 'nan' else ''}nearest digger {near}: "
                    + (f"gap {sc.gap[0]:.1f} m → {sc.gap[1]:.1f} m with a {float(r):.0f} m earlier shift"
                       if sc.gap else "gap n/a"))
        else:
            gain = (f"model-internal gain in dig probability: {100 * float(imp):+.1f} pp"
                    if pd.notna(imp) else "model-internal gain: n/a")
        sub = f"attack zone {sc.zone}, from the {sc.attack_from} · R = {r} m"
        size = (sc.images[sc.frames[0]].shape[1], sc.images[sc.frames[0]].shape[0] + vv.BAR_H)
        tcard = vv.card(size, [(f"Clip {n_done + 1}", 22, (200, 200, 200), False),
                               (title, 40, (255, 255, 255), True), (sub, 24, (220, 220, 220), False),
                               (gain, 20, (185, 188, 194), False),
                               (vv.disclaimer(sc.kind), 16, (185, 188, 194), False)])
        out_dir = clip_dir / f"{vid}_{clip}"
        frames, codec = ve.write_clip_variants(sc, title, out_dir, tcard)
        n_masks = ve.export_masks(sc, out_dir)
        ve.export_json(sc, out_dir, {"title": title, "subtitle": sub, "gain": gain,
                                     "improve": None if pd.isna(imp) else float(imp),
                                     "dug": None if pd.isna(row.get("dug")) else bool(row["dug"]),
                                     "ghost_kind": sc.kind})
        if reel is None:
            reel = vv.VideoWriter(args.out, size)
            reel.write_all([vv.legend_card(size, r, sc.kind)] * LEGEND_FRAMES)
        # clips of another broadcast resolution are letterboxed into the reel size
        fit = (lambda f: f) if size == reel.size else (lambda f: ve.letterbox(f, reel.size))
        reel.write_all([fit(tcard)] * TITLE_FRAMES + [fit(f) for f in frames])
        if not gif_frames:
            gif_frames = frames
        log.info("%s: %d mask PNGs, codec %s", out_dir, n_masks, codec)
        n_done += 1
        log.info("rendered vid %d clip %d (%s, %s): %d frames (%d broadcast frames ok)", vid, clip,
                 sc.zone, sc.attack_from, len(frames), len(sc.frames))
    if reel is None:
        raise SystemExit("no clip could be rendered")
    reel.close()
    gif = vv.save_gif(gif_frames, args.out.parent / "ghost_preview.gif")
    log.info("reel %s (%s), %d clips; gif %s (%.1f MB)", args.out, reel.codec, n_done, gif,
             gif.stat().st_size / 1e6)
    return 0


if __name__ == "__main__":
    sys.exit(main())
