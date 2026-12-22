import argparse
from pathlib import Path

from .load import h5_path


def media(file, run_id, kind):
    """Default video path: the run folder's media/ directory."""
    d = h5_path(file).parent / "media"
    d.mkdir(exist_ok=True)
    return d / f"run{run_id}_{kind}.mp4"


def main():
    p = argparse.ArgumentParser(prog="simviz", description="FILE is a run folder (runs/<group>/<date>_<name>) or its campaign.h5.")
    sub = p.add_subparsers(dest="cmd", required=True)
    ls = sub.add_parser("runs", help="list campaign executions, newest first")
    ls.add_argument("group", nargs="?", help="only this group (e.g. demos)")
    ls.add_argument("--root", default="runs")
    v = sub.add_parser("view", help="open one run in the rerun viewer")
    v.add_argument("file")
    v.add_argument("run_id", type=int)
    v.add_argument("--save", help="write an .rrd file instead of opening the viewer")
    m = sub.add_parser("animate", help="render a 2D planar or 3D debug video/GIF/PNG (.mp4, .gif, .png)")
    m.add_argument("file")
    m.add_argument("run_id", type=int)
    m.add_argument("out", nargs="?", help="output video (default: the run folder's media/)")
    m.add_argument("--agent", type=int, help="one agent (default: all of them, or the only one)")
    m.add_argument("--speed", type=float, help="playback speed relative to real time (default 1, or 60 for a fleet)")
    m.add_argument("--fps", type=int, default=30)
    m.add_argument("--title")
    r = sub.add_parser("present", help="presentation render of a 3D run via PyVista (or 2D fallback); supports .mp4, .gif, .png")
    r.add_argument("file")
    r.add_argument("run_id", type=int, nargs="+", help="one run, or several to overlay in one scene (compare mode)")
    r.add_argument("--out", help="output video (default: the run folder's media/)")
    r.add_argument("--agent", type=int, help="one agent (default: all of them)")
    r.add_argument("--speed", type=float, default=4.0, help="playback speed relative to real time")
    r.add_argument("--fps", type=int, default=30, help="frames per second (default: 30)")
    r.add_argument("--t-end", type=float, help="stop at this simulation time [s]")
    r.add_argument("--z-scale", type=float, default=1.0, help="vertical exaggeration")
    r.add_argument("--title")
    r.add_argument("--volumes", action="store_true", help="draw each vehicle's separation ellipsoids at half size, one per pair volume (they touch when h = 0)")
    r.add_argument("--encounter", action="store_true", help="show only the closest approach of a multi-vehicle run, framed around it")
    mo = sub.add_parser("montage", help="slide video: several runs tiled on one clock with one legend (1920x1080)")
    mo.add_argument("out")
    mo.add_argument("--panel", action="append", required=True,
                    help='"TITLE|RUN FOLDER|run ids[|volumes]", e.g. "4  Head-on|runs/x|2|volumes"; repeat per panel')
    mo.add_argument("--speed", type=float, default=6.0)
    mo.add_argument("--z-scale", type=float, default=3.0)
    mo.add_argument("--cols", type=int, default=3, help="panels per row (1 stacks wide panels, for long straight flights)")
    mv = sub.add_parser("multiview", help="slide video: one run from four views (overview, true-scale close-up, plan, side)")
    mv.add_argument("file")
    mv.add_argument("run_id", type=int, nargs="+")
    mv.add_argument("out")
    mv.add_argument("--title", required=True)
    mv.add_argument("--speed", type=float, default=4.0)
    mv.add_argument("--z-scale", type=float, default=3.0)
    a = p.parse_args()
    if a.cmd == "runs":
        import pandas as pd
        from .load import list_runs
        df = list_runs(a.root)
        if a.group and len(df):
            df = df[df.group == a.group]
        with pd.option_context("display.max_colwidth", 60, "display.width", 250):
            print(df.to_string(index=False) if len(df) else f"no runs under {a.root}")
    elif a.cmd == "montage":
        from .showcase import montage
        panels = []
        for spec in a.panel:
            f = spec.split("|")
            panels.append((f[0], f[1], [int(i) for i in f[2].split(",")], len(f) > 3 and f[3] == "volumes"))
        print(montage(panels, a.out, cols=a.cols, z=a.z_scale, speed=a.speed))
    elif a.cmd == "multiview":
        from .showcase import multiview
        print(multiview(a.file, a.run_id, a.out, a.title, z=a.z_scale, speed=a.speed))
    elif a.cmd == "view":
        from .rerun_view import view
        view(a.file, a.run_id, a.save)
    elif a.cmd == "animate":
        from .animate import animate
        out = a.out or media(a.file, a.run_id, "debug")
        animate(a.file, a.run_id, out, a.agent, a.speed, a.fps, title=a.title)
        print(out)
    else:
        from .present import present
        rid = a.run_id[0] if len(a.run_id) == 1 else a.run_id
        out = a.out or media(a.file, "_".join(map(str, a.run_id)), "present")
        present(a.file, rid, out, a.agent, a.speed, a.t_end, a.z_scale, a.title, fps=a.fps, volumes=a.volumes, encounter=a.encounter)
        print(out)


if __name__ == "__main__":
    main()
