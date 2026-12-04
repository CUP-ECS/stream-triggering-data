#!/usr/bin/env python3
"""Figures that put several systems side by side, from PingPong and CabanaGhost CSVs.

    paper-figures.py [--pingpong CSV ...] [--credit-off CSV ...] [--with-raw]
                     [--cabana CSV ...] [--out-dir DIR]

Each figure group is drawn only if its CSVs are given; the system comes from the CSV's
data/<Exp>/<SYSTEM>/ directory (or its GPU/System column). Statistics are the same as the
per-experiment scripts' (PingPong/pingpong-analysis.py, CabanaGhost/scaling-analysis.py), so
the numbers match theirs:

- pingpong-{latency,bandwidth}.png: every system, on-node and off-node. Cray MPICH Send and
  Rsend, stream-triggered Send and Rsend, direct HIP IPC. --with-raw adds the no-packing runs
  (pingpong_mpi_raw, pingpong_st_raw; the latter is a simultaneous exchange, not a ping-pong,
  so its time per iteration is about one-way). --credit-off adds the stream-triggered Send arm
  with CREDIT off (`cxi-coarse-no-credit`) from those CSVs; their other arms are left out, since
  they ran on other node pairs.
- cabanaghost-speedup-ppn{,-2GB-linear,-30GB-linear}.png: strong-scaling speedup per GPUs per
  node, one row per system (coarse-grained memory).
- cabanaghost-improvement-ranks.png (Figs. 6 and 7) and cabanaghost-improvement-edge.png
  (Fig. 9, 1-2 GPUs per node): percent improvement over Cray MPICH Send, one panel per system.
- cabanaghost-fine-<system>.png: fine- against coarse-grained memory, for each system with
  fine-grained runs.
"""

import argparse
import importlib.util
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sbn  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sdcommon as sd  # noqa: E402

_spec = importlib.util.spec_from_file_location("cbg", HERE / "CabanaGhost" / "scaling-analysis.py")
cbg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cbg)

plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11,
                     "legend.fontsize": 10, "xtick.labelsize": 9.5, "ytick.labelsize": 10})

TITLES = {"frontier": "Frontier (MI250X)", "tuolumne": "Tuolumne (MI300A)"}
UNITS = {"frontier": "GCD"}  # GPUs per node are GCDs on Frontier
GPU_TO_SYSTEM = {gpu: system for system, gpu in sd.GPU.items()}

# ---------------------------------------------------------------- ping-pong
PP_SERIES = [  # (backend, buffering, label, color, marker, linestyle)
    ("mpi", "db", "Cray MPICH Rsend", "tab:olive", "s", "--"),
    ("mpi", "sb", "Cray MPICH Send", "tab:green", "o", "-"),
    ("cxi-coarse", "sb", "ST Send", "tab:blue", "^", "-"),
    ("cxi-coarse", "db", "ST Rsend", "tab:orange", "v", "-"),
    ("ipc", "sb", "Direct HIP IPC", "tab:purple", "d", "-"),
]
PP_RAW = [("mpi", "raw", "Cray MPICH Send, no packing", "tab:green", "o", ":"),
          ("cxi-coarse", "raw", "ST Rsend, no packing†", "tab:orange", "v", ":")]
PP_CREDIT_OFF = [("cxi-coarse-no-credit", "sb", "ST Send, CREDIT off*", "tab:cyan", "P", "--")]


def system_of_csv(path, df):
    parent = Path(path).parent.name.lower()
    if parent in sd.GPU:
        return parent
    if "System" in df:
        return df.System.iloc[0].lower()
    if "GPU" in df and df.GPU.iloc[0] in GPU_TO_SYSTEM:
        return GPU_TO_SYSTEM[df.GPU.iloc[0]]
    raise SystemExit(f"can't tell the system of {path}")


def fmt_bytes(b):
    for unit, scale in (("GiB", 2**30), ("MiB", 2**20), ("KiB", 2**10)):
        if b >= scale:
            return f"{b // scale} {unit}"
    return f"{b} B"


def pp_load(pingpong, credit_off):
    """{system: DataFrame}, with the credit-off CSVs contributing only their credit-off arm."""
    frames = {}
    for paths, only_no_credit in ((pingpong, False), (credit_off, True)):
        for p in paths:
            d = pd.read_csv(p)
            system = system_of_csv(p, d)
            if only_no_credit:
                d = d[d.Backend == "cxi-coarse-no-credit"]
            frames.setdefault(system, []).append(d)
    out = {}
    for system, fs in frames.items():
        df = pd.concat(fs, ignore_index=True)
        df["Bytes"] = df.Items * 4
        df["Latency"] = df.Time / df.Iters * 1e6
        df["Bandwidth"] = df.Iters * 2 * df.Bytes / df.Time / 2**30
        out[system] = df
    return out


def pp_figure(data, series, metric, ylabel, out, max_bytes=None, notes=()):
    systems = sorted(data)
    with plt.rc_context({"font.size": 14, "axes.titlesize": 15, "axes.labelsize": 14, "legend.fontsize": 13,
                         "xtick.labelsize": 12.5, "ytick.labelsize": 12.5}):
        fig, axes = plt.subplots(len(systems), 2, figsize=(11.5, 3.3 * len(systems)), sharex=True,
                                 sharey=True, squeeze=False)
        for row, system in enumerate(systems):
            df = data[system]
            if max_bytes:
                df = df[df.Bytes <= max_bytes]
            g = df.groupby(["Backend", "Buffering", "IPC", "Bytes"])[metric]
            s = pd.DataFrame({"Mean": g.mean(), "CI": g.agg(sd.ci95)}).reset_index()
            for col, placement in enumerate(["ON-NODE", "OFF-NODE"]):
                ax = axes[row, col]
                for b, buf, label, color, marker, ls in series:
                    d = s[(s.Backend == b) & (s.Buffering == buf) & (s.IPC == placement)].sort_values("Bytes")
                    if d.empty:
                        continue
                    ax.plot(d.Bytes, d.Mean, color=color, marker=marker, ms=3.5, ls=ls, lw=1.4, label=label)
                    ax.fill_between(d.Bytes, d.Mean - d.CI, d.Mean + d.CI, color=color, alpha=0.18, lw=0)
                ax.set_xscale("log", base=2)
                ax.set_yscale("log")
                ticks = sorted(s.Bytes.unique())[::3]
                ax.set_xticks(ticks, [fmt_bytes(t) for t in ticks], rotation=35, ha="right")
                ax.minorticks_off()
                ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5) if metric == "Latency" else (1,)))
                ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
                ax.grid(True, ls=":")
                ax.set_title(f"{TITLES.get(system, system.capitalize())}, {placement.lower()}")
                if col == 0:
                    ax.set_ylabel(ylabel)
                if row == len(systems) - 1:
                    ax.set_xlabel("Message size")
        handles = [Line2D([], [], color=c, marker=m, ms=5, ls=ls, lw=1.6, label=lab)
                   for _, _, lab, c, m, ls in series]
        fig.legend(handles=handles, loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False)
        if notes:
            fig.text(1.005, 0.20, "\n".join(notes), fontsize=11.5, color="0.35", va="top")
        fig.tight_layout()
        fig.savefig(out, dpi=200, bbox_inches="tight")
        plt.close(fig)
    sd.log(f"wrote {out}")


def pingpong_figures(args):
    data = pp_load(args.pingpong, args.credit_off)
    series, notes = list(PP_SERIES), []
    if args.with_raw:
        series += PP_RAW
        notes.append("† pingpong_st_raw is a simultaneous exchange\n  (both ranks send at once), not a "
                     "ping-pong:\n  per-iteration time is ~one-way")
    if args.credit_off:
        series += PP_CREDIT_OFF
        notes.append("* CREDIT off: separate batch\n  (" + ", ".join(Path(p).stem for p in args.credit_off) + ")")
    pp_figure(data, series, "Latency", "Round-trip latency (µs)", args.out_dir / "pingpong-latency.png",
              max_bytes=2**20, notes=notes)
    pp_figure(data, series, "Bandwidth", "Bandwidth (GiB/s)", args.out_dir / "pingpong-bandwidth.png",
              notes=notes)


# ---------------------------------------------------------------- CabanaGhost
ST_LABELS = ["Stream-Triggered Rsend", "Stream-Triggered Send",
             "Stream-Triggered Rsend (fine)", "Stream-Triggered Send (fine)"]


def cbg_improvement(paths, with_fine):
    df = cbg.load(paths, with_fine, False)
    df, _ = sd.add_speedup(df, cbg.PROBLEM, cbg.CRAY, "min")
    df = sd.add_percent_improvement(df, cbg.PROBLEM, cbg.CRAY)
    return df[df.Label != cbg.CRAY]


def cbg_panels(df, x, out, titles, xlabel, split, style="Problem Size (GB)", sharey=False):
    keys = list(titles)
    fig, axes = plt.subplots(1, len(keys), figsize=(6.5 * len(keys), 4.6), sharey=sharey, squeeze=False)
    axes = axes[0]
    labels = [lab for lab in ST_LABELS if lab in set(df.Label)]
    for ax, key in zip(axes, keys):
        d = df[df[split] == key]
        sbn.lineplot(data=d, x=x, y="Percent Improvement", hue="Label", hue_order=labels,
                     palette=cbg.PALETTE, style=style, markers=True, errorbar=("ci", 95), ax=ax,
                     legend=(ax is axes[-1]))
        ax.set_xscale("log", base=2)
        ax.axhline(0, color="k", lw=0.8)
        ax.grid(True, ls=":")
        ax.set_title(titles[key])
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Improvement over Cray MPICH Send (%)" if ax is axes[0] else "")
    sbn.move_legend(axes[-1], "upper left", bbox_to_anchor=(1.02, 1), frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    sd.log(f"wrote {out}")


def per_node(system, n):
    unit = UNITS.get(system.lower(), "GPU")
    return f"{n} {unit}{'s' if n > 1 else ''} per node"


def cbg_speedup_ppn(paths, out, size=None):
    """Strong-scaling speedup by GPUs per node: one row per system, columns aligned by GPUs per
    node, one shared y-axis. size=None: both problem sizes, log2 y. size=<GB>: that size only,
    linear y (the ideal line clipped to the data)."""
    df = cbg.load(paths, False, False)
    df, _ = sd.add_speedup(df, cbg.PROBLEM, cbg.CRAY, "min")
    if size is not None:
        df = df[df["Problem Size (GB)"] == size]
        ymax = df.groupby(["System", "PPN", "Ranks", "Label"]).Speedup.mean().max() * 1.08
    labels = [lab for lab in cbg.PALETTE if lab in set(df.Label)]
    systems = sorted(df.System.unique())
    ppns = sorted(df.PPN.unique())
    sizes = sorted(df["Problem Size (GB)"].unique())
    with plt.rc_context({"font.size": 12, "axes.titlesize": 13, "axes.labelsize": 12, "legend.fontsize": 12}):
        fig, axes = plt.subplots(len(systems), len(ppns), figsize=(3.4 * len(ppns), 3.0 * len(systems)),
                                 sharey=True, squeeze=False)
        for row, system in enumerate(systems):
            sdf = df[df.System == system]
            for col, ppn in enumerate(ppns):
                ax = axes[row, col]
                d = sdf[sdf.PPN == ppn]
                if d.empty:
                    ax.set_axis_off()
                    continue
                sbn.lineplot(data=d, x="Ranks", y="Speedup", hue="Label", hue_order=labels, palette=cbg.PALETTE,
                             style="Problem Size (GB)", style_order=sizes, markers=True, errorbar=("ci", 95),
                             ax=ax, legend=False)
                xs = [2 ** k for k in range(0, int(d.Ranks.max()).bit_length())]
                ax.plot(xs, xs, "k--", lw=1)
                ax.set_xscale("log", base=2)
                if size is None:
                    ax.set_yscale("log", base=2)
                else:
                    ax.set_ylim(0, ymax)
                ax.grid(True, ls=":")
                ax.set_title(f"{system}, {per_node(system, ppn)}")
                ax.set_xlabel("Total ranks")
                ax.set_ylabel("Speedup" if col == 0 else "")
        handles = [Line2D([], [], color=cbg.PALETTE[lab], lw=2, label=lab) for lab in labels]
        if size is None:
            # seaborn's default style order: solid line with circles first, dashed with crosses next
            handles += [Line2D([], [], color="0.3", marker=m, ls=ls, label=f"{gb} GB")
                        for gb, m, ls in zip(sizes, ["o", "X"], ["-", "--"])]
        handles += [Line2D([], [], color="k", ls="--", lw=1, label="Ideal" if size is None else "Ideal (clipped)")]
        fig.legend(handles=handles, loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False)
        fig.tight_layout()
        fig.savefig(out, dpi=200, bbox_inches="tight")
        plt.close(fig)
    sd.log(f"wrote {out}")


def cabana_figures(args):
    paths = args.cabana
    cbg_speedup_ppn(paths, args.out_dir / "cabanaghost-speedup-ppn.png")
    for size in sorted(cbg.load(paths, False, False)["Problem Size (GB)"].unique()):
        cbg_speedup_ppn(paths, args.out_dir / f"cabanaghost-speedup-ppn-{size}GB-linear.png", size=size)

    coarse = cbg_improvement(paths, with_fine=False)
    systems = sorted(coarse.System.unique())
    top = coarse.groupby("System").PPN.agg(["min", "max"])
    cbg_panels(coarse, "Ranks", args.out_dir / "cabanaghost-improvement-ranks.png",
               {s: f"{s}, {top.loc[s, 'min']}–{per_node(s, top.loc[s, 'max'])}" for s in systems},
               "Total ranks", "System")
    edge = coarse[coarse.PPN.isin([1, 2])]
    cbg_panels(edge, "Edge Length", args.out_dir / "cabanaghost-improvement-edge.png",
               {s: f"{s}, 1–{per_node(s, 2)}" for s in systems}, "Mean halo edge length (bytes)", "System")

    fine = cbg_improvement(paths, with_fine=True)
    for system in sorted(fine[fine.Label.str.endswith("(fine)")].System.unique()):
        f = fine[fine.System == system]
        sizes = sorted(f["Problem Size (GB)"].unique())
        cbg_panels(f, "Ranks", args.out_dir / f"cabanaghost-fine-{system.lower()}.png",
                   {gb: f"{system}, {gb} GB" for gb in sizes}, "Total ranks", "Problem Size (GB)",
                   style=None, sharey=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pingpong", nargs="+", default=[], help="PingPong CSVs, one or more per system")
    parser.add_argument("--credit-off", nargs="+", default=[],
                        help="PingPong CSVs whose CREDIT-off Send arm to add (their other arms are left out)")
    parser.add_argument("--with-raw", action="store_true",
                        help="also plot the no-packing ping-pong runs (st_raw is a simultaneous exchange)")
    parser.add_argument("--cabana", nargs="+", default=[], help="CabanaGhost CSVs, one or more per system")
    parser.add_argument("--out-dir", type=Path, default=Path("figures/paper"))
    args = parser.parse_args()
    if not (args.pingpong or args.cabana):
        parser.error("give --pingpong and/or --cabana CSVs")
    if args.credit_off and not args.pingpong:
        parser.error("--credit-off needs --pingpong")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.pingpong:
        pingpong_figures(args)
    if args.cabana:
        cabana_figures(args)


if __name__ == "__main__":
    main()
