# stream-triggering-data

Scripts and data for the experiments in the stream-triggering (ST) papers: the packing ping-pong
benchmark, CabanaGhost halo-exchange strong scaling, and aCG CG-solver strong scaling. The repository
only holds what new runs need. Older scripts and data (the SC and CLUSTER submissions, Tioga) are
in git history: `git log --diff-filter=D --name-only` lists what was removed, and
`git show a5ac4fd:<path>` brings back a file as it was before the 2026 clean-up.

## Commits cited here

This README, `plot-scripts/PingPong/pingpong-compare.py` and the committed `*.manifest.txt` and
`*.run-info.txt` files name commits of this repository (`a5ac4fd`, `e8aeb02`, `675543f`, and those the
runs were submitted from) that were made on the `feat-sc-paper-tweaks` branch. That branch was
squash-merged into `main` as PR #4, so they aren't in `main`'s history. Fetch them once, and every
`git show <sha>:<path>` here works as written:
```bash
git fetch origin pull/4/head:pr-4
```

## Layout

| Path | What it is |
|---|---|
| `systems/<system>.modules` | The software stack: one module list per system, loaded for every build and every job |
| `systems/<system>.sh` | Per-system settings (GPU architecture, compilers, libfabric, scheduler, install prefix) and the launch and submit functions, for Tuolumne and Frontier |
| `systems/versions.sh` | Pinned third-party sources (Silo, Kokkos, aws-ofi-nccl) and where the ST repositories come from |
| `systems/common.sh` | Helpers shared by everything above (cloning, logging, manifests, dry runs) |
| `systems/metis-spack.yaml` | METIS for aCG on Tuolumne, through Spack (install steps in its header). Frontier uses its `metis` module |
| `build-scripts/build.sh` | Builds the stack into one prefix and writes `<prefix>/manifest.txt` |
| `run-scripts/submit.sh` | Submits one experiment (one job per node count per repeat) |
| `run-scripts/presets.sh` | What `smoke` and `full` mean for each experiment and system |
| `run-scripts/<experiment>-job.sh` | The batch job of each experiment |
| `plot-scripts/<Exp>/out-to-csv.py` | Run directory to CSV |
| `plot-scripts/<Exp>/*-analysis.py` | CSV to the paper's figures and tables. `PingPong/pingpong-compare.py` plots one set of runs against another |
| `plot-scripts/paper-figures.py` | Ping-pong and CabanaGhost CSVs of several systems to side-by-side figures (`--help`). The ping-pong scripts plot the no-packing runs only with `--with-raw` (`pingpong_st_raw` is a simultaneous exchange, not a ping-pong) |
| `data/<Exp>/<SYSTEM>/` | The CSVs, each with the build manifest and run info it came from |

## Build

```bash
build-scripts/build.sh -s tuolumne [-p prefix] [-g dir-with-the-ST-repos] [component...]
```
The components are `silo kokkos st cabana cabanaghost acg pingpong` (the default), plus `ofi-nccl`,
which is opt-in. Third-party sources are cloned under `<prefix>/src` at the pinned commits. Our own
repositories are built in place from `-g` (default `$HOME/git`), and missing ones are cloned. aCG
needs METIS (`METIS_DIR`, default `<prefix>/metis`): on Tuolumne, install it there with
`systems/metis-spack.yaml`; on Frontier, the `metis` module in `frontier.modules` sets it.
`SD_DRY_RUN=1` prints every command instead of running it.

## Run, collect, plot

```bash
run-scripts/submit.sh -s tuolumne -x cabana-ghost -P smoke [-l label]
#   -> outputs/CabanaGhost/TUOLUMNE/<date>-smoke/{*.out, manifest.txt, run-info.txt, logs/}
python3 plot-scripts/CabanaGhost/out-to-csv.py outputs/CabanaGhost/TUOLUMNE/<label> data/CabanaGhost/TUOLUMNE/<label>.csv
python3 plot-scripts/CabanaGhost/scaling-analysis.py data/CabanaGhost/TUOLUMNE/<label>.csv --out-dir figures/
```
`outputs/` and `*.png` are gitignored. Commit the CSV together with the run's `manifest.txt` and
`run-info.txt`, renamed to `<label>.manifest.txt` and `<label>.run-info.txt`, so every CSV can be traced to the commits and modules it was built
from. The parsers need only python3's standard library, so they can run on the cluster. The
analysis scripts need `plot-scripts/python-requirements.txt`.

Every job writes, for each run, a `Test: ...` line, the program's output, and then `Exit: <code>`.
The parsers report runs that failed (a nonzero `Exit:`) or printed no timing, and leave them out.
A run with its timing but no `Exit:` line (the job died after it) is kept.

## CSV formats

All columns are PascalCase, lines end in LF, there's one file per batch of runs, and existing files
are never overwritten.

| Experiment | Columns |
|---|---|
| PingPong | `GPU,Backend,Buffering,IPC,Iters,Items,Time,Run` (Time: seconds for all round trips; Items: ints) |
| CabanaGhost | `System,GPU,Backend,Buffering,Memory,Nodes,PPN,Size,Iters,SetupTime,SolveTime,Run` |
| aCG times | `System,GPU,Backend,Nodes,PPN,Matrix,SolveTime,Run` |
| aCG MPI stats | `System,Nodes,PPN,Matrix,Rank,MsgsSentPerIter,MsgsRecvPerIter,BytesSentPerIter,BytesRecvPerIter,TotalBytesSent,TotalBytesRecv,Backend,Run` |

Backends: PingPong `cxi-coarse`, `cxi-fine`, `cxi-coarse-no-credit`, `mpi`, `ipc` (raw runs have
Buffering `raw`). CabanaGhost `cxi` or `mpi`, with Buffering `sb` (Send) or `db` (Rsend) and Memory
`coarse` or `fine`. aCG `mpi`, `mpi-no-ipc` (Cray MPICH with GPU IPC and the eager protocol off),
`st` and `rccl`.

## Which data is current

One batch per experiment and system: the latest complete one. Superseded, partial and diagnostic
batches are removed once their replacement is in, and stay in git history; the Tuolumne ones removed
on 2026-11-29 (CabanaGhost `2026-11-11-full` and `2026-11-20-sdma`, aCG `2026-11-24-full`, ping-pong
`2026-10-15-develop` and `2026-10-16-patch1`) are at commit `e8aeb02`
(`git show e8aeb02:data/<Exp>/TUOLUMNE/<file>`). The four Frontier CabanaGhost batches merged into `2026-11-29-full` (`2026-11-28-full`,
`2026-11-29-512-r1`, `2026-11-29-1024-r1`, `2026-11-29-512-1024-r2-5`) and the two 1-64-node sweeps it
replaces (`2026-11-26-sweep64`, `2026-11-28-sweep64`) are at commit `675543f`. So are the Frontier ping-pong batches that
`2026-11-27-full-ipc` replaces (`2026-11-25-full`, `2026-11-27-full`).

| Experiment | System | Label | Notes |
|---|---|---|---|
| PingPong | Tuolumne | `2026-11-11-full` | 5 trials, 4 B–1 GiB |
| CabanaGhost | Tuolumne | `2026-11-22-full` | `gol -w` (`CBG_WARMUP=1`): one-time communication costs stay out of the solve time. Submitted as `2026-11-22-warmup`. 128N-r4 and 256N-r1 missing (killed); 4 repeats there was judged enough |
| aCG | Tuolumne | `2026-11-28-full` | 1200/1200 runs; `rccl` with the aCG mask fix and LC's fast-env settings |
| CabanaGhost | Frontier | `2026-11-29-full` | 1-1024 nodes, 5 repeats, coarse and fine: 2199 runs. Merged from four batches (1-256 nodes ran 11-28; 512/1024 needed `--gpu-counters=0`, OLCF known issue OLCFDEV-1890); one 2.7× outlier run removed (30 GB Rsend, 1024 nodes × 8, repeat 3, so that point has 4 runs). Details in `2026-11-29-full.run-info.txt` |
| PingPong | Frontier | `2026-11-27-full-ipc` | 5 trials, 4 B–1 GiB; every test of the earlier Frontier batches plus `ipc` (direct HIP IPC, on-node reference). ST library built from `30d6afc`, the benchmark from `493e70b`; the library code is the same as in CabanaGhost `2026-11-29-full` (`493e70b`: the two commits between change only the benchmark) |
| PingPong | Frontier | `2026-11-30-credit-off` | 3 trials, off-node, 4 B–128 KiB: ST Send with `MPIA_ST_DISABLE_CREDIT=1` (`cxi-coarse-no-credit`), with normal Send and Rsend from the same jobs as the control. Shows CREDIT is ST Send's whole gap over Rsend |

## How the tables are computed

Speedup is against the **minimum** single-GPU Cray MPICH solve time. That's how the paper's Tables III
and IV were computed (they reproduce exactly from the paper-era data, `git show a5ac4fd:data/...`),
although its text says the mean (`--base-stat mean`). The tables print mean ± **95% CI**. The paper
printed the standard deviation, which is kept in `table3.csv`/`table4.csv`. Fine-grained memory
(Frontier) is compared with coarse by `CabanaGhost/scaling-analysis.py --memory-check` and plotted as
its own variant (`--with-fine`). The paper's Frontier rows pooled the two; the current data isn't
pooled, since fine is slower than coarse in most configurations.
