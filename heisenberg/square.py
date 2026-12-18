"""4x4 Heisenberg antiferromagnet: dense SR vs MinSR on identical RBM states."""
import csv
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh
from scipy.linalg import eigh
from threadpoolctl import threadpool_limits

OUT = Path(__file__).resolve().parent
L, N, HIDDEN, SAMPLES, STEPS = 4, 16, 32, 128, 100
SEEDS, COUPLINGS = (8, 21, 42), (0., 0.5)
RATE, CUTOFF = 0.05, 1e-4
# The 8-up, 8-down sector. Bit 1 denotes a down spin.
basis = np.array([k for k in range(2**N) if k.bit_count() == N//2])
spins = (1 - 2*((basis[:, None] >> np.arange(N)) & 1)).astype(float)
sub_a = [i for i in range(N) if (i//L + i%L) % 2 == 0]
marshall = spins[:, sub_a].prod(axis=1)


def hamiltonian(j2):
    # One representative of each undirected bond on a 4x4 torus.
    rows, cols, vals = [], [], []
    diag = np.zeros(len(basis))
    for i in range(N):
        y, x = divmod(i, L)
        for dx, dy, coupling in [(1, 0, 1.), (0, 1, 1.), (1, 1, j2), (-1, 1, j2)]:
            if not coupling:
                continue
            j = ((y+dy) % L)*L + (x+dx) % L
            zz = spins[:, i] * spins[:, j]
            diag += coupling * zz / 4
            r = np.flatnonzero(zz < 0)
            rows.append(r)
            cols.append(np.searchsorted(basis, basis[r] ^ (1 << i) ^ (1 << j)))
            vals.append(np.full(len(r), coupling / 2))
    rows.append(np.arange(len(basis)))
    cols.append(rows[-1])
    vals.append(diag)
    H = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols)))).tocsr()
    # The uniform vector is the m=0 member of the maximal-spin multiplet.
    assert (H-H.T).nnz == 0 and np.allclose(H @ np.ones(len(basis)), 8*(1+j2))
    e, v = eigsh(H, k=1, which="SA", v0=np.random.default_rng(1).normal(size=len(basis)))
    assert np.linalg.norm(H @ v[:, 0] - e[0]*v[:, 0]) < 1e-9
    return H, e[0]


def state(weights):
    fields = spins @ weights
    log_amp = np.log(np.cosh(fields)).sum(axis=1)
    psi = marshall * np.exp(log_amp - log_amp.max())
    return psi / np.linalg.norm(psi), fields


def batch(psi, fields, hpsi, rng):
    idx = rng.choice(len(psi), SAMPLES, p=psi**2)
    O = (spins[idx, :, None] * np.tanh(fields[idx])[:, None, :]).reshape(SAMPLES, -1)
    local = hpsi[idx] / psi[idx]
    return (O - O.mean(axis=0))/np.sqrt(SAMPLES), (local.mean() - local)/np.sqrt(SAMPLES)


def solve(matrix, rhs):
    val, vec = eigh(matrix, check_finite=False)
    keep = val > CUTOFF * val[-1]
    Q = vec[:, keep]
    return Q @ ((Q.T @ rhs)/val[keep])


def sr(A, b):
    return solve(A.T @ A, A.T @ b)


def minsr(A, b):
    return A.T @ solve(A @ A.T, b)


def initial(seed):
    rng = np.random.default_rng(seed)
    return rng.normal(0, .08, (N, HIDDEN)), rng


def benchmark(H, j2, seed):
    weights, rng = initial(seed)
    psi, fields = state(weights)
    A, b = batch(psi, fields, H @ psi, rng)
    s, m = sr(A, b), minsr(A, b)  # warm up
    ref = np.linalg.lstsq(A, b, rcond=np.sqrt(CUTOFF))[0]
    diff = np.linalg.norm(m-s)/np.linalg.norm(s)
    ref_diff = np.linalg.norm(m-ref)/np.linalg.norm(ref)
    assert max(diff, ref_diff) < 1e-7
    times = {sr: [], minsr: []}
    for i in range(7):
        for solver in ([sr, minsr] if i % 2 == 0 else [minsr, sr]):
            t0 = perf_counter()
            solver(A, b)
            times[solver].append((perf_counter()-t0)*1000)
    return dict(j2=j2, seed=seed, sr_ms=np.median(times[sr]), minsr_ms=np.median(times[minsr]),
                relative_update_difference=diff, minsr_vs_lstsq=ref_diff)


def train(H, exact, j2, seed, solver):
    key = dict(j2=j2, seed=seed, method='SR' if solver is sr else 'MinSR')
    trajectory = []
    start = perf_counter()
    weights, rng = initial(seed)
    for step in range(STEPS+1):
        psi, fields = state(weights)
        hpsi = H @ psi
        energy = psi @ hpsi
        err = (energy - exact)/abs(exact)
        trajectory.append(dict(**key, step=step, energy_per_site=energy/N,
                               exact_per_site=exact/N, relative_error=err))
        if step < STEPS:
            A, b = batch(psi, fields, hpsi, rng)
            weights += RATE * solver(A, b).reshape(weights.shape)
    seconds = perf_counter() - start
    assert np.isfinite(err) and err >= -1e-12
    return trajectory, dict(**key, seconds=seconds, energy_per_site=energy/N,
                            exact_per_site=exact/N, relative_error=err)


def save(name, rows):
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def run():
    history, timings, bench = [], [], []
    for j2 in COUPLINGS:
        H, exact = hamiltonian(j2)
        for i, seed in enumerate(SEEDS):
            bench.append(benchmark(H, j2, seed))
            for solver in ([sr, minsr] if i%2 == 0 else [minsr, sr]):
                rows, result = train(H, exact, j2, seed, solver)
                print(result)
                history.extend(rows)
                timings.append(result)
        save("energy.csv", history)
        save("training-time.csv", timings)
        save("updates.csv", bench)
    return history, timings, bench


def report():
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt, font_manager
    from matplotlib.lines import Line2D

    def read(name):
        with (OUT / name).open(encoding="utf-8-sig") as stream:
            return [{k: (v if k == "method" else float(v)) for k, v in r.items()}
                    for r in csv.DictReader(stream)]

    bench, timings, history = [read(n) for n in ("updates.csv", "training-time.csv", "energy.csv")]
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    zh = next((f for f in ["Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC"] if f in fonts), None)
    ink, colors = "#12364A", ["#905125", "#00798D"]
    plt.rcParams.update({"font.family": zh or "DejaVu Sans", "font.size": 15,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.labelcolor": ink, "text.color": ink, "axes.edgecolor": ink,
                         "xtick.color": ink, "ytick.color": ink})
    fig, ax = plt.subplots(figsize=(7.8, 4.3), layout="constrained")
    summary = []
    for j2, color in zip(COUPLINGS, colors):
        tests = [r for r in bench if r["j2"] == j2]
        row = dict(j2=j2, steps=STEPS)
        curves = []
        for method in ["SR", "MinSR"]:
            prefix = method.lower()
            times = [r for r in timings if r["j2"] == j2 and r["method"] == method]
            row["exact_per_site"] = times[0]["exact_per_site"]
            for field in ["energy_per_site", "relative_error", "seconds"]:
                row[prefix+"_"+field] = np.median([r[field] for r in times])
            row[prefix+"_ms"] = np.median([r[prefix+"_ms"] for r in tests])
            curves.append(np.array([[r["energy_per_site"] for r in history if r["j2"] == j2
                                     and r["method"] == method and r["seed"] == seed] for seed in SEEDS]))
        for field in ("seconds", "ms"):
            row["speedup_"+field] = row["sr_"+field] / row["minsr_"+field]
        row["max_step_relative_diff"] = max(r["relative_update_difference"] for r in tests)
        row["max_paired_energy_gap_per_site"] = np.max(np.abs(curves[0] - curves[1]))
        summary.append(row)
        e0 = row["exact_per_site"]
        err = (np.array(curves) - e0)*100/abs(e0)
        x = np.arange(STEPS+1)
        ax.fill_between(x, err[1].min(axis=0), err[1].max(axis=0), color=color, alpha=.12)
        ax.plot(x, np.median(err[1],axis=0), color=color, lw=2.4)
        ax.plot(x, np.median(err[0],axis=0), "o", markevery=STEPS//10, ms=6.5, mew=1.7,
                color=color, mfc="white")
        ax.text(STEPS*1.04, row["minsr_relative_error"]*100,
                f'{row["minsr_relative_error"]:.2%}', va="center", color=color, weight="bold")
    save("summary.csv", summary)
    ax.set(yscale="log", xlim=(-STEPS*.02, STEPS*1.25), xticks=np.arange(6)*STEPS//5,
           xlabel="训练步数" if zh else "Training steps", ylabel="相对能量误差（%）" if zh else "Relative error (%)")
    ticks = [1, 2, 5, 10, 20, 50]
    if ax.get_ylim()[0] < 1:
        ticks.insert(0, 0.5)
    ax.set_yticks(ticks)
    ax.yaxis.set_major_formatter("{x:g}")
    ax.grid(axis="y", alpha=.2)
    handles = [Line2D([], [], color=c, lw=3, label=fr"$J_2/J_1={j:g}$") for j,c in zip(COUPLINGS, colors)]
    handles += [Line2D([],[],color=ink,ls="none",marker="o",mfc="white",mew=1.7,label="SR"),
                Line2D([], [], color=ink, lw=2.4, label="MinSR")]
    ax.legend(handles=handles, ncol=2, frameon=False, loc="upper right", fontsize=14)
    fig.savefig(OUT / "energy-error.png", dpi=190)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7.8, 4.3), layout="constrained")
    for i, (method, color) in enumerate(zip(["SR","MinSR"], colors)):
        ts = [r[method.lower()+"_seconds"] for r in summary]
        bars = ax.barh(np.arange(2)+.32*(i-.5), ts, height=.27, color=color, label=method)
        ax.bar_label(bars, fmt="%.3f", padding=6, color=color, weight="bold")
    ax.set_yticks(np.arange(2), [fr"$J_2/J_1={j:g}$" for j in COUPLINGS])
    ax.set_xlabel(f"{STEPS} 步训练耗时（秒）" if zh else f"Training time for {STEPS} steps (s)")
    ax.set_xlim(0, max(r["sr_seconds"] for r in summary)*1.25)
    ax.invert_yaxis()
    ax.legend(ncol=2, loc="lower center", bbox_to_anchor=(.5, 1), frameon=False)
    fig.savefig(OUT / "training-time.png", dpi=190)
    plt.close(fig)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, choices=[100, 500, 2000], default=100)
    parser.add_argument("--report-only", action="store_true", help="Use saved CSVs without re-training")
    args = parser.parse_args()
    STEPS = args.steps
    if STEPS != 100:
        OUT = OUT / f"{STEPS}steps"
        OUT.mkdir(exist_ok=True)
    if not args.report_only:
        with threadpool_limits(limits=1):
            run()
    report()
