"""Run the small-system SR/MinSR comparison and regenerate the talk figures."""
import csv
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from scipy.linalg import eigh
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh
from threadpoolctl import threadpool_limits


OUT = Path(__file__).resolve().parent
N, SAMPLES = 10, 64
SEEDS = (8, 21, 42)
CUTOFF, RATE, STEPS = 1e-5, 0.03, 100
indices = np.arange(2**N)
spins = (1 - 2 * ((indices[:, None] >> np.arange(N)) & 1)).astype(float)
flips = indices[:, None] ^ (1 << np.arange(N))
diagonal = -(spins * np.roll(spins, 1, axis=1)).sum(axis=1)


def initial_weights(hidden, rng):
    # Visible bias, hidden bias and couplings. Biases start at zero but are trainable.
    return np.r_[np.zeros(N + hidden), rng.normal(0, 0.1, (N, hidden)).ravel()]


def forward(theta, hidden):
    fields = spins @ theta[N + hidden:].reshape(N, hidden) + theta[N:N + hidden]
    logpsi = spins @ theta[:N] + np.logaddexp(fields, -fields).sum(axis=1)
    psi = np.exp(logpsi - logpsi.max())
    return psi / np.linalg.norm(psi), fields


def sample_batch(psi, fields, rng):
    ids = rng.choice(len(psi), SAMPLES, p=psi**2)
    v = spins[ids]
    t = np.tanh(fields[ids])
    derivatives = np.column_stack([v, t, (v[:, :, None] * t[:, None, :]).reshape(SAMPLES, -1)])
    energy = diagonal[ids] - psi[flips[ids]].sum(axis=1) / psi[ids]
    scale = np.sqrt(SAMPLES)
    return (derivatives - derivatives.mean(axis=0)) / scale, -(energy - energy.mean()) / scale


def pinv_times(matrix, vector):
    values, vectors = eigh(matrix, check_finite=False)
    keep = values > CUTOFF * values[-1]
    basis = vectors[:, keep]
    return basis @ ((basis.T @ vector) / values[keep])


def sr(A, b):
    return pinv_times(A.T @ A, A.T @ b)


def minsr(A, b):
    return A.T @ pinv_times(A @ A.T, b)


def timed_step(solver, A, b):
    direction = solver(A, b)  # warm up outside measurement
    times = []
    for _ in range(7):
        start = perf_counter()
        solver(A, b)
        times.append(1000 * (perf_counter() - start))
    return direction, np.median(times)


def benchmark():
    rows = []
    for hidden in (2, 8, 20, 40):
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            theta = initial_weights(hidden, rng)
            A, b = sample_batch(*forward(theta, hidden), rng)
            conventional, sr_ms = timed_step(sr, A, b)
            compact, minsr_ms = timed_step(minsr, A, b)
            diff = np.linalg.norm(compact - conventional) / np.linalg.norm(conventional)
            # A and both Gram matrices share singular directions; Gram eigenvalues are squared.
            reference = np.linalg.lstsq(A, b, rcond=np.sqrt(CUTOFF))[0]
            reference_diff = np.linalg.norm(compact - reference) / np.linalg.norm(reference)
            if max(diff, reference_diff) > 1e-7:
                raise ArithmeticError(f"Update mismatch for width {hidden}, seed {seed}")
            rows.append(dict(parameters=len(theta), samples=SAMPLES, seed=seed,
                             sr_ms=sr_ms, minsr_ms=minsr_ms, relative_update_difference=diff,
                             minsr_vs_direct_lstsq=reference_diff))
    return rows


def train():
    # Sparse Hamiltonian H = -sum Z_i Z_(i+1) - sum X_i with periodic boundaries.
    rows = np.r_[indices, np.repeat(indices, N)]
    cols = np.r_[indices, flips.ravel()]
    entries = np.r_[diagonal, -np.ones(flips.size)]
    H = coo_matrix((entries, (rows, cols)), shape=(len(indices), len(indices))).tocsr()
    exact = eigsh(H, k=1, which="SA", return_eigenvectors=False, v0=np.ones(len(indices)))[0]
    history, timings = [], []
    for index, seed in enumerate(SEEDS):
        methods = [("SR", sr), ("MinSR", minsr)]
        if index % 2:
            methods.reverse()
        for method, solver in methods:
            start = perf_counter()
            rng = np.random.default_rng(seed)
            hidden = 40
            theta = initial_weights(hidden, rng)
            for step in range(STEPS + 1):
                psi, fields = forward(theta, hidden)
                energy = psi @ (H @ psi)
                error = (energy - exact) / abs(exact)
                history.append(dict(seed=seed, method=method, step=step, energy=energy,
                                    exact_energy=exact, relative_energy_error=error))
                if step < STEPS:
                    A, b = sample_batch(psi, fields, rng)
                    theta += RATE * solver(A, b)
            timings.append(dict(seed=seed, method=method, steps=STEPS,
                                seconds=perf_counter()-start, final_relative_energy_error=error))
    return history, timings


def save_csv(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def plot_results(bench, history):
    candidates = ["Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "PingFang SC"]
    installed = {item.name for item in font_manager.fontManager.ttflist}
    chinese = next((name for name in candidates if name in installed), None)
    if chinese:
        plt.rcParams["font.family"] = chinese
    plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.unicode_minus": False})
    sizes = sorted({r["parameters"] for r in bench})
    fig, ax = plt.subplots(figsize=(7.5, 4.25), layout="constrained")
    for key, name, color in [("sr_ms", "SR", "#8a552b"), ("minsr_ms", "MinSR", "#006b75")]:
        medians = [np.median([r[key] for r in bench if r["parameters"] == size]) for size in sizes]
        ax.plot(sizes, medians, "o-", lw=2.6, ms=7, color=color, label=name)
    ax.set(xlabel="参数个数" if chinese else "Number of parameters",
           ylabel="一次矩阵更新耗时（毫秒）" if chinese else "Matrix update time (ms)",
           yscale="log", xticks=sizes)
    ax.grid(axis="y", alpha=.22)
    ax.legend(frameon=False)
    fig.savefig(OUT / "solve-time.png", dpi=220)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7.5, 4.25), layout="constrained")
    for method, color, style in [("SR", "#8a552b", "-"), ("MinSR", "#006b75", "--")]:
        errors = np.array([[100 * r["relative_energy_error"] for r in history
                            if r["seed"] == seed and r["method"] == method] for seed in SEEDS])
        steps = np.arange(STEPS + 1)
        ax.fill_between(steps, errors.min(axis=0), errors.max(axis=0), color=color, alpha=.12)
        ax.plot(steps, np.median(errors, axis=0), color=color, ls=style,
                lw=3 if method == "SR" else 2, label=method)
    ax.set(xlabel="训练步数" if chinese else "Training steps",
           ylabel="相对基态能量误差（%）" if chinese else "Relative ground-state energy error (%)", yscale="log")
    ax.grid(axis="y", alpha=.22)
    ax.legend(frameon=False)
    fig.savefig(OUT / "energy-error.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        bench = benchmark()
        history, timings = train()
    save_csv("updates.csv", bench)
    save_csv("energy.csv", history)
    save_csv("training-time.csv", timings)
    plot_results(bench, history)
    for size in sorted({r["parameters"] for r in bench}):
        group = [r for r in bench if r["parameters"] == size]
        print(size, "parameters | median milliseconds (SR, MinSR):",
              *(round(np.median([r[k] for r in group]), 4) for k in ("sr_ms", "minsr_ms")),
              "| max relative update difference:", max(r["relative_update_difference"] for r in group))
    for row in timings:
        print(row)
