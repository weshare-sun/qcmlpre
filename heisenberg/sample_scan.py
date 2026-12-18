"""Study batch-size effects on the same 4x4 J1-J2 RBM, independently of the main run."""
import csv
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits
import square

OUT = Path(__file__).resolve().parent / "样本数对照"
COUNTS = (32, 64, 128, 256, 512, 768)
TRAIN_COUNTS = (64, 128, 256, 512)
SEEDS = (8, 21, 42)
J2 = 0.5
STEPS = 100


def save(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def run():
    OUT.mkdir(exist_ok=True)
    bench, training = [], []
    square.STEPS = STEPS
    with threadpool_limits(limits=1):
        H, exact = square.hamiltonian(J2)
        for count in COUNTS:
            square.SAMPLES = count
            for n, seed in enumerate(SEEDS):
                r = square.benchmark(H, J2, seed)
                bench.append({"samples": count, **r})
                if count in TRAIN_COUNTS:
                    order = (square.sr, square.minsr) if n % 2 == 0 else (square.minsr, square.sr)
                    for solver in order:
                        _, row = square.train(H, exact, J2, seed, solver)
                        training.append({"samples": count, "steps": STEPS, **row})
                print(f"samples={count} seed={seed} complete", flush=True)
            save("updates.csv", bench)
            if training:
                save("training-time.csv", training)
    summary = []
    for count in COUNTS:
        entries = [r for r in bench if r['samples'] == count]
        sr = np.median([r['sr_ms'] for r in entries])
        msr = np.median([r['minsr_ms'] for r in entries])
        row = dict(samples=count, parameters=512, sr_ms=sr, minsr_ms=msr,
                   update_speedup=sr/msr,
                   max_update_relative_diff=max(r['relative_update_difference'] for r in entries))
        if count in TRAIN_COUNTS:
            a = [r for r in training if r['samples'] == count and r['method'] == 'SR']
            b = [r for r in training if r['samples'] == count and r['method'] == 'MinSR']
            row.update(sr_seconds=np.median([r['seconds'] for r in a]),
                       minsr_seconds=np.median([r['seconds'] for r in b]),
                       sr_error=np.median([r['relative_error'] for r in a]),
                       minsr_error=np.median([r['relative_error'] for r in b]))
            row['training_speedup'] = row['sr_seconds'] / row['minsr_seconds']
        else:
            row.update(sr_seconds='', minsr_seconds='', sr_error='', minsr_error='', training_speedup='')
        summary.append(row)
    save('summary.csv', summary)
    plot(summary)


def plot(summary):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.font_manager import fontManager
    fonts = {f.name for f in fontManager.ttflist}
    font = next((n for n in ('Microsoft YaHei', 'Noto Sans CJK SC') if n in fonts), 'DejaVu Sans')
    plt.rcParams.update({'font.family': font, 'font.size': 12, 'axes.unicode_minus': False,
                         'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout='constrained')
    for ax, rows, xkey, labels, ylabel in [
        (axes[0], summary, 'samples', ('sr_ms', 'minsr_ms'), '单次矩阵更新耗时（毫秒）'),
        (axes[1], [r for r in summary if r['sr_seconds'] != ''], 'samples',
         ('sr_seconds', 'minsr_seconds'), '100 步训练耗时（秒）')]:
        for key, label, color in zip(labels, ('SR', 'MinSR'), ('#8a552b', '#00798d')):
            ax.plot([r[xkey] for r in rows], [r[key] for r in rows], 'o-', lw=2.1,
                    label=label, color=color)
        ax.set(xlabel='每步样本数', ylabel=ylabel, yscale='log')
        ax.grid(axis='y', alpha=.2)
        ax.legend(frameon=False)
    fig.suptitle('4×4 受挫方格，512 参数；3 个种子中位数', color='#12364a')
    fig.savefig(OUT / 'sample-scan.png', dpi=190)


if __name__ == '__main__':
    run()
