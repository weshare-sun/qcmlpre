# MinSR 小规模复现

量子计算与机器学习课程项目。我们复现了 Chen 和 Heyl 在 [Empowering deep neural quantum states through efficient optimization](https://doi.org/10.1038/s41567-024-02566-1)（Nature Physics，2024）中提出的 MinSR 更新方法，比较 SR 与 MinSR 的更新向量、基态能量误差和计算耗时。[原作者代码](https://github.com/ChenAo-Phys/MinSR)

## 运行

在仓库根目录执行以下命令。建议使用 Python 3.12 或 3.14，普通 CPU 即可运行。自旋构型由脚本生成，无需下载训练集。

```bash
python -m pip install -r requirements.txt
python ising/reproduce.py
```

[一维实验](ising/)对应课堂汇报。10 个自旋构成周期横场 Ising 链，网络有 450 个参数，每步抽样 64 次。两种方法从相同初值出发，各训练 100 步。三组配对实验的最终能量相对误差均低于 0.06%。在本机单线程 CPU 上，矩阵求解的中位耗时比约为 30，整个训练循环的中位耗时比约为 7.7。计时随硬件和运行环境变化。

## 二维补充实验

在 [4×4 海森堡方格](heisenberg/)上，用固定 Marshall 符号的受限玻尔兹曼机比较无受挫和受挫两种情形。原文采用 10×10 方格和深层网络，本项目检验的是缩小规模后的求解方法。

```bash
python heisenberg/square.py --steps 100
python heisenberg/square.py --steps 2000 --report-only
python heisenberg/sample_scan.py
```

训练步数可选 100、500 或 2000。加 `--report-only` 可根据已有 CSV 重绘图表。最后一条命令比较不同样本数的求解开销。

仓库附带原始实验记录。重新运行会刷新相应目录的结果。`updates.csv` 记录单步求解，`energy.csv` 记录能量轨迹，`training-time.csv` 记录完整训练耗时。相对误差按小数保存，精确对角化结果仅用于评估。
