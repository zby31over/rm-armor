"""兜底算例：重心位置对俯仰姿态控制品质的影响。

依据 `文献调研报告-行程安排.md` v3.1 第 4 节兜底公式（XFLR5 不可用时使用）：

    Cm_alpha ~= (x_cg - x_ac) * CL_alpha      x_ac = 0.25c, CL_alpha = 2*pi（薄翼理论）
    K_n       = x_ac - x_cg                   静稳定裕度（简化 x_np ~= x_ac）

闭环二阶俯仰短周期（PD 控制）：
    theta'' = (M_alpha - M_delta*Kp)*theta + (M_q - M_delta*Kd)*theta' + M_delta*Kp*theta_cmd
    delta   = Kp*(theta_cmd - theta) - Kd*theta'

网格搜索 Kp/Kd，目标 = 超调 + 0.30*|delta|峰值（控制量惩罚）。
纯 numpy 数值积分，不依赖 XFLR5 / Matlab / scipy。

运行：cd D:/python_demo/flight_dynamics && python fallback.py
产出：table1_stability.csv, table2_gains.csv, fig1_cm_alpha.png, fig2_margin.png, fig3_tuning.png
"""
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

X_CG = [0.20, 0.25, 0.30, 0.35, 0.40]
X_AC = 0.25
CL_ALPHA = 2 * np.pi
M_DELTA = 6.0
M_Q = -0.8
M_ALPHA_SCALE = 8.0
KP_GRID = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]
KD_GRID = [0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0]
PENALTY = 0.30


def step_response(kp, kd, m_alpha, dt=0.005, T=8.0):
    a = m_alpha - M_DELTA * kp
    b = M_Q - M_DELTA * kd
    c = M_DELTA * kp
    th, om = 0.0, 0.0
    peak = 0.0
    peak_delta = 0.0
    for _ in range(int(T / dt)):
        acc = a * th + b * om + c
        om += acc * dt
        th += om * dt
        if th > peak:
            peak = th
        d = kp * (1.0 - th) - kd * om
        if abs(d) > peak_delta:
            peak_delta = abs(d)
    return peak, peak_delta


def main():
    rows, gains = [], []
    for x in X_CG:
        cm_alpha = (x - X_AC) * CL_ALPHA
        kn = X_AC - x
        m_alpha = M_ALPHA_SCALE * cm_alpha
        best = None
        for kp in KP_GRID:
            for kd in KD_GRID:
                ov, pd = step_response(kp, kd, m_alpha)
                score = ov + PENALTY * pd
                if best is None or score < best[4]:
                    best = (kp, kd, ov, pd, score)
        rows.append((x, cm_alpha, kn, m_alpha))
        gains.append((x, best[0], best[1], best[2], best[3]))
        print(f"x_cg={x:.2f}  Cm_alpha={cm_alpha:+.4f}  K_n={kn:+.3f}  "
              f"best Kp={best[0]:.1f} Kd={best[1]:.1f} "
              f"overshoot={best[2]:.4f} peak_delta={best[3]:.3f}")

    with open("table1_stability.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["x_cg_over_c", "Cm_alpha_per_rad", "Kn", "M_alpha"])
        w.writerows(rows)
    with open("table2_gains.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["x_cg_over_c", "best_Kp", "best_Kd", "overshoot", "peak_delta"])
        w.writerows(gains)

    xs = [r[0] for r in rows]
    plt.figure()
    plt.plot(xs, [r[1] for r in rows], "o-")
    plt.xlabel("x_cg / c"); plt.ylabel("Cm_alpha"); plt.grid()
    plt.savefig("fig1_cm_alpha.png", dpi=110)

    plt.figure()
    plt.plot(xs, [r[2] for r in rows], "o-", color="tab:red")
    plt.axhline(0, ls="--", color="gray")
    plt.xlabel("x_cg / c"); plt.ylabel("Kn (static margin)"); plt.grid()
    plt.savefig("fig2_margin.png", dpi=110)

    plt.figure()
    plt.plot([g[0] for g in gains], [g[3] for g in gains], "o-", color="tab:green")
    plt.xlabel("x_cg / c"); plt.ylabel("min overshoot"); plt.grid()
    plt.savefig("fig3_tuning.png", dpi=110)
    print("已出 3 图 2 表")


main()
