"""Render the manuscript's SHAP figures at their printed column width."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from reviewer_reanalysis import FEATURES_FULL, LABEL, ROOT, SEED, TARGET, fit_full_rf, shap


def main() -> None:
    project = ROOT
    frame = pd.read_csv(project / "Dataset" / "Dataset_Analisis_KabKota.csv")
    for pillar in ("infrastruktur", "keterampilan", "pemberdayaan", "pekerjaan"):
        frame[f"delta_pilar_{pillar}"] = (
            frame[f"pilar_{pillar}_2024"] - frame[f"pilar_{pillar}_2023"]
        )
    features = frame[FEATURES_FULL]
    model = fit_full_rf(frame, frame[TARGET].to_numpy(), FEATURES_FULL)
    values = shap.TreeExplainer(model).shap_values(features)
    importance = np.abs(values).mean(axis=0)
    order = np.argsort(importance)
    prior = pd.read_csv(project / "output/tables/table4_shap_importance.csv")
    np.testing.assert_allclose(importance[order[::-1]], prior["Mean_abs_SHAP"], atol=0.00005, rtol=0)

    output = project / "output/figures"
    plt.rcParams.update({"font.family": "Times New Roman", "font.size": 8.5})
    np.random.seed(SEED)
    fig, (bar, swarm) = plt.subplots(1, 2, figsize=(6.67, 3.15), gridspec_kw={"width_ratios": [1, 1.2]})
    labels = [LABEL[FEATURES_FULL[i]] for i in order]
    bar.barh(np.arange(len(order)), importance[order], color="#1a6faf")
    bar.set_yticks(np.arange(len(order)), labels)
    bar.set(xlabel="Mean absolute SHAP (IMDI points)", title="(a) Global feature importance")
    bar.xaxis.set_major_locator(MaxNLocator(4))
    bar.grid(axis="x", alpha=0.25)
    plt.sca(swarm)
    shap.summary_plot(values, features, show=False, plot_size=None, max_display=len(order))
    swarm.set_yticklabels([])
    swarm.set(xlabel="SHAP value (IMDI points)", title="(b) SHAP distribution")
    swarm.xaxis.set_major_locator(MaxNLocator(5))
    bar.set_ylim(swarm.get_ylim())
    for axis in fig.axes:
        axis.tick_params(labelsize=8.5)
    fig.subplots_adjust(left=0.34, right=0.93, bottom=0.15, top=0.90, wspace=0.37)
    fig.savefig(output / "fig6_shap_summary_L4.png", dpi=400, facecolor="white")
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(6.67, 3.55))
    colors = frame["status_3t"].map({1: "#c0392b", 0: "#1a6faf"})
    for axis, index, panel in zip(axes.ravel(), order[-1:-5:-1], "abcd", strict=True):
        feature = FEATURES_FULL[index]
        axis.scatter(features[feature], values[:, index], c=colors, s=8, alpha=0.62, edgecolors="none")
        axis.axhline(0, color="0.5", linewidth=0.7, linestyle="--")
        axis.set_xlabel(f"({panel}) {LABEL[feature]}")
        axis.xaxis.set_major_locator(MaxNLocator(5))
        axis.yaxis.set_major_locator(MaxNLocator(4))
        axis.grid(alpha=0.2)
    for axis in axes[:, 0]:
        axis.set_ylabel("SHAP value (IMDI points)")
    legend = [Line2D([], [], marker="o", linestyle="none", color=color, label=label)
              for color, label in [("#c0392b", "3T areas"), ("#1a6faf", "Non-3T areas")]]
    fig.legend(handles=legend, loc="lower center", frameon=False, ncol=2)
    fig.subplots_adjust(left=0.11, right=0.98, bottom=0.18, top=0.96, wspace=0.27, hspace=0.49)
    fig.savefig(output / "fig7_shap_dependence_L4.png", dpi=400, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
