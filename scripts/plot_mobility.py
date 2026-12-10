"""Draw log-ratio residuals for the 500 largest observed inter-area flows."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import FancyArrowPatch

from complex_networks.mobility import (
    fit_gravity,
    flow_matrix,
    haversine_matrix,
    radiation_matrix,
    read_mobility,
)


def residual_map():
    areas, flows = read_mobility()
    coordinates = areas[["lat", "lon"]].to_numpy(dtype=float)
    population = areas["population"].to_numpy(dtype=float)
    distance = haversine_matrix(coordinates)
    between = flow_matrix(areas.index, flows)
    np.fill_diagonal(between, 0)
    _, gravity = fit_gravity(population, distance, between)
    radiation = radiation_matrix(population, distance, between.sum(axis=1))

    SCALE = 1.5
    TOP_N = 500
    VMAX = 1.5
    CURVATURE = 0.18
    MIN_LW, MAX_LW = 0.55 * SCALE, 2.6 * SCALE
    ARROW_SCALE = 5.0 * SCALE
    CMAP_NAME = "RdBu_r"

    xy = coordinates[:, ::-1]
    aspect = 1.0 / np.cos(np.deg2rad(coordinates[:, 0].mean()))

    top_flat = np.argsort(between.ravel())[-TOP_N:]
    origins, destinations = np.unravel_index(top_flat, between.shape)
    obs_top = between[origins, destinations]
    flow_share = 100.0 * obs_top.sum() / between.sum()

    node_areas = (10.0 + 130.0 * np.sqrt(population / population.max())) * (SCALE**1.5)
    node_radii = np.sqrt(node_areas / np.pi)

    log_obs = np.log10(obs_top)
    lw_norm = (log_obs - log_obs.min()) / (log_obs.max() - log_obs.min())
    linewidths = MIN_LW + (MAX_LW - MIN_LW) * lw_norm
    alphas = 0.45 + 0.45 * lw_norm

    cmap = plt.get_cmap(CMAP_NAME)
    norm = TwoSlopeNorm(vmin=-VMAX, vcenter=0.0, vmax=VMAX)

    panels = [
        ("Gravity vs. Data", gravity),
        ("Radiation vs. Data", radiation),
    ]

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(9.0 * SCALE, 6.8 * SCALE),
        sharex=True,
        sharey=True,
        facecolor="white",
        gridspec_kw={"wspace": 0.02},
    )

    for ax, (title, model) in zip(axes, panels):
        residuals_top = np.log10(model[origins, destinations] / obs_top)

        for i, j, res, lw, alpha in zip(origins, destinations, residuals_top, linewidths, alphas):
            arrow = FancyArrowPatch(
                posA=xy[i],
                posB=xy[j],
                connectionstyle=f"arc3,rad={CURVATURE}",
                arrowstyle="-|>",
                mutation_scale=ARROW_SCALE + 1.2 * (lw - MIN_LW),
                linewidth=lw,
                color=cmap(norm(np.clip(res, -VMAX, VMAX))),
                alpha=alpha,
                shrinkA=node_radii[i] + 0.5,
                shrinkB=node_radii[j] + 1.0,
                zorder=2,
            )
            ax.add_patch(arrow)

        ax.scatter(
            xy[:, 0],
            xy[:, 1],
            s=node_areas,
            c="#2b2d42b7",
            edgecolors="white",
            linewidths=0.7 * SCALE,
            zorder=3,
        )

        ax.set_title(title, fontsize=14 * SCALE, fontweight="bold", pad=8 * SCALE)
        ax.set_aspect(aspect)
        ax.set_facecolor("white")
        ax.axis("off")

    axes[0].set_xlim(xy[:, 0].min() - 0.4, xy[:, 0].max() + 0.4)
    axes[0].set_ylim(xy[:, 1].min() - 0.35, xy[:, 1].max() + 0.45)

    fig.subplots_adjust(left=0.02, right=0.98, top=0.87, bottom=0.14, wspace=0.02)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cax = fig.add_axes([0.16, 0.085, 0.68, 0.026])
    cbar = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cbar.set_label(
        r"Log-ratio residual  $\log_{10}(\hat{T}_{ij} / T_{ij})$   [blue = underpredicted, red = overpredicted]",
        fontsize=10.5 * SCALE,
        labelpad=8,
    )
    cbar.set_ticks([-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5])
    cbar.set_ticklabels(
        [
            "-1.5\n(0.03×)",
            "-1.0\n(0.1×)",
            "-0.5\n(0.3×)",
            "0\n(exact)",
            "+0.5\n(3×)",
            "+1.0\n(10×)",
            "+1.5\n(30×)",
        ]
    )
    cbar.ax.tick_params(labelsize=9.5 * SCALE)

    fig.suptitle(
        f"Spatial Residuals on Italy's Top {TOP_N} Inter-Area Mobility Corridors ({flow_share:.1f}% of Total Flow)",
        fontsize=15 * SCALE,
        fontweight="bold",
        y=0.96,
    )

    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("build/italian_mobility_residuals.png"))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig = residual_map()
    fig.savefig(args.output, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
