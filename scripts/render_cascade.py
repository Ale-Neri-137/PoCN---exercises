"""Render the edge-overload cascade on a soft random geometric graph."""

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter, FuncAnimation
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, to_rgba
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import pdist


def largest_component(n, edges):
    rows, cols = edges.T
    matrix = coo_matrix((np.ones(len(edges)), (rows, cols)), shape=(n, n))
    _, labels = connected_components(matrix, directed=False)
    return labels == np.bincount(labels).argmax()


def spatial_graph(n, seed, mean_degree=4.5, beta=3.8):
    """Draw a soft geometric graph in a unit-area disk and keep its largest component."""
    rng = np.random.default_rng(seed)
    radius = np.sqrt(rng.uniform(size=n)) / math.sqrt(math.pi)
    angle = rng.uniform(0, 2 * math.pi, n)
    positions = np.column_stack((radius * np.cos(angle), radius * np.sin(angle)))
    integral = (2 * math.pi / beta) / math.sin(2 * math.pi / beta)
    scale = math.sqrt(mean_degree / (n * math.pi * integral))
    distances = pdist(positions)
    keep = rng.uniform(size=len(distances)) < 1 / (1 + (distances / scale) ** beta)
    sources, targets = np.triu_indices(n, k=1)
    edges = np.column_stack((sources[keep], targets[keep])).astype(np.int32)

    component = largest_component(n, edges)
    labels = np.cumsum(component) - 1
    edges = edges[component[edges].all(axis=1)]
    return positions[component], labels[edges]


def edge_loads(n, edges):
    """Exact, unnormalised betweenness in the input edge order."""
    try:
        import graph_tool.all as gt
    except ImportError:
        from igraph import Graph

        graph = Graph(n=n, edges=edges.tolist(), directed=False)
        return graph.edge_betweenness(directed=False)

    graph = gt.Graph(directed=False)
    graph.add_vertex(n)
    graph.add_edge_list(edges)
    _, values = gt.betweenness(graph, norm=False)
    return values.a.copy()


def cascade(n, edges, alpha):
    """Trip the busiest edge, then remove all overloaded edges in each wave."""
    if not len(edges):
        raise ValueError("the sampled graph has no edges")
    initial_load = np.asarray(edge_loads(n, edges), dtype=float)
    capacity = (1 + alpha) * initial_load
    alive = np.ones(len(edges), dtype=bool)
    rounds = [
        (alive.copy(), np.empty(0, dtype=int), initial_load / capacity, largest_component(n, edges))
    ]
    failed = np.array([np.argmax(initial_load)])
    while len(failed):
        alive[failed] = False
        load = np.zeros(len(edges))
        component = np.zeros(n, dtype=bool)
        if alive.any():
            load[alive] = edge_loads(n, edges[alive])
            component = largest_component(n, edges[alive])
        rounds.append((alive.copy(), failed, load / capacity, component))
        failed = np.flatnonzero(alive & (load > capacity + 1e-9))
    return rounds


def render(pos, edges, rounds, output, seed, dpi):
    n_nodes, n_edges = len(pos), len(edges)
    fps = 18
    fade_frames, fade_window = 32, 0.28
    lw_scale = math.sqrt(2000.0 / max(n_nodes, 400))
    base_lw = 0.50 * lw_scale

    stress_cmap = LinearSegmentedColormap.from_list(
        "stress", ["#d8e0e8", "#94a6b8", "#236875", "#d97724"]
    )
    scar_rgba = np.array(to_rgba("#f1f5f9"))
    island_rgba = np.array(to_rgba("#e5ebf1"))

    def state_style(state):
        """Line appearance at one settled cascade state."""
        alive_mask, _, ratio_vec, gc_nodes_mask = state
        r = np.clip(ratio_vec, 0.0, 1.0)
        cols = stress_cmap(r)
        lws = np.full(n_edges, base_lw) * (0.72 + 1.55 * (r**1.45))

        dead = ~alive_mask
        cols[dead] = scar_rgba
        lws[dead] = 0.22 * lw_scale

        gc_e = gc_nodes_mask[edges[:, 0]] & gc_nodes_mask[edges[:, 1]]
        isl = alive_mask & ~gc_e
        cols[isl] = island_rgba
        lws[isl] = base_lw * 0.65
        return cols, lws

    # The return to the intact drawing closes the visual loop.
    init_cols, init_lws = state_style(rounds[0])
    end_cols, end_lws = state_style(rounds[-1])

    # Stagger the return from left to right across the disk.
    heal_rng = np.random.default_rng(seed + 99)
    max_start = 1.0 - fade_window
    edge_mid_x = 0.5 * (pos[edges[:, 0], 0] + pos[edges[:, 1], 0])
    norm_x = (edge_mid_x - edge_mid_x.min()) / (edge_mid_x.max() - edge_mid_x.min() + 1e-9)
    heal_start = max_start * (0.75 * norm_x + 0.25 * heal_rng.uniform(0.0, 1.0, size=n_edges))

    # Edges in the final largest component fade for the full return sequence.
    alive_end, _, _, gc_end = rounds[-1]
    still_live = alive_end & gc_end[edges[:, 0]] & gc_end[edges[:, 1]]
    heal_start[still_live] = 0.0
    heal_dur = np.where(still_live, 1.0, fade_window)

    # Schedule entries: ("cascade", k0, k1, t) or ("heal", p)
    schedule = [("cascade", 0, 0, 0.0)] * 16
    for k in range(len(rounds) - 1):
        n_sub = 10 if k == 0 else 5
        for s in range(n_sub):
            schedule.append(("cascade", k, k + 1, s / max(n_sub - 1, 1)))
    schedule.extend([("cascade", len(rounds) - 1, len(rounds) - 1, 1.0)] * 26)

    # Omit the final frame so the loop joins the intact network smoothly
    for s in range(1, fade_frames):
        schedule.append(("heal", s / fade_frames))

    segments = pos[edges]
    radius = 1 / math.sqrt(math.pi)

    fig, ax = plt.subplots(figsize=(6.3, 6.3), facecolor="white")
    ax.set_facecolor("white")
    pad = 0.03
    ax.set_xlim(-radius - pad, radius + pad)
    ax.set_ylim(-radius - pad, radius + pad)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)

    main_lc = LineCollection(segments, capstyle="round", zorder=2)
    halo_lc = LineCollection([], colors="#ef4444", capstyle="round", zorder=4)
    core_lc = LineCollection([], colors="#dc2626", capstyle="round", zorder=5)
    for lc in (main_lc, halo_lc, core_lc):
        ax.add_collection(lc)

    def update(frame_idx):
        entry = schedule[frame_idx]

        if entry[0] == "heal":
            p = entry[1]
            u = np.clip((p - heal_start) / heal_dur, 0.0, 1.0)
            u = u * u * (3.0 - 2.0 * u)  # Smoothstep easing

            colors = (1.0 - u[:, None]) * end_cols + u[:, None] * init_cols
            lws = (1.0 - u) * end_lws + u * init_lws

            main_lc.set_color(colors)
            main_lc.set_linewidths(lws)
            halo_lc.set_segments([])
            core_lc.set_segments([])
            return main_lc, halo_lc, core_lc

        _, k0, k1, t = entry
        alive0, _, r0, gc_n0 = rounds[k0]
        alive1, tripping, r1, gc_n1 = rounds[k1]

        gc_e0 = gc_n0[edges[:, 0]] & gc_n0[edges[:, 1]]
        gc_e1 = gc_n1[edges[:, 0]] & gc_n1[edges[:, 1]]

        r_interp = np.clip((1.0 - t) * r0 + t * r1, 0.0, 1.0)
        colors = stress_cmap(r_interp)
        lws = np.full(n_edges, base_lw) * (0.72 + 1.55 * (r_interp**1.45))

        dead_before = ~alive0
        colors[dead_before] = scar_rgba
        lws[dead_before] = 0.22 * lw_scale

        was_isl = alive0 & ~gc_e0
        colors[was_isl] = island_rgba
        lws[was_isl] = base_lw * 0.65

        newly_isl = alive1 & gc_e0 & ~gc_e1
        if np.any(newly_isl):
            colors[newly_isl] = (1.0 - t) * colors[newly_isl] + t * island_rgba
            lws[newly_isl] = (1.0 - t) * lws[newly_isl] + t * (base_lw * 0.65)

        if len(tripping):
            colors[tripping] = (1.0 - t) * colors[tripping] + t * scar_rgba
            lws[tripping] = (1.0 - t) * lws[tripping] + t * 0.22 * lw_scale

            flare = math.sin(math.pi * min(1.0, (t + 0.14) / 1.14)) ** 1.3
            boost = 2.0 if k0 == 0 else 1.0
            trip_segs = segments[tripping]

            halo_lc.set_segments(trip_segs)
            halo_lc.set_alpha(0.34 * flare)
            halo_lc.set_linewidths(base_lw * boost * (3.5 + 5.2 * flare))

            core_lc.set_segments(trip_segs)
            core_lc.set_alpha(0.96 * flare)
            core_lc.set_linewidths(base_lw * boost * (1.6 + 1.8 * flare))
        else:
            halo_lc.set_segments([])
            core_lc.set_segments([])

        main_lc.set_color(colors)
        main_lc.set_linewidths(lws)
        return main_lc, halo_lc, core_lc

    anim = FuncAnimation(fig, update, frames=len(schedule), interval=1000 / fps, blit=False)

    output.parent.mkdir(parents=True, exist_ok=True)
    writer = FFMpegWriter(fps=fps, codec="h264", bitrate=4500, extra_args=["-pix_fmt", "yuv420p"])
    anim.save(output, writer=writer, dpi=dpi)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nodes", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--alpha", type=float, default=1.20)
    parser.add_argument("--dpi", type=int, default=150)
    parser.add_argument("--output", type=Path, default=Path("build/soft_rgg_cascade.mp4"))
    args = parser.parse_args()
    if args.nodes < 2 or not np.isfinite(args.alpha) or args.alpha < 0 or args.dpi <= 0:
        parser.error("use at least two vertices, a nonnegative finite alpha and a positive DPI")
    if args.output.suffix.lower() != ".mp4":
        parser.error("choose an MP4 output path")

    positions, edges = spatial_graph(args.nodes, args.seed)
    rounds = cascade(len(positions), edges, args.alpha)
    waves = [len(failed) for _, failed, _, _ in rounds[1:]]
    print(f"{len(positions):,} vertices and {len(edges):,} edges in the starting component")
    print("Edges lost in each wave (including the trigger):", *waves)
    print(f"Final largest component: {rounds[-1][3].mean():.1%} of starting vertices", flush=True)
    render(positions, edges, rounds, args.output, args.seed, args.dpi)


if __name__ == "__main__":
    main()
