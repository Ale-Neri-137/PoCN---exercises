"""Vertex removal and betweenness-load cascades on synthetic undirected graphs."""

import numpy as np


def erdos_renyi_graph(n, mean_degree, rng):
    if n < 2 or not 0 <= mean_degree <= n - 1:
        raise ValueError("expected at least two vertices and 0 <= mean_degree <= n-1")
    p = mean_degree / (n - 1)
    upper = np.triu(rng.random((n, n)) < p, k=1)
    rows, cols = np.nonzero(upper)
    adjacency = [set() for _ in range(n)]
    for i, j in zip(rows, cols):
        adjacency[int(i)].add(int(j))
        adjacency[int(j)].add(int(i))
    return adjacency


def preferential_attachment_graph(n, m, rng):
    if not 1 <= m < n:
        raise ValueError("require 1 <= m < n")
    adjacency = [set() for _ in range(n)]
    initial = m + 1
    for i in range(initial):
        for j in range(i + 1, initial):
            adjacency[i].add(j)
            adjacency[j].add(i)

    for new_vertex in range(initial, n):
        degrees = np.array([len(adjacency[i]) for i in range(new_vertex)], dtype=float)
        targets = rng.choice(new_vertex, size=m, replace=False, p=degrees / degrees.sum())
        for target in targets:
            adjacency[new_vertex].add(int(target))
            adjacency[int(target)].add(new_vertex)
    return adjacency


def giant_component_fraction(adjacency, alive):
    n = len(adjacency)
    seen = np.zeros(n, dtype=bool)
    largest = 0
    for source in np.flatnonzero(alive):
        if seen[source]:
            continue
        seen[source] = True
        stack = [int(source)]
        size = 0
        while stack:
            vertex = stack.pop()
            size += 1
            for neighbour in adjacency[vertex]:
                if alive[neighbour] and not seen[neighbour]:
                    seen[neighbour] = True
                    stack.append(neighbour)
        largest = max(largest, size)
    return largest / n


def removal_curve(adjacency, ranking, fractions):
    n = len(adjacency)
    ranking = np.asarray(ranking)
    fractions = np.asarray(fractions)
    if (
        not np.issubdtype(ranking.dtype, np.integer)
        or not np.array_equal(np.sort(ranking), np.arange(n))
        or not np.all((fractions >= 0) & (fractions <= 1))
    ):
        raise ValueError("supply a vertex permutation and removal fractions in [0, 1]")
    values = []
    for fraction in fractions:
        alive = np.ones(n, dtype=bool)
        alive[ranking[: round(fraction * n)]] = False
        values.append(giant_component_fraction(adjacency, alive))
    return np.asarray(values)


def betweenness_load(adjacency, alive=None):
    """Unnormalized node betweenness, excluding endpoints and splitting tied paths."""
    n = len(adjacency)
    if alive is None:
        alive = [True] * n
    active = [v for v in range(n) if alive[v]]
    neighbours = [[w for w in row if alive[w]] for row in adjacency]
    centrality = [0.0] * n

    for source in active:
        order = [source]
        predecessors = [[] for _ in range(n)]
        paths = [0.0] * n
        paths[source] = 1.0
        distance = [-1] * n
        distance[source] = 0
        # Breadth-first order is also the order needed for the backward pass.
        for vertex in order:
            next_distance = distance[vertex] + 1
            for neighbour in neighbours[vertex]:
                if distance[neighbour] < 0:
                    order.append(neighbour)
                    distance[neighbour] = next_distance
                if distance[neighbour] == next_distance:
                    paths[neighbour] += paths[vertex]
                    predecessors[neighbour].append(vertex)

        dependency = [0.0] * n
        for vertex in reversed(order):
            coefficient = (1.0 + dependency[vertex]) / paths[vertex]
            for predecessor in predecessors[vertex]:
                dependency[predecessor] += paths[predecessor] * coefficient
            if vertex != source:
                centrality[vertex] += dependency[vertex]

    return 0.5 * np.asarray(centrality)


def _cascade_runs(adjacency, tolerances, seed, fixed_total_load):
    """Reuse the intact graph and the first rerouting across capacity margins."""
    n = len(adjacency)
    tolerances = np.asarray(tolerances, dtype=float)
    if n == 0 or (seed is not None and not 0 <= seed < n):
        raise ValueError("supply a nonempty graph and a valid trigger vertex")
    if tolerances.ndim != 1 or not np.all(np.isfinite(tolerances) & (tolerances >= 0)):
        raise ValueError("capacity margins must be finite and nonnegative")
    initial_load = betweenness_load(adjacency)
    initial_total = initial_load.sum()
    trigger = int(np.argmax(initial_load)) if seed is None else seed
    after_trigger = np.ones(n, dtype=bool)
    after_trigger[trigger] = False
    first_load = betweenness_load(adjacency, after_trigger)

    for tolerance in tolerances:
        capacity = (1.0 + tolerance) * initial_load
        alive = after_trigger.copy()
        load = first_load
        rounds = [np.array([trigger], dtype=int)]
        while True:
            total = load.sum()
            if fixed_total_load and total > 0:
                load = load * (initial_total / total)
            overloaded = np.flatnonzero(alive & (load > capacity + 1e-10))
            if not len(overloaded):
                break
            alive[overloaded] = False
            rounds.append(overloaded)
            load = betweenness_load(adjacency, alive)
        yield alive, rounds


def overload_cascade(adjacency, tolerance, *, seed=None, fixed_total_demand=False):
    """Return surviving vertices and failure waves. The optional rescaling fixes total node load."""
    return next(_cascade_runs(adjacency, [tolerance], seed, fixed_total_demand))


def survival_curve(adjacency, tolerances, *, seed=None, fixed_total_load=False):
    """Fraction of original vertices alive at each capacity margin, including isolated survivors."""
    runs = _cascade_runs(adjacency, tolerances, seed, fixed_total_load)
    return np.array([alive.mean() for alive, _ in runs])
