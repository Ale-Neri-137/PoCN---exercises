import unittest

import numpy as np
import pandas as pd
from numpy.testing import assert_allclose, assert_array_equal

from complex_networks.configuration import (
    degrees_from_edges,
    pair_stubs,
    sample_degree_sequence,
    simple_projection,
)
from complex_networks.mobility import (
    fit_gravity,
    flow_matrix,
    haversine_matrix,
    log_scores,
    radiation_matrix,
    read_mobility,
)
from complex_networks.robustness import (
    betweenness_load,
    overload_cascade,
    removal_curve,
    survival_curve,
)


class ConfigurationTests(unittest.TestCase):
    def test_stub_matching_and_projection(self):
        rng = np.random.default_rng(8)
        degrees = sample_degree_sequence(31, [0, 1, 2], [0.1, 0.5, 0.4], rng)
        assert_array_equal(degrees_from_edges(31, pair_stubs(degrees, rng)), degrees)
        edges = np.array([[0, 0], [1, 0], [0, 1], [1, 2]])
        assert_array_equal(simple_projection(edges), [[0, 1], [1, 2]])
        assert_array_equal(degrees_from_edges(3, edges), [4, 3, 1])

    def test_impossible_parity(self):
        with self.assertRaises(ValueError):
            sample_degree_sequence(3, [0, 1], [0, 1], np.random.default_rng(5))


class MobilityTests(unittest.TestCase):
    def test_flow_ids_and_repeated_observations(self):
        flows = pd.DataFrame({"from": [2, 2, 7], "to": [7, 7, 7], "estimated_flow": [3, 4, 1]})
        assert_array_equal(flow_matrix([7, 2], flows), [[1, 0], [7, 0]])
        with self.assertRaises(ValueError):
            flow_matrix([1, 2], flows)

    def test_radiation_finite_mass_and_equal_distances(self):
        pop = np.array([2.0, 3.0, 5.0])
        outflow = np.array([10.0, 20.0, 30.0])
        distances = np.array([[0, 1, 3], [1, 0, 2], [3, 2, 0]])
        estimates = radiation_matrix(pop, distances, outflow)
        assert_allclose(estimates.sum(axis=1), outflow * (1 - pop / pop.sum()))
        distances[0, 2] = distances[2, 0] = 1
        estimates = radiation_matrix(pop, distances, outflow)
        assert_allclose(estimates[0, 1:], outflow[0] * pop[1:] / (pop[0] + pop[1:]))

    def test_course_mobility_fit(self):
        areas, flows = read_mobility()
        pop = areas["population"].to_numpy()
        observed = flow_matrix(areas.index, flows)
        distance = haversine_matrix(areas[["lat", "lon"]])
        _, gravity = fit_gravity(pop, distance, observed)
        outflow = observed.sum(axis=1) - np.diag(observed)
        radiation = radiation_matrix(pop, distance, outflow)
        assert_allclose(log_scores(observed, gravity), [0.6882398993, 0.7692123091])
        assert_allclose(log_scores(observed, radiation), [0.4921491846, 0.7275051502])


class RobustnessTests(unittest.TestCase):
    path = ((1,), (0, 2), (1, 3), (2, 4), (3,))

    def test_betweenness_keeps_vertex_labels(self):
        assert_allclose(betweenness_load(self.path), [0, 3, 4, 3, 0])
        assert_allclose(
            betweenness_load(self.path, [False, True, True, True, True]),
            [0, 0, 2, 2, 0],
        )

    def test_vertex_removal_and_cascade(self):
        assert_allclose(removal_curve(self.path, [2, 1, 3, 0, 4], [0, 0.2, 1]), [1, 0.4, 0])
        for fixed_total in (False, True):
            alive, rounds = overload_cascade(self.path, 0, fixed_total_demand=fixed_total)
            assert_array_equal(alive, [True, True, False, True, True])
            assert_array_equal(np.concatenate(rounds), [2])

    def test_conserved_load_on_a_five_cycle(self):
        cycle = [{(v - 1) % 5, (v + 1) % 5} for v in range(5)]
        # Removing node zero leaves a path with two transit nodes of load 2.
        # Restoring the original total of 5 gives them a load of 2.5 each.
        margins = [1.0, 1.5, 1.0]
        assert_allclose(survival_curve(cycle, margins, seed=0), [0.8, 0.8, 0.8])
        assert_allclose(
            survival_curve(cycle, margins, seed=0, fixed_total_load=True),
            [0.4, 0.8, 0.4],
        )
