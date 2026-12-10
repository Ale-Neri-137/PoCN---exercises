"""Gravity and radiation models of directed origin–destination flows."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ITALY_DATA = Path(__file__).with_name("data") / "italy"


def read_mobility(directory=ITALY_DATA):
    """Area attributes indexed by administrative ID, and estimated directed flows."""
    directory = Path(directory)
    areas = (
        pd.read_csv(directory / "areas.csv")
        .set_index("adm_id", verify_integrity=True)
        .sort_index()
    )
    flows = pd.read_csv(directory / "flows.csv")
    return areas, flows


def flow_matrix(area_ids, flows):
    """Sum supplied rows by origin and destination, in the order of area_ids."""
    ids = pd.Index(area_ids)
    origin = ids.get_indexer(flows["from"])
    destination = ids.get_indexer(flows["to"])
    values = flows["estimated_flow"].to_numpy(dtype=float)
    if np.any(origin < 0) or np.any(destination < 0):
        raise ValueError("a flow endpoint has no corresponding area")
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("flows must be nonnegative and finite")
    observed = np.zeros((len(ids), len(ids)))
    np.add.at(observed, (origin, destination), values)
    return observed


def haversine_matrix(latitude_longitude, radius_km=6371.0088):
    """Great-circle distance in kilometres for rows of latitude and longitude in degrees."""
    lat, lon = np.radians(np.asarray(latitude_longitude, dtype=float)).T
    dlat = lat[:, None] - lat
    dlon = lon[:, None] - lon
    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(lat[:, None]) * np.cos(lat) * np.sin(dlon / 2) ** 2
    )
    return 2 * radius_km * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def fit_gravity(population, distance, observed):
    """Return (log K, origin exponent, destination exponent, distance exponent) and fitted flows."""
    population = np.asarray(population, dtype=float)
    distance, observed = np.asarray(distance), np.asarray(observed)
    n = len(population)
    off_diagonal = ~np.eye(n, dtype=bool)
    if (
        distance.shape != (n, n)
        or observed.shape != (n, n)
        or not np.isfinite(population).all()
        or np.any(population <= 0)
        or not np.isfinite(distance).all()
        or not np.isfinite(observed).all()
        or np.any(observed < 0)
        or np.any(distance[off_diagonal] <= 0)
    ):
        raise ValueError(
            "expected positive populations and inter-area distances, and nonnegative finite flows"
        )
    origin, dest = np.nonzero((observed > 0) & off_diagonal)
    if not len(origin):
        raise ValueError("the fit requires positive inter-area flows")
    log_pop = np.log(population)
    design = np.column_stack(
        (
            np.ones(len(origin)),
            log_pop[origin],
            log_pop[dest],
            -np.log(distance[origin, dest]),
        )
    )
    params = np.linalg.lstsq(design, np.log(observed[origin, dest]), rcond=None)[0]
    log_k, alpha, beta, gamma = params
    log_mass = log_k + alpha * log_pop[:, None] + beta * log_pop
    prediction = np.zeros((n, n))
    prediction[off_diagonal] = np.exp(
        log_mass[off_diagonal] - gamma * np.log(distance[off_diagonal])
    )
    return params, prediction


def radiation_matrix(population, distance, total_outflow):
    """Unnormalised radiation model using the population strictly closer to each origin."""
    pop = np.asarray(population, dtype=float)
    distance, outflow = (
        np.asarray(distance, dtype=float),
        np.asarray(total_outflow, dtype=float),
    )
    n = len(pop)
    if distance.shape != (n, n) or outflow.shape != (n,):
        raise ValueError(
            "populations, distance matrix and outflows must have matching sizes"
        )
    if (
        not np.isfinite(pop).all()
        or np.any(pop <= 0)
        or not np.isfinite(outflow).all()
        or np.any(outflow < 0)
        or not np.isfinite(distance).all()
        or np.any(distance < 0)
    ):
        raise ValueError(
            "expected positive populations and nonnegative finite distances and outflows"
        )
    prediction = np.zeros((n, n))
    for i in range(n):
        order = np.argsort(distance[i], kind="stable")
        destinations = order[order != i]
        radii = distance[i, destinations]
        previous_pop = np.r_[0.0, np.cumsum(pop[destinations])]
        intervening = previous_pop[np.searchsorted(radii, radii, side="left")]
        ni, nj = pop[i], pop[destinations]
        prediction[i, destinations] = (
            outflow[i] * (ni * nj) / ((ni + intervening) * (ni + nj + intervening))
        )
    return prediction


def log_scores(observed, prediction):
    """Log-scale R² and Spearman rank correlation on positive observed inter-area pairs."""
    mask = (observed > 0) & ~np.eye(len(observed), dtype=bool)
    if (
        np.any(prediction[mask] <= 0)
        or not np.isfinite(prediction[mask]).all()
        or mask.sum() < 2
    ):
        raise ValueError("need at least two positive observed and fitted flows")
    response, fitted = np.log(observed[mask]), np.log(prediction[mask])
    total = np.sum((response - response.mean()) ** 2)
    if total == 0:
        raise ValueError("the observations have no log-scale variance")
    return 1 - np.sum((response - fitted) ** 2) / total, float(
        spearmanr(response, fitted).statistic
    )
