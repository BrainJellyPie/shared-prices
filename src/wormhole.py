"""Wasserstein Wormhole with the published software (dpeerlab/WassersteinWormhole), trained on the distributions of one
collection. The comparison includes the collections whose distributions occupy at most 30 places.

usage: wormhole.py [collection ...]
Writes cost_tables/wormhole_<collection>.npy, which benchmark.py reads."""

import os, sys, types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, data, competing_methods as methods
from benchmark import TABLES, key
from scipy.spatial.distance import cdist

package = types.ModuleType("wassersteinwormhole")
package.__path__ = [os.path.join(methods.PUBLISHED, "WassersteinWormhole", "wassersteinwormhole")]
sys.modules["wassersteinwormhole"] = package  # the package without its module for spatial data
from wassersteinwormhole.Wormhole import Wormhole
from wassersteinwormhole.DefaultConfig import DefaultConfig


def embedding_distances(M, C, steps=4000, batch=16):
    """Distances between the embeddings of all pairs of distributions."""
    X = methods.coordinates(C)
    X = X[:, : min(X.shape[1], 40)]
    X = X / np.abs(X).max()
    points = [X[a > 0].astype(np.float32) for a in M]
    weights = [(a[a > 0] / a.sum()).astype(np.float32) for a in M]
    config = DefaultConfig(
        dist_func_enc="S_R",
        dist_func_dec="S2",
        eps_enc=0.01,
        eps_dec=0.1,
        num_sinkhorn_iter=100,
        coeff_dec=-1.0,
        num_particles_output=32,
        scale_ot=True,
    )
    W = Wormhole(point_clouds=points, weights=weights, config=config)
    W.train(training_steps=steps, batch_size=batch, verbose=10**9)
    Z = np.asarray(W.encode(W.point_clouds, W.weights), float)
    return cdist(Z, Z)[np.triu_indices(len(M), 1)]


if __name__ == "__main__":
    few = [k for k in data.TUNING + data.TEST if (data.load(k)[0] > 0).sum(1).max() <= 30]
    for name in sys.argv[1:] or few:
        M, C, _ = data.load(name)
        np.save(os.path.join(TABLES, f"wormhole_{key(name)}.npy"), embedding_distances(M, C))
