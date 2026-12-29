"""Paired seed and example bootstrap at rank eight."""
import numpy as np
import pandas as pd
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
import dmd
from sensitivity import fit_stage2_methods


def predictions(data, dataset, seed, balanced):
    x, y, e, xt, yt, et = data
    models, _ = fit_stage2_methods(dataset, x, y, e, 8, num_avg=8, seed=seed+20)
    weights = np.ones(len(et))
    if balanced:
        _, ids, counts = np.unique(et, return_inverse=True, return_counts=True)
        weights = len(et) / (len(counts) * counts[ids])

    def evaluate(a, b):
        task = dmd.fit_logreg_representation(a, y, b, yt, seed=seed+100)
        if dataset == "civilcomments":
            scaler = StandardScaler().fit(a)
            clf = MLPClassifier(hidden_layer_sizes=(64,), early_stopping=True,
                                max_iter=200, random_state=seed+500)
            env = clf.fit(scaler.transform(a), e).predict(scaler.transform(b))
        else:
            env = dmd.fit_env_probe_quadratic(a, e, b, et, seed=seed+200)["pred"]
        prob = task["prob"][np.arange(len(yt)), np.searchsorted(task["classes"], yt)]
        return np.stack([weights * (env == et), task["pred"] == yt,
                         -np.log(np.maximum(prob, np.finfo(float).eps))])

    full = evaluate(x, xt)
    changes = []
    for method in ("dmd", "raw_cov"):
        v = models[method]["V"][:, :8]
        diff = evaluate(dmd.residualize_subspace(x, v), dmd.residualize_subspace(xt, v)) - full
        diff[0] *= -1
        changes.append(diff)
    advantage = changes[0] - changes[1]
    advantage[2] *= -1
    return np.vstack([*changes, advantage])


def interval(data, dataset, seeds, rng_seed, balanced=False, draws=1000):
    y, e = data[4:]
    cells = [np.flatnonzero((y == a) & (e == b)) for a, b in sorted(set(zip(y, e)))]
    scores = np.stack([predictions(data, dataset, s, balanced) for s in sorted(seeds)])
    rng = np.random.default_rng(rng_seed)
    samples = []
    # Fixed cell sizes preserve class denominators for balanced accuracy.
    for _ in range(draws):
        idx = np.concatenate([rng.choice(c, len(c), replace=True) for c in cells])
        rng.shuffle(idx)
        runs = rng.integers(0, len(seeds), size=len(seeds))
        samples.append(scores[runs].mean(axis=0)[:, idx].mean(axis=1))
    low, high = np.quantile(samples, [0.025, 0.975], axis=0)
    return pd.DataFrame(dict(
        method=np.repeat(["dmd", "raw_cov", "advantage"], 3),
        metric=["auditor_reduction", "task_accuracy", "task_nll"] * 3,
        seed_mean=scores.mean(axis=(0, 2)), bootstrap_mean=np.mean(samples, axis=0),
        lower=low, upper=high))
