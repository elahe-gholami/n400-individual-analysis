from collections import Counter

import numpy as np


def time_mask(times, lo, hi):
    out = (np.asarray(times) >= lo) & (np.asarray(times) <= hi)
    if not out.any():
        raise ValueError(f"No samples in [{lo}, {hi}] ms")
    return out


def temporal_bank(times, spec):
    times = np.asarray(times, float)
    lo, hi = spec["support_ms"]
    support = time_mask(times, lo, hi)
    rows, metadata = [], []
    for center in spec["centers_ms"]:
        for sigma in spec["sigma_ms"]:
            row = np.zeros(len(times), float)
            row[support] = -np.exp(
                -0.5 * ((times[support] - float(center)) / float(sigma)) ** 2
            )
            if spec["zero_mean"]:
                row[support] -= row[support].mean()
            row /= max(np.linalg.norm(row), 1e-12)
            rows.append(row)
            metadata.append((float(center), float(sigma)))
    return np.asarray(rows), np.asarray(metadata)


def angular_distance_matrix(xyz):
    xyz = np.asarray(xyz, float)
    unit = xyz / np.maximum(np.linalg.norm(xyz, axis=1, keepdims=True), 1e-12)
    return np.arccos(np.clip(unit @ unit.T, -1.0, 1.0))


def injection_topography(channels, xyz, center_channel, width_radians):
    channels = list(map(str, channels))
    if center_channel not in channels:
        raise ValueError(f"Injection center missing: {center_channel}")
    dist = angular_distance_matrix(xyz)
    ci = channels.index(center_channel)
    topo = np.exp(-0.5 * (dist[ci] / float(width_radians)) ** 2)
    topo /= max(topo.max(), 1e-12)
    return topo


def channel_distance_degrees(channels, xyz, first, second):
    channels = list(map(str, channels))
    if first not in channels or second not in channels:
        return np.nan
    dist = angular_distance_matrix(xyz)
    return float(np.degrees(dist[channels.index(first), channels.index(second)]))


def candidate_centers(component):
    lo, hi = component["m1_search_window_ms"]
    half = component["m1_half_width_ms"]
    step = component["candidate_step_ms"]
    return np.arange(lo + half, hi - half + step * 0.25, step, dtype=float)


def benchmark_feature_matrix(trace, times, component):
    trace = np.asarray(trace)
    centers = candidate_centers(component)
    half = component["m1_half_width_ms"]
    candidates = np.column_stack([
        trace[:, time_mask(times, c - half, c + half)].mean(axis=1)
        for c in centers
    ])
    lo, hi = component["m0_fixed_window_ms"]
    fixed = trace[:, time_mask(times, lo, hi)].mean(axis=1)
    return fixed, candidates, centers


def welch_z(values, y, direction=1.0):
    values, y = np.asarray(values, float), np.asarray(y)
    a, b = values[y == 1], values[y == 0]
    effect = float(a.mean() - b.mean())
    se = float(np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)))
    z = float(direction * effect / se) if se > 0 else 0.0
    return z, effect, se


def m1_stat(values, y, folds, centers, direction=-1.0):
    values, y, folds = np.asarray(values), np.asarray(y), np.asarray(folds)
    oof = np.full(len(y), np.nan)
    selected = []
    for fold in np.unique(folds):
        test, train = folds == fold, folds != fold
        vt, yt = values[train], y[train]
        a, b = vt[yt == 1], vt[yt == 0]
        effects = a.mean(0) - b.mean(0)
        ses = np.sqrt(a.var(0, ddof=1) / len(a) + b.var(0, ddof=1) / len(b))
        scores = np.divide(
            direction * effects, ses, out=np.full_like(effects, -np.inf),
            where=ses > 0
        )
        best = int(np.argmax(scores))
        oof[test] = values[test, best]
        selected.append(float(centers[best]))
    if not np.isfinite(oof).all():
        raise RuntimeError("Incomplete M1 out-of-fold values")
    z, effect, se = welch_z(oof, y, direction)
    return {
        "model": "M1", "z": z, "effect": effect, "se": se,
        "latency_median_ms": float(np.median(selected)),
        "latency_iqr_ms": float(
            np.percentile(selected, 75) - np.percentile(selected, 25)
        )
    }


def benchmark_stats(fixed, candidates, y, folds, centers, component):
    direction = float(component["direction_multiplier"])
    z0, e0, se0 = welch_z(fixed, y, direction)
    m0 = {
        "model": "M0", "z": z0, "effect": e0, "se": se0,
        "latency_median_ms": np.nan, "latency_iqr_ms": np.nan
    }
    m1 = m1_stat(candidates, y, folds, centers, direction)
    driver = m0 if m0["z"] >= m1["z"] else m1
    m01 = {
        "model": "M01", "z": max(m0["z"], m1["z"]),
        "effect": driver["effect"], "se": driver["se"],
        "driver": driver["model"],
        "latency_median_ms": m1["latency_median_ms"],
        "latency_iqr_ms": m1["latency_iqr_ms"]
    }
    return {"M0": m0, "M1": m1, "M01": m01}


def _candidate_weights(train_features, train_y, inv_cov, priors, lambdas):
    a = train_features[train_y == 1]
    b = train_features[train_y == 0]
    difference = a.mean(axis=0) - b.mean(axis=0)
    difference /= np.maximum(np.linalg.norm(difference, axis=1, keepdims=True), 1e-12)
    weights, descriptors = [], []
    for ti in range(train_features.shape[1]):
        for pi, prior in enumerate(priors):
            individual = difference[ti].copy()
            if np.dot(individual, prior) < 0:
                individual *= -1
            for lam in lambdas:
                topo = float(lam) * prior + (1.0 - float(lam)) * individual
                topo /= max(np.linalg.norm(topo), 1e-12)
                weight = inv_cov @ topo
                weight /= max(np.sqrt(topo @ inv_cov @ topo), 1e-12)
                weights.append(weight)
                descriptors.append((ti, pi, float(lam)))
    return np.asarray(weights), descriptors


def _mode_text(values):
    counts = Counter(map(str, values))
    return sorted(counts, key=lambda x: (-counts[x], x))[0]


def m2_multi_oof(
    features, y, folds, inverse_covariances, priors, variant_lambdas,
    temporal_meta, spatial_meta
):
    features, y, folds = np.asarray(features), np.asarray(y), np.asarray(folds)
    all_lambdas = sorted({
        float(x) for allowed in variant_lambdas.values() for x in allowed
    }, reverse=True)
    oof = {name: np.full(len(y), np.nan) for name in variant_lambdas}
    selected = {name: [] for name in variant_lambdas}

    for fold in np.unique(folds):
        test, train = folds == fold, folds != fold
        train_f, yt = features[train], y[train]
        weights, descriptors = _candidate_weights(
            train_f, yt, inverse_covariances[int(fold)], priors, all_lambdas
        )
        scores = np.empty((train.sum(), len(descriptors)), float)
        for j, (ti, _, _) in enumerate(descriptors):
            scores[:, j] = train_f[:, ti, :] @ weights[j]
        a, b = scores[yt == 1], scores[yt == 0]
        effects = a.mean(0) - b.mean(0)
        ses = np.sqrt(a.var(0, ddof=1) / len(a) + b.var(0, ddof=1) / len(b))
        zs = np.divide(
            effects, ses, out=np.full_like(effects, -np.inf), where=ses > 0
        )

        for name, allowed in variant_lambdas.items():
            allowed_ix = np.array([
                any(np.isclose(desc[2], value) for value in allowed)
                for desc in descriptors
            ])
            indices = np.flatnonzero(allowed_ix)
            best = int(indices[np.argmax(zs[indices])])
            ti, pi, lam = descriptors[best]
            oof[name][test] = features[test, ti, :] @ weights[best]
            selected[name].append({
                "fold": int(fold),
                "center_ms": float(temporal_meta[ti, 0]),
                "sigma_ms": float(temporal_meta[ti, 1]),
                "spatial_center": str(spatial_meta[pi][0]),
                "spatial_width": float(spatial_meta[pi][1]),
                "population_lambda": float(lam)
            })

    results = {}
    for name in variant_lambdas:
        if not np.isfinite(oof[name]).all():
            raise RuntimeError(f"Incomplete {name} out-of-fold scores")
        z, effect, se = welch_z(oof[name], y, direction=1.0)
        rows = selected[name]
        centers = [x["center_ms"] for x in rows]
        results[name] = {
            "model": name, "z": z, "effect": effect, "se": se,
            "latency_median_ms": float(np.median(centers)),
            "latency_iqr_ms": float(
                np.percentile(centers, 75) - np.percentile(centers, 25)
            ),
            "sigma_median_ms": float(np.median([x["sigma_ms"] for x in rows])),
            "spatial_center_mode": _mode_text(
                [x["spatial_center"] for x in rows]
            ),
            "spatial_width_median": float(np.median(
                [x["spatial_width"] for x in rows]
            )),
            "population_lambda_median": float(np.median(
                [x["population_lambda"] for x in rows]
            ))
        }
    return results


def permute_within_folds(y, folds, rng):
    out = np.asarray(y).copy()
    for fold in np.unique(folds):
        ix = np.flatnonzero(folds == fold)
        out[ix] = rng.permutation(out[ix])
    return out


def joint_permutation_test(
    fixed, candidates, m2_features, y, folds, m1_centers, component,
    inverse_covariances, priors, variant_lambdas, temporal_meta, spatial_meta,
    n_perm, rng
):
    observed_b = benchmark_stats(
        fixed, candidates, y, folds, m1_centers, component
    )
    observed_m2 = m2_multi_oof(
        m2_features, y, folds, inverse_covariances, priors,
        variant_lambdas, temporal_meta, spatial_meta
    )
    observed = {**observed_b, **observed_m2}
    exceed = {name: 0 for name in observed}

    for _ in range(n_perm):
        yp = permute_within_folds(y, folds, rng)
        perm_b = benchmark_stats(
            fixed, candidates, yp, folds, m1_centers, component
        )
        perm_m2 = m2_multi_oof(
            m2_features, yp, folds, inverse_covariances, priors,
            variant_lambdas, temporal_meta, spatial_meta
        )
        perm = {**perm_b, **perm_m2}
        for name in observed:
            exceed[name] += int(perm[name]["z"] >= observed[name]["z"])

    for name in observed:
        observed[name]["p"] = (1 + exceed[name]) / (1 + n_perm)
    return [observed[name] for name in observed]
