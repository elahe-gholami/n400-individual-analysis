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
            row[support] = -np.exp(-0.5 * ((times[support] - center) / sigma) ** 2)
            if spec["zero_mean"]:
                row[support] -= row[support].mean()
            norm = np.linalg.norm(row)
            if norm == 0:
                raise ValueError("Degenerate temporal template")
            rows.append(row / norm)
            metadata.append((float(center), float(sigma)))
    return np.asarray(rows), np.asarray(metadata)


def angular_distance_matrix(xyz):
    xyz = np.asarray(xyz, float)
    norms = np.linalg.norm(xyz, axis=1, keepdims=True)
    unit = xyz / np.maximum(norms, 1e-12)
    return np.arccos(np.clip(unit @ unit.T, -1.0, 1.0))


def spatial_bank(channels, xyz, spec):
    channels = list(map(str, channels))
    dist = angular_distance_matrix(xyz)
    rows, metadata = [], []
    for center in spec["center_channels"]:
        if center not in channels:
            raise ValueError(f"Spatial center missing: {center}")
        ci = channels.index(center)
        for width in spec["angular_width_radians"]:
            row = np.exp(-0.5 * (dist[ci] / float(width)) ** 2)
            row /= np.linalg.norm(row)
            rows.append(row)
            metadata.append((center, float(width)))
    return np.asarray(rows), metadata


def extract_features(epochs, temporal_filters):
    return np.einsum(
        "ntc,kt->nkc", np.asarray(epochs, dtype=np.float32),
        np.asarray(temporal_filters, dtype=np.float32), optimize=True
    ).astype(np.float32)


def shrinkage_inverse_covariance(samples, shrinkage, ridge_fraction):
    x = np.asarray(samples, float)
    x = x - x.mean(axis=0, keepdims=True)
    cov = (x.T @ x) / max(len(x) - 1, 1)
    diagonal = np.diag(np.diag(cov))
    cov = (1 - shrinkage) * cov + shrinkage * diagonal
    ridge = ridge_fraction * np.trace(cov) / cov.shape[0]
    cov = cov + np.eye(cov.shape[0]) * max(ridge, 1e-12)
    return np.linalg.pinv(cov, hermitian=True)


def welch_z(values, y, direction=1.0):
    values, y = np.asarray(values, float), np.asarray(y)
    a, b = values[y == 1], values[y == 0]
    effect = float(a.mean() - b.mean())
    se = float(np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)))
    z = float(direction * effect / se) if se > 0 else 0.0
    return z, effect, se


def _candidate_weights(train_features, train_y, inv_cov, priors, lambdas):
    a = train_features[train_y == 1]
    b = train_features[train_y == 0]
    difference = a.mean(axis=0) - b.mean(axis=0)
    difference /= np.maximum(np.linalg.norm(difference, axis=1, keepdims=True), 1e-12)
    weights = []
    descriptors = []
    for ti in range(train_features.shape[1]):
        for pi, prior in enumerate(priors):
            individual = difference[ti].copy()
            if np.dot(individual, prior) < 0:
                individual *= -1
            for lam in lambdas:
                topo = float(lam) * prior + (1 - float(lam)) * individual
                topo /= max(np.linalg.norm(topo), 1e-12)
                w = inv_cov @ topo
                w /= max(np.sqrt(topo @ inv_cov @ topo), 1e-12)
                weights.append(w)
                descriptors.append((ti, pi, float(lam)))
    return np.asarray(weights), descriptors


def m2_oof(features, y, folds, inverse_covariances, priors, lambdas, temporal_meta, spatial_meta):
    features, y, folds = np.asarray(features), np.asarray(y), np.asarray(folds)
    oof = np.full(len(y), np.nan)
    selected_rows = []
    for fold in np.unique(folds):
        test, train = folds == fold, folds != fold
        train_f = features[train]
        weights, descriptors = _candidate_weights(
            train_f, y[train], inverse_covariances[int(fold)], priors, lambdas
        )
        candidate_scores = np.empty((train.sum(), len(descriptors)), float)
        for j, (ti, _, _) in enumerate(descriptors):
            candidate_scores[:, j] = train_f[:, ti, :] @ weights[j]
        yt = y[train]
        a, b = candidate_scores[yt == 1], candidate_scores[yt == 0]
        effects = a.mean(0) - b.mean(0)
        ses = np.sqrt(a.var(0, ddof=1) / len(a) + b.var(0, ddof=1) / len(b))
        zs = np.divide(effects, ses, out=np.full_like(effects, -np.inf), where=ses > 0)
        best = int(np.argmax(zs))
        ti, pi, lam = descriptors[best]
        oof[test] = features[test, ti, :] @ weights[best]
        selected_rows.append({
            "fold": int(fold),
            "temporal_index": int(ti),
            "center_ms": float(temporal_meta[ti, 0]),
            "sigma_ms": float(temporal_meta[ti, 1]),
            "spatial_index": int(pi),
            "spatial_center": str(spatial_meta[pi][0]),
            "spatial_width": float(spatial_meta[pi][1]),
            "population_lambda": float(lam),
            "train_z": float(zs[best])
        })
    if not np.isfinite(oof).all():
        raise RuntimeError("Incomplete M2 out-of-fold scores")
    z, effect, se = welch_z(oof, y, direction=1.0)
    return {
        "z": z, "effect": effect, "se": se, "selected_rows": selected_rows,
        "center_median_ms": float(np.median([x["center_ms"] for x in selected_rows])),
        "center_iqr_ms": float(
            np.percentile([x["center_ms"] for x in selected_rows], 75) -
            np.percentile([x["center_ms"] for x in selected_rows], 25)
        )
    }


def permute_within_folds(y, folds, rng):
    out = np.asarray(y).copy()
    for fold in np.unique(folds):
        ix = np.flatnonzero(folds == fold)
        out[ix] = rng.permutation(out[ix])
    return out


def m2_permutation_test(features, y, folds, inv_covs, priors, lambdas,
                        temporal_meta, spatial_meta, n_perm, rng):
    observed = m2_oof(
        features, y, folds, inv_covs, priors, lambdas, temporal_meta, spatial_meta
    )
    exceed = 0
    for _ in range(n_perm):
        yp = permute_within_folds(y, folds, rng)
        perm = m2_oof(
            features, yp, folds, inv_covs, priors, lambdas,
            temporal_meta, spatial_meta
        )
        exceed += int(perm["z"] >= observed["z"])
    observed["permutation_p"] = (1 + exceed) / (1 + n_perm)
    return observed
