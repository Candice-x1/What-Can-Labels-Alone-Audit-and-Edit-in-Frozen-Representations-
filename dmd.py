"""Dual-moment decomposition and subspace evaluation."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, normalize

def sym(A):
    return 0.5 * (A + A.T)


def mean_std(arr):
    arr = np.asarray(arr, dtype=float)
    if arr.size == 0:
        return 0.0, 0.0
    return float(np.mean(arr)), float(np.std(arr))


def pearson_corr(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) < 2 or len(y) < 2:
        return 0.0
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def top_bottom_gap(score, target):
    score = np.asarray(score, dtype=float)
    target = np.asarray(target, dtype=float)
    if len(score) < 2:
        return 0.0
    order = np.argsort(score)
    m = max(1, len(score) // 2)
    low = order[:m]
    high = order[-m:]
    return float(np.mean(target[high]) - np.mean(target[low]))


def unique_count(arr):
    return len(np.unique(arr))


def remap_labels_to_contiguous(y):
    y = np.asarray(y)
    classes = np.unique(y)
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    y_new = np.array([cls_to_idx[v] for v in y], dtype=np.int64)
    return y_new, classes


def sample_cov(X):
    if X.shape[0] <= 1:
        return np.zeros((X.shape[1], X.shape[1]), dtype=float)
    Xc = X - X.mean(axis=0, keepdims=True)
    return (Xc.T @ Xc) / float(X.shape[0])


def shrink_cov(C, alpha=0.10):
    p = C.shape[0]
    if p == 0:
        return C
    tau = np.trace(C) / max(1, p)
    return (1.0 - alpha) * C + alpha * tau * np.eye(p)


def top_eigenspace(A, k):
    A = sym(A)
    p = A.shape[0]
    k = int(k)
    if k <= 0:
        return np.zeros((p, 0), dtype=float), np.zeros((0,), dtype=float)
    vals, vecs = np.linalg.eigh(A)
    idx = np.argsort(vals)[::-1][:k]
    return vecs[:, idx], vals[idx]


def top_eigenvalues(A, max_rank=None):
    vals = np.linalg.eigvalsh(sym(A))
    vals = np.sort(vals)[::-1]
    if max_rank is not None:
        vals = vals[:max_rank]
    return vals.astype(float)


def smallest_signal_eig(A, k):
    k = int(k)
    if k <= 0:
        return 0.0
    vals = np.linalg.eigvalsh(sym(A))
    vals = np.sort(vals)
    k = min(k, len(vals))
    return float(vals[-k])


def subspace_distance(Uhat, U):
    if Uhat.shape[1] == 0 and U.shape[1] == 0:
        return 0.0
    if Uhat.shape[1] != U.shape[1]:
        raise ValueError("Subspaces must have same dimension")
    s = np.linalg.svd(Uhat.T @ U, compute_uv=False)
    s = np.clip(s, 0.0, 1.0)
    smin = float(np.min(s))
    return float(np.sqrt(max(0.0, 1.0 - smin * smin)))


def subspace_overlap(Uhat, U):
    if Uhat.shape[1] == 0 and U.shape[1] == 0:
        return 1.0
    if Uhat.shape[1] == 0 or U.shape[1] == 0:
        return 0.0
    q = min(Uhat.shape[1], U.shape[1])
    A = Uhat[:, :q].T @ U[:, :q]
    return float(np.linalg.norm(A, ord="fro") ** 2 / max(1, q))


def mean_pairwise_subspace_distance(subspaces):
    vals = []
    for i in range(len(subspaces)):
        for j in range(i + 1, len(subspaces)):
            vals.append(subspace_distance(subspaces[i], subspaces[j]))
    return mean_std(vals)


def mean_pairwise_subspace_overlap(subspaces):
    vals = []
    for i in range(len(subspaces)):
        for j in range(i + 1, len(subspaces)):
            vals.append(subspace_overlap(subspaces[i], subspaces[j]))
    return mean_std(vals)


def aggregate_subspaces(subspace_list, k):
    p = subspace_list[0].shape[0]
    if k <= 0:
        return np.zeros((p, 0), dtype=float)
    P = np.zeros((p, p), dtype=float)
    for U in subspace_list:
        P += U @ U.T
    P /= float(len(subspace_list))
    Uagg, _ = top_eigenspace(P, k)
    return Uagg


def random_projection_matrix(p, k, seed=0):
    k = int(k)
    if k <= 0:
        return np.zeros((p, 0), dtype=float)
    rng = np.random.default_rng(seed)
    M = rng.normal(size=(p, k))
    Q, _ = np.linalg.qr(M)
    return Q[:, :k]


def project_subspace(X, U):
    return X @ U


def residualize_subspace(X, U):
    if U.shape[1] == 0:
        return X.copy()
    return X - (X @ U) @ U.T


def project_cov(C, U):
    if U.shape[1] == 0:
        return C.copy()
    P = np.eye(C.shape[0]) - U @ U.T
    return P @ C @ P


def choose_pca_dim(dataset_name):
    dataset_name = dataset_name.lower()
    if dataset_name == "celeba":
        return 128
    if dataset_name == "waterbirds":
        return 64
    if dataset_name == "pacs":
        return 128
    return 128


def preprocess_real_features(X_train, X_test, pca_dim=128, whiten=True, l2norm=True):
    Xtr = X_train.copy()
    Xte = X_test.copy()

    if l2norm:
        Xtr = normalize(Xtr, norm="l2")
        Xte = normalize(Xte, norm="l2")

    scaler = StandardScaler(with_mean=True, with_std=True)
    Xtr = scaler.fit_transform(Xtr)
    Xte = scaler.transform(Xte)

    pca_dim = min(int(pca_dim), Xtr.shape[1], max(2, Xtr.shape[0] - 1))
    if pca_dim >= 2:
        pca = PCA(n_components=pca_dim, whiten=whiten, random_state=0)
        Xtr = pca.fit_transform(Xtr)
        Xte = pca.transform(Xte)

    return Xtr.astype(np.float32), Xte.astype(np.float32)


def choose_r_q(dataset_name, y_train, e_train):
    dataset_name = dataset_name.lower()
    if dataset_name in ["celeba", "waterbirds"]:
        return 1, 8
    if dataset_name == "pacs":
        return min(unique_count(y_train) - 1, 4), 8
    K = unique_count(y_train)
    return min(K - 1, 4), 8


def two_way_split_by_class(y, seed=0):
    rng = np.random.default_rng(seed)
    labels = sorted(np.unique(y).tolist())
    blocks = {"A": {}, "B": {}}
    for c in labels:
        idx = np.where(y == c)[0].copy()
        rng.shuffle(idx)
        n = len(idx)
        n2 = n // 2
        blocks["A"][int(c)] = idx[:n2]
        blocks["B"][int(c)] = idx[n2:2 * n2]
    return blocks


def train_val_split_by_class(y, fit_frac=0.7, seed=0):
    rng = np.random.default_rng(seed)
    fit_idx, val_idx = [], []
    for c in sorted(np.unique(y).tolist()):
        idx = np.where(y == c)[0].copy()
        rng.shuffle(idx)
        n = len(idx)
        if n < 4:
            n_fit = max(1, n - 1)
        else:
            n_fit = int(round(fit_frac * n))
            n_fit = min(max(2, n_fit), n - 2)
        fit_idx.extend(idx[:n_fit].tolist())
        val_idx.extend(idx[n_fit:].tolist())
    return np.array(sorted(fit_idx), dtype=int), np.array(sorted(val_idx), dtype=int)


def stratified_subsample_by_class(y, frac=0.85, seed=0):
    rng = np.random.default_rng(seed)
    keep = []
    for c in sorted(np.unique(y).tolist()):
        idx = np.where(y == c)[0].copy()
        rng.shuffle(idx)
        m = max(2, int(round(frac * len(idx))))
        keep.extend(idx[:m].tolist())
    return np.array(sorted(keep), dtype=int)


def binary_env_fixed_size_subset(y, e, total_per_class, minor_frac=0.1, seed=0):
    rng = np.random.default_rng(seed)
    classes = np.unique(y)
    keep = []

    for c in classes:
        idx = np.where(y == c)[0]
        idx0 = idx[e[idx] == 0]
        idx1 = idx[e[idx] == 1]

        if len(idx0) <= len(idx1):
            minority = idx0.copy()
            majority = idx1.copy()
        else:
            minority = idx1.copy()
            majority = idx0.copy()

        rng.shuffle(minority)
        rng.shuffle(majority)

        n_minor = int(round(total_per_class * minor_frac))
        n_minor = min(n_minor, len(minority))
        n_major = total_per_class - n_minor
        n_major = min(n_major, len(majority))

        chosen = list(minority[:n_minor]) + list(majority[:n_major])

        if len(chosen) < total_per_class:
            rem = total_per_class - len(chosen)
            leftover = list(minority[n_minor:]) + list(majority[n_major:])
            rng.shuffle(leftover)
            chosen += leftover[:rem]

        keep.extend(chosen)

    return np.array(sorted(keep), dtype=int)


def class_means_from_indices(X, class_indices):
    means = {}
    for c, idx in class_indices.items():
        means[int(c)] = X[idx].mean(axis=0)
    return means


def class_covs_from_indices_shrunk(X, class_indices, shrink_alpha=0.10):
    covs = {}
    for c, idx in class_indices.items():
        C = sample_cov(X[idx])
        covs[int(c)] = shrink_cov(C, alpha=shrink_alpha)
    return covs


def empirical_M_plugin(X, y):
    classes = sorted(np.unique(y).tolist())
    pi = {c: float(np.mean(y == c)) for c in classes}
    all_idx = {c: np.where(y == c)[0] for c in classes}
    means = class_means_from_indices(X, all_idx)
    global_mean = np.sum([pi[c] * means[c] for c in classes], axis=0)

    p = X.shape[1]
    M = np.zeros((p, p), dtype=float)
    for c in classes:
        mu = means[c] - global_mean
        M += pi[c] * np.outer(mu, mu)
    return sym(M)


def empirical_T_perp_plugin(X, y, Uproj, shrink_alpha=0.10):
    classes = sorted(np.unique(y).tolist())
    pi = {c: float(np.mean(y == c)) for c in classes}
    all_idx = {c: np.where(y == c)[0] for c in classes}
    covs = class_covs_from_indices_shrunk(X, all_idx, shrink_alpha=shrink_alpha)
    proj_covs = {c: project_cov(covs[c], Uproj) for c in classes}
    bar = np.sum([pi[c] * proj_covs[c] for c in classes], axis=0)

    p = X.shape[1]
    T = np.zeros((p, p), dtype=float)
    for c in classes:
        D = proj_covs[c] - bar
        T += pi[c] * (D @ D)
    return sym(T)


def empirical_T_raw_plugin(X, y, shrink_alpha=0.10):
    classes = sorted(np.unique(y).tolist())
    pi = {c: float(np.mean(y == c)) for c in classes}
    all_idx = {c: np.where(y == c)[0] for c in classes}
    covs = class_covs_from_indices_shrunk(X, all_idx, shrink_alpha=shrink_alpha)
    bar = np.sum([pi[c] * covs[c] for c in classes], axis=0)

    p = X.shape[1]
    T = np.zeros((p, p), dtype=float)
    for c in classes:
        D = covs[c] - bar
        T += pi[c] * (D @ D)
    return sym(T)


def empirical_T_env_oracle(X, y, e, Uproj, shrink_alpha=0.10):
    classes = sorted(np.unique(y).tolist())
    envs = sorted(np.unique(e).tolist())
    pi_y = {c: float(np.mean(y == c)) for c in classes}

    p = X.shape[1]
    T = np.zeros((p, p), dtype=float)

    for c in classes:
        idx_c = np.where(y == c)[0]
        if len(idx_c) <= 1:
            continue

        probs = {}
        covs = {}
        total_mass = 0.0
        for env in envs:
            idx_ce = np.where((y == c) & (e == env))[0]
            if len(idx_ce) <= 1:
                continue
            prob = float(len(idx_ce)) / float(len(idx_c))
            C = shrink_cov(sample_cov(X[idx_ce]), alpha=shrink_alpha)
            C = project_cov(C, Uproj)
            probs[env] = prob
            covs[env] = C
            total_mass += prob

        if total_mass <= 0:
            continue

        for env in list(probs.keys()):
            probs[env] /= total_mass

        bar_c = np.sum([probs[env] * covs[env] for env in probs], axis=0)
        for env in probs:
            D = covs[env] - bar_c
            T += pi_y[c] * probs[env] * (D @ D)

    return sym(T)


def estimate_M_crossfit_two_way(X, y, blocks):
    classes = sorted(blocks["A"].keys())
    pi = {c: float(np.mean(y == c)) for c in classes}

    means_A = class_means_from_indices(X, blocks["A"])
    means_B = class_means_from_indices(X, blocks["B"])

    global_A = np.sum([pi[c] * means_A[c] for c in classes], axis=0)
    global_B = np.sum([pi[c] * means_B[c] for c in classes], axis=0)

    p = X.shape[1]
    Mhat = np.zeros((p, p), dtype=float)
    for c in classes:
        muA = means_A[c] - global_A
        muB = means_B[c] - global_B
        Mhat += pi[c] * sym(np.outer(muA, muB))
    return sym(Mhat)


def estimate_M_crossfit_ensemble(X, y, base_seed=0, num_avg=8):
    Macc = np.zeros((X.shape[1], X.shape[1]), dtype=float)
    for s in range(num_avg):
        blocks = two_way_split_by_class(y, seed=base_seed + 1009 * (s + 1))
        Macc += estimate_M_crossfit_two_way(X, y, blocks)
    return Macc / float(num_avg)


def fit_real_dmd_bagged_refit(X_train, y_train, r, q, split_seed=0, num_avg=8, shrink_alpha=0.10):
    U_list = []
    for s in range(num_avg):
        blocks = two_way_split_by_class(y_train, seed=split_seed + 3001 * (s + 1))
        Mhat = estimate_M_crossfit_two_way(X_train, y_train, blocks)
        Uhat_s, _ = top_eigenspace(Mhat, r)
        U_list.append(Uhat_s)
    Uhat = aggregate_subspaces(U_list, r)

    That = empirical_T_perp_plugin(X_train, y_train, Uhat, shrink_alpha=shrink_alpha)
    Vhat, _ = top_eigenspace(That, q)

    That_raw = empirical_T_raw_plugin(X_train, y_train, shrink_alpha=shrink_alpha)
    Vhat_raw, _ = top_eigenspace(That_raw, q)

    Mhat_ens = estimate_M_crossfit_ensemble(X_train, y_train, base_seed=split_seed, num_avg=num_avg)

    return {
        "Uhat": Uhat,
        "Vhat": Vhat,
        "Vhat_raw": Vhat_raw,
        "Mhat": Mhat_ens,
        "That": That,
        "That_raw": That_raw,
        "lambda_r_Mhat": smallest_signal_eig(Mhat_ens, r),
        "lambda_q_That": smallest_signal_eig(That, q),
        "lambda_q_That_raw": smallest_signal_eig(That_raw, q),
    }


def fit_real_dmd_single_split_refit(X_train, y_train, r, q, split_seed=0, shrink_alpha=0.10):
    blocks = two_way_split_by_class(y_train, seed=split_seed)
    Mhat = estimate_M_crossfit_two_way(X_train, y_train, blocks)
    Uhat, _ = top_eigenspace(Mhat, r)
    That = empirical_T_perp_plugin(X_train, y_train, Uhat, shrink_alpha=shrink_alpha)
    Vhat, _ = top_eigenspace(That, q)
    return {
        "Uhat": Uhat,
        "Vhat": Vhat,
        "Mhat": Mhat,
        "That": That,
        "lambda_r_Mhat": smallest_signal_eig(Mhat, r),
        "lambda_q_That": smallest_signal_eig(That, q),
    }


def fit_second_stage_given_U(X_train, y_train, Uproj, q, shrink_alpha=0.10):
    That = empirical_T_perp_plugin(X_train, y_train, Uproj, shrink_alpha=shrink_alpha)
    Vhat, _ = top_eigenspace(That, q)
    return {
        "Uhat": Uproj,
        "Vhat": Vhat,
        "That": That,
        "lambda_q_That": smallest_signal_eig(That, q),
    }


def top_principal_subspace(X, k):
    C = sample_cov(X)
    U, _ = top_eigenspace(C, k)
    return U


def lda_subspace(X, y, k):
    K = unique_count(y)
    if K < 2 or k <= 0:
        return np.zeros((X.shape[1], 0), dtype=float)
    k_eff = min(k, K - 1, X.shape[1])
    clf = LinearDiscriminantAnalysis(n_components=k_eff)
    clf.fit(X, y)
    scalings = clf.scalings_[:, :k_eff]
    Q, _ = np.linalg.qr(scalings)
    return Q[:, :k_eff]


def random_subspace(X, k, seed=0):
    return random_projection_matrix(X.shape[1], k, seed=seed)


def pls_subspace(X, y, k):
    y_enc, classes = remap_labels_to_contiguous(y)
    K = len(classes)
    if K < 2 or k <= 0:
        return np.zeros((X.shape[1], 0), dtype=float)

    k_eff = min(k, X.shape[1], max(1, X.shape[0] - 1))
    Y_onehot = np.zeros((len(y_enc), K), dtype=float)
    Y_onehot[np.arange(len(y_enc)), y_enc] = 1.0

    try:
        pls = PLSRegression(n_components=k_eff)
        pls.fit(X, Y_onehot)
        W = pls.x_weights_[:, :k_eff]
        Q, _ = np.linalg.qr(W)
        return Q[:, :k_eff]
    except Exception:
        return np.zeros((X.shape[1], 0), dtype=float)


def multiclass_nll(y_true, prob, eps=1e-12):
    prob = np.clip(prob, eps, 1.0)
    return float(-np.mean(np.log(prob[np.arange(len(y_true)), y_true])))


def multiclass_ece(y_true, prob, n_bins=10):
    pred = np.argmax(prob, axis=1)
    conf = np.max(prob, axis=1)
    acc = (pred == y_true).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (conf >= lo) & (conf < hi if i < n_bins - 1 else conf <= hi)
        if np.sum(mask) == 0:
            continue
        w = np.mean(mask)
        ece += w * abs(np.mean(acc[mask]) - np.mean(conf[mask]))
    return float(ece)


def fit_logreg_representation(Xtr, ytr, Xte, yte, seed=0):
    ytr = np.asarray(ytr)
    yte = np.asarray(yte)

    train_classes = np.unique(ytr)
    cls_to_idx = {c: i for i, c in enumerate(train_classes)}

    if not np.all(np.isin(yte, train_classes)):
        raise ValueError("yte contains labels not seen in ytr.")

    ytr_enc = np.array([cls_to_idx[c] for c in ytr], dtype=np.int64)
    yte_enc = np.array([cls_to_idx[c] for c in yte], dtype=np.int64)

    if Xtr.shape[1] == 0 or len(train_classes) < 2:
        K = len(train_classes)
        counts = np.bincount(ytr_enc, minlength=K).astype(float)
        probs = counts / max(1.0, np.sum(counts))
        prob = np.tile(probs[None, :], (len(yte_enc), 1))
        pred_enc = np.argmax(prob, axis=1)
        pred = train_classes[pred_enc]
        return {
            "acc": float(np.mean(pred == yte)),
            "nll": multiclass_nll(yte_enc, prob),
            "ece": multiclass_ece(yte_enc, prob),
            "pred": pred,
            "pred_enc": pred_enc,
            "prob": prob,
            "classes": train_classes,
        }

    scaler = StandardScaler(with_mean=True, with_std=True)
    Xtr_s = scaler.fit_transform(Xtr)
    Xte_s = scaler.transform(Xte)

    clf = LogisticRegression(
        max_iter=2000,
        random_state=seed,
        class_weight="balanced",
        solver="lbfgs",
    )
    clf.fit(Xtr_s, ytr_enc)
    prob = clf.predict_proba(Xte_s)
    pred_enc = np.argmax(prob, axis=1)
    pred = train_classes[pred_enc]

    return {
        "acc": float(np.mean(pred == yte)),
        "nll": multiclass_nll(yte_enc, prob),
        "ece": multiclass_ece(yte_enc, prob),
        "pred": pred,
        "pred_enc": pred_enc,
        "prob": prob,
        "classes": train_classes,
    }


def full_quadratic_feature_map(X):
    n, d = X.shape
    if d == 0:
        return np.zeros((n, 0), dtype=float)
    idx_i, idx_j = np.triu_indices(d)
    quad = X[:, idx_i] * X[:, idx_j]
    return np.concatenate([X, quad], axis=1)


def maybe_reduce_for_quadratic(Xtr, Xte, max_input_dim=16, seed=0):
    if Xtr.shape[1] <= max_input_dim:
        return Xtr, Xte
    pca = PCA(n_components=max_input_dim, whiten=False, random_state=seed)
    return pca.fit_transform(Xtr), pca.transform(Xte)


def fit_env_probe_quadratic(Xtr, etr, Xte, ete, seed=0, max_input_dim=16):
    etr = np.asarray(etr)
    ete = np.asarray(ete)

    env_classes = np.unique(etr)
    env_to_idx = {c: i for i, c in enumerate(env_classes)}

    if not np.all(np.isin(ete, env_classes)):
        raise ValueError("ete contains labels not seen in etr.")

    etr_enc = np.array([env_to_idx[c] for c in etr], dtype=np.int64)
    ete_enc = np.array([env_to_idx[c] for c in ete], dtype=np.int64)

    if Xtr.shape[1] == 0 or len(env_classes) < 2:
        K = len(env_classes)
        counts = np.bincount(etr_enc, minlength=K).astype(float)
        probs = counts / max(1.0, np.sum(counts))
        prob = np.tile(probs[None, :], (len(ete_enc), 1))
        pred_enc = np.argmax(prob, axis=1)
        pred = env_classes[pred_enc]
        return {"acc": float(np.mean(pred == ete)), "pred": pred, "pred_enc": pred_enc}

    Xtr_red, Xte_red = maybe_reduce_for_quadratic(Xtr, Xte, max_input_dim=max_input_dim, seed=seed)
    Xtr_q = full_quadratic_feature_map(Xtr_red)
    Xte_q = full_quadratic_feature_map(Xte_red)

    scaler = StandardScaler(with_mean=True, with_std=True)
    Xtr_s = scaler.fit_transform(Xtr_q)
    Xte_s = scaler.transform(Xte_q)

    clf = LogisticRegression(
        max_iter=2000,
        random_state=seed,
        class_weight="balanced",
        solver="lbfgs",
    )
    clf.fit(Xtr_s, etr_enc)
    pred_enc = clf.predict(Xte_s)
    pred = env_classes[pred_enc]
    return {"acc": float(np.mean(pred == ete)), "pred": pred, "pred_enc": pred_enc}


def mean_capture(U, M, eps=1e-12):
    if U.shape[1] == 0:
        return 0.0
    return float(np.trace(U.T @ M @ U) / (np.trace(M) + eps))


def hetero_capture(U, T, eps=1e-12):
    if U.shape[1] == 0:
        return 0.0
    return float(np.trace(U.T @ T @ U) / (np.trace(T) + eps))


def background_purity(hetero_cap, mean_cap, eps=1e-12):
    return float(hetero_cap / (hetero_cap + mean_cap + eps))


def oracle_purity(oracle_cap, mean_cap, eps=1e-12):
    """Relative capture of environment covariance versus label means."""
    return float(oracle_cap / (oracle_cap + mean_cap + eps))


def evaluate_v_subspace(
    Vhat,
    Xtr, ytr, etr,
    Xte, yte, ete,
    M_test,
    T_test_common,
    T_env_common,
    seed=0,
):
    mean_cap = mean_capture(Vhat, M_test)
    hetero_cap = hetero_capture(Vhat, T_test_common)
    oracle_cap = hetero_capture(Vhat, T_env_common)

    purity = background_purity(hetero_cap, mean_cap)
    oracle_p = oracle_purity(oracle_cap, mean_cap)

    Xtr_v = residualize_subspace(Xtr, Vhat)
    Xte_v = residualize_subspace(Xte, Vhat)

    label_ev = fit_logreg_representation(Xtr_v, ytr, Xte_v, yte, seed=seed + 1)
    env_ev = fit_env_probe_quadratic(Xtr_v, etr, Xte_v, ete, seed=seed + 2)

    return {
        "mean_capture": float(mean_cap),
        "hetero_capture": float(hetero_cap),
        "oracle_capture": float(oracle_cap),
        "purity": float(purity),
        "oracle_purity": float(oracle_p),
        "label_acc_after": float(label_ev["acc"]),
        "label_nll_after": float(label_ev["nll"]),
        "env_acc_after": float(env_ev["acc"]),
    }


def experiment_semantic_auditing(dataset_name, Xtr, ytr, Xte, yte, seed=0):
    r, _ = choose_r_q(dataset_name, ytr, np.zeros_like(ytr))
    fit = fit_real_dmd_bagged_refit(Xtr, ytr, r=r, q=min(8, Xtr.shape[1] - 1), split_seed=seed, num_avg=6)
    U_dmd = fit["Uhat"]

    U_pca = top_principal_subspace(Xtr, r)
    U_lda = lda_subspace(Xtr, ytr, r)
    U_rand = random_subspace(Xtr, r, seed=seed + 13)
    U_pls = pls_subspace(Xtr, ytr, r)

    methods = {
        "full": None,
        "dmd_u": U_dmd,
        "pca_u": U_pca,
        "lda_u": U_lda,
        "rand_u": U_rand,
        "pls_u": U_pls,
    }

    full_eval = fit_logreg_representation(Xtr, ytr, Xte, yte, seed=seed + 1)
    out = {}
    rows = []

    for name, U in methods.items():
        if U is None:
            Xtr_rep, Xte_rep = Xtr, Xte
        else:
            Xtr_rep, Xte_rep = project_subspace(Xtr, U), project_subspace(Xte, U)
        ev = fit_logreg_representation(Xtr_rep, ytr, Xte_rep, yte, seed=seed + 11)
        out[name] = {
            "acc": float(ev["acc"]),
            "nll": float(ev["nll"]),
            "ece": float(ev["ece"]),
            "dim": int(Xtr_rep.shape[1]),
            "sufficiency_gap_nll": float(ev["nll"] - full_eval["nll"]),
            "sufficiency_gap_acc": float(full_eval["acc"] - ev["acc"]),
            "sufficiency_gap_ece": float(ev["ece"] - full_eval["ece"]),
        }
        rows.append({"method": name, **out[name]})


    return {
        "exp_name": "semantic_auditing",
        "r": int(r),
        "methods": out,
        "methods_table": rows,

    }


def experiment_residual_editing(dataset_name, Xtr, ytr, etr, Xte, yte, ete, seed=0, num_avg=8):
    r, q = choose_r_q(dataset_name, ytr, etr)
    q = min(q, Xtr.shape[1] - 1)

    fit_dmd = fit_real_dmd_bagged_refit(Xtr, ytr, r=r, q=q, split_seed=seed + 10, num_avg=num_avg)
    U_dmd = fit_dmd["Uhat"]
    V_dmd = fit_dmd["Vhat"]
    V_raw = fit_dmd["Vhat_raw"]

    U_pca = top_principal_subspace(Xtr, r)
    U_lda = lda_subspace(Xtr, ytr, r)
    U_rand = random_subspace(Xtr, r, seed=seed + 20)
    U_pls = pls_subspace(Xtr, ytr, r)

    fit_pca = fit_second_stage_given_U(Xtr, ytr, U_pca, q, shrink_alpha=0.10)
    fit_lda = fit_second_stage_given_U(Xtr, ytr, U_lda, q, shrink_alpha=0.10)
    fit_rand = fit_second_stage_given_U(Xtr, ytr, U_rand, q, shrink_alpha=0.10)
    fit_pls = fit_second_stage_given_U(Xtr, ytr, U_pls, q, shrink_alpha=0.10) if U_pls.shape[1] > 0 else {"Vhat": np.zeros((Xtr.shape[1], 0))}

    M_test = empirical_M_plugin(Xte, yte)
    T_test_common = empirical_T_perp_plugin(Xte, yte, U_dmd, shrink_alpha=0.10)
    T_env_common = empirical_T_env_oracle(Xte, yte, ete, U_dmd, shrink_alpha=0.10)

    full_label = fit_logreg_representation(Xtr, ytr, Xte, yte, seed=seed + 30)
    full_env = fit_env_probe_quadratic(Xtr, etr, Xte, ete, seed=seed + 31)

    methods = {
        "dmd": V_dmd,
        "raw_cov": V_raw,
        "pca_first": fit_pca["Vhat"],
        "lda_first": fit_lda["Vhat"],
        "rand_first": fit_rand["Vhat"],
        "pls_first": fit_pls["Vhat"],
    }

    out = {}
    rows = []
    for i, (name, Vhat) in enumerate(methods.items()):
        ev = evaluate_v_subspace(
            Vhat, Xtr, ytr, etr, Xte, yte, ete,
            M_test, T_test_common, T_env_common,
            seed=seed + 100 + i
        )
        ev["env_leak_reduction_vs_full"] = float(full_env["acc"] - ev["env_acc_after"])
        ev["label_change_vs_full"] = float(ev["label_acc_after"] - full_label["acc"])
        ev["label_nll_change_vs_full"] = float(ev["label_nll_after"] - full_label["nll"])
        out[name] = ev
        rows.append({"method": name, **ev})


    return {
        "exp_name": "residual_editing",
        "r": int(r),
        "q": int(q),
        "methods": out,
        "methods_table": rows,

        "fit_artifacts": {
            "U_dmd": U_dmd,
            "V_dmd": V_dmd,
            "V_raw": V_raw,
            "That_dmd": fit_dmd["That"],
            "That_raw": fit_dmd["That_raw"],
        }
    }


def compute_bridge_trial_metrics(
    dataset_name,
    Xfit, yfit, efit,
    Xval, yval,
    Xte, yte, ete,
    seed=0,
):
    r, q = choose_r_q(dataset_name, yfit, efit)
    q = min(q, Xfit.shape[1] - 1)

    fit = fit_real_dmd_bagged_refit(Xfit, yfit, r=r, q=q, split_seed=seed, num_avg=6)
    Uhat = fit["Uhat"]
    Vhat = fit["Vhat"]
    Vraw = fit["Vhat_raw"]

    M_val = empirical_M_plugin(Xval, yval)
    T_val = empirical_T_perp_plugin(Xval, yval, Uhat, shrink_alpha=0.10)

    mean_cap_dmd_val = mean_capture(Vhat, M_val)
    mean_cap_raw_val = mean_capture(Vraw, M_val)
    hetero_cap_dmd_val = hetero_capture(Vhat, T_val)
    hetero_cap_raw_val = hetero_capture(Vraw, T_val)

    proxy_purity_dmd = background_purity(hetero_cap_dmd_val, mean_cap_dmd_val)
    proxy_purity_raw = background_purity(hetero_cap_raw_val, mean_cap_raw_val)
    proxy_purity_gain = float(proxy_purity_dmd - proxy_purity_raw)

    Xfit_v = residualize_subspace(Xfit, Vhat)
    Xval_v = residualize_subspace(Xval, Vhat)
    Xfit_rawv = residualize_subspace(Xfit, Vraw)
    Xval_rawv = residualize_subspace(Xval, Vraw)

    val_label_dmd = fit_logreg_representation(Xfit_v, yfit, Xval_v, yval, seed=seed + 1)
    val_label_raw = fit_logreg_representation(Xfit_rawv, yfit, Xval_rawv, yval, seed=seed + 2)
    proxy_label_gain = float(val_label_dmd["acc"] - val_label_raw["acc"])

    M_test = empirical_M_plugin(Xte, yte)
    T_test = empirical_T_perp_plugin(Xte, yte, Uhat, shrink_alpha=0.10)
    T_env = empirical_T_env_oracle(Xte, yte, ete, Uhat, shrink_alpha=0.10)

    dmd_ev = evaluate_v_subspace(Vhat, Xfit, yfit, efit, Xte, yte, ete, M_test, T_test, T_env, seed=seed + 10)
    raw_ev = evaluate_v_subspace(Vraw, Xfit, yfit, efit, Xte, yte, ete, M_test, T_test, T_env, seed=seed + 20)

    return {
        "log_lambda_q_That": float(np.log10(max(fit["lambda_q_That"], 1e-12))),
        "proxy_purity_gain_vs_raw": proxy_purity_gain,
        "proxy_label_gain_vs_raw": proxy_label_gain,
        "oracle_purity_gain_vs_raw": float(dmd_ev["oracle_purity"] - raw_ev["oracle_purity"]),
        "env_leak_reduction_vs_raw": float(raw_ev["env_acc_after"] - dmd_ev["env_acc_after"]),
        "label_gain_vs_raw": float(dmd_ev["label_acc_after"] - raw_ev["label_acc_after"]),
    }


def experiment_bridge_diagnostics(
    dataset_name,
    Xtr, ytr, etr,
    Xte, yte, ete,
    repeats=8,
    fit_frac=0.7,
    seed=0,
):
    records = []
    for rep in range(repeats):
        idx_fit, idx_val = train_val_split_by_class(ytr, fit_frac=fit_frac, seed=seed + 101 * rep)
        Xfit, yfit, efit = Xtr[idx_fit], ytr[idx_fit], etr[idx_fit]
        Xval, yval = Xtr[idx_val], ytr[idx_val]

        rec = compute_bridge_trial_metrics(
            dataset_name,
            Xfit, yfit, efit,
            Xval, yval,
            Xte, yte, ete,
            seed=seed + 1000 + rep,
        )
        rec["repeat_id"] = int(rep)
        records.append(rec)

    proxy = np.array([r["proxy_purity_gain_vs_raw"] for r in records], dtype=float)
    proxy_lab = np.array([r["proxy_label_gain_vs_raw"] for r in records], dtype=float)
    loglam = np.array([r["log_lambda_q_That"] for r in records], dtype=float)
    oracle_gain = np.array([r["oracle_purity_gain_vs_raw"] for r in records], dtype=float)
    leak_red = np.array([r["env_leak_reduction_vs_raw"] for r in records], dtype=float)
    label_gain = np.array([r["label_gain_vs_raw"] for r in records], dtype=float)

    metrics = {
        "corr_proxy_vs_oracle_purity_gain": pearson_corr(proxy, oracle_gain),
        "corr_proxy_vs_env_leak_reduction": pearson_corr(proxy, leak_red),
        "corr_proxy_label_vs_test_label_gain": pearson_corr(proxy_lab, label_gain),
        "corr_loglambda_vs_oracle_purity_gain": pearson_corr(loglam, oracle_gain),
        "corr_loglambda_vs_env_leak_reduction": pearson_corr(loglam, leak_red),
        "top_half_proxy_minus_bottom_half_oracle_gain": top_bottom_gap(proxy, oracle_gain),
        "top_half_proxy_minus_bottom_half_env_leak_red": top_bottom_gap(proxy, leak_red),
        "repeats": int(repeats),
    }


    return {
        "exp_name": "bridge_diagnostics",
        "metrics": metrics,

        "trial_records": records,
    }


def tercile_means(score, target):
    score = np.asarray(score, dtype=float)
    target = np.asarray(target, dtype=float)
    if len(score) < 3:
        return 0.0, 0.0, 0.0
    q1 = np.quantile(score, 1.0 / 3.0)
    q2 = np.quantile(score, 2.0 / 3.0)
    low = target[score <= q1]
    mid = target[(score > q1) & (score < q2)]
    high = target[score >= q2]
    return (
        float(np.mean(low)) if low.size > 0 else 0.0,
        float(np.mean(mid)) if mid.size > 0 else 0.0,
        float(np.mean(high)) if high.size > 0 else 0.0,
    )


def experiment_failure_cases(
    dataset_name,
    Xtr, ytr, etr,
    Xte, yte, ete,
    subset_fracs=(0.20, 0.35, 0.50, 0.70, 0.90, 1.00),
    repeats=4,
    fit_frac=0.7,
    seed=0,
):
    records = []
    trial_id = 0
    for frac in subset_fracs:
        for rep in range(repeats):
            idx_sub = stratified_subsample_by_class(ytr, frac=float(frac), seed=seed + 101 * trial_id)
            Xs, ys, es = Xtr[idx_sub], ytr[idx_sub], etr[idx_sub]

            idx_fit, idx_val = train_val_split_by_class(ys, fit_frac=fit_frac, seed=seed + 1000 + trial_id)
            Xfit, yfit, efit = Xs[idx_fit], ys[idx_fit], es[idx_fit]
            Xval, yval = Xs[idx_val], ys[idx_val]

            rec = compute_bridge_trial_metrics(
                dataset_name,
                Xfit, yfit, efit,
                Xval, yval,
                Xte, yte, ete,
                seed=seed + 2000 + trial_id,
            )
            rec["subset_frac"] = float(frac)
            rec["subset_n"] = int(len(idx_sub))
            rec["failure_oracle"] = bool(rec["oracle_purity_gain_vs_raw"] < 0.0)
            rec["failure_env"] = bool(rec["env_leak_reduction_vs_raw"] < 0.0)
            records.append(rec)
            trial_id += 1

    loglam = np.array([r["log_lambda_q_That"] for r in records], dtype=float)
    proxy = np.array([r["proxy_purity_gain_vs_raw"] for r in records], dtype=float)
    oracle_gain = np.array([r["oracle_purity_gain_vs_raw"] for r in records], dtype=float)
    leak_red = np.array([r["env_leak_reduction_vs_raw"] for r in records], dtype=float)
    fail_env = np.array([float(r["failure_env"]) for r in records], dtype=float)
    fail_orc = np.array([float(r["failure_oracle"]) for r in records], dtype=float)

    low_env, mid_env, high_env = tercile_means(proxy, fail_env)
    low_orc, mid_orc, high_orc = tercile_means(proxy, fail_orc)

    metrics = {
        "corr_proxy_vs_oracle_gain": pearson_corr(proxy, oracle_gain),
        "corr_proxy_vs_env_leak_reduction": pearson_corr(proxy, leak_red),
        "corr_loglambda_vs_oracle_gain": pearson_corr(loglam, oracle_gain),
        "corr_loglambda_vs_env_leak_reduction": pearson_corr(loglam, leak_red),
        "env_failure_rate_low_proxy": low_env,
        "env_failure_rate_mid_proxy": mid_env,
        "env_failure_rate_high_proxy": high_env,
        "oracle_failure_rate_low_proxy": low_orc,
        "oracle_failure_rate_mid_proxy": mid_orc,
        "oracle_failure_rate_high_proxy": high_orc,
        "top_half_proxy_minus_bottom_half_env_gain": top_bottom_gap(proxy, leak_red),
        "top_half_proxy_minus_bottom_half_oracle_gain": top_bottom_gap(proxy, oracle_gain),
        "num_trials": int(len(records)),
    }

    return metrics


def experiment_stability(
    dataset_name,
    Xtr, ytr, etr,
    Xte, yte, ete,
    repeats=8,
    num_avg=8,
    seed=0,
):
    r, q = choose_r_q(dataset_name, ytr, etr)
    q = min(q, Xtr.shape[1] - 1)

    U_single_list, V_single_list = [], []
    U_bag_list, V_bag_list = [], []

    purity_single_list, purity_bag_list = [], []
    label_single_list, label_bag_list = [], []

    for rep in range(repeats):
        fit_single = fit_real_dmd_single_split_refit(
            X_train=Xtr, y_train=ytr, r=r, q=q,
            split_seed=seed + 100 * rep,
            shrink_alpha=0.10,
        )
        fit_bag = fit_real_dmd_bagged_refit(
            X_train=Xtr, y_train=ytr, r=r, q=q,
            split_seed=seed + 1000 + rep,
            num_avg=num_avg,
            shrink_alpha=0.10,
        )

        U_single, V_single = fit_single["Uhat"], fit_single["Vhat"]
        U_bag, V_bag = fit_bag["Uhat"], fit_bag["Vhat"]

        M_test_single = empirical_M_plugin(Xte, yte)
        T_test_single = empirical_T_perp_plugin(Xte, yte, U_single, shrink_alpha=0.10)
        T_env_single = empirical_T_env_oracle(Xte, yte, ete, U_single, shrink_alpha=0.10)
        ev_single = evaluate_v_subspace(V_single, Xtr, ytr, etr, Xte, yte, ete, M_test_single, T_test_single, T_env_single, seed=seed + 2000 + rep)

        M_test_bag = empirical_M_plugin(Xte, yte)
        T_test_bag = empirical_T_perp_plugin(Xte, yte, U_bag, shrink_alpha=0.10)
        T_env_bag = empirical_T_env_oracle(Xte, yte, ete, U_bag, shrink_alpha=0.10)
        ev_bag = evaluate_v_subspace(V_bag, Xtr, ytr, etr, Xte, yte, ete, M_test_bag, T_test_bag, T_env_bag, seed=seed + 3000 + rep)

        U_single_list.append(U_single)
        V_single_list.append(V_single)
        U_bag_list.append(U_bag)
        V_bag_list.append(V_bag)

        purity_single_list.append(ev_single["purity"])
        purity_bag_list.append(ev_bag["purity"])
        label_single_list.append(ev_single["label_acc_after"])
        label_bag_list.append(ev_bag["label_acc_after"])

    U_single_mu, U_single_sd = mean_pairwise_subspace_distance(U_single_list)
    U_bag_mu, U_bag_sd = mean_pairwise_subspace_distance(U_bag_list)
    V_single_mu, V_single_sd = mean_pairwise_subspace_distance(V_single_list)
    V_bag_mu, V_bag_sd = mean_pairwise_subspace_distance(V_bag_list)

    purity_single_mu, purity_single_sd = mean_std(purity_single_list)
    purity_bag_mu, purity_bag_sd = mean_std(purity_bag_list)
    label_single_mu, label_single_sd = mean_std(label_single_list)
    label_bag_mu, label_bag_sd = mean_std(label_bag_list)

    metrics = {
        "pairwise_U_single_mean": U_single_mu,
        "pairwise_U_bagged_mean": U_bag_mu,
        "pairwise_V_single_mean": V_single_mu,
        "pairwise_V_bagged_mean": V_bag_mu,
        "U_mean_reduction_ratio": float((U_single_mu - U_bag_mu) / max(U_single_mu, 1e-12)),
        "V_mean_reduction_ratio": float((V_single_mu - V_bag_mu) / max(V_single_mu, 1e-12)),
        "purity_single_std": purity_single_sd,
        "purity_bagged_std": purity_bag_sd,
        "label_single_std": label_single_sd,
        "label_bagged_std": label_bag_sd,
        "purity_std_reduction_ratio": float((purity_single_sd - purity_bag_sd) / max(purity_single_sd, 1e-12)),
        "label_std_reduction_ratio": float((label_single_sd - label_bag_sd) / max(label_single_sd, 1e-12)),
        "repeats": int(repeats),
    }


    return {
        "exp_name": "stability",
        "metrics": metrics,

    }


def experiment_waterbirds_coverage_sweep(
    Xtr, ytr, etr,
    Xte, yte, ete,
    num_avg=8,
    seed=0,
):
    if unique_count(etr) != 2:
        return {
            "exp_name": "waterbirds_coverage_sweep",
            "skipped": True,
            "reason": "env_not_binary",
        }

    r, q = choose_r_q("waterbirds", ytr, etr)
    q = min(q, Xtr.shape[1] - 1)

    class_counts = [np.sum(ytr == c) for c in np.unique(ytr)]
    total_per_class = int(0.5 * min(class_counts))
    total_per_class = max(total_per_class, 100)

    coverage_grid = [0.02, 0.05, 0.10, 0.20, 0.35, 0.50]
    num_repeats = 3

    records = []
    trial_id = 0
    for frac_id, frac in enumerate(coverage_grid):
        for rep in range(num_repeats):
            idx = binary_env_fixed_size_subset(
                ytr, etr,
                total_per_class=total_per_class,
                minor_frac=frac,
                seed=seed + 1000 + 100 * frac_id + rep,
            )
            Xs, ys, es = Xtr[idx], ytr[idx], etr[idx]

            fit = fit_real_dmd_bagged_refit(
                X_train=Xs,
                y_train=ys,
                r=r,
                q=q,
                split_seed=seed + 2000 + trial_id,
                num_avg=num_avg,
                shrink_alpha=0.10,
            )

            Uhat = fit["Uhat"]
            Vhat = fit["Vhat"]
            Vraw = fit["Vhat_raw"]

            M_test = empirical_M_plugin(Xte, yte)
            T_test = empirical_T_perp_plugin(Xte, yte, Uhat, shrink_alpha=0.10)
            T_env = empirical_T_env_oracle(Xte, yte, ete, Uhat, shrink_alpha=0.10)

            dmd_ev = evaluate_v_subspace(Vhat, Xs, ys, es, Xte, yte, ete, M_test, T_test, T_env, seed=seed + 3000 + trial_id)
            raw_ev = evaluate_v_subspace(Vraw, Xs, ys, es, Xte, yte, ete, M_test, T_test, T_env, seed=seed + 4000 + trial_id)

            support_min = float(min(np.sum((ys == c) & (es == ee)) for c in np.unique(ys) for ee in np.unique(es)))

            records.append({
                "coverage_frac": float(frac),
                "support_min_cell_count": support_min,
                "subset_n": int(len(idx)),
                "log_lambda_q_That": float(np.log10(max(fit["lambda_q_That"], 1e-12))),
                "purity_gain_vs_raw": float(dmd_ev["purity"] - raw_ev["purity"]),
                "oracle_purity_gain_vs_raw": float(dmd_ev["oracle_purity"] - raw_ev["oracle_purity"]),
                "env_leak_reduction_vs_raw": float(raw_ev["env_acc_after"] - dmd_ev["env_acc_after"]),
                "label_gain_vs_raw": float(dmd_ev["label_acc_after"] - raw_ev["label_acc_after"]),
            })
            trial_id += 1

    frac_arr = np.array([r["coverage_frac"] for r in records], dtype=float)
    support_arr = np.array([r["support_min_cell_count"] for r in records], dtype=float)
    oracle_purity_gain = np.array([r["oracle_purity_gain_vs_raw"] for r in records], dtype=float)
    leak_red = np.array([r["env_leak_reduction_vs_raw"] for r in records], dtype=float)
    loglam = np.array([r["log_lambda_q_That"] for r in records], dtype=float)

    metrics = {
        "corr_frac_vs_oracle_purity_gain": pearson_corr(frac_arr, oracle_purity_gain),
        "corr_frac_vs_env_leak_reduction": pearson_corr(frac_arr, leak_red),
        "corr_support_vs_oracle_purity_gain": pearson_corr(support_arr, oracle_purity_gain),
        "corr_support_vs_env_leak_reduction": pearson_corr(support_arr, leak_red),
        "corr_loglambda_vs_oracle_purity_gain": pearson_corr(loglam, oracle_purity_gain),
        "corr_loglambda_vs_env_leak_reduction": pearson_corr(loglam, leak_red),
        "top_half_support_minus_bottom_half_oracle_gain": top_bottom_gap(support_arr, oracle_purity_gain),
        "top_half_support_minus_bottom_half_leak_reduction": top_bottom_gap(support_arr, leak_red),
        "num_trials": int(len(records)),
        "total_per_class": int(total_per_class),
    }


    return {
        "exp_name": "waterbirds_coverage_sweep",
        "skipped": False,
        "metrics": metrics,

        "trial_records": records,
    }


def select_rank_by_permutation_M(X, y, num_perm=32, alpha=0.95, max_rank=20, seed=0):
    max_rank = min(int(max_rank), X.shape[1], max(1, unique_count(y) - 1))
    M_obs = empirical_M_plugin(X, y)
    obs = top_eigenvalues(M_obs, max_rank=max_rank)

    null_eigs = []
    rng = np.random.default_rng(seed)
    for _ in range(num_perm):
        yp = y.copy()
        rng.shuffle(yp)
        M_perm = empirical_M_plugin(X, yp)
        null_eigs.append(top_eigenvalues(M_perm, max_rank=max_rank))
    null_eigs = np.asarray(null_eigs, dtype=float)
    null_q = np.quantile(null_eigs, alpha, axis=0)

    mask = obs > null_q
    selected_rank = int(np.max(np.where(mask)[0]) + 1) if np.any(mask) else 0

    return {
        "selected_rank": int(selected_rank),
        "observed_eigs": obs,
        "null_eigs_samples": null_eigs,
        "null_q_alpha": null_q,
        "num_perm": int(num_perm),
        "alpha": float(alpha),
        "max_rank": int(max_rank),
    }


def select_rank_by_permutation_T(X, y, Uproj, num_perm=32, alpha=0.95, max_rank=20, seed=0):
    max_rank = min(int(max_rank), X.shape[1])
    T_obs = empirical_T_perp_plugin(X, y, Uproj, shrink_alpha=0.10)
    obs = top_eigenvalues(T_obs, max_rank=max_rank)

    null_eigs = []
    rng = np.random.default_rng(seed)
    for _ in range(num_perm):
        yp = y.copy()
        rng.shuffle(yp)
        T_perm = empirical_T_perp_plugin(X, yp, Uproj, shrink_alpha=0.10)
        null_eigs.append(top_eigenvalues(T_perm, max_rank=max_rank))
    null_eigs = np.asarray(null_eigs, dtype=float)
    null_q = np.quantile(null_eigs, alpha, axis=0)

    mask = obs > null_q
    selected_rank = int(np.max(np.where(mask)[0]) + 1) if np.any(mask) else 0

    return {
        "selected_rank": int(selected_rank),
        "observed_eigs": obs,
        "null_eigs_samples": null_eigs,
        "null_q_alpha": null_q,
        "num_perm": int(num_perm),
        "alpha": float(alpha),
        "max_rank": int(max_rank),
    }


def residual_top3_eig_sum(T):
    vals = np.maximum(top_eigenvalues(T, max_rank=10), 0.0)
    return float(np.sum(vals[:min(3, len(vals))]))


def residual_eigengap_ratio(T, q=3):
    vals = np.maximum(top_eigenvalues(T, max_rank=max(q + 1, 6)), 0.0)
    if len(vals) <= q:
        if len(vals) >= 2:
            return float(vals[0] / max(vals[1], 1e-12))
        return 0.0
    return float(vals[q - 1] / max(vals[q], 1e-12))


def residual_mass_above_null(X, y, Uproj, shrink_alpha=0.10, q=3, num_perm=24, seed=0):
    T_obs = empirical_T_perp_plugin(X, y, Uproj, shrink_alpha=shrink_alpha)
    obs_top3 = residual_top3_eig_sum(T_obs)
    obs_trace = float(max(np.trace(T_obs), 1e-12))

    rng = np.random.default_rng(seed)
    null_top3 = []
    for _ in range(num_perm):
        yp = y.copy()
        rng.shuffle(yp)
        T_perm = empirical_T_perp_plugin(X, yp, Uproj, shrink_alpha=shrink_alpha)
        null_top3.append(residual_top3_eig_sum(T_perm))
    null_top3 = np.asarray(null_top3, dtype=float)

    above_null = max(0.0, obs_top3 - float(np.mean(null_top3)))
    explained_above_null = float(above_null / obs_trace)
    return {
        "top3_obs": float(obs_top3),
        "null_top3_mean": float(np.mean(null_top3)) if len(null_top3) > 0 else 0.0,
        "null_top3_std": float(np.std(null_top3)) if len(null_top3) > 0 else 0.0,
        "explained_spectral_mass_above_null": explained_above_null,
        "null_top3_samples": null_top3,
        "T_obs": T_obs,
    }


def cluster_balance(X, y, max_clusters=3, reduce_dim=8, seed=0):
    vals = []
    for c in sorted(np.unique(y).tolist()):
        idx = np.where(y == c)[0]
        Xc = X[idx]
        if Xc.shape[0] < 12:
            continue
        d_eff = min(reduce_dim, Xc.shape[1], max(2, Xc.shape[0] - 1))
        if d_eff < Xc.shape[1]:
            try:
                pca = PCA(n_components=d_eff, whiten=False, random_state=seed)
                Xcr = pca.fit_transform(Xc)
            except Exception:
                Xcr = Xc
        else:
            Xcr = Xc

        k = min(max_clusters, max(2, Xcr.shape[0] // 40))
        k = min(k, Xcr.shape[0] - 1)
        if k <= 1:
            vals.append(1.0)
            continue
        try:
            km = KMeans(n_clusters=k, random_state=seed, n_init=10)
            lab = km.fit_predict(Xcr)
            cnt = np.bincount(lab, minlength=k).astype(float)
            p = cnt / np.sum(cnt)
            H = -np.sum(p * np.log(p + 1e-12))
            eff = np.exp(H) / float(k)
            vals.append(float(eff))
        except Exception:
            vals.append(0.0)
    if len(vals) == 0:
        return 0.0
    return float(np.mean(vals))


def split_stability_dmd(dataset_name, Xtr, ytr, etr, q_eval=3, repeats=5, subset_frac=0.85, num_avg=6, seed=0):
    Vs = []
    r, q = choose_r_q(dataset_name, ytr, etr)
    q = min(max(q_eval, 1), q, Xtr.shape[1] - 1)
    for rep in range(repeats):
        idx = stratified_subsample_by_class(ytr, frac=subset_frac, seed=seed + 99 * rep)
        Xs, ys, es = Xtr[idx], ytr[idx], etr[idx]
        fit = fit_real_dmd_bagged_refit(Xs, ys, r=r, q=q, split_seed=seed + 1000 + rep, num_avg=num_avg)
        Vs.append(fit["Vhat"][:, :min(q_eval, fit["Vhat"].shape[1])])

    if len(Vs) <= 1:
        return {"split_stability": 0.0, "split_instability": 1.0}

    dist_mu, dist_sd = mean_pairwise_subspace_distance(Vs)
    ov_mu, ov_sd = mean_pairwise_subspace_overlap(Vs)
    stability = float(ov_mu)
    instability = float(dist_mu)
    return {
        "split_stability": stability,
        "split_instability": instability,
        "pairwise_overlap_mean": float(ov_mu),
        "pairwise_overlap_std": float(ov_sd),
        "pairwise_distance_mean": float(dist_mu),
        "pairwise_distance_std": float(dist_sd),
    }


def residual_diagnostics(
    dataset_name,
    Xtr, ytr, etr,
    num_avg=8,
    q_eval=3,
    num_perm=24,
    split_repeats=5,
    seed=0,
):
    r, _ = choose_r_q(dataset_name, ytr, etr)
    fit = fit_real_dmd_bagged_refit(Xtr, ytr, r=r, q=max(q_eval, 8),
                                    split_seed=seed+10, num_avg=num_avg)
    u = fit["Uhat"]
    mass = residual_mass_above_null(Xtr, ytr, u, q=q_eval, num_perm=num_perm, seed=seed+11)
    support = cluster_balance(residualize_subspace(Xtr, u), ytr, seed=seed+12)
    stability = split_stability_dmd(dataset_name, Xtr, ytr, etr, q_eval=q_eval,
                                    repeats=split_repeats, subset_frac=.85,
                                    num_avg=min(num_avg,6), seed=seed+800)
    return dict(eigengap_ratio=residual_eigengap_ratio(fit["That"], q=q_eval),
                explained_spectral_mass_above_null=mass["explained_spectral_mass_above_null"],
                cluster_balance=support, split_stability=stability["split_stability"])


def experiment_abstention_protocol(
    dataset_name,
    Xtr, ytr, etr,
    Xte, yte, ete,
    subset_fracs=(1.0, 0.7, 0.4, 0.2),
    repeats=5,
    num_avg=8,
    q_eval=3,
    num_perm=24,
    gate_support=0.45,
    gate_stability=0.55,
    gate_mass=0.01,
    label_damage_tol=0.02,
    seed=0,
):
    records = []
    trial_id = 0
    r, q = choose_r_q(dataset_name, ytr, etr)
    q = min(q, Xtr.shape[1] - 1)

    full_label = fit_logreg_representation(Xtr, ytr, Xte, yte, seed=seed + 1)
    full_env = fit_env_probe_quadratic(Xtr, etr, Xte, ete, seed=seed + 2)

    for frac in subset_fracs:
        for rep in range(repeats):
            idx_sub = stratified_subsample_by_class(ytr, frac=float(frac), seed=seed + 100 * trial_id)
            Xs, ys, es = Xtr[idx_sub], ytr[idx_sub], etr[idx_sub]

            fit = fit_real_dmd_bagged_refit(Xs, ys, r=r, q=q, split_seed=seed + 2000 + trial_id, num_avg=num_avg)
            Uhat = fit["Uhat"]
            Vhat = fit["Vhat"][:, :min(q_eval, fit["Vhat"].shape[1])]
            Vraw = fit["Vhat_raw"][:, :min(q_eval, fit["Vhat_raw"].shape[1])]

            mass_rep = residual_mass_above_null(Xs, ys, Uhat, q=q_eval, num_perm=num_perm, seed=seed + 3000 + trial_id)
            support = cluster_balance(residualize_subspace(Xs, Uhat), ys, seed=seed + 3001 + trial_id)
            stab = split_stability_dmd(
                dataset_name, Xs, ys, es,
                q_eval=q_eval,
                repeats=min(4, repeats + 1),
                subset_frac=0.85,
                num_avg=min(num_avg, 6),
                seed=seed + 3100 + trial_id,
            )

            M_test = empirical_M_plugin(Xte, yte)
            T_test = empirical_T_perp_plugin(Xte, yte, Uhat, shrink_alpha=0.10)
            T_env = empirical_T_env_oracle(Xte, yte, ete, Uhat, shrink_alpha=0.10)

            dmd_ev = evaluate_v_subspace(Vhat, Xs, ys, es, Xte, yte, ete, M_test, T_test, T_env, seed=seed + 3200 + trial_id)
            raw_ev = evaluate_v_subspace(Vraw, Xs, ys, es, Xte, yte, ete, M_test, T_test, T_env, seed=seed + 3300 + trial_id)

            always_env_red = float(full_env["acc"] - dmd_ev["env_acc_after"])
            always_label_drop = float(full_label["acc"] - dmd_ev["label_acc_after"])
            always_oracle_gain_vs_raw = float(dmd_ev["oracle_purity"] - raw_ev["oracle_purity"])

            gate_pass = bool(
                (support >= gate_support) and
                (stab["split_stability"] >= gate_stability) and
                (mass_rep["explained_spectral_mass_above_null"] >= gate_mass)
            )

            if gate_pass:
                gated_env_red = always_env_red
                gated_label_drop = always_label_drop
                gated_oracle_gain_vs_raw = always_oracle_gain_vs_raw
                action = "edit"
            else:
                gated_env_red = 0.0
                gated_label_drop = 0.0
                gated_oracle_gain_vs_raw = 0.0
                action = "abstain"

            always_harm = bool((always_env_red <= 0.0) or (always_label_drop > label_damage_tol))
            gated_harm = bool((action == "edit") and ((gated_env_red <= 0.0) or (gated_label_drop > label_damage_tol)))

            records.append({
                "trial_id": int(trial_id),
                "subset_frac": float(frac),
                "subset_n": int(len(idx_sub)),
                "gate_pass": int(gate_pass),
                "action": action,
                "support_quality": float(support),
                "split_stability": float(stab["split_stability"]),
                "split_instability": float(stab["split_instability"]),
                "top3_residual_eig_sum": float(mass_rep["top3_obs"]),
                "explained_spectral_mass_above_null": float(mass_rep["explained_spectral_mass_above_null"]),
                "eigengap_ratio": float(residual_eigengap_ratio(fit["That"], q=q_eval)),
                "always_env_leak_reduction_vs_full": float(always_env_red),
                "always_label_acc_drop_vs_full": float(always_label_drop),
                "always_oracle_purity_gain_vs_raw": float(always_oracle_gain_vs_raw),
                "always_harm": int(always_harm),
                "gated_env_leak_reduction_vs_full": float(gated_env_red),
                "gated_label_acc_drop_vs_full": float(gated_label_drop),
                "gated_oracle_purity_gain_vs_raw": float(gated_oracle_gain_vs_raw),
                "gated_harm": int(gated_harm),
            })
            trial_id += 1

    df = pd.DataFrame(records)
    metrics = {
        "always_mean_env_leak_reduction": float(df["always_env_leak_reduction_vs_full"].mean()) if len(df) > 0 else 0.0,
        "gated_mean_env_leak_reduction": float(df["gated_env_leak_reduction_vs_full"].mean()) if len(df) > 0 else 0.0,
        "always_mean_label_drop": float(df["always_label_acc_drop_vs_full"].mean()) if len(df) > 0 else 0.0,
        "gated_mean_label_drop": float(df["gated_label_acc_drop_vs_full"].mean()) if len(df) > 0 else 0.0,
        "always_harm_rate": float(df["always_harm"].mean()) if len(df) > 0 else 0.0,
        "gated_harm_rate": float(df["gated_harm"].mean()) if len(df) > 0 else 0.0,
        "gate_pass_rate": float(df["gate_pass"].mean()) if len(df) > 0 else 0.0,
        "always_mean_oracle_gain_vs_raw": float(df["always_oracle_purity_gain_vs_raw"].mean()) if len(df) > 0 else 0.0,
        "gated_mean_oracle_gain_vs_raw": float(df["gated_oracle_purity_gain_vs_raw"].mean()) if len(df) > 0 else 0.0,
    }


    return {
        "exp_name": "abstention_protocol",
        "gate": {
            "support_threshold": float(gate_support),
            "stability_threshold": float(gate_stability),
            "mass_threshold": float(gate_mass),
            "label_damage_tol": float(label_damage_tol),
        },
        "metrics": metrics,

        "trial_records": records,
    }


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def synthetic_quotient_invariance(seed=0, n=400):
    z = np.linspace(-3.0, 3.0, n)

    s1 = z.copy()
    p1 = sigmoid(2.2 * s1)

    s2 = np.tanh(0.9 * z)
    p2 = sigmoid(2.2 * np.arctanh(s2) / 0.9)

    df = pd.DataFrame({
        "z": z,
        "latent_param_1": s1,
        "latent_param_2": s2,
        "posterior_1": p1,
        "posterior_2": p2,
    })
    return df


def synthetic_contamination_curve(seed=0, strengths=None, n=1200, p=32):
    if strengths is None:
        strengths = np.linspace(0.0, 1.5, 9)

    rng = np.random.default_rng(seed)
    rows = []

    for a in strengths:
        U = np.zeros((p, 1)); U[0, 0] = 1.0
        V = np.zeros((p, 1)); V[1, 0] = 1.0

        y = rng.integers(0, 2, size=n)
        s = (2 * y - 1)[:, None] + 0.25 * rng.normal(size=(n, 1))
        b = rng.normal(size=(n, 1))
        contam = (2 * y - 1)[:, None] * a * rng.normal(size=(n, 1))

        X = s @ U.T + b @ V.T + contam @ U.T + 0.3 * rng.normal(size=(n, p))

        M = empirical_M_plugin(X, y)
        Uhat, _ = top_eigenspace(M, 1)
        Tq = empirical_T_perp_plugin(X, y, Uhat, shrink_alpha=0.10)
        Vq, _ = top_eigenspace(Tq, 1)

        Tr = empirical_T_raw_plugin(X, y, shrink_alpha=0.10)
        Vr, _ = top_eigenspace(Tr, 1)

        trueV = V[:, :1]
        purity_q = subspace_overlap(Vq, trueV)
        purity_r = subspace_overlap(Vr, trueV)

        rows.append({
            "contamination_strength": float(a),
            "quotient_first_overlap": float(purity_q),
            "raw_second_order_overlap": float(purity_r),
        })

    return pd.DataFrame(rows)


def synthetic_phase_heatmap(seed=0, signal_grid=None, support_grid=None, reps=5):
    if signal_grid is None:
        signal_grid = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5]
    if support_grid is None:
        support_grid = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]

    rng = np.random.default_rng(seed)
    rows = []
    p = 24

    for sig in signal_grid:
        for sup in support_grid:
            gains = []
            for rep in range(reps):
                n_per_class = int(sup)
                n = 2 * n_per_class
                y = np.concatenate([np.zeros(n_per_class, dtype=int), np.ones(n_per_class, dtype=int)])

                U = np.zeros((p, 1)); U[0, 0] = 1.0
                V = np.zeros((p, 1)); V[1, 0] = 1.0

                s = (2 * y - 1)[:, None] + 0.25 * rng.normal(size=(n, 1))
                b = np.sqrt(sig) * (2 * y - 1)[:, None] * rng.normal(size=(n, 1))
                X = s @ U.T + b @ V.T + 0.4 * rng.normal(size=(n, p))

                M = empirical_M_plugin(X, y)
                Uhat, _ = top_eigenspace(M, 1)

                Tq = empirical_T_perp_plugin(X, y, Uhat, shrink_alpha=0.10)
                Vq, _ = top_eigenspace(Tq, 1)

                Tr = empirical_T_raw_plugin(X, y, shrink_alpha=0.10)
                Vr, _ = top_eigenspace(Tr, 1)

                trueV = V[:, :1]
                gain = subspace_overlap(Vq, trueV) - subspace_overlap(Vr, trueV)
                gains.append(gain)

            rows.append({
                "residual_signal_strength": float(sig),
                "support_quality": float(sup),
                "mean_purity_gain_dmd_minus_raw": float(np.mean(gains)),
                "std_purity_gain_dmd_minus_raw": float(np.std(gains)),
            })

    return pd.DataFrame(rows)
