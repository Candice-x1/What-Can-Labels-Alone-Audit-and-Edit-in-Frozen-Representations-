"""Supervised subspaces, rank frontiers and probe families."""
import warnings
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
import dmd as base

def projector_overlap(A, B):
    """
    trace(P_A P_B) / min(dim A, dim B).
    """
    if A is None or B is None:
        return 0.0
    if A.shape[1] == 0 or B.shape[1] == 0:
        return 0.0
    PA = A @ A.T
    PB = B @ B.T
    return float(np.trace(PA @ PB) / max(1, min(A.shape[1], B.shape[1])))


def orthogonalize_against(U, V, tol=1e-10):
    """
    Orthonormal basis for span((I-UU^T)V).
    This makes quotient-first residual edits explicitly satisfy P_V U = 0.
    """
    if V is None or V.shape[1] == 0:
        p = U.shape[0] if U is not None and U.shape[0] > 0 else 0
        return np.zeros((p, 0), dtype=float)

    Vres = V.copy()
    if U is not None and U.shape[1] > 0:
        Vres = Vres - U @ (U.T @ Vres)

    Q, R = np.linalg.qr(Vres)
    diag = np.abs(np.diag(R)) if R.ndim == 2 else np.array([])
    keep = np.where(diag > tol)[0]

    if keep.size == 0:
        return np.zeros((V.shape[0], 0), dtype=float)

    return Q[:, keep]


def majority_baseline_accuracy(y_train, y_test):
    vals, counts = np.unique(y_train, return_counts=True)
    if len(vals) == 0:
        return 0.0
    maj = vals[np.argmax(counts)]
    return float(np.mean(np.asarray(y_test) == maj))


def fit_stage2_methods(
    dataset_name,
    Xtr,
    ytr,
    etr,
    q_max,
    num_avg=8,
    seed=0,
    shrink_alpha=0.10,
    r_override=None,
):
    if r_override is None:
        r, _ = base.choose_r_q(dataset_name, ytr, etr)
    else:
        r = int(r_override)

    q_max = min(int(q_max), max(1, Xtr.shape[1] - 1))

    fit_dmd = base.fit_real_dmd_bagged_refit(
        Xtr,
        ytr,
        r=r,
        q=q_max,
        split_seed=seed + 10,
        num_avg=num_avg,
        shrink_alpha=shrink_alpha,
    )
    U_dmd = fit_dmd["Uhat"]

    U_pca = base.top_principal_subspace(Xtr, r)
    U_lda = base.lda_subspace(Xtr, ytr, r)
    U_pls = base.pls_subspace(Xtr, ytr, r)
    U_rand = base.random_subspace(Xtr, r, seed=seed + 20)

    fit_pca = base.fit_second_stage_given_U(Xtr, ytr, U_pca, q_max, shrink_alpha=shrink_alpha)
    fit_lda = base.fit_second_stage_given_U(Xtr, ytr, U_lda, q_max, shrink_alpha=shrink_alpha)
    fit_rand = base.fit_second_stage_given_U(Xtr, ytr, U_rand, q_max, shrink_alpha=shrink_alpha)

    if U_pls.shape[1] > 0:
        fit_pls = base.fit_second_stage_given_U(
            Xtr, ytr, U_pls, q_max, shrink_alpha=shrink_alpha
        )
        V_pls_raw = fit_pls["Vhat"]
        T_pls = fit_pls["That"]
    else:
        V_pls_raw = np.zeros((Xtr.shape[1], 0), dtype=float)
        T_pls = np.zeros((Xtr.shape[1], Xtr.shape[1]), dtype=float)

    V_dmd = orthogonalize_against(U_dmd, fit_dmd["Vhat"])
    V_pca = orthogonalize_against(U_pca, fit_pca["Vhat"])
    V_lda = orthogonalize_against(U_lda, fit_lda["Vhat"])
    V_pls = orthogonalize_against(U_pls, V_pls_raw)
    V_rand = orthogonalize_against(U_rand, fit_rand["Vhat"])

    methods = {
        "dmd": {
            "U": U_dmd,
            "V": V_dmd,
            "T": fit_dmd["That"],
        },
        "raw_cov": {
            "U": np.zeros((Xtr.shape[1], 0), dtype=float),
            "V": fit_dmd["Vhat_raw"],
            "T": fit_dmd["That_raw"],
        },
        "pca_first": {
            "U": U_pca,
            "V": V_pca,
            "T": fit_pca["That"],
        },
        "lda_first": {
            "U": U_lda,
            "V": V_lda,
            "T": fit_lda["That"],
        },
        "pls_first": {
            "U": U_pls,
            "V": V_pls,
            "T": T_pls,
        },
        "rand_first": {
            "U": U_rand,
            "V": V_rand,
            "T": fit_rand["That"],
        },
    }

    artifacts = {
        "r": int(r),
        "q_max": int(q_max),
        "U_dmd": U_dmd,
        "U_lda": U_lda,
        "U_pls": U_pls,
        "U_pca": U_pca,
        "fit_dmd": fit_dmd,
    }
    return methods, artifacts


def fit_env_probe_linear(Xtr, etr, Xte, ete, seed=0):
    ev = base.fit_logreg_representation(Xtr, etr, Xte, ete, seed=seed)
    return {"acc": float(ev["acc"])}


def fit_env_probe_quadratic(Xtr, etr, Xte, ete, seed=0):
    ev = base.fit_env_probe_quadratic(Xtr, etr, Xte, ete, seed=seed)
    return {"acc": float(ev["acc"])}


def fit_env_probe_mlp(Xtr, etr, Xte, ete, seed=0, hidden_dim=64):
    etr = np.asarray(etr)
    ete = np.asarray(ete)
    env_classes = np.unique(etr)
    env_to_idx = {c: i for i, c in enumerate(env_classes)}

    if Xtr.shape[1] == 0 or len(env_classes) < 2:
        return {"acc": majority_baseline_accuracy(etr, ete)}

    etr_enc = np.array([env_to_idx[c] for c in etr], dtype=np.int64)
    ete_enc = np.array([env_to_idx[c] for c in ete], dtype=np.int64)

    scaler = StandardScaler(with_mean=True, with_std=True)
    Xtr_s = scaler.fit_transform(Xtr)
    Xte_s = scaler.transform(Xte)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=ConvergenceWarning)
        clf = MLPClassifier(
            hidden_layer_sizes=(hidden_dim,),
            activation="relu",
            alpha=1e-4,
            learning_rate_init=1e-3,
            max_iter=200,
            early_stopping=True,
            random_state=seed,
        )
        clf.fit(Xtr_s, etr_enc)

    pred = clf.predict(Xte_s)
    return {"acc": float(np.mean(pred == ete_enc))}


def eval_env_probe_family(Xtr, etr, Xte, ete, probes, seed=0):
    out = {}
    for p in probes:
        p = p.strip().lower()
        if p == "linear":
            out[p] = fit_env_probe_linear(Xtr, etr, Xte, ete, seed=seed + 1)["acc"]
        elif p == "quadratic":
            out[p] = fit_env_probe_quadratic(Xtr, etr, Xte, ete, seed=seed + 2)["acc"]
        elif p == "mlp":
            out[p] = fit_env_probe_mlp(Xtr, etr, Xte, ete, seed=seed + 3)["acc"]
        else:
            raise ValueError(f"Unknown probe: {p}")
    out["max"] = float(max(out.values())) if len(out) > 0 else 0.0
    return out


def experiment_stage1_equivalence(dataset_name, Xtr, ytr, etr, seed=0, num_avg=8):
    r, _ = base.choose_r_q(dataset_name, ytr, etr)
    q_dummy = min(8, Xtr.shape[1] - 1)

    _, artifacts = fit_stage2_methods(
        dataset_name, Xtr, ytr, etr,
        q_max=q_dummy,
        num_avg=num_avg,
        seed=seed,
    )

    U_dmd = artifacts["U_dmd"]
    U_lda = artifacts["U_lda"]
    U_pls = artifacts["U_pls"]

    return [dict(method="dmd_vs_lda", value=projector_overlap(U_dmd, U_lda)),
            dict(method="pls_vs_dmd", value=projector_overlap(U_pls, U_dmd))]


def experiment_frontier_budgeted(
    dataset_name,
    Xtr, ytr, etr,
    Xte, yte, ete,
    q_grid,
    num_avg=8,
    seed=0,
):
    q_grid = sorted(set(int(q) for q in q_grid if int(q) > 0))
    q_max = min(max(q_grid), Xtr.shape[1] - 1)

    methods, _ = fit_stage2_methods(
        dataset_name, Xtr, ytr, etr,
        q_max=q_max,
        num_avg=num_avg,
        seed=seed,
    )

    full_label = base.fit_logreg_representation(Xtr, ytr, Xte, yte, seed=seed + 10)
    full_env = base.fit_env_probe_quadratic(Xtr, etr, Xte, ete, seed=seed + 11)

    records = []

    for method in ("dmd", "raw_cov", "pca_first"):
        mf = methods[method]
        Vfull = mf["V"]
        for q in q_grid:
            q_eff = min(q, Vfull.shape[1])
            Vq = Vfull[:, :q_eff]

            Xtr_edit = base.residualize_subspace(Xtr, Vq)
            Xte_edit = base.residualize_subspace(Xte, Vq)

            lab = base.fit_logreg_representation(
                Xtr_edit, ytr, Xte_edit, yte, seed=seed + 100 + q_eff
            )
            env = base.fit_env_probe_quadratic(
                Xtr_edit, etr, Xte_edit, ete, seed=seed + 200 + q_eff
            )

            records.append({
                "experiment": "frontier_budget_curve",
                "method": method,
                "q": int(q_eff),
                "env_leak_reduction_vs_full": float(full_env["acc"] - env["acc"]),
                "label_change_vs_full": float(lab["acc"] - full_label["acc"]),
                "label_acc_drop_vs_full": float(full_label["acc"] - lab["acc"]),
                "label_nll_change_vs_full": float(lab["nll"] - full_label["nll"]),
                "label_acc_after": float(lab["acc"]),
                "label_nll_after": float(lab["nll"]),
            })

    return records


def experiment_alternative_probes(
    dataset_name,
    Xtr, ytr, etr,
    Xte, yte, ete,
    q_eval=8,
    probes=("linear", "quadratic", "mlp"),
    num_avg=8,
    seed=0,
):
    q_eval = min(int(q_eval), Xtr.shape[1] - 1)
    methods, _ = fit_stage2_methods(
        dataset_name, Xtr, ytr, etr,
        q_max=q_eval,
        num_avg=num_avg,
        seed=seed,
    )

    full_label = base.fit_logreg_representation(Xtr, ytr, Xte, yte, seed=seed + 10)
    full_envs = eval_env_probe_family(Xtr, etr, Xte, ete, probes=probes, seed=seed + 20)

    records = []

    full_row = {
        "experiment": "alternative_probes",
        "method": "full",
        "q": 0,
        "label_acc_after": float(full_label["acc"]),
        "label_nll_after": float(full_label["nll"]),
        "label_change_vs_full": 0.0,
        "label_nll_change_vs_full": 0.0,
    }
    for p, v in full_envs.items():
        full_row[f"env_acc_{p}"] = float(v)
        full_row[f"env_leak_reduction_{p}"] = 0.0
    records.append(full_row)

    for method in ["dmd"]:
        Vq = methods[method]["V"][:, :q_eval]
        Xtr_edit = base.residualize_subspace(Xtr, Vq)
        Xte_edit = base.residualize_subspace(Xte, Vq)

        lab = base.fit_logreg_representation(
            Xtr_edit, ytr, Xte_edit, yte, seed=seed + 100
        )
        envs = eval_env_probe_family(
            Xtr_edit, etr, Xte_edit, ete,
            probes=probes,
            seed=seed + 200,
        )

        row = {
            "experiment": "alternative_probes",
            "method": method,
            "q": int(q_eval),
            "label_acc_after": float(lab["acc"]),
            "label_nll_after": float(lab["nll"]),
            "label_change_vs_full": float(lab["acc"] - full_label["acc"]),
            "label_nll_change_vs_full": float(lab["nll"] - full_label["nll"]),
        }
        for p, v in envs.items():
            row[f"env_acc_{p}"] = float(v)
            row[f"env_leak_reduction_{p}"] = float(full_envs[p] - v)
        records.append(row)

    return records


def default_r_grid(dataset_name, ytr):
    dataset_name = dataset_name.lower()
    if dataset_name in ["celeba", "waterbirds"]:
        return [1, 2, 4]
    if dataset_name == "pacs":
        K = base.unique_count(ytr)
        return sorted(set([2, 4, min(6, K - 1)]))
    K = base.unique_count(ytr)
    return sorted(set([1, min(2, K - 1), min(4, K - 1)]))


def experiment_r_alpha_sensitivity(
    dataset_name,
    Xtr, ytr, etr,
    Xte, yte, ete,
    r_grid=None,
    alpha_grid=(0.0, 0.05, 0.10, 0.20, 0.50),
    q_eval=8,
    num_avg=4,
    seed=0,
):
    if r_grid is None:
        r_grid = default_r_grid(dataset_name, ytr)

    q_eval = min(int(q_eval), Xtr.shape[1] - 1)

    full_label = base.fit_logreg_representation(Xtr, ytr, Xte, yte, seed=seed + 10)
    full_env = base.fit_env_probe_quadratic(Xtr, etr, Xte, ete, seed=seed + 11)

    records = []

    for r in r_grid:
        for alpha in alpha_grid:
            methods, _ = fit_stage2_methods(
                dataset_name,
                Xtr, ytr, etr,
                q_max=q_eval,
                num_avg=num_avg,
                seed=seed + int(1000 * alpha) + 17 * int(r),
                shrink_alpha=float(alpha),
                r_override=int(r),
            )

            for method in ["dmd"]:
                Vq = methods[method]["V"][:, :q_eval]
                Xtr_edit = base.residualize_subspace(Xtr, Vq)
                Xte_edit = base.residualize_subspace(Xte, Vq)

                lab = base.fit_logreg_representation(
                    Xtr_edit, ytr, Xte_edit, yte,
                    seed=seed + 100 + int(r)
                )
                env = base.fit_env_probe_quadratic(
                    Xtr_edit, etr, Xte_edit, ete,
                    seed=seed + 200 + int(r)
                )

                records.append({
                    "experiment": "r_alpha_sensitivity",
                    "method": method,
                    "r": int(r),
                    "alpha": float(alpha),
                    "q": int(q_eval),
                    "env_leak_reduction_vs_full": float(full_env["acc"] - env["acc"]),
                    "label_change_vs_full": float(lab["acc"] - full_label["acc"]),
                    "label_acc_drop_vs_full": float(full_label["acc"] - lab["acc"]),
                    "label_nll_change_vs_full": float(lab["nll"] - full_label["nll"]),
                })

    return records
