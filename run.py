"""Frozen feature experiments."""
import argparse
from threadpoolctl import threadpool_limits
from pathlib import Path
import numpy as np
import pandas as pd
import dmd
import sensitivity as sens
from paired import interval


SEEDS = [42, 123, 3407, 2024, 2025, 7, 17, 29, 314, 2718]
PROBE_SEEDS = [42, 123, 3407, 0, 1, 2, 3, 4, 5, 2026]
VISION = [(d, b) for b in ("resnet18", "clip_vit_b32")
          for d in ("celeba", "waterbirds", "pacs")]
OTHER = [("civilcomments", b) for b in ("all_mpnet_base_v2", "qwen2_5_1_5b_last",
                                        "bge_large_en_v1_5")]
OTHER.append(("waterbirds", "openclip_vit_l14_laion2b"))


def load(root, dataset, backbone):
    def arrays(split):
        path = root / "feature_cache" / f"{dataset}_{split}_{backbone}_pt1.npz"
        with np.load(path, allow_pickle=False) as f:
            return f["X"].astype(np.float32), f["y"].astype(np.int64), f["e"].astype(np.int64)
    x, y, e = arrays("train")
    xt, yt, et = arrays("test")
    if (dataset, backbone) == ("pacs", "resnet18") and (len(y), len(yt)) != (8977, 1014):
        raise ValueError("PACS ResNet-18 requires the train and crossval folds.")
    x, xt = dmd.preprocess_real_features(x, xt, dmd.choose_pca_dim(dataset))
    return x, y, e, xt, yt, et


def population_sd(x):
    return np.std(x.to_numpy())


def summarize(rows, path):
    df = pd.DataFrame(rows)
    keys = ["experiment", "method", "metric"]
    summary = df.groupby(keys).value.agg(["mean", "std", "count"])
    summary.to_csv(path)
    df.to_csv(path.with_name(f"{path.stem}_seeds.csv"), index=False)


def vision(dataset, data, out, experiments):
    x, y, e, xt, yt, et = data
    rows, sweep, spectra = [], [], []

    def add(exp, method, metrics, fields=None):
        for k in fields or metrics:
            rows.append(dict(experiment=exp, method=method, seed=seed, metric=k, value=metrics[k]))

    for seed in SEEDS:
        if "main" in experiments:
            audit = dmd.experiment_semantic_auditing(dataset, x, y, xt, yt, seed=seed)
            for name, result in audit["methods"].items():
                add("semantic_auditing", name, result, ["acc", "nll", "ece"])
            edits = dmd.experiment_residual_editing(dataset, *data, seed=seed+100)
            for name, result in edits["methods"].items():
                add("residual_editing", name, result, ["env_leak_reduction_vs_full",
                    "label_change_vs_full", "label_nll_change_vs_full", "oracle_purity", "oracle_capture", "mean_capture"])
            for z in sens.experiment_stage1_equivalence(dataset, x, y, e, seed=seed+10):
                add("overlap", z["method"], {"overlap": z["value"]})
        if "diagnostics" in experiments:
            diag = dmd.residual_diagnostics(dataset, x, y, e, seed=seed+140)
            add("residual_diagnostics", "dmd", diag)
            bridge = dmd.experiment_bridge_diagnostics(dataset, *data, seed=seed+200)
            add("bridge_diagnostics", "summary", bridge["metrics"], [
                "corr_proxy_vs_oracle_purity_gain", "corr_proxy_vs_env_leak_reduction",
                "corr_loglambda_vs_oracle_purity_gain", "corr_loglambda_vs_env_leak_reduction"])
            add("failure_cases", "summary", dmd.experiment_failure_cases(dataset, *data, seed=seed+300))
            bag = dmd.experiment_stability(dataset, *data, seed=seed+400)
            add("stability", "summary", bag["metrics"])
            if dataset == "waterbirds":
                sw = dmd.experiment_waterbirds_coverage_sweep(*data, seed=seed+500)
                add("coverage_sweep", "summary", sw["metrics"], [
                    "corr_support_vs_oracle_purity_gain", "corr_support_vs_env_leak_reduction",
                    "top_half_support_minus_bottom_half_oracle_gain",
                    "top_half_support_minus_bottom_half_leak_reduction", "total_per_class"])
                sweep.extend(dict(row, seed=seed) for row in sw["trial_records"])
            gate = dmd.experiment_abstention_protocol(dataset, *data, seed=seed+820)
            add("abstention_protocol", "dmd_gate", gate["metrics"], [
                "gate_pass_rate", "always_harm_rate", "gated_harm_rate",
                "always_mean_oracle_gain_vs_raw", "always_mean_env_leak_reduction"])
        if "spectra" in experiments:
            a = dmd.select_rank_by_permutation_M(x, y, seed=seed+611)
            u, _ = dmd.top_eigenspace(dmd.empirical_M_plugin(x, y), a["selected_rank"])
            b = dmd.select_rank_by_permutation_T(x, y, u, seed=seed+629)
            for i, report in enumerate([a, b], 1):
                for k, (val, null) in enumerate(zip(report["observed_eigs"], report["null_q_alpha"]), 1):
                    spectra.append(dict(stage=i, index=k, eigenvalue=val, quantile=null,
                                        rank=report["selected_rank"]))
    if rows:
        summarize(rows, out / ("summary.csv" if len(experiments)>1 else experiments[0]+".csv"))
    if sweep:
        pd.DataFrame(sweep).groupby("coverage_frac").agg({
            k:["mean", population_sd] for k in ["support_min_cell_count", "oracle_purity_gain_vs_raw",
                                        "env_leak_reduction_vs_raw"]}).to_csv(out / "support.csv")
    if spectra:
        pd.DataFrame(spectra).groupby(["stage","index"]).mean().to_csv(out / "spectra.csv")


def sensitivity(dataset, data, out):
    grid, stress, probes = [], [], []
    for seed in SEEDS:
        grid.extend(sens.experiment_frontier_budgeted(dataset, *data,
                    q_grid=[1, 2, 4, 8, 16, 32], seed=seed+40))
        stress.extend(sens.experiment_r_alpha_sensitivity(dataset, *data, seed=seed+60))
    for seed in PROBE_SEEDS:
        probes.extend(sens.experiment_alternative_probes(dataset, *data, seed=seed+50))
    df = pd.DataFrame(grid)
    front = df.groupby(["method","q"])[["label_change_vs_full","env_leak_reduction_vs_full"]].mean()
    front["feasible"] = front.label_change_vs_full >= -.005
    front.to_csv(out / "frontier.csv")
    df = pd.DataFrame(stress).query("method=='dmd'").copy()
    df["feasible"] = (df.label_change_vs_full >= -.005).astype(int)
    df.groupby(["r","alpha"]).agg({"feasible":"sum","env_leak_reduction_vs_full":"mean"}).to_csv(
        out / "sensitivity.csv")
    cols = ["env_leak_reduction_"+p for p in ("linear","quadratic","mlp")]
    pd.DataFrame(probes).query("method=='dmd'")[cols].mean().to_csv(out / "probes.csv")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--dataset")
    p.add_argument("--backbone")
    p.add_argument("--experiment", choices=["all","main","diagnostics","spectra","sensitivity",
                                            "paired","synthetic"], default="all")
    args = p.parse_args()
    tasks = (["main","diagnostics","spectra","sensitivity","paired"]
             if args.experiment == "all" else [args.experiment])
    args.out.mkdir(parents=True, exist_ok=True)
    if args.experiment == "synthetic" or (args.experiment == "all" and not args.dataset and not args.backbone):
        for name, fn, seed in [("quotient", dmd.synthetic_quotient_invariance, 42),
                               ("contamination", dmd.synthetic_contamination_curve, 43),
                               ("phase", dmd.synthetic_phase_heatmap, 44)]:
            fn(seed=seed).to_csv(args.out / (name+".csv"), index=False)
        if args.experiment == "synthetic":
            return
    settings = [pair for pair in VISION + OTHER if (not args.dataset or args.dataset == pair[0])
                and (not args.backbone or args.backbone == pair[1])
                and (pair in VISION or "paired" in tasks)]
    if not settings:
        p.error("No setting matches these arguments.")
    for pair in settings:
        d, b = pair
        print(d, b, flush=True)
        out = args.out / f"{d}_{b}"
        out.mkdir(parents=True, exist_ok=True)
        with threadpool_limits(limits=1 if pair == ("pacs", "resnet18") else None):
            data = load(args.data, d, b)
            if pair in VISION:
                vision(d, data, out, tasks)
                if "sensitivity" in tasks:
                    sensitivity(d, data, out)
            if "paired" in tasks:
                seed = 271828 + (1009 * VISION.index(pair) if pair in VISION else 0)
                interval(data, d, SEEDS, seed, balanced=pair in OTHER).to_csv(out/"paired.csv", index=False)


if __name__ == "__main__":
    main()
