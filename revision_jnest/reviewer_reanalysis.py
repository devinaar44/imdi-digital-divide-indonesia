"""Reviewer-requested sensitivity and robustness analyses for the JNEST revision.

This script leaves the submitted manuscript untouched and writes only to
``revision_jnest/analysis``. It uses the same fixed seed, model families, nested
fold design, and tuning budget as ``src/02_modeling_shap.py``.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, KFold, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


SEED = 42
N_OUTER_FOLDS = 5
N_INNER_FOLDS = 3
N_SEARCH_ITER = 3
N_BOOT = 5_000

ROOT = Path(os.environ.get("JNEST_ANALYSIS_ROOT", Path(__file__).resolve().parents[1]))
OUT = ROOT / "revision_jnest" / "analysis"
OUT.mkdir(parents=True, exist_ok=True)

DATA_PATH = ROOT / "Dataset" / "Dataset_Analisis_KabKota.csv"
GEO_PATH = ROOT / "Dataset" / "GeoJSON" / "gadm41_IDN_2.json"

TARGET = "imdi_2025"
LAG_FEATURES = [
    "pilar_infrastruktur_2024",
    "pilar_keterampilan_2024",
    "pilar_pemberdayaan_2024",
    "pilar_pekerjaan_2024",
]
MOMENTUM_FEATURES = [
    "delta_pilar_infrastruktur",
    "delta_pilar_keterampilan",
    "delta_pilar_pemberdayaan",
    "delta_pilar_pekerjaan",
]
SOSEK_FEATURES = [
    "umur_harapan_hidup_2024",
    "rata_rata_lama_sekolah_2025",
    "persentase_penduduk_miskin_2025",
    "pengeluaran_riil_per_kapita_2025",
]
GEO_FEATURES = ["is_kota", "is_jawa_bali", "status_3t"]
FEATURES_FULL = LAG_FEATURES + MOMENTUM_FEATURES + SOSEK_FEATURES + GEO_FEATURES
FEATURES_NO_MOMENTUM = LAG_FEATURES + SOSEK_FEATURES + GEO_FEATURES

LABEL = {
    "pilar_infrastruktur_2024": "Infrastructure pillar, 2024",
    "pilar_keterampilan_2024": "Skills pillar, 2024",
    "pilar_pemberdayaan_2024": "Empowerment pillar, 2024",
    "pilar_pekerjaan_2024": "Employment pillar, 2024",
    "delta_pilar_infrastruktur": "Infrastructure momentum, 2023–24",
    "delta_pilar_keterampilan": "Skills momentum, 2023–24",
    "delta_pilar_pemberdayaan": "Empowerment momentum, 2023–24",
    "delta_pilar_pekerjaan": "Employment momentum, 2023–24",
    "umur_harapan_hidup_2024": "Life expectancy, 2024",
    "rata_rata_lama_sekolah_2025": "Mean years of schooling, 2025",
    "persentase_penduduk_miskin_2025": "Poverty rate (%), 2025",
    "pengeluaran_riil_per_kapita_2025": "Real expenditure per capita, 2025",
    "is_kota": "Municipality status",
    "is_jawa_bali": "Java–Bali region",
    "status_3t": "Underdeveloped-region status (3T)",
}

RF_SPACE = {
    "n_estimators": [100, 200, 300],
    "max_depth": [None, 6, 10, 16],
    "min_samples_leaf": [1, 2, 4, 8],
    "max_features": [0.4, 0.6, 0.8, 1.0],
}
RIDGE_SPACE = {"m__alpha": np.logspace(-3, 3, 25)}


def models() -> dict[str, object]:
    return {
        "OLS": Pipeline([("sc", StandardScaler()), ("m", LinearRegression())]),
        "Ridge": Pipeline([("sc", StandardScaler()), ("m", Ridge())]),
        "Random Forest": RandomForestRegressor(random_state=SEED, n_jobs=1),
    }


def search_space(name: str) -> dict[str, object] | None:
    if name == "Ridge":
        return RIDGE_SPACE
    if name == "Random Forest":
        return RF_SPACE
    return None


def nested_fit_predict(
    frame: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    features: list[str],
    name: str,
    grouped: bool,
) -> tuple[np.ndarray, list[tuple[np.ndarray, object]]]:
    x = frame[features]
    outer = GroupKFold(N_OUTER_FOLDS) if grouped else KFold(
        N_OUTER_FOLDS, shuffle=True, random_state=SEED
    )
    outer_groups = groups if grouped else None
    pred = np.full(len(frame), np.nan)
    fitted: list[tuple[np.ndarray, object]] = []

    for fold, (train, test) in enumerate(outer.split(x, y, outer_groups), start=1):
        estimator = clone(models()[name])
        space = search_space(name)
        if space is not None:
            if grouped:
                inner = GroupKFold(
                    min(N_INNER_FOLDS, len(np.unique(groups[train])))
                )
                fit_groups = groups[train]
            else:
                inner = KFold(
                    N_INNER_FOLDS, shuffle=True, random_state=SEED + fold
                )
                fit_groups = None
            search = RandomizedSearchCV(
                estimator,
                space,
                n_iter=N_SEARCH_ITER,
                cv=inner,
                scoring="neg_root_mean_squared_error",
                random_state=SEED + fold,
                n_jobs=1,
            )
            if grouped:
                search.fit(x.iloc[train], y[train], groups=fit_groups)
            else:
                search.fit(x.iloc[train], y[train])
            estimator = search.best_estimator_
        else:
            estimator.fit(x.iloc[train], y[train])
        pred[test] = estimator.predict(x.iloc[test])
        fitted.append((test, estimator))

    if not np.isfinite(pred).all():
        raise RuntimeError("Nested predictions contain non-finite values")
    return pred, fitted


def metric_row(specification: str, validation: str, model: str, y: np.ndarray, p: np.ndarray) -> dict[str, object]:
    return {
        "Specification": specification,
        "Validation": validation,
        "Model": model,
        "R2": r2_score(y, p),
        "RMSE": np.sqrt(mean_squared_error(y, p)),
        "MAE": mean_absolute_error(y, p),
    }


def fit_full_rf(frame: pd.DataFrame, y: np.ndarray, features: list[str]) -> RandomForestRegressor:
    search = RandomizedSearchCV(
        RandomForestRegressor(random_state=SEED, n_jobs=1),
        RF_SPACE,
        n_iter=N_SEARCH_ITER,
        cv=KFold(N_INNER_FOLDS, shuffle=True, random_state=SEED),
        scoring="neg_root_mean_squared_error",
        random_state=SEED,
        n_jobs=1,
    )
    search.fit(frame[features], y)
    return search.best_estimator_


def rank_desc(values: np.ndarray) -> np.ndarray:
    return pd.Series(values).rank(method="min", ascending=False).astype(int).to_numpy()


def predict_with_outer_models(
    x: pd.DataFrame, fitted: list[tuple[np.ndarray, object]]
) -> np.ndarray:
    result = np.full(len(x), np.nan)
    for test, estimator in fitted:
        result[test] = estimator.predict(x.iloc[test])
    if not np.isfinite(result).all():
        raise RuntimeError("Scenario predictions contain non-finite values")
    return result


def gini(values: np.ndarray) -> float:
    x = np.sort(np.asarray(values, float))
    n = len(x)
    return float((n + 1 - 2 * np.sum(np.cumsum(x)) / np.sum(x)) / n)


def percentile_interval(values: np.ndarray) -> tuple[float, float]:
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def bootstrap_scenario(
    base: np.ndarray,
    scenario: np.ndarray,
    is_3t: np.ndarray,
    rng: np.random.Generator,
) -> dict[str, float]:
    idx_3t = np.flatnonzero(is_3t)
    idx_non = np.flatnonzero(~is_3t)
    change_draws = np.empty(N_BOOT)
    gap_draws = np.empty(N_BOOT)
    gap_reduction_draws = np.empty(N_BOOT)
    for b in range(N_BOOT):
        draw_3t = rng.choice(idx_3t, size=len(idx_3t), replace=True)
        draw_non = rng.choice(idx_non, size=len(idx_non), replace=True)
        change_draws[b] = (scenario[draw_3t] - base[draw_3t]).mean()
        mean_3t = scenario[draw_3t].mean()
        gap_draws[b] = (scenario[draw_non].mean() - mean_3t) / mean_3t * 100
        base_mean_3t = base[draw_3t].mean()
        base_gap = (base[draw_non].mean() - base_mean_3t) / base_mean_3t * 100
        gap_reduction_draws[b] = base_gap - gap_draws[b]
    change_low, change_high = percentile_interval(change_draws)
    gap_low, gap_high = percentile_interval(gap_draws)
    reduction_low, reduction_high = percentile_interval(gap_reduction_draws)
    return {
        "Change_3T_CI_low": change_low,
        "Change_3T_CI_high": change_high,
        "Gap_CI_low": gap_low,
        "Gap_CI_high": gap_high,
        "Gap_reduction_CI_low_pp": reduction_low,
        "Gap_reduction_CI_high_pp": reduction_high,
    }


def update_pillar(
    x: pd.DataFrame,
    frame: pd.DataFrame,
    mask: np.ndarray,
    column: str,
    new_values: np.ndarray | float,
) -> None:
    x.loc[mask, column] = new_values
    pillar = column.removeprefix("pilar_").removesuffix("_2024")
    x.loc[mask, f"delta_pilar_{pillar}"] = (
        x.loc[mask, column].to_numpy()
        - frame.loc[mask, f"pilar_{pillar}_2023"].to_numpy()
    )


def run_momentum_sensitivity(frame: pd.DataFrame, y: np.ndarray, groups: np.ndarray) -> None:
    rows = []
    for name in models():
        for grouped, validation in ((False, "Random nested 5-fold"), (True, "Province-blocked nested 5-fold")):
            pred, _ = nested_fit_predict(
                frame, y, groups, FEATURES_NO_MOMENTUM, name, grouped
            )
            rows.append(metric_row("Without momentum (11 features)", validation, name, y, pred))
            print(f"momentum sensitivity: {name}, {validation}")
    pd.DataFrame(rows).round(4).to_csv(
        OUT / "table_s1_momentum_sensitivity.csv", index=False, encoding="utf-8-sig"
    )


def run_ranking_checks(frame: pd.DataFrame, y: np.ndarray) -> None:
    rf_full = fit_full_rf(frame, y, FEATURES_FULL)
    rf_no = fit_full_rf(frame, y, FEATURES_NO_MOMENTUM)
    sv_full = shap.TreeExplainer(rf_full).shap_values(frame[FEATURES_FULL])
    sv_no = shap.TreeExplainer(rf_no).shap_values(frame[FEATURES_NO_MOMENTUM])
    imp_full = np.abs(sv_full).mean(axis=0)
    imp_no = np.abs(sv_no).mean(axis=0)

    ols = models()["OLS"].fit(frame[FEATURES_FULL], y)
    ridge_search = RandomizedSearchCV(
        models()["Ridge"],
        RIDGE_SPACE,
        n_iter=N_SEARCH_ITER,
        cv=KFold(N_INNER_FOLDS, shuffle=True, random_state=SEED),
        scoring="neg_root_mean_squared_error",
        random_state=SEED,
        n_jobs=1,
    ).fit(frame[FEATURES_FULL], y)
    ridge = ridge_search.best_estimator_
    ols_abs = np.abs(ols.named_steps["m"].coef_)
    ridge_abs = np.abs(ridge.named_steps["m"].coef_)

    ranking = pd.DataFrame(
        {
            "Feature": [LABEL[c] for c in FEATURES_FULL],
            "RF_mean_abs_SHAP": imp_full,
            "RF_rank": rank_desc(imp_full),
            "Ridge_abs_standardized_coefficient": ridge_abs,
            "Ridge_rank": rank_desc(ridge_abs),
            "OLS_abs_standardized_coefficient": ols_abs,
            "OLS_rank": rank_desc(ols_abs),
        }
    ).sort_values("RF_rank")
    ranking.round(4).to_csv(
        OUT / "table_s2_feature_ranking_comparison.csv", index=False, encoding="utf-8-sig"
    )

    correlations = []
    for name, other_rank in (("Ridge", ranking["Ridge_rank"]), ("OLS", ranking["OLS_rank"])):
        rho, p_value = spearmanr(ranking["RF_rank"], other_rank)
        correlations.append(
            {"Comparison": f"Random Forest SHAP vs {name} |coefficient|", "Spearman_rho": rho, "p_value": p_value, "n_features": len(ranking)}
        )

    no_table = pd.DataFrame(
        {
            "Feature_key": FEATURES_NO_MOMENTUM,
            "Feature": [LABEL[c] for c in FEATURES_NO_MOMENTUM],
            "No_momentum_mean_abs_SHAP": imp_no,
            "No_momentum_rank": rank_desc(imp_no),
        }
    )
    full_common = pd.DataFrame(
        {"Feature_key": FEATURES_FULL, "Full_mean_abs_SHAP": imp_full, "Full_rank": rank_desc(imp_full)}
    )
    no_table = no_table.merge(full_common, on="Feature_key").sort_values("No_momentum_rank")
    no_table.round(4).to_csv(
        OUT / "table_s1b_no_momentum_shap.csv", index=False, encoding="utf-8-sig"
    )
    rho, p_value = spearmanr(no_table["No_momentum_rank"], no_table["Full_rank"])
    correlations.append(
        {"Comparison": "Random Forest SHAP full vs no-momentum (common features)", "Spearman_rho": rho, "p_value": p_value, "n_features": len(no_table)}
    )
    pd.DataFrame(correlations).round(4).to_csv(
        OUT / "table_s2b_rank_correlations.csv", index=False, encoding="utf-8-sig"
    )


def run_scenarios_and_targeting(frame: pd.DataFrame, y: np.ndarray, groups: np.ndarray) -> None:
    base_pred, fitted = nested_fit_predict(
        frame, y, groups, FEATURES_FULL, "Random Forest", grouped=True
    )
    x_base = frame[FEATURES_FULL].copy()
    is_3t = frame["status_3t"].to_numpy(dtype=bool)
    rng = np.random.default_rng(SEED)
    medians = {c: frame[c].median() for c in LAG_FEATURES}
    p90 = {c: frame[c].quantile(0.90) for c in LAG_FEATURES}
    scenarios: list[tuple[str, dict[str, float]]] = [("Baseline", {})]
    for c in LAG_FEATURES:
        scenarios.append((f"{LABEL[c]} to national median", {c: medians[c]}))
    scenarios.extend(
        [
            ("All pillars to national median", medians),
            (
                "Infrastructure and Empowerment to 90th percentile",
                {
                    "pilar_infrastruktur_2024": p90["pilar_infrastruktur_2024"],
                    "pilar_pemberdayaan_2024": p90["pilar_pemberdayaan_2024"],
                },
            ),
        ]
    )
    rows = []
    base_mean_3t = base_pred[is_3t].mean()
    base_gap = (base_pred[~is_3t].mean() - base_mean_3t) / base_mean_3t * 100
    for label, changes in scenarios:
        x = x_base.copy()
        for column, threshold in changes.items():
            values = np.maximum(frame.loc[is_3t, column].to_numpy(), threshold)
            update_pillar(x, frame, is_3t, column, values)
        p = predict_with_outer_models(x, fitted)
        mean_3t = p[is_3t].mean()
        scenario_gap = (p[~is_3t].mean() - mean_3t) / mean_3t * 100
        row = {
            "Scenario": label,
            "Mean_predicted_IMDI_3T": mean_3t,
            "Change_predicted_IMDI_3T": (p[is_3t] - base_pred[is_3t]).mean(),
            "Predicted_non3T_vs_3T_gap_pct": scenario_gap,
            "Predicted_Gini": gini(p),
            "Gap_reduction_pp": base_gap - scenario_gap,
        }
        row.update(bootstrap_scenario(base_pred, p, is_3t, rng))
        rows.append(row)
    pd.DataFrame(rows).round(4).to_csv(
        OUT / "table_s3_simulation_uncertainty.csv", index=False, encoding="utf-8-sig"
    )

    infra = "pilar_infrastruktur_2024"
    median = frame[infra].median()
    admin_mask = is_3t.copy()
    lowest_indices = frame[infra].nsmallest(int(is_3t.sum())).index.to_numpy()
    indicator_mask = np.zeros(len(frame), dtype=bool)
    indicator_mask[lowest_indices] = True
    admin_deficit = np.maximum(median - frame.loc[admin_mask, infra].to_numpy(), 0)
    indicator_deficit = np.maximum(median - frame.loc[indicator_mask, infra].to_numpy(), 0)
    admin_budget = float(admin_deficit.sum())
    indicator_potential = float(indicator_deficit.sum())
    scale = min(1.0, admin_budget / indicator_potential) if indicator_potential else 0.0

    targeting_specs = [
        (f"Administrative: all {int(admin_mask.sum())} 3T regions", admin_mask, admin_deficit),
        (
            f"Indicator: {int(admin_mask.sum())} lowest Infrastructure, same total input-point budget",
            indicator_mask,
            indicator_deficit * scale,
        ),
    ]
    target_rows = []
    targeting_changes = []
    for label, mask, increments in targeting_specs:
        x = x_base.copy()
        new_values = frame.loc[mask, infra].to_numpy() + increments
        update_pillar(x, frame, mask, infra, new_values)
        p = predict_with_outer_models(x, fitted)
        paired = p - base_pred
        targeting_changes.append(paired)
        draw_means = np.empty(N_BOOT)
        for b in range(N_BOOT):
            draw = rng.choice(np.arange(len(frame)), size=len(frame), replace=True)
            draw_means[b] = paired[draw].mean()
        ci_low, ci_high = percentile_interval(draw_means)
        target_rows.append(
            {
                "Targeting_rule": label,
                "Designated_recipients": int(mask.sum()),
                "Recipients_with_positive_input_change": int((increments > 0).sum()),
                "3T_regions_among_recipients": int((mask & is_3t).sum()),
                "Aggregate_infrastructure_input_increase": float(increments.sum()),
                "National_mean_predicted_change": paired.mean(),
                "National_mean_change_CI_low": ci_low,
                "National_mean_change_CI_high": ci_high,
                "Mean_predicted_change_among_recipients": paired[mask].mean(),
                "Predicted_Gini": gini(p),
                "Predicted_Gini_change": gini(p) - gini(base_pred),
                "Sum_predicted_change_per_input_point": paired.sum() / increments.sum(),
            }
        )
    pd.DataFrame(target_rows).round(4).to_csv(
        OUT / "table_s4_targeting_comparison.csv", index=False, encoding="utf-8-sig"
    )
    administrative_change, indicator_change = targeting_changes
    contrast = administrative_change - indicator_change
    contrast_draws = np.empty(N_BOOT)
    for b in range(N_BOOT):
        draw = rng.integers(len(frame), size=len(frame))
        contrast_draws[b] = contrast[draw].mean()
    contrast_low, contrast_high = percentile_interval(contrast_draws)
    pd.DataFrame([{
        "Contrast": "Administrative minus indicator targeting",
        "National_mean_predicted_change_difference": contrast.mean(),
        "Difference_CI_low": contrast_low,
        "Difference_CI_high": contrast_high,
    }]).round(4).to_csv(
        OUT / "table_s4b_targeting_contrast.csv", index=False, encoding="utf-8-sig"
    )


SPATIAL_ALIAS = {
    "KOTAMAKASAR": "KOTAMAKASSAR",
    "KOTAPADANGSIDEMPUAN": "KOTAPADANGSIDIMPUAN",
    "PAHUWATO": "POHUWATO",
    "KEPSIAUTAGULANDANGBIARO": "SIAUTAGULANDANGBIARO",
    "MALUKUTENGGARABARAT": "KEPTANIMBAR",
    "MAMUJUUTARA": "PASANGKAYU",
    "TOBASAMOSIR": "TOBA",
    "PAKPAKBARAT": "PAKPAKBHARAT",
    "TANJUNGJABUNGB": "TANJUNGJABUNGBARAT",
    "TANJUNGJABUNGT": "TANJUNGJABUNGTIMUR",
    "PONTIANAK": "MEMPAWAH",
}


def norm_name(value: object) -> str:
    text = str(value).upper().strip().replace("KEPULAUAN", "KEP").replace("KABUPATEN", "")
    text = re.sub(r"[^A-Z]", "", text)
    return SPATIAL_ALIAS.get(text, text)


def run_spatial_omission_audit(frame: pd.DataFrame) -> None:
    with GEO_PATH.open(encoding="utf-8") as handle:
        features = json.load(handle)["features"]
    dataset_keys = set(frame["kabupaten_kota"].map(norm_name))
    geo_keys = set()
    for feature in features:
        properties = feature["properties"]
        if str(properties.get("TYPE_2")) == "WaterBody":
            continue
        base = norm_name(properties["NAME_2"])
        is_city = "Kota" in str(properties.get("TYPE_2")) or "City" in str(properties.get("ENGTYPE_2"))
        candidates = ["KOTA" + base, base] if is_city else [base, "KOTA" + base]
        geo_keys.add(next((candidate for candidate in candidates if candidate in dataset_keys), candidates[0]))
    audit = frame[["provinsi", "kabupaten_kota", "imdi_2025", "pilar_infrastruktur_2025", "status_3t"]].copy()
    audit["included_in_GADM_analysis"] = frame["kabupaten_kota"].map(norm_name).isin(geo_keys)
    audit["Papua_province"] = audit["provinsi"].str.contains("PAPUA", case=False, na=False)
    omitted = audit[~audit["included_in_GADM_analysis"]].sort_values("imdi_2025")
    omitted.to_csv(OUT / "table_s5_omitted_spatial_regions.csv", index=False, encoding="utf-8-sig")
    summary = []
    for label, subset in (("Included (GADM match)", audit[audit["included_in_GADM_analysis"]]), ("Omitted (no GADM match)", omitted)):
        summary.append(
            {
                "Group": label,
                "n": len(subset),
                "Mean_IMDI_2025": subset["imdi_2025"].mean(),
                "Median_IMDI_2025": subset["imdi_2025"].median(),
                "Mean_Infrastructure_2025": subset["pilar_infrastruktur_2025"].mean(),
                "Share_3T_pct": subset["status_3t"].mean() * 100,
                "Share_Papua_provinces_pct": subset["Papua_province"].mean() * 100,
            }
        )
    pd.DataFrame(summary).round(4).to_csv(
        OUT / "table_s5b_spatial_omission_summary.csv", index=False, encoding="utf-8-sig"
    )


def run_collision_audit() -> None:
    path = ROOT / "Dataset" / "Data Indeks Masyarakat Digital Indonesia Kab_Kota 2024.xlsx"
    raw = pd.read_excel(path, header=None, skiprows=2).iloc[:, :5]
    raw.columns = ["year", "province_code", "province", "district_code", "district_or_city"]
    raw["code_key"] = pd.to_numeric(raw["province_code"]) * 100 + pd.to_numeric(raw["district_code"])
    collisions = (
        raw[raw["code_key"].duplicated(keep=False)]
        .groupby(["code_key", "province"], as_index=False)
        .agg(
            entity_count=("district_or_city", "size"),
            colliding_names=("district_or_city", lambda values: " | ".join(map(str, values))),
        )
        .sort_values(["province", "code_key"])
    )
    collisions.to_csv(OUT / "table_s6_code_collisions.csv", index=False, encoding="utf-8-sig")


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce the reviewer analyses.")
    parser.add_argument("--skip-spatial", action="store_true", help="Skip the omission audit when GADM is unavailable.")
    args = parser.parse_args()
    if not args.skip_spatial and not GEO_PATH.is_file():
        parser.error("GADM GeoJSON is missing. See Dataset/README.md or pass --skip-spatial.")
    frame = pd.read_csv(DATA_PATH)
    for pillar in ("infrastruktur", "keterampilan", "pemberdayaan", "pekerjaan"):
        frame[f"delta_pilar_{pillar}"] = frame[f"pilar_{pillar}_2024"] - frame[f"pilar_{pillar}_2023"]
    y = frame[TARGET].to_numpy()
    groups = frame["provinsi"].to_numpy()

    run_momentum_sensitivity(frame, y, groups)
    run_ranking_checks(frame, y)
    run_scenarios_and_targeting(frame, y, groups)
    if not args.skip_spatial:
        run_spatial_omission_audit(frame)
    run_collision_audit()
    print(f"Reviewer analyses written to {OUT}")


if __name__ == "__main__":
    main()
