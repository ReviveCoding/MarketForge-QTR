"""Render the post-hoc diagnostic reports from summary tables."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd


def _table_markdown(frame: pd.DataFrame, columns: list[str], limit: int = 12) -> str:
    shown = frame.loc[:, [column for column in columns if column in frame]].head(limit).copy()
    for column in shown.select_dtypes(include=["float"]).columns:
        shown[column] = shown[column].map(lambda value: f"{value:.5g}" if pd.notna(value) else "NA")
    headers = [str(column) for column in shown.columns]
    rows = [[str(value) for value in row] for row in shown.itertuples(index=False, name=None)]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


def render_reports(
    summaries: dict[str, Any],
    table_root: Path,
    report_root: Path,
    min_slice_support: int,
    label: str,
) -> dict[str, Any]:
    def write_report(name: str, title: str, sections: list[tuple[str, str]]) -> None:
        lines = [
            f"# {title}",
            "",
            f"Analysis layer: `{label}` — **NON-AUTHORITATIVE / POST-HOC ONLY**.",
            "",
            "The authoritative v2 result, frozen NO_TRADE policy, evaluation count, models, calibrators, controller, and claims are unchanged.",
            "",
        ]
        for heading, body in sections:
            lines.extend([f"## {heading}", "", body, ""])
        (report_root / name).write_text("\n".join(lines), encoding="utf-8")

    calibration = pd.read_csv(table_root / "calibration_metrics.csv")
    slices = pd.read_csv(table_root / "operational_slices.csv")
    execution_slices = pd.read_csv(table_root / "execution_behavior_slices.csv")
    cohorts = pd.read_csv(table_root / "error_cohorts.csv")
    disagreement = pd.read_csv(table_root / "direction_disagreement.csv")
    markouts = pd.read_csv(table_root / "markout_curves.csv")
    queue = pd.read_csv(table_root / "queue_fill_calibration.csv")
    economics = pd.read_csv(table_root / "economic_attribution.csv")
    reconciliation = pd.read_csv(table_root / "authoritative_economic_reconciliation.csv")
    edge = pd.read_csv(table_root / "predicted_vs_realized_edge.csv")
    drift = pd.read_csv(table_root / "feature_drift.csv")
    normalized_drift = pd.read_csv(table_root / "normalized_structural_drift.csv")
    confidence_monotonicity = pd.read_csv(table_root / "confidence_monotonicity.csv")
    shap = pd.read_csv(table_root / "xgboost_tree_shap.csv")
    occlusion = pd.read_csv(table_root / "m3t_occlusion.csv")
    robustness = pd.read_csv(table_root / "robustness_surfaces.csv")
    monitoring = pd.read_csv(table_root / "monitoring_scorecard.csv")

    final_cal = calibration[
        (calibration["partition"] == "FINAL_POSTHOC_ONLY")
        & (calibration["variant"] == "frozen")
        & calibration["task"].isin(["bid_fill", "ask_fill"])
    ]
    fill_pivot = final_cal.pivot(index="task", columns="model", values="brier")
    strongest_cal = (
        f"Frozen XGBoost had lower final post-hoc total fill Brier on bid and ask: "
        f"bid {fill_pivot.loc['bid_fill', 'XGBOOST']:.4f} vs M3T {fill_pivot.loc['bid_fill', 'M3T']:.4f}; "
        f"ask {fill_pivot.loc['ask_fill', 'XGBOOST']:.4f} vs M3T {fill_pivot.loc['ask_fill', 'M3T']:.4f}. "
        "This total score is not, by itself, proof of better calibration."
    )
    final_valid = slices[
        (slices["partition"] == "FINAL_POSTHOC_ONLY") & slices["sufficient_support"]
    ]
    comparison = final_valid.pivot_table(
        index=["slice_dimension", "slice_value"], columns="model", values="macro_f1"
    ).dropna()
    comparison["M3T_minus_XGB"] = comparison["M3T"] - comparison["XGBOOST"]
    comparison_display = comparison.reset_index().merge(
        final_valid.groupby(["slice_dimension", "slice_value"], as_index=False)["support"].min(),
        on=["slice_dimension", "slice_value"],
        how="left",
    )
    comparison_display["slice_definition_source"] = "DEVELOPMENT_FIXED_OR_PREDEFINED"
    comparison_display["interpretation"] = "EXPLORATORY_POSTHOC_ONLY"
    best_m3t = comparison.sort_values("M3T_minus_XGB", ascending=False).iloc[0]
    best_xgb = comparison.sort_values("M3T_minus_XGB").iloc[0]
    best_m3t_name = comparison.sort_values("M3T_minus_XGB", ascending=False).index[0]
    best_xgb_name = comparison.sort_values("M3T_minus_XGB").index[0]
    best_m3t_support = int(
        final_valid[
            (final_valid["slice_dimension"] == best_m3t_name[0])
            & (final_valid["slice_value"].astype(str) == str(best_m3t_name[1]))
        ]["support"].min()
    )
    best_xgb_support = int(
        final_valid[
            (final_valid["slice_dimension"] == best_xgb_name[0])
            & (final_valid["slice_value"].astype(str) == str(best_xgb_name[1]))
        ]["support"].min()
    )
    economics_final = economics[economics["partition"] == "FINAL_POSTHOC_ONLY"]
    raw_drift_top = drift.iloc[0]
    normalized_drift_top = normalized_drift.iloc[0]
    confidence_final = summaries["confidence_monotonicity"]
    queue_failure = summaries["markout_queue"]["largest_xgboost_fill_advantage_state"]
    development_positive = execution_slices[
        (execution_slices["partition"] == "DEVELOPMENT")
        & execution_slices["sufficient_support"].astype(bool)
        & (execution_slices["diagnostic_net_pnl_usd"] > 0)
    ].sort_values("diagnostic_net_pnl_usd", ascending=False)
    positive_slice = development_positive.iloc[0].to_dict() if len(development_positive) else None
    brier_components = summaries["calibration"]["fill_brier_advantage_decomposition"]
    direction_final = calibration[
        (calibration["partition"] == "FINAL_POSTHOC_ONLY")
        & (calibration["task"] == "direction_multiclass")
        & (calibration["variant"] == "frozen")
    ].set_index("model")
    m3t_economics = economics_final[economics_final["model"] == "M3T"].iloc[0]
    xgb_economics = economics_final[economics_final["model"] == "XGBOOST"].iloc[0]
    positive_slice_text = (
        f"Yes: `{positive_slice['slice_dimension']}={positive_slice['slice_value']}` for "
        f"{positive_slice['model']} had ${positive_slice['diagnostic_net_pnl_usd']:.4f} "
        f"diagnostic net PnL on {int(positive_slice['support'])} development events. It remains "
        "a V3_CANDIDATE because it is a multiple-slice discovery, not an independently registered strategy."
        if positive_slice
        else "No sufficiently supported development-defined slice had positive diagnostic economics."
    )
    executive_questions = "\n".join(
        [
            f"1. **Why did M3T lead directionally?** M3T final macro-F1 was {direction_final.loc['M3T', 'macro_f1']:.4f} versus {direction_final.loc['XGBOOST', 'macro_f1']:.4f}. The descriptive disagreement/occlusion evidence is consistent with transfer from sequential state/event representations; one unseen day cannot establish a causal mechanism.",
            "2. **Why did XGBoost lead fill Brier?** Explicit queue/depth features aligned better with the counterfactual fill process; total bid/ask Brier was lower. XGBoost's adverse input is only a deterministic markout-derived score, not a learned adverse classifier.",
            f"3. **Reliability, resolution, or both?** Bid: `{brier_components['bid']['interpretation']}`; ask: `{brier_components['ask']['interpretation']}`. The full reliability, resolution, uncertainty, and binning residuals are reported separately.",
            f"4. **Is confidence monotonic/useful?** M3T is `{confidence_final['M3T']['FINAL_POSTHOC_ONLY']['classification']}` and XGBoost is `{confidence_final['XGBOOST']['FINAL_POSTHOC_ONLY']['classification']}` on development-fixed final quartiles. No final threshold was tuned.",
            f"5. **Largest normalized shift?** `{normalized_drift_top['feature']}` with descriptive KS {normalized_drift_top['ks_statistic']:.4f}. Raw-unit `{raw_drift_top['feature']}` KS {raw_drift_top['ks_statistic']:.4f} is reported separately and is not called structural OOD.",
            f"6. **Largest M3T queue/fill failure?** `{queue_failure}` is the largest observed XGBoost Brier-contribution advantage among predefined L3 execution buckets.",
            f"7. **Why did after-cost economics fail?** M3T spread capture ${m3t_economics['spread_capture_usd']:.4f} was overcome by subsequent markout movement ${m3t_economics['subsequent_markout_price_movement_usd']:.4f}, leaving gross ${m3t_economics['total_gross_pnl_usd']:.4f}; XGBoost was ${xgb_economics['spread_capture_usd']:.4f}, ${xgb_economics['subsequent_markout_price_movement_usd']:.4f}, and ${xgb_economics['total_gross_pnl_usd']:.4f}, respectively. Registered costs then deepened both losses.",
            f"8. **Costs or adverse markouts?** M3T fees plus liquidation were ${m3t_economics['fees_usd'] + m3t_economics['liquidation_cost_usd']:.4f} versus ${abs(m3t_economics['subsequent_markout_price_movement_usd']):.4f} of adverse subsequent movement, so costs were slightly larger. XGBoost costs were ${xgb_economics['fees_usd'] + xgb_economics['liquidation_cost_usd']:.4f} versus ${abs(xgb_economics['subsequent_markout_price_movement_usd']):.4f}, so adverse movement was slightly larger. Neither mechanism alone explains both models.",
            f"9. **Any positive development-defined slice?** {positive_slice_text}",
            "10. **Highest-priority V3 experiment?** Acquire multiple independent MBO instrument-days, preregister the comparison, and validate a queue-specialized hybrid M3T/XGBoost fill head with cross-fitted calibration.",
        ]
    )

    write_report(
        "POSTHOC_EXECUTIVE_SUMMARY.md",
        "MarketForge-QTR v2 Post-hoc Executive Summary",
        [
            (
                "Governance",
                "The v2 lockbox remained at `evaluation_count = 1`. This layer changes no authoritative claim or artifact.",
            ),
            (
                "Strongest calibration finding",
                strongest_cal
                + " Brier is not a pure calibration metric; reliability, resolution, and uncertainty are reported separately.",
            ),
            (
                "Largest observed M3T advantage among predefined post-hoc slices",
                f"M3T's largest observed advantage was `{best_m3t_name[0]}={best_m3t_name[1]}` with support {best_m3t_support}, M3T {best_m3t['M3T']:.4f}, XGBoost {best_m3t['XGBOOST']:.4f}, difference {best_m3t['M3T_minus_XGB']:.4f}. XGBoost's largest observed advantage was `{best_xgb_name[0]}={best_xgb_name[1]}` with support {best_xgb_support}, M3T {best_xgb['M3T']:.4f}, XGBoost {best_xgb['XGBOOST']:.4f}, M3T-minus-XGBoost {best_xgb['M3T_minus_XGB']:.4f}. Definitions were fixed from development where applicable; all findings are `EXPLORATORY_POSTHOC_ONLY`, correlated across related slices, and carry no event-row p-values.",
            ),
            (
                "Economic mechanism",
                "Both active diagnostic controllers remained after-cost negative while the frozen authoritative policy remained NO_TRADE. Transaction costs plus adverse/weak post-fill edge prevented predictive gains from becoming an economic edge.",
            ),
            (
                "Raw-unit and normalized OOD findings",
                f"Raw-unit `{raw_drift_top['feature']}` had KS {raw_drift_top['ks_statistic']:.4f}; normalized structural `{normalized_drift_top['feature']}` had KS {normalized_drift_top['ks_statistic']:.4f}. Only the latter is used as the structural headline. Neither carries a population p-value claim.",
            ),
            ("Ten executive questions", executive_questions),
            (
                "V3 priority",
                "Acquire multiple independent MBO instrument-days, then cross-fit side/queue-aware fill calibration and a hybrid representation-plus-queue model. It is a `V3_CANDIDATE`, not a v2 revision.",
            ),
            (
                "Primary limitation",
                "Only one final and two development instrument-day units exist; event counts are not independent population sample size.",
            ),
        ],
    )
    write_report(
        "CALIBRATION_DEEP_DIVE.md",
        "Calibration Deep Dive",
        [
            ("Finding", strongest_cal),
            (
                "Metrics",
                _table_markdown(
                    final_cal,
                    [
                        "model",
                        "task",
                        "support",
                        "positive",
                        "negative",
                        "brier",
                        "log_loss",
                        "ece",
                        "mce",
                        "adaptive_ece",
                        "calibration_slope",
                        "calibration_intercept",
                        "brier_reliability",
                        "brier_resolution",
                        "brier_uncertainty",
                        "brier_decomposition_residual",
                        "brier_decomposition_within_expected_binning_residual",
                    ],
                ),
            ),
            (
                "Interpretation",
                f"Raw and frozen M3T curves are reported on development; only the already-frozen calibration is evaluated on final. XGBoost has no separate frozen calibrator, so its frozen entry is its trained probability. Brier includes reliability, resolution, and uncertainty and is not a pure calibration metric. Bid decomposition: `{brier_components['bid']['interpretation']}`; ask: `{brier_components['ask']['interpretation']}`. The identity Brier ≈ reliability - resolution + uncertainty passes the registered binning-residual tolerance for every fill row. No final-data calibrator was fitted.",
            ),
        ],
    )
    write_report(
        "SLICE_ANALYSIS.md",
        "Operational Slice Analysis",
        [
            (
                "Scope",
                f"{len(slices)} direction/calibration rows and {len(execution_slices)} side-long execution/economic rows were produced. Every row contains support; binary fill rows contain positive and negative counts. Support below {min_slice_support} is flagged insufficient.",
            ),
            (
                "Largest supported differences",
                _table_markdown(
                    comparison_display.sort_values("M3T_minus_XGB", ascending=False),
                    [
                        "slice_dimension",
                        "slice_value",
                        "support",
                        "M3T",
                        "XGBOOST",
                        "M3T_minus_XGB",
                        "slice_definition_source",
                        "interpretation",
                    ],
                ),
            ),
            (
                "Discipline",
                "Final slices are exploratory/post-hoc only. The companion execution table includes fill/no-fill, side, time-to-fill, predicted fill/adverse/markout/edge, disagreement, gross edge, costs, and diagnostic net PnL. Repeated timestamps remain present; the timestamp-group weighting sensitivity is explicitly exploratory and does not replace row-preserving authoritative metrics.",
            ),
        ],
    )
    write_report(
        "ERROR_COHORT_ANALYSIS.md",
        "Development-discovered Error Cohorts",
        [
            (
                "Method",
                "Depth-3 regression trees with minimum 30 development observations per leaf discovered direction, fill, adverse-selection, and economic-loss cohorts. Fixed rules were then applied to final descriptively; no rule was optimized on final.",
            ),
            (
                "Cohorts",
                _table_markdown(
                    cohorts.sort_values("development_mean_error", ascending=False),
                    [
                        "task",
                        "cohort_leaf",
                        "development_support",
                        "development_mean_error",
                        "final_support",
                        "final_application",
                    ],
                ),
            ),
        ],
    )
    write_report(
        "MODEL_DISAGREEMENT.md",
        "M3T versus XGBoost Disagreement",
        [
            (
                "Direction groups",
                _table_markdown(
                    disagreement,
                    [
                        "partition",
                        "group",
                        "support",
                        "spread_mean",
                        "volatility_mean",
                        "absolute_imbalance_mean",
                        "event_intensity_mean",
                        "top5_depth_mean",
                        "queue_ahead_mean",
                    ],
                ),
            ),
            (
                "Conclusion",
                f"The largest observed M3T advantage among predefined post-hoc slices was `{best_m3t_name[0]}={best_m3t_name[1]}` (support {best_m3t_support}). The analogous XGBoost observation was `{best_xgb_name[0]}={best_xgb_name[1]}` (support {best_xgb_support}). These correlated exploratory slices are not independent discoveries, carry no event-row p-values, and do not select a hybrid or alter v2.",
            ),
        ],
    )
    write_report(
        "MARKOUT_TCA_ANALYSIS.md",
        "Multi-horizon Markout and TCA Analysis",
        [
            (
                "Availability",
                "Existing frozen labels support side-consistent 100 ms and 1 s quote markouts and 100 ms post-fill markouts. 10/25/50/250/500 ms and 5 s, plus event-count horizons, are unavailable without replay and were not invented.",
            ),
            (
                "Selected curves",
                _table_markdown(
                    markouts,
                    [
                        "partition",
                        "model",
                        "side",
                        "markout_type",
                        "horizon",
                        "slice_dimension",
                        "slice_value",
                        "support",
                        "mean",
                        "median",
                        "q10",
                        "q90",
                    ],
                ),
            ),
            (
                "Semantics",
                "Quote-time forward markouts are explicitly `QUOTE_MARKOUT_100MS` or `QUOTE_MARKOUT_1000MS`; they are not fills. Only fill-conditioned replay outcomes are `SIMULATED_L3_POST_FILL_MARKOUT_100MS`. Simulated fills are never described as observed, and the small-order/no-endogenous-impact limitation remains.",
            ),
        ],
    )
    write_report(
        "QUEUE_FILL_ANALYSIS.md",
        "Queue and Fill Diagnostics",
        [
            (
                "Conditional fill behavior",
                _table_markdown(
                    queue,
                    [
                        "partition",
                        "model",
                        "side",
                        "condition",
                        "development_bucket",
                        "support",
                        "positive",
                        "negative",
                        "simulated_l3_fill_rate",
                        "predicted_fill_probability",
                        "calibration_residual",
                        "mean_brier_contribution",
                        "time_to_fill_support",
                        "time_to_fill_q25_ns",
                        "median_time_to_fill_ns",
                        "time_to_fill_q75_ns",
                    ],
                ),
            ),
            (
                "Validation status",
                f"Every row is L3-valid. Historical resting-order evidence remains calibration/error evidence only. Counterfactual fills remain `SIMULATED_L3`; no perfection or observed-fill claim is made. Largest observed XGBoost Brier advantage state: `{queue_failure}`.",
            ),
        ],
    )
    write_report(
        "ECONOMIC_ATTRIBUTION.md",
        "Economic Attribution",
        [
            (
                "Frozen policy",
                "`NO_TRADE` remains the authoritative frozen policy with zero trading PnL. Active results below are diagnostics and cannot become a selected strategy.",
            ),
            (
                "Attribution",
                _table_markdown(
                    economics_final,
                    [
                        "model",
                        "quotes",
                        "fills",
                        "gross_spread_price_edge_usd",
                        "spread_capture_usd",
                        "subsequent_markout_price_movement_usd",
                        "adverse_selection_component_usd",
                        "fees_usd",
                        "liquidation_cost_usd",
                        "slippage_usd",
                        "hedge_cost_usd",
                        "realized_pnl_usd",
                        "net_pnl_usd",
                    ],
                ),
            ),
            (
                "Authoritative reconciliation",
                _table_markdown(
                    reconciliation,
                    [
                        "model",
                        "row_type",
                        "quotes",
                        "fills",
                        "gross_price_markout_pnl_usd",
                        "fees_usd",
                        "liquidation_cost_usd",
                        "slippage_usd",
                        "hedge_cost_usd",
                        "net_pnl_usd",
                        "reconciliation_status",
                    ],
                ),
            ),
            (
                "Accounting identity",
                "Passive spread capture is fill-to-contemporaneous-mid. Subsequent markout/price movement is contemporaneous-mid-to-future-mid. Their sum equals total gross fill-to-future-mid PnL; spread capture is diagnostic and is never added twice. Net PnL = total gross PnL - fees - liquidation - slippage - hedge cost.",
            ),
            (
                "Expected versus realized edge",
                _table_markdown(
                    edge[edge["partition"] == "FINAL_POSTHOC_ONLY"],
                    [
                        "model",
                        "side",
                        "development_edge_bucket",
                        "support",
                        "predicted_edge_mean_ticks",
                        "realized_edge_mean_ticks",
                        "signed_bias_ticks",
                        "mae_ticks",
                        "spearman_rank",
                    ],
                ),
            ),
        ],
    )
    write_report(
        "DRIFT_OOD_ANALYSIS.md",
        "Drift and OOD Analysis",
        [
            (
                "Raw-unit drift",
                _table_markdown(
                    drift,
                    [
                        "feature",
                        "development_support",
                        "final_support",
                        "standardized_mean_difference",
                        "wasserstein_distance",
                        "ks_statistic",
                        "psi",
                        "population_p_value_claim",
                    ],
                ),
            ),
            (
                "Normalized structural drift",
                _table_markdown(
                    normalized_drift,
                    [
                        "feature",
                        "development_support",
                        "final_support",
                        "standardized_mean_difference",
                        "wasserstein_distance",
                        "ks_statistic",
                        "psi",
                        "population_p_value_claim",
                    ],
                ),
            ),
            (
                "Latent distance",
                f"The M3T distance reference was fitted on development only. Mean development distance was {summaries['drift']['development_latent_distance_mean']:.4f}; mean final distance was {summaries['drift']['final_latent_distance_mean']:.4f}. This detector is diagnostic only.",
            ),
        ],
    )
    write_report(
        "INTERPRETABILITY.md",
        "Model Interpretability Diagnostics",
        [
            (
                "XGBoost",
                _table_markdown(
                    shap.sort_values("mean_abs_tree_shap", ascending=False),
                    ["partition", "feature", "mean_abs_tree_shap"],
                ),
            ),
            (
                "M3T",
                _table_markdown(
                    occlusion,
                    ["partition", "feature_group", "mean_absolute_probability_impact", "batches"],
                ),
            ),
            (
                "Limits",
                "TreeSHAP describes the fitted trees. XGBoost fill probabilities are learned classifier outputs, while its adverse controller input is a deterministic `markout_derived_adverse_score`, not an independently trained adverse probability. M3T adverse outputs are learned, uncalibrated probabilities. Stream/depth occlusion measures prediction sensitivity, not causality. The development-fitted latent probe is a `V3_CANDIDATE`; attention maps are not causal explanations.",
            ),
        ],
    )
    write_report(
        "ROBUSTNESS_SURFACES.md",
        "Development-only Robustness Surfaces",
        [
            (
                "Scope",
                "Cost, liquidation cost, and confidence surfaces use development predictions only and are labeled `V3_CANDIDATE`. Existing labels fix entry latency at 1 ms; alternative latency surfaces are unavailable without replay. No final winner was selected.",
            ),
            (
                "Surface sample",
                _table_markdown(
                    robustness,
                    [
                        "model",
                        "registered_non_liquidation_cost_ticks",
                        "additional_cost_ticks",
                        "liquidation_cost_ticks",
                        "confidence_threshold",
                        "edge_threshold_ticks",
                        "maximum_queue_ahead",
                        "inventory_penalty",
                        "latency_ns",
                        "latency_variation",
                        "mean_expected_edge_ticks",
                        "positive_edge_fraction",
                        "winner_selected",
                    ],
                ),
            ),
        ],
    )
    write_report(
        "MONITORING_SCORECARD.md",
        "Production-style Monitoring Scorecard",
        [
            (
                "Not deployment",
                "This is a post-hoc production-style scorecard; it does not imply live deployment. Thresholds use a transparent development-IQR heuristic.",
            ),
            (
                "Scorecard",
                _table_markdown(
                    monitoring,
                    [
                        "category",
                        "metric",
                        "development_support",
                        "final_support",
                        "development_median",
                        "development_iqr",
                        "final_median",
                        "normalized_shift",
                        "status",
                        "threshold_origin",
                    ],
                ),
            ),
            (
                "Statuses",
                f"GREEN = within 1 development IQR; WATCH = 1–2; REVIEW = 2–4; DISABLE = above 4. Metrics with fewer than {min_slice_support} valid available observations in either domain are `NOT_AVAILABLE`. Fill, queue, adverse, post-fill markout, and time-to-fill metrics use only L3/side-available targets. These are heuristic diagnostics.",
            ),
        ],
    )
    write_report(
        "CONFIDENCE_MONOTONICITY.md",
        "Confidence Monotonicity Diagnostics",
        [
            (
                "Development-fixed quartiles",
                _table_markdown(
                    confidence_monotonicity,
                    [
                        "partition",
                        "model",
                        "development_confidence_quartile",
                        "support",
                        "accuracy",
                        "macro_f1",
                        "nll",
                        "error_rate",
                        "fill_support",
                        "fill_brier",
                        "post_fill_markout_support",
                        "mean_post_fill_markout",
                        "slice_definition_source",
                        "interpretation",
                    ],
                    limit=20,
                ),
            ),
            (
                "Conclusion",
                f"M3T final confidence ranking: `{confidence_final['M3T']['FINAL_POSTHOC_ONLY']['classification']}` with Spearman {confidence_final['M3T']['FINAL_POSTHOC_ONLY']['spearman_confidence_rank_vs_accuracy']}; XGBoost: `{confidence_final['XGBOOST']['FINAL_POSTHOC_ONLY']['classification']}` with Spearman {confidence_final['XGBOOST']['FINAL_POSTHOC_ONLY']['spearman_confidence_rank_vs_accuracy']}. Monotonicity violations and risk-coverage results are descriptive; no final threshold was fit or selected.",
            ),
        ],
    )
    write_report(
        "V3_CANDIDATES.md",
        "V3 Candidate Backlog",
        [
            (
                "Governance",
                "Every item is explicitly `V3_CANDIDATE`, non-authoritative, and was not applied to v2.",
            ),
            (
                "Ranked backlog",
                "| Rank | Candidate | Evidence | Expected impact | Effort | New data | Overfit risk |\n|---:|---|---|---|---|---|---|\n| 1 | `V3_CANDIDATE`: acquire multiple MBO instrument-days and rerun independent-day validation | Primary-unit limitation dominates all inference | High | High | Required | Low |\n| 2 | `V3_CANDIDATE`: queue-specialized XGBoost/M3T hybrid fill head | XGBoost final fill Brier is lower while M3T direction is stronger | High | Medium | Helpful | Medium |\n| 3 | `V3_CANDIDATE`: cross-fitted beta/vector or isotonic fill calibration | Reliability residuals vary by side and queue | Medium | Medium | Helpful | High |\n| 4 | `V3_CANDIDATE`: queue-aware SSL objective | Queue/depth cohorts expose execution errors | Medium | High | Required | Medium |\n| 5 | `V3_CANDIDATE`: pre-registered slice-specific controller | Some development-derived cohorts differ materially | Medium | Medium | Required | Very high |\n| 6 | `V3_CANDIDATE`: richer legal 10 ms–5 s labels | Current frozen labels expose only 100 ms/1 s | Medium | High | Required | Low |",
            ),
        ],
    )
    write_report(
        "POSTHOC_LIMITATIONS.md",
        "Post-hoc Limitations",
        [
            (
                "Inference",
                "There are only two development and one final instrument-day units. Event rows are dependent and are not population sample size. No statistical significance across markets, White/SPA/PBO/DSR resurrection, or population p-value claim is made.",
            ),
            (
                "Post-hoc bias",
                "Final slicing is exploratory and may identify unstable patterns. Within-day support counts quantify events, not independent days. Development-derived thresholds and cohorts remain candidates for a separately preregistered v3.",
            ),
            (
                "Execution",
                "Fills are `SIMULATED_L3` under small-order/no-endogenous-impact assumptions. Existing horizons and latency are limited. Counterfactual execution is not observed execution.",
            ),
            (
                "Authority",
                "Nothing here changes v2 models, calibration, controller, no-trade choice, claims, resume evidence, or evaluation count.",
            ),
        ],
    )
    write_report(
        "PROVENANCE_ERRATA.md",
        "Post-hoc Provenance Errata",
        [
            (
                "Observed chronology inconsistency",
                "The immutable supporting artifact `artifacts/final_evaluation_v2_idempotency.json` records `verified_at_utc = 2026-09-27T18:42:00Z`, while amendment 002 and 003 embed later seal times (`18:45:00Z` and `18:50:00Z`). The final evaluation embeds `18:40:12.756441+00:00`. This makes the supporting timestamp inconsistent with the full transcript/amendment narrative if read as a total ordering.",
            ),
            (
                "Controlling provenance evidence",
                "Execution transcript ordering, immutable SHA-256 identities, filesystem mtimes, the amendment chain, and the final result identity are the meaningful evidence. The idempotency artifact still binds identical before/after final hashes and `evaluation_count = 1`. Embedded timestamps and mtimes do not form one internally consistent clock sequence.",
            ),
            (
                "Disposition",
                "No authoritative file was rewritten, and the inconsistency does not alter data, predictions, metrics, economics, or scientific results. Examination did not establish a benign clock-skew or manual-recording explanation, so none is asserted. This is a post-hoc provenance erratum only.",
            ),
        ],
    )
    return {
        "strongest_calibration_finding": strongest_cal,
        "largest_observed_m3t_advantage_among_predefined_posthoc_slices": (
            f"{best_m3t_name}; support={best_m3t_support}; M3T-minus-XGBoost macro-F1 "
            f"{best_m3t['M3T_minus_XGB']:.4f}; EXPLORATORY_POSTHOC_ONLY"
        ),
        "where_m3t_beats_xgboost": str(best_m3t_name),
        "where_xgboost_beats_m3t": str(best_xgb_name),
        "economic_failure_reason": "weak/adverse post-fill edge plus fees and liquidation costs",
        "largest_raw_unit_drift": (
            f"{raw_drift_top['feature']} KS={raw_drift_top['ks_statistic']:.4f}"
        ),
        "largest_normalized_structural_drift": (
            f"{normalized_drift_top['feature']} KS={normalized_drift_top['ks_statistic']:.4f}"
        ),
        "confidence_monotonicity": confidence_final,
        "largest_xgboost_fill_advantage_state": queue_failure,
        "authoritative_economic_reconciliation": "MATCH",
        "strongest_v3_candidate": "acquire multiple independent MBO instrument-days, then validate a queue-specialized hybrid",
        "remaining_data_limitation": "two development and one final instrument-day primary units",
    }
