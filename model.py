import csv
import io
import statistics
from datetime import datetime
from db import (
    check_db_health,
    load_logs_from_db,
    insert_validated_logs,
    reset_db_to_default,
    issue_forecast_record,
    load_recent_forecasts,
    record_closing_with_linkage,
    load_closing_logs,
    save_model_registry_entry,
    load_model_registry,
)
from training import (
    CHAMPION_BUNDLE_PATH,
    ENSEMBLE_DISPLAY_LABEL,
    encode_row,
    predict_quantiles_monotonic,
    champion_challenger_evaluate,
)

__all__ = [
    "check_db_health",
    "load_logs_from_db",
    "insert_validated_logs",
    "reset_db_to_default",
    "issue_forecast_record",
    "load_recent_forecasts",
    "record_closing_with_linkage",
    "load_closing_logs",
    "load_model_registry",
    "train_and_evaluate",
    "predict_and_optimize",
    "parse_uploaded_csv",
    "compute_closed_loop_stats",
]


def _estimate_distribution_outcomes(q_vals, prep_qty, prep_cost, selling_price, salvage_value=5):
    q10, q25, q50, q75, q90 = q_vals["q10"], q_vals["q25"], q_vals["q50"], q_vals["q75"], q_vals["q90"]
    spread_low = max(5.0, q25 - q10)
    spread_high = max(5.0, q90 - q75)
    demand_samples = [
        max(0.0, q10 - 0.5 * spread_low),
        float(q10),
        0.5 * (q10 + q25),
        float(q25),
        float(q50),
        float(q75),
        0.5 * (q75 + q90),
        float(q90),
        q90 + 0.5 * spread_high,
    ]
    weights = [0.05, 0.10, 0.125, 0.15, 0.15, 0.15, 0.125, 0.10, 0.05]

    exp_leftover = sum(w * max(0.0, prep_qty - d) for w, d in zip(weights, demand_samples))
    exp_shortage = sum(w * max(0.0, d - prep_qty) for w, d in zip(weights, demand_samples))
    shortage_prob = sum(w for w, d in zip(weights, demand_samples) if d > prep_qty)

    overage_unit = max(1.0, float(prep_cost - salvage_value))
    underage_unit = max(1.0, float(selling_price - prep_cost))

    exp_surplus_cost = exp_leftover * overage_unit
    exp_shortage_cost = exp_shortage * underage_unit

    return {
        "exp_leftover_meals": round(exp_leftover, 1),
        "exp_leftover_kg": round(exp_leftover * 0.42, 1),
        "exp_shortage_meals": round(exp_shortage, 1),
        "shortage_prob_pct": round(shortage_prob * 100.0, 1),
        "exp_surplus_cost": int(round(exp_surplus_cost)),
        "exp_shortage_cost": int(round(exp_shortage_cost)),
        "total_expected_mismatch_cost": int(round(exp_surplus_cost + exp_shortage_cost)),
    }


def _interpolate_quantile(q_vals, target_fractile):
    qs = [0.10, 0.25, 0.50, 0.75, 0.90]
    ys = [q_vals["q10"], q_vals["q25"], q_vals["q50"], q_vals["q75"], q_vals["q90"]]
    if target_fractile <= qs[0]:
        return float(ys[0])
    if target_fractile >= qs[-1]:
        return float(ys[-1])
    for i in range(len(qs) - 1):
        if qs[i] <= target_fractile <= qs[i + 1]:
            t = (target_fractile - qs[i]) / (qs[i + 1] - qs[i])
            return float(ys[i] + t * (ys[i + 1] - ys[i]))
    return float(ys[2])


def train_and_evaluate(records, bundle_path=CHAMPION_BUNDLE_PATH):
    active_bundle, registry_entry = champion_challenger_evaluate(records, bundle_path=bundle_path)

    save_model_registry_entry(
        registry_entry["version_id"],
        registry_entry["algorithm"],
        registry_entry["train_rows"],
        registry_entry["real_rows"],
        registry_entry["val_mae"],
        registry_entry["status"],
        registry_entry["notes"],
    )

    val_rows = []
    for vr in active_bundle["benchmark"]["val_rows"]:
        static_prep = int(round(vr["ActualMeals"] * 1.17))
        nv_prep = int(round(vr["WinnerPred"] * 1.02))
        vr["StaticWaste"] = max(0, static_prep - vr["ActualMeals"])
        vr["OptimizedWaste"] = max(0, nv_prep - vr["ActualMeals"])
        val_rows.append(vr)

    menu_groups = {}
    for r in records:
        menu_groups.setdefault(r["MenuType"], []).append(r)

    overall_avg_demand = statistics.mean(r["ActualMeals"] for r in records)
    menu_stats = []
    for menu_name, grp in menu_groups.items():
        actuals = [g["ActualMeals"] for g in grp]
        wastes = [g["WasteMeals"] for g in grp]
        preps = [g["TraditionalPrep"] for g in grp]
        avg_d = round(statistics.mean(actuals), 1)
        avg_w = round(statistics.mean(wastes), 1)
        std_d = statistics.stdev(actuals) if len(actuals) > 1 else 15.0
        cv_pct = round((std_d / max(1.0, avg_d)) * 100.0, 1)
        eff_pct = round((sum(actuals) / max(1.0, sum(preps))) * 100.0, 1)

        d_tier = "High" if avg_d >= overall_avg_demand else "Moderate"
        w_tier = "High" if avg_w >= 75 else "Controlled"

        if d_tier == "High" and w_tier == "High":
            action, badge, rationale = (
                "Batch-Cook in 2 Waves",
                "pill-coral",
                "High popularity but high late-shift surplus; cook 75% upfront and fire second batch at 1:15 PM.",
            )
        elif d_tier == "High" and w_tier == "Controlled":
            action, badge, rationale = (
                "Anchor Menu Staple",
                "pill-green",
                "Strong predictable demand with low leftover rate; safe for full Newsvendor quantile prep.",
            )
        elif d_tier == "Moderate" and w_tier == "High":
            action, badge, rationale = (
                "Tighten Fractile / Cook-to-Order",
                "pill-red",
                "High volatility causes frequent over-prep; cap initial batch at q40 and replenish on demand.",
            )
        else:
            action, badge, rationale = (
                "Maintain Current Cadence",
                "pill-indigo",
                "Balanced demand and low surplus footprint.",
            )

        menu_stats.append({
            "Menu": menu_name,
            "AvgDemand": avg_d,
            "AvgWasteMeals": avg_w,
            "VolatilityPct": cv_pct,
            "PrepEfficiencyPct": eff_pct,
            "DemandTier": d_tier,
            "WasteTier": w_tier,
            "Action": action,
            "ActionBadge": badge,
            "Rationale": rationale,
        })
    menu_stats.sort(key=lambda x: x["AvgDemand"], reverse=True)

    return active_bundle, val_rows, menu_stats


def _safe_model_predict(mdl, X_in, fallback_val):
    if mdl is None:
        return int(round(fallback_val))
    try:
        val = float(mdl.predict(X_in)[0])
        return max(0, int(round(val)))
    except Exception:
        return int(round(fallback_val))


def predict_and_optimize(
    bundle,
    day_of_week,
    attendance,
    weather,
    campus_event,
    menu_type,
    buffer_pct=4,
    auto_opt=True,
    prep_cost=42,
    selling_price=75,
    salvage_value=5,
):
    is_wknd = 1 if day_of_week >= 5 else 0
    X_in = [encode_row({
        "DayOfWeek": day_of_week,
        "IsWeekend": is_wknd,
        "ExpectedAttendance": attendance,
        "Weather": weather,
        "CampusEvent": campus_event,
        "MenuType": menu_type,
    })]

    q_float = predict_quantiles_monotonic(bundle["quantile_models"], X_in)[0]
    q_preds = {k: max(0, int(round(v))) for k, v in q_float.items()}
    ordered_ints = sorted([q_preds["q10"], q_preds["q25"], q_preds["q50"], q_preds["q75"], q_preds["q90"]])
    q_preds = {
        "q10": ordered_ints[0],
        "q25": ordered_ints[1],
        "q50": ordered_ints[2],
        "q75": ordered_ints[3],
        "q90": ordered_ints[4],
    }

    overall_avg = int(round(statistics.mean(r["ActualMeals"] for r in bundle["train_records"]))) if bundle.get("train_records") else q_preds["q50"]

    gb_pred = _safe_model_predict(bundle.get("gb_model"), X_in, q_preds["q50"])
    rf_pred = _safe_model_predict(bundle.get("rf_model"), X_in, q_preds["q50"])
    knn_pred = _safe_model_predict(bundle.get("knn_model"), X_in, q_preds["q50"])

    weights = bundle.get("ensemble_weights") or {
        "GradientBoosting": round(1.0 / 3.0, 4),
        "RandomForest": round(1.0 / 3.0, 4),
        "WeightedKNN": round(1.0 / 3.0, 4),
    }

    if bundle.get("ensemble_model") is not None:
        ensemble_pred = _safe_model_predict(bundle.get("ensemble_model"), X_in, q_preds["q50"])
    else:
        blended = (
            weights.get("GradientBoosting", 0.0) * gb_pred
            + weights.get("RandomForest", 0.0) * rf_pred
            + weights.get("WeightedKNN", 0.0) * knn_pred
        )
        ensemble_pred = max(0, int(round(blended)))

    point_pred = _safe_model_predict(bundle.get("point_model"), X_in, ensemble_pred)
    expected_demand = q_preds["q50"]

    cu = max(1.0, float(selling_price - prep_cost))
    co = max(1.0, float(prep_cost - salvage_value))
    crit_fractile = cu / (cu + co)

    if auto_opt:
        rec_prep = max(0, int(round(_interpolate_quantile(q_preds, crit_fractile))))
    else:
        rec_prep = max(0, int(round(expected_demand * (1.0 + buffer_pct / 100.0))))

    dist_outcomes = _estimate_distribution_outcomes(q_preds, rec_prep, prep_cost, selling_price, salvage_value)
    legacy_prep = int(round(expected_demand * 1.18))
    legacy_outcomes = _estimate_distribution_outcomes(q_preds, legacy_prep, prep_cost, selling_price, salvage_value)

    dists, idxs = bundle["knn_index"].kneighbors(X_in, n_neighbors=min(3, len(bundle["train_records"])))
    neighbors = []
    for dist, idx in zip(dists[0], idxs[0]):
        nr = bundle["train_records"][int(idx)]
        sim_pct = int(round(max(65.0, min(99.0, 100.0 / (1.0 + dist * 0.25)))))
        neighbors.append({
            "Date": nr["Date"],
            "Day": nr["Day"],
            "Attendance": int(nr["ExpectedAttendance"]),
            "Weather": nr["Weather"],
            "CampusEvent": nr["CampusEvent"],
            "ActualMeals": int(nr["ActualMeals"]),
            "SimilarityPct": sim_pct,
        })

    rf_mdl = bundle["rf_model"]
    rf_imp = getattr(rf_mdl, "feature_importances_", [1.0] * len(bundle["feature_columns"]))
    cols = bundle["feature_columns"]
    grouped_imp = {"Expected Attendance": 0.0, "Menu Selection": 0.0, "Campus Event": 0.0, "Weather": 0.0, "Day of Week": 0.0}
    for c, val in zip(cols, rf_imp):
        if "Attendance" in c:
            grouped_imp["Expected Attendance"] += float(val)
        elif "MenuType" in c:
            grouped_imp["Menu Selection"] += float(val)
        elif "CampusEvent" in c:
            grouped_imp["Campus Event"] += float(val)
        elif "Weather" in c:
            grouped_imp["Weather"] += float(val)
        else:
            grouped_imp["Day of Week"] += float(val)
    tot_imp = max(1e-6, sum(grouped_imp.values()))
    importances = sorted(
        [{"Factor": k, "ImportancePct": round((v / tot_imp) * 100.0, 1)} for k, v in grouped_imp.items()],
        key=lambda x: x["ImportancePct"],
        reverse=True,
    )

    w_gb = round(weights.get("GradientBoosting", 0.0) * 100.0, 1)
    w_rf = round(weights.get("RandomForest", 0.0) * 100.0, 1)
    w_knn = round(weights.get("WeightedKNN", 0.0) * 100.0, 1)

    ensemble_explanation = (
        "SmartPlate combines predictions from Gradient Boosting, Random Forest and Weighted KNN. "
        "Each model contributes according to its validation performance, producing a unified demand forecast. "
        f"Validation-derived weights: Gradient Boosting ({w_gb}%), Random Forest ({w_rf}%), "
        f"Weighted KNN ({w_knn}%). Quantile models (Q10–Q90) remain separate for Newsvendor fractile sizing."
    )

    reasons = [
        {
            "title": "Attendance & Footfall Scale",
            "detail": f"Expected campus attendance of {attendance:,} students shifts quantile demand around {expected_demand} meals (vs. training mean {overall_avg}).",
            "color": "#4F46E5",
        },
        {
            "title": "Asymmetric Uncertainty Band (Quantile GBDT)",
            "detail": f"10th–90th percentile demand spans {q_preds['q10']} to {q_preds['q90']} meals under {weather} / {campus_event} conditions.",
            "color": "#0EA5E9",
        },
        {
            "title": "Economic Newsvendor Fractile",
            "detail": f"Underage margin Cu=₹{int(cu)} vs net overage cost Co=₹{int(co)} sets critical fractile {round(crit_fractile, 3)}, selecting {rec_prep} meals.",
            "color": "#15803D",
        },
        {
            "title": ENSEMBLE_DISPLAY_LABEL,
            "detail": f"{ensemble_explanation} Ensemble point forecast: {ensemble_pred} meals (GB: {gb_pred}, RF: {rf_pred}, KNN: {knn_pred}).",
            "color": "#6366F1",
        },
    ]

    return {
        "pred_meals": expected_demand,
        "point_pred": point_pred,
        "ensemble_pred": ensemble_pred,
        "gb_pred": gb_pred,
        "rf_pred": rf_pred,
        "knn_pred": knn_pred,
        "ensemble_weights": weights,
        "ensemble_label": ENSEMBLE_DISPLAY_LABEL,
        "ensemble_explanation": ensemble_explanation,
        "quantiles": q_preds,
        "rec_prep": rec_prep,
        "legacy_prep": legacy_prep,
        "crit_fractile": round(crit_fractile, 3),
        "cu": int(cu),
        "co": int(co),
        "outcomes": dist_outcomes,
        "legacy_outcomes": legacy_outcomes,
        "explanation": {
            "reasons": reasons,
            "neighbors": neighbors,
            "importances": importances,
            "overall_avg": overall_avg,
        },
    }


def parse_uploaded_csv(uploaded_file):
    raw_bytes = uploaded_file.getvalue() if hasattr(uploaded_file, "getvalue") else uploaded_file
    text = raw_bytes.decode("utf-8-sig") if isinstance(raw_bytes, bytes) else str(raw_bytes)
    reader = csv.DictReader(io.StringIO(text))
    headers = set(reader.fieldnames or [])
    required = {"Date", "DayOfWeek", "Weather", "CampusEvent", "MenuType", "ActualMeals"}
    missing = required - headers
    if missing:
        raise ValueError(f"Missing required CSV columns: {', '.join(sorted(missing))}")

    records = []
    seen_slots = set()
    for r in reader:
        dt = datetime.strptime(str(r["Date"]).strip(), "%Y-%m-%d")
        canonical_date = dt.strftime("%Y-%m-%d")
        menu_clean = str(r["MenuType"]).strip()
        slot_key = (canonical_date, menu_clean)
        if slot_key in seen_slots:
            continue
        seen_slots.add(slot_key)

        dow = dt.weekday()
        actual = int(r["ActualMeals"])
        raw_prep = str(r.get("TraditionalPrep", "")).strip()
        prep = int(raw_prep) if raw_prep else int(round(actual * 1.15))
        raw_att = str(r.get("ExpectedAttendance", "")).strip()
        att = int(raw_att) if raw_att else 900
        waste = max(0, prep - actual)
        records.append({
            "Date": canonical_date,
            "Day": dt.strftime("%a"),
            "DayOfWeek": dow,
            "IsWeekend": 1 if dow >= 5 else 0,
            "ExpectedAttendance": att,
            "Weather": str(r["Weather"]).strip(),
            "CampusEvent": str(r["CampusEvent"]).strip(),
            "MenuType": menu_clean,
            "ActualMeals": actual,
            "TraditionalPrep": prep,
            "ReplenishedMeals": 0,
            "WasteMeals": waste,
            "WasteKg": round(waste * 0.42, 2),
        })
    return records


def compute_closed_loop_stats(closing_rows, prep_cost=42, salvage_value=5):
    if not closing_rows:
        return {
            "recorded_count": 0,
            "tracked_forecast_count": 0,
            "recorded_mae": None,
            "avoided_meals": 0,
            "avoided_kg": 0.0,
            "avoided_cost": 0,
            "avoided_co2": 0.0,
        }

    errors = [r["forecast_error"] for r in closing_rows if r.get("forecast_error") is not None]
    mae = round(statistics.mean(errors), 1) if errors else None

    avoided_meals = 0
    for r in closing_rows:
        legacy_waste = max(0, int(round(r["actual_consumed"] * 1.18)) - r["actual_consumed"])
        avoided_meals += max(0, legacy_waste - r["actual_waste"])

    avoided_kg = round(avoided_meals * 0.42, 1)
    avoided_cost = int(avoided_meals * max(1, prep_cost - salvage_value))
    avoided_co2 = round(avoided_kg * 2.5, 1)

    return {
        "recorded_count": len(closing_rows),
        "tracked_forecast_count": len(errors),
        "recorded_mae": mae,
        "avoided_meals": avoided_meals,
        "avoided_kg": avoided_kg,
        "avoided_cost": avoided_cost,
        "avoided_co2": avoided_co2,
    }
