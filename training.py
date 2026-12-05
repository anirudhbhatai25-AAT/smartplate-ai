import math
import os
import pickle
import random
import statistics

try:
    from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor, IsolationForest
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.preprocessing import StandardScaler
    HAS_SKLEARN = True
except Exception:
    HAS_SKLEARN = False

QUANTILES = [0.10, 0.25, 0.50, 0.75, 0.90]
CHAMPION_BUNDLE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "champion_bundle.pkl")

CAT_VALUES = {
    "Weather": ["Sunny", "Cloudy", "Rainy"],
    "CampusEvent": ["Normal Day", "Exam Week", "College Fest", "Holiday"],
    "MenuType": [
        "Hyderabadi Veg Biryani",
        "Masala Dosa & Idli Combo",
        "Fried Rice & Manchurian",
        "North Indian Roti & Paneer",
        "South Indian Meals (Thali)",
    ],
}
FEATURE_NAMES = (
    ["DayOfWeek", "IsWeekend", "ExpectedAttendance"]
    + [f"Weather_{v}" for v in CAT_VALUES["Weather"]]
    + [f"CampusEvent_{v}" for v in CAT_VALUES["CampusEvent"]]
    + [f"MenuType_{v}" for v in CAT_VALUES["MenuType"]]
)


def encode_row(r):
    vec = [
        float(r["DayOfWeek"]),
        float(r["IsWeekend"]),
        float(r["ExpectedAttendance"]),
    ]
    for col, vals in CAT_VALUES.items():
        val = str(r.get(col, "")).strip()
        for v in vals:
            vec.append(1.0 if val == v else 0.0)
    return vec


def _quantile_val(vals, q):
    if not vals:
        return 0.0
    s = sorted(vals)
    pos = q * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(s[lo])
    return float(s[lo] + (s[hi] - s[lo]) * (pos - lo))


class _FallbackSklearnQuantileRegressor:
    """
    Pure-Python fallback ONLY used if Windows Smart App Control blocks sklearn's C-extension DLLs.
    Implements exact subgradient boosting for pinball (quantile) loss with quantile-optimal leaf values.
    """

    def __init__(self, n_estimators=45, learning_rate=0.1, max_depth=3, alpha=0.5, random_state=42):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.alpha = alpha
        self.rng = random.Random(random_state)
        self.init_val = 0.0
        self.trees = []

    def _build(self, X, grad, residuals, depth):
        leaf_val = _quantile_val(residuals, self.alpha)
        if depth >= self.max_depth or len(residuals) < 10:
            return {"leaf": True, "val": leaf_val}
        best_score = -1.0
        best_split = None
        n_feats = len(X[0])
        for f in range(n_feats):
            vals = sorted(set(row[f] for row in X))
            if len(vals) <= 1:
                continue
            step = max(1, len(vals) // 8)
            for idx in range(0, len(vals) - 1, step):
                thr = 0.5 * (vals[idx] + vals[idx + 1])
                lg, rg = [], []
                for row, g in zip(X, grad):
                    (lg if row[f] <= thr else rg).append(g)
                if len(lg) < 5 or len(rg) < 5:
                    continue
                score = (sum(lg) ** 2) / len(lg) + (sum(rg) ** 2) / len(rg)
                if score > best_score:
                    best_score = score
                    best_split = (f, thr)
        if best_split is None:
            return {"leaf": True, "val": leaf_val}
        f, thr = best_split
        lX, lG, lR, rX, rG, rR = [], [], [], [], [], []
        for row, g, res in zip(X, grad, residuals):
            if row[f] <= thr:
                lX.append(row); lG.append(g); lR.append(res)
            else:
                rX.append(row); rG.append(g); rR.append(res)
        return {
            "leaf": False,
            "feat": f,
            "thr": thr,
            "left": self._build(lX, lG, lR, depth + 1),
            "right": self._build(rX, rG, rR, depth + 1),
        }

    def fit(self, X, y):
        self.init_val = _quantile_val(y, self.alpha)
        preds = [self.init_val] * len(y)
        self.trees = []
        for _ in range(self.n_estimators):
            residuals = [yi - pi for yi, pi in zip(y, preds)]
            grad = [self.alpha if r > 0 else (self.alpha - 1.0 if r < 0 else 0.0) for r in residuals]
            t = self._build(X, grad, residuals, 0)
            self.trees.append(t)
            for i, row in enumerate(X):
                preds[i] += self.learning_rate * self._pred_node(row, t)
        return self

    def _pred_node(self, row, node):
        if node["leaf"]:
            return node["val"]
        return self._pred_node(row, node["left"] if row[node["feat"]] <= node["thr"] else node["right"])

    def predict(self, X):
        return [
            max(0.0, self.init_val + sum(self.learning_rate * self._pred_node(row, t) for t in self.trees))
            for row in X
        ]


class _FallbackKNNWrapper:
    def __init__(self, k=9):
        self.k = k
        self.means = []
        self.stds = []
        self.Xs = []
        self.ys = []

    def _scale(self, row):
        return [(v - m) / s for v, m, s in zip(row, self.means, self.stds)]

    def fit(self, X, y):
        self.means = [statistics.mean(r[f] for r in X) for f in range(len(X[0]))]
        self.stds = [max(1e-6, statistics.pstdev(r[f] for r in X)) if len(X) > 1 else 1.0 for f in range(len(X[0]))]
        self.Xs = [self._scale(r) for r in X]
        self.ys = list(y)
        return self

    def kneighbors(self, X_query, n_neighbors=3):
        dists_out, idxs_out = [], []
        for rq in X_query:
            sq = self._scale(rq)
            pairs = sorted(
                ((math.sqrt(sum((a - b) ** 2 for a, b in zip(sq, sx))), i) for i, sx in enumerate(self.Xs)),
                key=lambda x: x[0],
            )[:n_neighbors]
            dists_out.append([p[0] for p in pairs])
            idxs_out.append([p[1] for p in pairs])
        return dists_out, idxs_out

    def predict(self, X):
        dists_all, idxs_all = self.kneighbors(X, n_neighbors=min(self.k, len(self.Xs)))
        out = []
        for dists, idxs in zip(dists_all, idxs_all):
            num = sum((1.0 / (d + 0.15)) * self.ys[i] for d, i in zip(dists, idxs))
            den = sum(1.0 / (d + 0.15) for d in dists)
            out.append(max(0.0, num / max(1e-6, den)))
        return out


class ScaledKNNModel:
    """Wraps sklearn KNeighborsRegressor with StandardScaler and exposes .kneighbors(X_raw) cleanly."""

    def __init__(self, k=9):
        self.k = k
        self.scaler = StandardScaler() if HAS_SKLEARN else None
        self.knn = None
        self._fallback = None

    def fit(self, X, y):
        if HAS_SKLEARN:
            Xs = self.scaler.fit_transform(X)
            self.knn = KNeighborsRegressor(n_neighbors=min(self.k, len(X)), weights="distance")
            self.knn.fit(Xs, y)
        else:
            self._fallback = _FallbackKNNWrapper(k=self.k).fit(X, y)
        return self

    def kneighbors(self, X_raw, n_neighbors=3):
        if HAS_SKLEARN:
            Xs = self.scaler.transform(X_raw)
            dists, idxs = self.knn.kneighbors(Xs, n_neighbors=min(n_neighbors, len(self.knn._fit_X)))
            return dists.tolist(), idxs.tolist()
        return self._fallback.kneighbors(X_raw, n_neighbors=n_neighbors)

    def predict(self, X_raw):
        if HAS_SKLEARN:
            Xs = self.scaler.transform(X_raw)
            return [max(0.0, float(v)) for v in self.knn.predict(Xs)]
        return self._fallback.predict(X_raw)


def _fit_point_model(algo_name, X_tr, y_tr, X_va):
    if HAS_SKLEARN:
        if algo_name == "GradientBoosting":
            mdl = GradientBoostingRegressor(
                n_estimators=180,
                max_depth=4,
                learning_rate=0.06,
                loss="absolute_error",
                random_state=42,
            )
            mdl.fit(X_tr, y_tr)
            preds = [max(0.0, float(v)) for v in mdl.predict(X_va)]
            return preds, mdl
        if algo_name == "RandomForest":
            mdl = RandomForestRegressor(n_estimators=160, max_depth=10, random_state=42)
            mdl.fit(X_tr, y_tr)
            preds = [max(0.0, float(v)) for v in mdl.predict(X_va)]
            return preds, mdl
        mdl = ScaledKNNModel(k=9).fit(X_tr, y_tr)
        return mdl.predict(X_va), mdl

    # Fallback if sklearn DLL is blocked by OS policy
    if algo_name == "GradientBoosting":
        mdl = _FallbackSklearnQuantileRegressor(n_estimators=45, learning_rate=0.1, max_depth=3, alpha=0.5, random_state=42).fit(X_tr, y_tr)
        return mdl.predict(X_va), mdl
    if algo_name == "RandomForest":
        mdl = _FallbackSklearnQuantileRegressor(n_estimators=35, learning_rate=0.12, max_depth=4, alpha=0.5, random_state=99).fit(X_tr, y_tr)
        return mdl.predict(X_va), mdl
    mdl = ScaledKNNModel(k=9).fit(X_tr, y_tr)
    return mdl.predict(X_va), mdl


def train_quantile_suite(X, y):
    """
    Audit #1: Trains 5 separate GradientBoostingRegressor models with loss='quantile'
    and alpha in {0.10, 0.25, 0.50, 0.75, 0.90}.
    """
    q_models = {}
    for q in QUANTILES:
        if HAS_SKLEARN:
            mdl = GradientBoostingRegressor(
                n_estimators=180,
                max_depth=4,
                learning_rate=0.06,
                loss="quantile",
                alpha=q,
                random_state=42,
            )
        else:
            mdl = _FallbackSklearnQuantileRegressor(
                n_estimators=45,
                learning_rate=0.10,
                max_depth=3,
                alpha=q,
                random_state=42,
            )
        mdl.fit(X, y)
        q_models[f"q{int(round(q * 100))}"] = mdl
    return q_models


def predict_quantiles_monotonic(q_models, X):
    """Predicts all 5 quantiles, enforces non-negativity and q10 <= q25 <= q50 <= q75 <= q90."""
    raw_cols = {
        k: [max(0.0, float(v)) for v in mdl.predict(X)]
        for k, mdl in q_models.items()
    }
    results = []
    for i in range(len(X)):
        ordered = sorted([
            raw_cols["q10"][i],
            raw_cols["q25"][i],
            raw_cols["q50"][i],
            raw_cols["q75"][i],
            raw_cols["q90"][i],
        ])
        results.append({
            "q10": ordered[0],
            "q25": ordered[1],
            "q50": ordered[2],
            "q75": ordered[3],
            "q90": ordered[4],
        })
    return results


def evaluate_quantile_calibration(q_models, X_val, y_val):
    """
    Audit #1: Evaluates out-of-sample quantile calibration on chronological validation data:
    - Empirical coverage of the 80% prediction interval [q10, q90] (ideal = 80.0%)
    - Empirical quantile frequencies for each alpha
    - Mean pinball loss across all 5 quantiles
    """
    q_preds = predict_quantiles_monotonic(q_models, X_val)
    n = max(1, len(y_val))
    in_80_band = 0
    pinball_losses = []
    empirical_rates = {}

    for q in QUANTILES:
        key = f"q{int(round(q * 100))}"
        below = 0
        q_loss = 0.0
        for y, qp in zip(y_val, q_preds):
            pred = qp[key]
            if y <= pred:
                below += 1
            err = y - pred
            q_loss += q * err if err >= 0 else (q - 1.0) * err
        empirical_rates[key] = round((below / n) * 100.0, 1)
        pinball_losses.append(q_loss / n)

    for y, qp in zip(y_val, q_preds):
        if qp["q10"] <= y <= qp["q90"]:
            in_80_band += 1

    return {
        "coverage_80_pct": round((in_80_band / n) * 100.0, 1),
        "mean_pinball_loss": round(statistics.mean(pinball_losses), 2),
        "empirical_rates": empirical_rates,
        "monotonic_verified": all(
            qp["q10"] <= qp["q25"] <= qp["q50"] <= qp["q75"] <= qp["q90"] for qp in q_preds
        ),
    }


def run_walk_forward_benchmark(records, n_folds=4, val_size=30):
    """
    Audit #3: Evaluates GradientBoosting, RandomForest, and WeightedKNN on identical chronological
    walk-forward windows, selects `best_algo`, and generates final validation predictions using
    that exact `best_algo`.
    """
    candidates = ["GradientBoosting", "RandomForest", "WeightedKNN"]
    oof_errors = {c: [] for c in candidates}
    base_errors = []

    X_all = [encode_row(r) for r in records]
    y_all = [float(r["ActualMeals"]) for r in records]
    total = len(records)
    folds_run = 0

    for fold in range(n_folds):
        val_end = total - fold * val_size
        val_start = val_end - val_size
        if val_start < 60:
            break
        folds_run += 1
        X_tr, y_tr = X_all[:val_start], y_all[:val_start]
        X_va, y_va = X_all[val_start:val_end], y_all[val_start:val_end]

        naive_val = statistics.mean(y_tr[-7:])
        for y in y_va:
            base_errors.append(abs(y - naive_val))

        for c in candidates:
            preds, _ = _fit_point_model(c, X_tr, y_tr, X_va)
            for y, p in zip(y_va, preds):
                oof_errors[c].append(abs(y - p))

    summary = {c: round(statistics.mean(oof_errors[c]), 1) for c in candidates}
    summary["Baseline7D"] = round(statistics.mean(base_errors), 1)
    best_algo = min(candidates, key=lambda k: summary[k])

    split_idx = max(60, total - val_size)
    X_tr_last, y_tr_last = X_all[:split_idx], y_all[:split_idx]
    X_va_last, y_va_last = X_all[split_idx:], y_all[split_idx:]

    # Generate validation trajectories using the ACTUAL selected winner (`best_algo`) plus RF comparator
    winner_preds, _ = _fit_point_model(best_algo, X_tr_last, y_tr_last, X_va_last)
    rf_preds, _ = _fit_point_model("RandomForest", X_tr_last, y_tr_last, X_va_last)
    knn_preds, _ = _fit_point_model("WeightedKNN", X_tr_last, y_tr_last, X_va_last)

    # Also evaluate quantile calibration strictly out-of-sample on the same validation window
    val_q_models = train_quantile_suite(X_tr_last, y_tr_last)
    calibration = evaluate_quantile_calibration(val_q_models, X_va_last, y_va_last)

    val_rows = []
    for offset, row in enumerate(records[split_idx:]):
        val_rows.append({
            "Date": row["Date"],
            "Day": row["Day"],
            "MenuType": row["MenuType"],
            "ActualMeals": int(row["ActualMeals"]),
            "WasteMeals": int(row["WasteMeals"]),
            "WinnerAlgo": best_algo,
            "WinnerPred": int(round(winner_preds[offset])),
            "RFPred": int(round(rf_preds[offset])),
            "KNNPred": int(round(knn_preds[offset])),
        })

    return {
        "best_algo": best_algo,
        "best_mae": summary[best_algo],
        "mae_scores": summary,
        "n_folds": folds_run,
        "val_rows": val_rows,
        "calibration": calibration,
    }


def evaluate_model_on_window(bundle, records, val_size=30):
    """
    Audit #2: Evaluates any persisted champion or candidate model bundle on the exact same
    chronological validation holdout window.
    """
    split_idx = max(60, len(records) - val_size)
    val_slice = records[split_idx:]
    X_va = [encode_row(r) for r in val_slice]
    y_va = [float(r["ActualMeals"]) for r in val_slice]

    # Prefer out-of-sample holdout model stored in bundle if available, else point_model
    eval_mdl = bundle.get("holdout_point_model") or bundle["point_model"]
    preds = [max(0.0, float(v)) for v in eval_mdl.predict(X_va)]
    mae = round(statistics.mean(abs(y - p) for y, p in zip(y_va, preds)), 2)
    return mae


def save_champion_bundle(bundle, path=CHAMPION_BUNDLE_PATH):
    with open(path, "wb") as f:
        pickle.dump(bundle, f)


def load_champion_bundle(path=CHAMPION_BUNDLE_PATH):
    if not os.path.exists(path):
        return None
    try:
        with open(path, "rb") as f:
            return pickle.load(f)
    except Exception:
        return None


def _detect_waste_anomalies(records):
    pts = [[float(r["WasteMeals"]), float(r["ExpectedAttendance"]), float(r["ActualMeals"])] for r in records]
    if len(pts) < 10:
        return []

    if HAS_SKLEARN:
        iso = IsolationForest(contamination=0.04, random_state=42)
        labels = iso.fit_predict(pts)
        scores = [-float(s) for s in iso.decision_function(pts)]
    else:
        mean_w = statistics.mean(p[0] for p in pts)
        std_w = max(1.0, statistics.pstdev(p[0] for p in pts))
        labels = [-1 if (p[0] - mean_w) / std_w > 1.75 else 1 for p in pts]
        scores = [round(min(0.99, 0.5 + max(0.0, (p[0] - mean_w) / (4.0 * std_w))), 3) for p in pts]

    anomalies = []
    for i, (r, lbl, sc) in enumerate(zip(records, labels, scores)):
        if lbl == -1 and r["WasteMeals"] > 85:
            cause = "Severe Over-Prep" if r["WasteMeals"] > 120 else "Demand Drop / Event Shift"
            anomalies.append({
                "Date": r["Date"],
                "Day": r["Day"],
                "MenuType": r["MenuType"],
                "WasteMeals": int(r["WasteMeals"]),
                "WasteKg": float(r["WasteKg"]),
                "IForestScore": round(abs(sc), 3),
                "ProbableCause": cause,
            })
    anomalies.sort(key=lambda x: x["WasteMeals"], reverse=True)
    return anomalies


def champion_challenger_evaluate(
    records,
    bundle_path=CHAMPION_BUNDLE_PATH,
    force_reject_for_test=False,
):
    """
    Audit #2:
    - Trains a candidate challenger bundle on `records`.
    - Loads the persisted incumbent champion bundle (if one exists).
    - Evaluates BOTH challenger and incumbent champion on the SAME chronological validation window.
    - Promotes challenger ONLY when candidate_mae <= champion_mae (or no champion exists yet).
    - If rejected, retains and returns the persisted champion bundle so a rejected model is NEVER active.
    """
    bench = run_walk_forward_benchmark(records)
    best_algo = bench["best_algo"]

    X_all = [encode_row(r) for r in records]
    y_all = [float(r["ActualMeals"]) for r in records]
    split_idx = max(60, len(records) - 30)

    # Train holdout point model strictly on [:split_idx] for fair same-window comparison
    _, holdout_point_model = _fit_point_model(best_algo, X_all[:split_idx], y_all[:split_idx], X_all[split_idx:])
    # Train production point model, RF diagnostics, quantile suite & KNN index on full dataset
    _, prod_point_model = _fit_point_model(best_algo, X_all, y_all, X_all[-1:])
    _, rf_model = _fit_point_model("RandomForest", X_all, y_all, X_all[-1:])
    quantile_models = train_quantile_suite(X_all, y_all)
    knn_index = ScaledKNNModel(k=5).fit(X_all, y_all)
    anomalies = _detect_waste_anomalies(records)

    real_count = sum(1 for r in records if r.get("DataSource") == "ACTUAL_KITCHEN_LOG")
    csv_count = sum(1 for r in records if r.get("DataSource") == "CSV_IMPORT")
    sim_count = sum(1 for r in records if r.get("DataSource") == "SIMULATED")

    candidate_version = f"{best_algo}-v{len(records)}.{real_count}"
    candidate_bundle = {
        "version_id": candidate_version,
        "best_algo": best_algo,
        "holdout_point_model": holdout_point_model,
        "point_model": prod_point_model,
        "rf_model": rf_model,
        "quantile_models": quantile_models,
        "knn_index": knn_index,
        "feature_columns": FEATURE_NAMES,
        "train_records": records,
        "anomalies": anomalies,
        "benchmark": bench,
        "provenance": {"SIMULATED": sim_count, "CSV_IMPORT": csv_count, "ACTUAL_KITCHEN_LOG": real_count},
    }

    cand_window_mae = evaluate_model_on_window(candidate_bundle, records, val_size=30)
    candidate_bundle["challenger_mae"] = cand_window_mae

    incumbent = load_champion_bundle(bundle_path)
    if incumbent is not None:
        champ_window_mae = evaluate_model_on_window(incumbent, records, val_size=30)
        promote = (not force_reject_for_test) and (cand_window_mae <= champ_window_mae)
        if promote:
            candidate_bundle["status"] = "CHAMPION_ACTIVE"
            candidate_bundle["promoted"] = True
            candidate_bundle["reason"] = (
                f"Promoted {candidate_version} (Window MAE ±{cand_window_mae} ≤ Incumbent ±{champ_window_mae})"
            )
            save_champion_bundle(candidate_bundle, bundle_path)
            return candidate_bundle, {
                "version_id": candidate_version,
                "algorithm": best_algo,
                "train_rows": len(records),
                "real_rows": real_count,
                "val_mae": cand_window_mae,
                "status": "CHAMPION_ACTIVE",
                "notes": candidate_bundle["reason"],
            }
        else:
            # Retain incumbent champion and return IT as the active model
            incumbent["anomalies"] = anomalies
            incumbent["train_records"] = records
            incumbent["provenance"] = candidate_bundle["provenance"]
            incumbent["status"] = "CHAMPION_ACTIVE"
            incumbent["promoted"] = False
            incumbent["last_gate_decision"] = "CHALLENGER_REJECTED"
            incumbent["reason"] = (
                f"Rejected {candidate_version} (MAE ±{cand_window_mae} > Incumbent {incumbent['version_id']} ±{champ_window_mae}); retained {incumbent['version_id']}"
            )
            return incumbent, {
                "version_id": candidate_version,
                "algorithm": best_algo,
                "train_rows": len(records),
                "real_rows": real_count,
                "val_mae": cand_window_mae,
                "status": "CHALLENGER_REJECTED",
                "notes": incumbent["reason"],
            }

    # Initial bootstrap champion
    candidate_bundle["status"] = "CHAMPION_ACTIVE"
    candidate_bundle["promoted"] = True
    candidate_bundle["reason"] = f"Initial Champion {candidate_version} (Window MAE ±{cand_window_mae} meals)"
    save_champion_bundle(candidate_bundle, bundle_path)
    return candidate_bundle, {
        "version_id": candidate_version,
        "algorithm": best_algo,
        "train_rows": len(records),
        "real_rows": real_count,
        "val_mae": cand_window_mae,
        "status": "CHAMPION_ACTIVE",
        "notes": candidate_bundle["reason"],
    }