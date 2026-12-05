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
INDIVIDUAL_ALGOS = ["GradientBoosting", "RandomForest", "WeightedKNN"]
ENSEMBLE_ALGO = "WeightedEnsemble"
ENSEMBLE_DISPLAY_LABEL = "Ensemble Learning – Gradient Boosting + Random Forest + Weighted KNN"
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


def compute_regression_metrics(y_true, y_pred):
    """Computes MAE, RMSE, and R^2 on chronological validation targets."""
    n = len(y_true)
    if n == 0 or len(y_pred) != n:
        return {"mae": 0.0, "rmse": 0.0, "r2": 0.0}

    yt = [float(v) for v in y_true]
    yp = [float(v) for v in y_pred]

    mae = statistics.mean(abs(a - b) for a, b in zip(yt, yp))
    mse = statistics.mean((a - b) ** 2 for a, b in zip(yt, yp))
    rmse = math.sqrt(max(0.0, mse))

    y_mean = statistics.mean(yt)
    ss_tot = sum((a - y_mean) ** 2 for a in yt)
    ss_res = sum((a - b) ** 2 for a, b in zip(yt, yp))
    if ss_tot <= 1e-12:
        r2 = 1.0 if ss_res <= 1e-12 else 0.0
    else:
        r2 = 1.0 - (ss_res / ss_tot)

    return {
        "mae": round(mae, 2),
        "rmse": round(rmse, 2),
        "r2": round(r2, 4),
    }


def compute_validation_weights(algo_maes, active_algos=None):
    """
    Calculates non-negative weights (W1, W2, W3) summing to 1.0 strictly from
    prior chronological validation MAE values using inverse-error weighting:
      w_i proportional to 1 / (mae_i + eps).
    Excludes final holdout/test data to prevent leakage.
    """
    algos = list(active_algos) if active_algos else list(INDIVIDUAL_ALGOS)
    valid = []
    for a in algos:
        err = algo_maes.get(a)
        if err is not None and math.isfinite(float(err)) and float(err) >= 0.0:
            valid.append((a, float(err)))

    if not valid:
        eq = round(1.0 / len(INDIVIDUAL_ALGOS), 4)
        weights = {a: eq for a in INDIVIDUAL_ALGOS}
        weights[INDIVIDUAL_ALGOS[0]] = round(1.0 - sum(weights[k] for k in INDIVIDUAL_ALGOS[1:]), 4)
        return weights

    eps = 1e-3
    inv_scores = {a: 1.0 / (err + eps) for a, err in valid}
    total_inv = sum(inv_scores.values())

    weights = {a: 0.0 for a in INDIVIDUAL_ALGOS}
    if total_inv <= 0.0:
        eq = 1.0 / len(valid)
        for a, _ in valid:
            weights[a] = round(eq, 4)
    else:
        for a, _ in valid:
            weights[a] = round(inv_scores[a] / total_inv, 4)

    active_keys = [a for a, _ in valid]
    top_key = max(active_keys, key=lambda k: weights[k])
    residual = round(1.0 - sum(weights.values()), 4)
    weights[top_key] = round(max(0.0, weights[top_key] + residual), 4)
    return weights


class _FallbackSklearnQuantileRegressor:
    """
    Pure-Python fallback ONLY used if sklearn's C-extension DLLs are blocked.
    Implements subgradient boosting for pinball (quantile) loss.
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
    """Wraps sklearn KNeighborsRegressor with StandardScaler and exposes .kneighbors(X_raw)."""

    def __init__(self, k=9):
        self.k = k
        self.scaler = StandardScaler() if HAS_SKLEARN else None
        self.knn = None
        self._fallback = None

    def fit(self, X, y):
        if HAS_SKLEARN:
            Xs = self.scaler.fit_transform(X)
            self.knn = KNeighborsRegressor(n_neighbors=max(1, min(self.k, len(X))), weights="distance")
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


class WeightedEnsembleModel:
    """
    Combines Gradient Boosting, Random Forest, and Weighted KNN via non-negative
    validation-derived weights summing to 1.0, with safe fallback if an estimator fails.
    """

    def __init__(self, weights=None, knn_k=9):
        self.raw_weights = dict(weights) if weights else {
            "GradientBoosting": round(1.0 / 3.0, 4),
            "RandomForest": round(1.0 / 3.0, 4),
            "WeightedKNN": round(1.0 / 3.0, 4),
        }
        self.knn_k = knn_k
        self.models = {}
        self.active_weights = {}
        self._mean_fallback = 0.0

    def fit(self, X, y):
        self._mean_fallback = max(0.0, float(statistics.mean(y)) if y else 0.0)
        fitted = {}
        for algo in INDIVIDUAL_ALGOS:
            try:
                _, mdl = _fit_single_model(algo, X, y, X[:1])
                fitted[algo] = mdl
            except Exception:
                continue

        self.models = fitted
        if not fitted:
            self.active_weights = {}
            return self

        usable = {k: max(0.0, float(self.raw_weights.get(k, 0.0))) for k in fitted}
        total = sum(usable.values())
        if total <= 0.0:
            eq = 1.0 / len(fitted)
            self.active_weights = {k: eq for k in fitted}
        else:
            self.active_weights = {k: v / total for k, v in usable.items()}
        return self

    def predict(self, X):
        if not X:
            return []
        if not self.models or not self.active_weights:
            return [self._mean_fallback] * len(X)

        comp = {}
        for algo in self.active_weights:
            mdl = self.models.get(algo)
            if mdl is None:
                comp[algo] = [self._mean_fallback] * len(X)
                continue
            try:
                comp[algo] = [max(0.0, float(v)) for v in mdl.predict(X)]
            except Exception:
                comp[algo] = [self._mean_fallback] * len(X)

        return [
            max(0.0, float(sum(w * comp[algo][i] for algo, w in self.active_weights.items())))
            for i in range(len(X))
        ]


def _fit_single_model(algo_name, X_tr, y_tr, X_va):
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
            return [max(0.0, float(v)) for v in mdl.predict(X_va)], mdl
        if algo_name == "RandomForest":
            mdl = RandomForestRegressor(n_estimators=160, max_depth=10, random_state=42)
            mdl.fit(X_tr, y_tr)
            return [max(0.0, float(v)) for v in mdl.predict(X_va)], mdl
        mdl = ScaledKNNModel(k=9).fit(X_tr, y_tr)
        return mdl.predict(X_va), mdl

    if algo_name == "GradientBoosting":
        mdl = _FallbackSklearnQuantileRegressor(
            n_estimators=45, learning_rate=0.1, max_depth=3, alpha=0.5, random_state=42
        ).fit(X_tr, y_tr)
        return mdl.predict(X_va), mdl
    if algo_name == "RandomForest":
        mdl = _FallbackSklearnQuantileRegressor(
            n_estimators=35, learning_rate=0.12, max_depth=4, alpha=0.5, random_state=99
        ).fit(X_tr, y_tr)
        return mdl.predict(X_va), mdl
    mdl = ScaledKNNModel(k=9).fit(X_tr, y_tr)
    return mdl.predict(X_va), mdl


def _fit_point_model(algo_name, X_tr, y_tr, X_va, weights=None):
    if algo_name == ENSEMBLE_ALGO:
        mdl = WeightedEnsembleModel(weights=weights, knn_k=9).fit(X_tr, y_tr)
        return mdl.predict(X_va), mdl
    return _fit_single_model(algo_name, X_tr, y_tr, X_va)


def train_quantile_suite(X, y):
    """Trains 5 separate GradientBoostingRegressor models for Q10, Q25, Q50, Q75, Q90."""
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
    """Evaluates out-of-sample 80% interval coverage, pinball loss, and monotonicity."""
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


def _select_champion_algo(metrics_by_model):
    """
    Promotes WeightedEnsemble only when it outperforms every individual model on
    chronological validation MAE (with RMSE and R^2 tie-breakers). Otherwise retains
    the best individual model.
    """
    best_individual = min(
        INDIVIDUAL_ALGOS,
        key=lambda m: (
            metrics_by_model[m]["mae"],
            metrics_by_model[m]["rmse"],
            -metrics_by_model[m]["r2"],
        ),
    )
    ens_m = metrics_by_model.get(ENSEMBLE_ALGO)
    ind_m = metrics_by_model[best_individual]

    if ens_m is not None:
        if (ens_m["mae"], ens_m["rmse"], -ens_m["r2"]) < (ind_m["mae"], ind_m["rmse"], -ind_m["r2"]):
            return ENSEMBLE_ALGO, True, best_individual

    return best_individual, False, best_individual


def run_walk_forward_benchmark(records, n_folds=4, val_size=30):
    """
    Evaluates GradientBoosting, RandomForest, WeightedKNN, and WeightedEnsemble on
    identical chronological splits without test leakage during weight estimation.
    """
    all_models = INDIVIDUAL_ALGOS + [ENSEMBLE_ALGO]
    X_all = [encode_row(r) for r in records]
    y_all = [float(r["ActualMeals"]) for r in records]
    total = len(records)
    folds_run = 0

    fold_mae_accum = {m: [] for m in INDIVIDUAL_ALGOS}
    for fold in range(1, n_folds + 1):
        val_end = total - fold * val_size
        val_start = val_end - val_size
        if val_start < 60 or val_end <= val_start:
            break
        folds_run += 1
        X_tr, y_tr = X_all[:val_start], y_all[:val_start]
        X_va, y_va = X_all[val_start:val_end], y_all[val_start:val_end]

        for m in INDIVIDUAL_ALGOS:
            preds, _ = _fit_single_model(m, X_tr, y_tr, X_va)
            fold_mae_accum[m].append(statistics.mean(abs(y - p) for y, p in zip(y_va, preds)))

    prior_maes = {
        m: (statistics.mean(errs) if errs else 25.0)
        for m, errs in fold_mae_accum.items()
    }
    ensemble_weights = compute_validation_weights(prior_maes, active_algos=INDIVIDUAL_ALGOS)

    split_idx = max(60, total - val_size)
    X_tr_last, y_tr_last = X_all[:split_idx], y_all[:split_idx]
    X_va_last, y_va_last = X_all[split_idx:], y_all[split_idx:]
    if folds_run == 0 and len(X_tr_last) >= 20:
        folds_run = 1

    naive_val = statistics.mean(y_tr_last[-7:]) if y_tr_last else 0.0
    base_preds = [naive_val] * len(y_va_last)

    holdout_preds_map = {}
    metrics_by_model = {}
    for m in all_models:
        preds, _ = _fit_point_model(m, X_tr_last, y_tr_last, X_va_last, weights=ensemble_weights)
        holdout_preds_map[m] = preds
        metrics_by_model[m] = compute_regression_metrics(y_va_last, preds)

    metrics_by_model["Baseline7D"] = compute_regression_metrics(y_va_last, base_preds)
    mae_scores = {k: v["mae"] for k, v in metrics_by_model.items()}
    best_algo, ensemble_won, best_individual = _select_champion_algo(metrics_by_model)

    val_q_models = train_quantile_suite(X_tr_last, y_tr_last)
    calibration = evaluate_quantile_calibration(val_q_models, X_va_last, y_va_last)

    gb_p = holdout_preds_map["GradientBoosting"]
    rf_p = holdout_preds_map["RandomForest"]
    knn_p = holdout_preds_map["WeightedKNN"]
    ens_p = holdout_preds_map[ENSEMBLE_ALGO]
    champ_p = holdout_preds_map[best_algo]

    val_rows = []
    for offset, row in enumerate(records[split_idx:]):
        val_rows.append({
            "Date": row["Date"],
            "Day": row["Day"],
            "MenuType": row["MenuType"],
            "ActualMeals": int(row["ActualMeals"]),
            "WasteMeals": int(row["WasteMeals"]),
            "WinnerAlgo": best_algo,
            "WinnerPred": int(round(champ_p[offset])),
            "EnsemblePred": int(round(ens_p[offset])),
            "GBPred": int(round(gb_p[offset])),
            "RFPred": int(round(rf_p[offset])),
            "KNNPred": int(round(knn_p[offset])),
        })

    return {
        "best_algo": best_algo,
        "best_individual_algo": best_individual,
        "ensemble_won": ensemble_won,
        "ensemble_weights": ensemble_weights,
        "best_mae": metrics_by_model[best_algo]["mae"],
        "mae_scores": mae_scores,
        "metrics_by_model": metrics_by_model,
        "n_folds": folds_run,
        "val_rows": val_rows,
        "calibration": calibration,
    }


def evaluate_model_on_window(bundle, records, val_size=30):
    split_idx = max(60, len(records) - val_size)
    val_slice = records[split_idx:]
    X_va = [encode_row(r) for r in val_slice]
    y_va = [float(r["ActualMeals"]) for r in val_slice]

    eval_mdl = bundle.get("holdout_point_model") or bundle["point_model"]
    preds = [max(0.0, float(v)) for v in eval_mdl.predict(X_va)]
    return round(statistics.mean(abs(y - p) for y, p in zip(y_va, preds)), 2)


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


def _count_provenance(records):
    return {
        "SIMULATED": sum(1 for r in records if r.get("DataSource") == "SIMULATED"),
        "CSV_IMPORT": sum(1 for r in records if r.get("DataSource") == "CSV_IMPORT"),
        "ACTUAL_KITCHEN_LOG": sum(1 for r in records if r.get("DataSource") == "ACTUAL_KITCHEN_LOG"),
    }


def champion_challenger_evaluate(
    records,
    bundle_path=CHAMPION_BUNDLE_PATH,
    force_reject_for_test=False,
):
    bench = run_walk_forward_benchmark(records)
    best_algo = bench["best_algo"]
    weights = bench["ensemble_weights"]

    X_all = [encode_row(r) for r in records]
    y_all = [float(r["ActualMeals"]) for r in records]
    split_idx = max(60, len(records) - 30)

    _, holdout_point_model = _fit_point_model(
        best_algo, X_all[:split_idx], y_all[:split_idx], X_all[split_idx:], weights=weights
    )
    _, prod_point_model = _fit_point_model(
        best_algo, X_all, y_all, X_all[-1:], weights=weights
    )
    _, ensemble_model = _fit_point_model(
        ENSEMBLE_ALGO, X_all, y_all, X_all[-1:], weights=weights
    )
    _, gb_model = _fit_single_model("GradientBoosting", X_all, y_all, X_all[-1:])
    _, rf_model = _fit_single_model("RandomForest", X_all, y_all, X_all[-1:])
    knn_model = ScaledKNNModel(k=9).fit(X_all, y_all)
    quantile_models = train_quantile_suite(X_all, y_all)
    knn_index = ScaledKNNModel(k=5).fit(X_all, y_all)
    anomalies = _detect_waste_anomalies(records)

    prov_counts = _count_provenance(records)
    real_count = prov_counts["ACTUAL_KITCHEN_LOG"]

    candidate_version = f"{best_algo}-v{len(records)}.{real_count}"
    candidate_bundle = {
        "version_id": candidate_version,
        "best_algo": best_algo,
        "best_individual_algo": bench["best_individual_algo"],
        "ensemble_won": bench["ensemble_won"],
        "ensemble_weights": weights,
        "holdout_point_model": holdout_point_model,
        "point_model": prod_point_model,
        "ensemble_model": ensemble_model,
        "gb_model": gb_model,
        "rf_model": rf_model,
        "knn_model": knn_model,
        "quantile_models": quantile_models,
        "knn_index": knn_index,
        "feature_columns": FEATURE_NAMES,
        "train_records": records,
        "anomalies": anomalies,
        "benchmark": bench,
        "provenance": prov_counts,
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
            # Keep incumbent's fitted knn_index, point_model, and train_records consistent
            incumbent["anomalies"] = anomalies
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
