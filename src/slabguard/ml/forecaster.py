"""Pure ML daily electricity forecaster (LightGBM / scikit-learn Quantile Regression)."""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from slabguard.config import MODEL_BUNDLE_PATH, ensure_directories
from slabguard.features import FEATURE_COLUMNS, engineer_features


class _NumpyRidgeQuantileFallback:
    """Zero-dependency Ridge + residual quantile model used only if lightgbm/sklearn are absent."""

    def __init__(self, alpha: float = 1.0, quantile_offset: float = 0.0) -> None:
        self.alpha = alpha
        self.quantile_offset = quantile_offset
        self.mean_: Optional[np.ndarray] = None
        self.std_: Optional[np.ndarray] = None
        self.coef_: Optional[np.ndarray] = None
        self.intercept_: float = 0.0
        self.residual_shift_: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_NumpyRidgeQuantileFallback":
        self.mean_ = X.mean(axis=0)
        self.std_ = np.where(X.std(axis=0) > 1e-8, X.std(axis=0), 1.0)
        Xs = (X - self.mean_) / self.std_
        n_features = Xs.shape[1]
        A = Xs.T @ Xs + self.alpha * np.eye(n_features)
        b = Xs.T @ (y - y.mean())
        self.coef_ = np.linalg.solve(A, b)
        self.intercept_ = float(y.mean())
        preds = self.intercept_ + Xs @ self.coef_
        residuals = y - preds
        if self.quantile_offset != 0.0:
            self.residual_shift_ = float(np.quantile(residuals, self.quantile_offset))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        Xs = (X - self.mean_) / self.std_
        return self.intercept_ + Xs @ self.coef_ + self.residual_shift_


def _build_regressor(quantile: Optional[float] = None) -> tuple[Any, str]:
    """Select LightGBM -> scikit-learn GBDT -> NumPy Ridge fallback."""
    try:
        import lightgbm as lgb

        if quantile is None:
            model = lgb.LGBMRegressor(
                n_estimators=260,
                learning_rate=0.05,
                num_leaves=31,
                subsample=0.85,
                colsample_bytree=0.85,
                random_state=42,
                verbose=-1,
            )
        else:
            model = lgb.LGBMRegressor(
                objective="quantile",
                alpha=quantile,
                n_estimators=220,
                learning_rate=0.05,
                num_leaves=23,
                random_state=42,
                verbose=-1,
            )
        return model, "lightgbm"
    except ImportError:
        pass

    try:
        from sklearn.ensemble import GradientBoostingRegressor

        if quantile is None:
            model = GradientBoostingRegressor(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=4,
                random_state=42,
            )
        else:
            model = GradientBoostingRegressor(
                loss="quantile",
                alpha=quantile,
                n_estimators=180,
                learning_rate=0.05,
                max_depth=3,
                random_state=42,
            )
        return model, "sklearn_gbdt"
    except ImportError:
        pass

    q_shift = 0.0 if quantile is None else quantile
    return _NumpyRidgeQuantileFallback(alpha=2.0, quantile_offset=q_shift), "numpy_ridge_fallback"


@dataclass
class TrainingMetrics:
    engine: str
    train_rows: int
    test_rows: int
    mae_kwh: float
    rmse_kwh: float
    r2_score: float
    mape_pct: float
    top_features: List[Dict[str, float]]


class ElectricityForecaster:
    """Pure ML multi-quantile daily unit forecaster with recursive weather-aware rollout."""

    def __init__(self, bundle_path: Path | str = MODEL_BUNDLE_PATH) -> None:
        ensure_directories()
        self.bundle_path = Path(bundle_path)
        self.model_p50: Any = None
        self.model_p10: Any = None
        self.model_p90: Any = None
        self.engine_name: str = "untrained"
        self.metrics: Optional[Dict[str, Any]] = None

    def fit(self, daily_df: pd.DataFrame, test_ratio: float = 0.2) -> TrainingMetrics:
        """Train P10/P50/P90 models using a strict chronological split (zero future leakage)."""
        feat_df = engineer_features(daily_df).dropna(subset=FEATURE_COLUMNS + ["units_kwh"]).reset_index(drop=True)
        if len(feat_df) < 30:
            raise ValueError(f"Need at least 30 days of cleaned data to train (got {len(feat_df)}).")

        split_idx = max(20, int(len(feat_df) * (1.0 - test_ratio)))
        train_df = feat_df.iloc[:split_idx]
        test_df = feat_df.iloc[split_idx:]

        X_train = train_df[FEATURE_COLUMNS].to_numpy(dtype=float)
        y_train = train_df["units_kwh"].to_numpy(dtype=float)
        X_test = test_df[FEATURE_COLUMNS].to_numpy(dtype=float)
        y_test = test_df["units_kwh"].to_numpy(dtype=float)

        self.model_p50, self.engine_name = _build_regressor(quantile=None)
        self.model_p10, _ = _build_regressor(quantile=0.10)
        self.model_p90, _ = _build_regressor(quantile=0.90)

        self.model_p50.fit(X_train, y_train)
        self.model_p10.fit(X_train, y_train)
        self.model_p90.fit(X_train, y_train)

        preds = np.maximum(0.5, self.model_p50.predict(X_test))
        mae = float(np.mean(np.abs(y_test - preds)))
        rmse = float(np.sqrt(np.mean((y_test - preds) ** 2)))
        ss_res = float(np.sum((y_test - preds) ** 2))
        ss_tot = float(np.sum((y_test - np.mean(y_test)) ** 2))
        r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-8 else 0.0
        mape = float(np.mean(np.abs((y_test - preds) / np.maximum(0.5, y_test))) * 100.0)

        # Retrain final models on 100% of available history for production forecasting
        X_all = feat_df[FEATURE_COLUMNS].to_numpy(dtype=float)
        y_all = feat_df["units_kwh"].to_numpy(dtype=float)
        self.model_p50.fit(X_all, y_all)
        self.model_p10.fit(X_all, y_all)
        self.model_p90.fit(X_all, y_all)

        top_features = self._extract_feature_importance()
        metrics_obj = TrainingMetrics(
            engine=self.engine_name,
            train_rows=len(train_df),
            test_rows=len(test_df),
            mae_kwh=round(mae, 3),
            rmse_kwh=round(rmse, 3),
            r2_score=round(r2, 3),
            mape_pct=round(mape, 2),
            top_features=top_features,
        )
        self.metrics = metrics_obj.__dict__
        return metrics_obj

    def _extract_feature_importance(self) -> List[Dict[str, float]]:
        if hasattr(self.model_p50, "feature_importances_"):
            raw = np.asarray(self.model_p50.feature_importances_, dtype=float)
        elif hasattr(self.model_p50, "coef_"):
            raw = np.abs(np.asarray(self.model_p50.coef_, dtype=float))
        else:
            return []
        total = float(raw.sum()) or 1.0
        pairs = sorted(zip(FEATURE_COLUMNS, raw / total), key=lambda kv: kv[1], reverse=True)
        return [{"feature": name, "importance": round(float(val), 4)} for name, val in pairs[:8]]

    def forecast_days(self, history_df: pd.DataFrame, future_weather_df: pd.DataFrame) -> pd.DataFrame:
        """Recursively predict daily kWh (P10, P50, P90) for every upcoming day using weather forecast."""
        if self.model_p50 is None:
            raise RuntimeError("Forecaster is not trained. Call fit() or load() first.")

        hist = history_df.sort_values("usage_date").tail(14).copy()
        recent_units = list(hist["units_kwh"].astype(float).values)
        if not recent_units:
            recent_units = [6.0] * 7

        results = []
        for rec in future_weather_df.to_dict(orient="records"):
            row_df = pd.DataFrame([rec])
            row_feat = engineer_features(row_df)

            # Inject recursive lag features from actual + predicted history
            row_feat["lag_1_units"] = recent_units[-1]
            row_feat["lag_2_units"] = recent_units[-2] if len(recent_units) >= 2 else recent_units[-1]
            row_feat["lag_7_units"] = recent_units[-7] if len(recent_units) >= 7 else float(np.mean(recent_units))
            row_feat["rolling_3d_mean"] = float(np.mean(recent_units[-3:]))
            row_feat["rolling_7d_mean"] = float(np.mean(recent_units[-7:]))
            row_feat["rolling_7d_std"] = float(np.std(recent_units[-7:])) if len(recent_units) >= 2 else 0.5

            X_row = row_feat[FEATURE_COLUMNS].to_numpy(dtype=float)
            p50 = float(max(1.0, self.model_p50.predict(X_row)[0]))
            p10 = float(max(0.8, min(p50, self.model_p10.predict(X_row)[0])))
            p90 = float(max(p50, self.model_p90.predict(X_row)[0]))

            recent_units.append(p50)
            results.append(
                {
                    "usage_date": pd.Timestamp(rec["usage_date"]).strftime("%Y-%m-%d"),
                    "temp_max_c": float(rec["temp_max_c"]),
                    "temp_min_c": float(rec["temp_min_c"]),
                    "humidity_pct": float(rec["humidity_pct"]),
                    "weather_type": str(rec.get("weather_type", "Clear")),
                    "pred_p10_kwh": round(p10, 2),
                    "pred_p50_kwh": round(p50, 2),
                    "pred_p90_kwh": round(p90, 2),
                }
            )
        return pd.DataFrame(results)

    def save(self) -> Path:
        self.bundle_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_p50": self.model_p50,
            "model_p10": self.model_p10,
            "model_p90": self.model_p90,
            "engine_name": self.engine_name,
            "metrics": self.metrics,
        }
        with open(self.bundle_path, "wb") as f:
            pickle.dump(payload, f)
        return self.bundle_path

    def load(self) -> "ElectricityForecaster":
        with open(self.bundle_path, "rb") as f:
            payload = pickle.load(f)
        self.model_p50 = payload["model_p50"]
        self.model_p10 = payload["model_p10"]
        self.model_p90 = payload["model_p90"]
        self.engine_name = payload["engine_name"]
        self.metrics = payload.get("metrics")
        return self
