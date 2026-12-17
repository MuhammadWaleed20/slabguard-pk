"""Pure ML energy-waste anomaly detector (Isolation Forest with robust MAD fallback)."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, List

import numpy as np
import pandas as pd

from slabguard.config import ANOMALY_MODEL_PATH, ensure_directories

ANOMALY_FEATURES = ["units_kwh", "temp_max_c", "humidity_pct", "units_per_degree"]


class EnergyAnomalyDetector:
    """Detects abnormal electricity-waste days (e.g., AC left on, faulty fridge seal, water pump leak)."""

    def __init__(self, model_path: Path | str = ANOMALY_MODEL_PATH, contamination: float = 0.04) -> None:
        ensure_directories()
        self.model_path = Path(model_path)
        self.contamination = contamination
        self.model: Any = None
        self.engine_name: str = "untrained"
        self.median_: float = 0.0
        self.mad_: float = 1.0

    @staticmethod
    def _prepare(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out["units_per_degree"] = out["units_kwh"] / np.maximum(10.0, out["temp_max_c"])
        return out

    def fit(self, df: pd.DataFrame) -> "EnergyAnomalyDetector":
        prep = self._prepare(df)
        X = prep[ANOMALY_FEATURES].to_numpy(dtype=float)
        try:
            from sklearn.ensemble import IsolationForest

            self.model = IsolationForest(
                n_estimators=150,
                contamination=self.contamination,
                random_state=42,
            )
            self.model.fit(X)
            self.engine_name = "sklearn_isolation_forest"
        except ImportError:
            # Robust median absolute deviation fallback
            ratio = prep["units_per_degree"].to_numpy(dtype=float)
            self.median_ = float(np.median(ratio))
            self.mad_ = float(np.median(np.abs(ratio - self.median_))) or 0.05
            self.engine_name = "robust_mad_fallback"
        return self

    def detect(self, df: pd.DataFrame) -> pd.DataFrame:
        """Annotate dataframe with is_anomaly flag and plain-English reason."""
        if self.engine_name == "untrained":
            self.fit(df)
        prep = self._prepare(df)
        X = prep[ANOMALY_FEATURES].to_numpy(dtype=float)

        if self.engine_name == "sklearn_isolation_forest" and self.model is not None:
            preds = self.model.predict(X)
            # Flag only high-consumption spikes (not low-usage vacation days)
            median_u = float(prep["units_kwh"].median())
            flags = (preds == -1) & (prep["units_kwh"] > median_u * 1.25)
        else:
            z = 0.6745 * (prep["units_per_degree"] - self.median_) / self.mad_
            flags = z > 2.6

        prep["is_anomaly"] = flags.astype(bool)
        reasons: List[str] = []
        for is_anom, u, t in zip(prep["is_anomaly"], prep["units_kwh"], prep["temp_max_c"]):
            if is_anom:
                reasons.append(f"Unusually high draw ({u:.1f} kWh at {t:.0f}°C)—check AC, motor, or heavy loads")
            else:
                reasons.append("Normal")
        prep["anomaly_reason"] = reasons
        return prep

    def save(self) -> Path:
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.model_path, "wb") as f:
            pickle.dump(
                {
                    "model": self.model,
                    "engine_name": self.engine_name,
                    "median_": self.median_,
                    "mad_": self.mad_,
                },
                f,
            )
        return self.model_path

    def load(self) -> "EnergyAnomalyDetector":
        with open(self.model_path, "rb") as f:
            payload = pickle.load(f)
        self.model = payload["model"]
        self.engine_name = payload["engine_name"]
        self.median_ = payload["median_"]
        self.mad_ = payload["mad_"]
        return self
