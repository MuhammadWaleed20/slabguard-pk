"""Configurable Pakistan electricity slab-cliff tariff calculator."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

from slabguard.config import TARIFF_PATH


@dataclass
class BillBreakdown:
    units: float
    category: str
    slab_label: str
    energy_charges_pkr: float
    fixed_charges_pkr: float
    fca_charges_pkr: float
    electricity_duty_pkr: float
    gst_pkr: float
    tv_fee_pkr: float
    total_bill_pkr: float
    effective_rate_per_unit: float
    protected_lost: bool


class PakistanTariffEngine:
    """Calculates electricity bills honoring the Protected (<=200) vs Non-Protected (>200) cliff."""

    def __init__(self, tariff_path: Path | str = TARIFF_PATH) -> None:
        self.tariff_path = Path(tariff_path)
        self.config: Dict[str, Any] = self._load_config()

    def _load_config(self) -> Dict[str, Any]:
        with open(self.tariff_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def save_config(self, new_config: Dict[str, Any]) -> None:
        self.config = new_config
        with open(self.tariff_path, "w", encoding="utf-8") as f:
            json.dump(new_config, f, indent=2)

    def calculate_bill(self, units: float, include_taxes: bool = True) -> BillBreakdown:
        """Compute exact bill for a given monthly unit total."""
        units = max(0.0, float(units))
        protected_limit = float(self.config["protected_limit_units"])
        is_protected = units <= protected_limit

        slabs: List[Dict[str, Any]] = (
            self.config["protected_slabs"] if is_protected else self.config["non_protected_slabs"]
        )
        category = "Protected" if is_protected else "Non-Protected"

        energy_charges = 0.0
        slab_label = slabs[0]["label"]
        remaining = units

        # Progressive slab billing within the selected category (Protected vs Non-Protected)
        for slab in slabs:
            low = float(slab["min_units"])
            high = float(slab["max_units"])
            rate = float(slab["rate_pkr"])
            slab_width = high - low + 1.0
            if remaining <= 0:
                break
            billed_in_slab = min(remaining, slab_width)
            energy_charges += billed_in_slab * rate
            slab_label = slab["label"]
            remaining -= billed_in_slab

        fixed_cfg = self.config["fixed_charges_pkr"]
        if is_protected:
            fixed_charges = float(fixed_cfg["protected"])
        elif units <= 300:
            fixed_charges = float(fixed_cfg["non_protected_up_to_300"])
        else:
            fixed_charges = float(fixed_cfg["non_protected_over_300"])

        tax_cfg = self.config["taxes_and_surcharges"]
        if include_taxes:
            fca = units * float(tax_cfg["fca_per_unit_pkr"])
            duty = energy_charges * (float(tax_cfg["electricity_duty_pct"]) / 100.0)
            gst = (energy_charges + fixed_charges + fca + duty) * (float(tax_cfg["gst_pct"]) / 100.0)
            tv_fee = float(tax_cfg["tv_fee_pkr"])
        else:
            fca = duty = gst = tv_fee = 0.0

        total = energy_charges + fixed_charges + fca + duty + gst + tv_fee
        eff_rate = (total / units) if units > 0 else 0.0

        return BillBreakdown(
            units=round(units, 2),
            category=category,
            slab_label=slab_label,
            energy_charges_pkr=round(energy_charges, 2),
            fixed_charges_pkr=round(fixed_charges, 2),
            fca_charges_pkr=round(fca, 2),
            electricity_duty_pkr=round(duty, 2),
            gst_pkr=round(gst, 2),
            tv_fee_pkr=round(tv_fee, 2),
            total_bill_pkr=round(total, 2),
            effective_rate_per_unit=round(eff_rate, 2),
            protected_lost=not is_protected,
        )

    def cliff_penalty_analysis(self, predicted_units: float, target_units: float = 198.0) -> Dict[str, Any]:
        """Quantify how many rupees are saved by staying just under the 200-unit cliff."""
        bill_predicted = self.calculate_bill(predicted_units)
        bill_safe = self.calculate_bill(min(predicted_units, target_units))
        savings_this_month = max(0.0, round(bill_predicted.total_bill_pkr - bill_safe.total_bill_pkr, 2))
        return {
            "predicted_bill_pkr": bill_predicted.total_bill_pkr,
            "safe_target_units": round(min(predicted_units, target_units), 1),
            "safe_bill_pkr": bill_safe.total_bill_pkr,
            "immediate_savings_pkr": savings_this_month,
            "protected_loss_months": int(self.config.get("protected_loss_months", 6)),
            "predicted_category": bill_predicted.category,
            "predicted_effective_rate": bill_predicted.effective_rate_per_unit,
            "safe_effective_rate": bill_safe.effective_rate_per_unit,
        }
