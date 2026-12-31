"""Validate, quarantine anomalies, impute missing costs, and persist clean Parquet marts."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml


@dataclass
class QAReport:
    receipt_duplicates_removed: int
    transfer_duplicates_removed: int
    missing_costs_imputed: int
    negative_stock_rows_quarantined: int
    zero_or_negative_rrp_flagged: int

    def to_dict(self) -> dict[str, int]:
        return {
            "receipt_duplicates_removed": self.receipt_duplicates_removed,
            "transfer_duplicates_removed": self.transfer_duplicates_removed,
            "missing_costs_imputed": self.missing_costs_imputed,
            "negative_stock_rows_quarantined": self.negative_stock_rows_quarantined,
            "zero_or_negative_rrp_flagged": self.zero_or_negative_rrp_flagged,
        }


def load_config(config_path: Path) -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def clean_and_validate(
    raw_dir: Path,
    processed_dir: Path,
    config_path: Path = Path("config/config.yaml"),
) -> tuple[dict[str, pd.DataFrame], QAReport]:
    cfg = load_config(config_path)
    processed_dir.mkdir(parents=True, exist_ok=True)

    products = pd.read_parquet(raw_dir / "products.parquet")
    locations = pd.read_parquet(raw_dir / "locations.parquet")
    receipts = pd.read_parquet(raw_dir / "receipts.parquet")
    transfers = pd.read_parquet(raw_dir / "transfers.parquet")
    daily_sales = pd.read_parquet(raw_dir / "daily_sales.parquet")
    snapshots = pd.read_parquet(raw_dir / "stock_snapshots.parquet")

    # 1. Deduplicate receipts & transfers
    rec_before = len(receipts)
    receipts_clean = receipts.drop_duplicates(subset=["receipt_id"]).copy()
    rec_dups = rec_before - len(receipts_clean)

    trn_before = len(transfers)
    transfers_clean = transfers.drop_duplicates(subset=["transfer_id"]).copy()
    trn_dups = trn_before - len(transfers_clean)

    # 2. Impute missing unit_cost_aed via brand-category median, then category median
    missing_cost_mask = products["unit_cost_aed"].isna() | (products["unit_cost_aed"] <= 0)
    missing_cost_count = int(missing_cost_mask.sum())

    brand_cat_median = products.groupby(["brand_id", "category"])["unit_cost_aed"].transform("median")
    cat_median = products.groupby("category")["unit_cost_aed"].transform("median")
    fallback_cost = products["rrp_aed"] / 3.4

    products_clean = products.copy()
    products_clean["cost_was_imputed"] = missing_cost_mask
    products_clean["unit_cost_aed"] = (
        products_clean["unit_cost_aed"]
        .fillna(brand_cat_median)
        .fillna(cat_median)
        .fillna(fallback_cost)
        .round(2)
    )

    # 3. Flag invalid prices
    bad_price_count = int((products_clean["rrp_aed"] <= 0).sum())

    # 4. Quarantine negative on-hand stock rows into separate exception mart
    neg_mask = snapshots["on_hand_qty"] < 0
    neg_stock_quarantine = snapshots.loc[neg_mask].copy()
    neg_stock_quarantine["exception_reason"] = "NEGATIVE_ON_HAND_QTY"

    snapshots_clean = snapshots.loc[~neg_mask].copy()
    snapshots_clean["damaged_qty"] = np.clip(
        snapshots_clean["damaged_qty"], 0, snapshots_clean["on_hand_qty"]
    )

    # 5. Aging band tags (aligned to config rules)
    fresh_max = int(cfg["rules"]["aging_bands"]["fresh_max_days"])
    mid_max = int(cfg["rules"]["aging_bands"]["mid_max_days"])
    snapshots_clean["aging_band"] = pd.cut(
        snapshots_clean["days_since_last_receipt"],
        bins=[-1, fresh_max, mid_max, 10_000],
        labels=["0-90 Days", "91-180 Days", ">180 Days"],
    ).astype(str)

    # 6. Enrich daily_sales with net revenue & gross margin estimate
    cost_map = products_clean.set_index("sku_id")["unit_cost_aed"]
    daily_sales_clean = daily_sales.copy()
    daily_sales_clean["unit_cost_aed"] = daily_sales_clean["sku_id"].map(cost_map)
    daily_sales_clean["revenue_aed"] = (
        daily_sales_clean["qty_sold"] * daily_sales_clean["selling_price_aed"]
    ).round(2)
    daily_sales_clean["cogs_aed"] = (
        daily_sales_clean["qty_sold"] * daily_sales_clean["unit_cost_aed"]
    ).round(2)
    daily_sales_clean["gross_margin_aed"] = (
        daily_sales_clean["revenue_aed"] - daily_sales_clean["cogs_aed"]
    ).round(2)

    cleaned = {
        "products_clean": products_clean,
        "locations_clean": locations,
        "receipts_clean": receipts_clean,
        "transfers_clean": transfers_clean,
        "daily_sales_clean": daily_sales_clean,
        "snapshots_clean": snapshots_clean,
        "exceptions_negative_stock": neg_stock_quarantine,
    }
    for name, df in cleaned.items():
        df.to_parquet(processed_dir / f"{name}.parquet", index=False)

    report = QAReport(
        receipt_duplicates_removed=rec_dups,
        transfer_duplicates_removed=trn_dups,
        missing_costs_imputed=missing_cost_count,
        negative_stock_rows_quarantined=int(len(neg_stock_quarantine)),
        zero_or_negative_rrp_flagged=bad_price_count,
    )
    return cleaned, report


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean and validate raw fashion retail Parquet tables.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--config", type=Path, default=Path("config/config.yaml"))
    args = parser.parse_args()

    _, report = clean_and_validate(args.raw_dir, args.processed_dir, args.config)
    print("QA Summary:", report.to_dict())


if __name__ == "__main__":
    main()
