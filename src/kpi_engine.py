"""Compute retail stock-health KPIs, broken size-curve flags, and aging marts."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml


def load_config(config_path: Path) -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _compute_broken_size_curves(
    latest_snap: pd.DataFrame,
    products: pd.DataFrame,
) -> pd.DataFrame:
    merged = latest_snap.merge(
        products[["sku_id", "style_id", "color", "is_core_size"]],
        on="sku_id",
        how="left",
    )
    store_only = merged[merged["location_id"].str.startswith("STR_")].copy()
    if store_only.empty:
        return pd.DataFrame(columns=["location_id", "style_id", "color", "is_broken_size_curve"])

    grp = (
        store_only.groupby(["location_id", "style_id", "color"], as_index=False)
        .agg(
            total_oh=("on_hand_qty", "sum"),
            core_skus_total=("is_core_size", "sum"),
            core_skus_in_stock=("on_hand_qty", lambda s: int((s > 0).sum())),
        )
    )
    # Flag broken curve when style-color has on-hand units, yet core sizes are missing
    core_stock = (
        store_only[store_only["is_core_size"]]
        .groupby(["location_id", "style_id", "color"], as_index=False)["on_hand_qty"]
        .sum()
        .rename(columns={"on_hand_qty": "core_oh"})
    )
    grp = grp.merge(core_stock, on=["location_id", "style_id", "color"], how="left")
    grp["core_oh"] = grp["core_oh"].fillna(0)
    grp["is_broken_size_curve"] = (grp["total_oh"] > 0) & (grp["core_oh"] <= 0)
    return grp[["location_id", "style_id", "color", "is_broken_size_curve"]]


def build_kpi_marts(
    processed_dir: Path,
    config_path: Path = Path("config/config.yaml"),
) -> dict[str, pd.DataFrame]:
    cfg = load_config(config_path)
    rules = cfg["rules"]
    inactive_days = int(rules["inactive_days_threshold"])

    products = pd.read_parquet(processed_dir / "products_clean.parquet")
    locations = pd.read_parquet(processed_dir / "locations_clean.parquet")
    sales = pd.read_parquet(processed_dir / "daily_sales_clean.parquet")
    snapshots = pd.read_parquet(processed_dir / "snapshots_clean.parquet")

    latest_date = snapshots["month_end_date"].max()
    latest_snap = snapshots[snapshots["month_end_date"] == latest_date].copy()

    # Sales aggregation per location-sku
    sales_agg = (
        sales.groupby(["store_id", "sku_id"], as_index=False)
        .agg(
            units_sold=("qty_sold", "sum"),
            revenue_aed=("revenue_aed", "sum"),
            cogs_aed=("cogs_aed", "sum"),
            gross_margin_aed=("gross_margin_aed", "sum"),
            full_price_units=("qty_sold", lambda s: float(s[sales.loc[s.index, "is_full_price"]].sum())),
        )
    )
    sales_agg = sales_agg.rename(columns={"store_id": "location_id"})

    # Average inventory across snapshot months for GMROI
    avg_inv = (
        snapshots.groupby(["location_id", "sku_id"], as_index=False)["on_hand_qty"]
        .mean()
        .rename(columns={"on_hand_qty": "avg_on_hand_qty"})
    )

    sku_loc = latest_snap.merge(products, on="sku_id", how="left")
    sku_loc = sku_loc.merge(locations, on="location_id", how="left")
    sku_loc = sku_loc.merge(sales_agg, on=["location_id", "sku_id"], how="left")
    sku_loc = sku_loc.merge(avg_inv, on=["location_id", "sku_id"], how="left")

    for col in ["units_sold", "revenue_aed", "cogs_aed", "gross_margin_aed", "full_price_units"]:
        sku_loc[col] = sku_loc[col].fillna(0.0)
    sku_loc["avg_on_hand_qty"] = sku_loc["avg_on_hand_qty"].fillna(sku_loc["on_hand_qty"])

    # Financial stock values
    sku_loc["stock_cost_aed"] = (sku_loc["on_hand_qty"] * sku_loc["unit_cost_aed"]).round(2)
    sku_loc["stock_retail_aed"] = (sku_loc["on_hand_qty"] * sku_loc["rrp_aed"]).round(2)
    sku_loc["damaged_cost_aed"] = (sku_loc["damaged_qty"] * sku_loc["unit_cost_aed"]).round(2)
    sku_loc["avg_inv_cost_aed"] = (sku_loc["avg_on_hand_qty"] * sku_loc["unit_cost_aed"]).round(2)

    # Core velocity metrics
    weekly_sales_est = np.maximum(sku_loc["units_sold"] / 26.0, 0.05)
    sku_loc["weeks_of_supply"] = np.where(
        sku_loc["units_sold"] > 0,
        (sku_loc["on_hand_qty"] / weekly_sales_est).clip(0, 120),
        99.0,
    ).round(2)

    denom_str = sku_loc["units_sold"] + sku_loc["on_hand_qty"]
    sku_loc["sell_through_pct"] = np.where(denom_str > 0, (sku_loc["units_sold"] / denom_str) * 100.0, 0.0).round(2)

    sku_loc["is_inactive"] = sku_loc["days_since_last_sale"] >= inactive_days
    sku_loc["inactive_cost_aed"] = np.where(sku_loc["is_inactive"], sku_loc["stock_cost_aed"], 0.0)

    # Rule-based stock-health segmentation
    over_wos = float(rules["wos_overstock_threshold"])
    conds = [
        sku_loc["damaged_qty"] > 0,
        (sku_loc["days_since_last_receipt"] > int(rules["aging_bands"]["mid_max_days"])) & (sku_loc["is_inactive"]),
        (sku_loc["days_since_last_receipt"] > int(rules["aging_bands"]["fresh_max_days"]))
        | (sku_loc["weeks_of_supply"] > over_wos),
    ]
    choices = ["Damaged", "Dead_Stock", "Slow_Moving"]
    sku_loc["stock_health_segment"] = np.select(conds, choices, default="Healthy")

    # Markdown & clearance cost estimation
    md = rules["markdown_tiers"]
    sku_loc["est_markdown_loss_aed"] = np.select(
        [
            sku_loc["stock_health_segment"] == "Damaged",
            sku_loc["stock_health_segment"] == "Dead_Stock",
            sku_loc["stock_health_segment"] == "Slow_Moving",
        ],
        [
            sku_loc["damaged_cost_aed"] * (1.0 - float(md["damaged_salvage_recovery_pct"])),
            sku_loc["stock_cost_aed"] * float(md["dead_clearance_pct"]),
            sku_loc["stock_cost_aed"] * float(md["slow_stage_1_pct"]),
        ],
        default=0.0,
    ).round(2)

    # Broken size-curve flag
    curve_flags = _compute_broken_size_curves(latest_snap, products)
    sku_loc = sku_loc.merge(curve_flags, on=["location_id", "style_id", "color"], how="left")
    sku_loc["is_broken_size_curve"] = (sku_loc["is_broken_size_curve"].astype("boolean").fillna(False).astype(bool))


    # Mart 1: SKU-Location Health Table
    sku_loc.to_parquet(processed_dir / "mart_sku_location_health.parquet", index=False)

    # Mart 2: Brand x Season x Category Buying Review
    brand_mart = (
        sku_loc.groupby(["brand_id", "brand_name", "season_id", "category"], as_index=False)
        .agg(
            on_hand_units=("on_hand_qty", "sum"),
            units_sold=("units_sold", "sum"),
            full_price_units=("full_price_units", "sum"),
            stock_cost_aed=("stock_cost_aed", "sum"),
            stock_retail_aed=("stock_retail_aed", "sum"),
            aged_180_cost_aed=("stock_cost_aed", lambda s: float(s[sku_loc.loc[s.index, "aging_band"] == ">180 Days"].sum())),
            inactive_cost_aed=("inactive_cost_aed", "sum"),
            damaged_cost_aed=("damaged_cost_aed", "sum"),
            revenue_aed=("revenue_aed", "sum"),
            cogs_aed=("cogs_aed", "sum"),
            gross_margin_aed=("gross_margin_aed", "sum"),
            avg_inv_cost_aed=("avg_inv_cost_aed", "sum"),
            est_markdown_loss_aed=("est_markdown_loss_aed", "sum"),
            broken_curve_count=("is_broken_size_curve", "sum"),
        )
    )
    denom_b = brand_mart["units_sold"] + brand_mart["on_hand_units"]
    brand_mart["sell_through_pct"] = np.where(denom_b > 0, brand_mart["units_sold"] / denom_b * 100.0, 0.0).round(2)
    brand_mart["stock_to_sales_ratio"] = np.where(
        brand_mart["revenue_aed"] > 0, brand_mart["stock_retail_aed"] / brand_mart["revenue_aed"], 0.0
    ).round(2)
    brand_mart["gmroi"] = np.where(
        brand_mart["avg_inv_cost_aed"] > 0, brand_mart["gross_margin_aed"] / brand_mart["avg_inv_cost_aed"], 0.0
    ).round(2)
    brand_mart["full_price_share_pct"] = np.where(
        brand_mart["units_sold"] > 0, brand_mart["full_price_units"] / brand_mart["units_sold"] * 100.0, 0.0
    ).round(2)
    brand_mart["bought_vs_sold_units"] = brand_mart["on_hand_units"] - brand_mart["units_sold"]
    brand_mart.to_parquet(processed_dir / "mart_brand_buying_review.parquet", index=False)

    # Mart 3: Monthly Unit Summary
    unit_mart = (
        sku_loc.groupby(["location_id", "location_name", "location_type", "emirate", "mall_tier"], as_index=False)
        .agg(
            on_hand_units=("on_hand_qty", "sum"),
            stock_cost_aed=("stock_cost_aed", "sum"),
            stock_retail_aed=("stock_retail_aed", "sum"),
            aged_0_90_cost_aed=("stock_cost_aed", lambda s: float(s[sku_loc.loc[s.index, "aging_band"] == "0-90 Days"].sum())),
            aged_91_180_cost_aed=("stock_cost_aed", lambda s: float(s[sku_loc.loc[s.index, "aging_band"] == "91-180 Days"].sum())),
            aged_180_cost_aed=("stock_cost_aed", lambda s: float(s[sku_loc.loc[s.index, "aging_band"] == ">180 Days"].sum())),
            damaged_cost_aed=("damaged_cost_aed", "sum"),
            est_markdown_loss_aed=("est_markdown_loss_aed", "sum"),
            median_wos=("weeks_of_supply", "median"),
            broken_curve_count=("is_broken_size_curve", "sum"),
            stockout_sku_count=("on_hand_qty", lambda s: int((s == 0).sum())),
        )
    )
    unit_mart["damaged_share_pct"] = np.where(
        unit_mart["stock_cost_aed"] > 0, unit_mart["damaged_cost_aed"] / unit_mart["stock_cost_aed"] * 100.0, 0.0
    ).round(2)
    unit_mart.to_parquet(processed_dir / "mart_unit_report.parquet", index=False)

    return {
        "sku_location_health": sku_loc,
        "brand_buying_review": brand_mart,
        "unit_report": unit_mart,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute retail stock-health KPI marts.")
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--config", type=Path, default=Path("config/config.yaml"))
    args = parser.parse_args()

    marts = build_kpi_marts(args.processed_dir, args.config)
    for name, df in marts.items():
        print(f"Built {name}: {len(df):,} rows")


if __name__ == "__main__":
    main()
