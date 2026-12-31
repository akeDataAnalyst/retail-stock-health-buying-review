"""Generate prioritized clearance, transfer, reorder, and audit recommendations."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd
import yaml


def load_config(config_path: Path) -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def generate_recommendations(
    processed_dir: Path,
    config_path: Path = Path("config/config.yaml"),
) -> dict[str, pd.DataFrame]:
    cfg = load_config(config_path)
    rules = cfg["rules"]
    over_wos = float(rules["wos_overstock_threshold"])
    under_wos = float(rules["wos_understock_threshold"])

    sku_loc = pd.read_parquet(processed_dir / "mart_sku_location_health.parquet")
    brand_mart = pd.read_parquet(processed_dir / "mart_brand_buying_review.parquet")
    unit_mart = pd.read_parquet(processed_dir / "mart_unit_report.parquet")

    # 1. Clearance List: Dead & Slow-Moving items ranked by markdown exposure
    clearance = sku_loc[sku_loc["stock_health_segment"].isin(["Dead_Stock", "Slow_Moving"])].copy()
    clearance["markdown_plan"] = clearance["stock_health_segment"].map(
        {
            "Slow_Moving": "Staged: 30% now -> 50% at Week 4 if STR below target",
            "Dead_Stock": "Immediate 60% clearance or outlet liquidation",
        }
    )
    clearance = clearance.sort_values("est_markdown_loss_aed", ascending=False).head(500)
    clearance_cols = [
        "location_id",
        "location_name",
        "brand_name",
        "season_id",
        "category",
        "sku_id",
        "size",
        "aging_band",
        "on_hand_qty",
        "weeks_of_supply",
        "stock_cost_aed",
        "est_markdown_loss_aed",
        "markdown_plan",
    ]
    clearance = clearance[clearance_cols]

    # 2. Inter-store Transfers: Over-covered stores (>20 WOS) -> Under-covered (<4 WOS)
    stores = sku_loc[sku_loc["location_type"] == "Store"].copy()
    donors = stores[stores["weeks_of_supply"] > over_wos].sort_values("on_hand_qty", ascending=False)
    receivers = stores[(stores["weeks_of_supply"] < under_wos) & (stores["is_core_style"]) & (stores["is_core_size"])]

    donor_by_sku = donors.groupby("sku_id", as_index=False).first()
    transfers_rec = receivers.merge(
        donor_by_sku[["sku_id", "location_id", "location_name", "on_hand_qty", "weeks_of_supply"]],
        on="sku_id",
        suffixes=("_to", "_from"),
    )
    transfers_rec = transfers_rec[transfers_rec["location_id_from"] != transfers_rec["location_id_to"]].copy()
    transfers_rec["recommended_transfer_qty"] = (
        transfers_rec["on_hand_qty_from"].clip(upper=12) * 0.5
    ).round().clip(lower=1).astype(int)
    transfers_rec = transfers_rec.sort_values("recommended_transfer_qty", ascending=False).head(250)

    # 3. Buying Review Actions: Flag brands below GMROI target or heavy excess inventory
    brand_targets = {b["brand_id"]: float(b["target_gmroi"]) for b in cfg["brands"]}
    buying = brand_mart.copy()
    buying["target_gmroi"] = buying["brand_id"].map(brand_targets)
    buying["buying_action"] = buying.apply(
        lambda r: "Cut next-season buy & reduce depth on slow categories"
        if (r["gmroi"] < r["target_gmroi"] or r["bought_vs_sold_units"] > 2500)
        else "Maintain core buy; reorder core sizes only",
        axis=1,
    )

    # 4. High-Damage Store Audit Actions (top 3 stores by damaged share)
    store_units = unit_mart[unit_mart["location_type"] == "Store"].sort_values("damaged_share_pct", ascending=False)
    damage_audits = store_units.head(3).copy()
    damage_audits["audit_action"] = "Inspect receiving docks, garment racks, and backroom handling SOPs"

    # Consolidated Action Queue
    actions: list[dict[str, Any]] = []
    for row in damage_audits.itertuples(index=False):
        actions.append(
            {
                "action_type": "DAMAGE_AUDIT",
                "target": f"{row.location_id} ({row.location_name})",
                "financial_impact_aed": round(float(row.damaged_cost_aed), 2),
                "recommendation": row.audit_action,
            }
        )
    for row in buying[buying["buying_action"].str.startswith("Cut")].head(6).itertuples(index=False):
        actions.append(
            {
                "action_type": "BUYING_CUT",
                "target": f"{row.brand_name} | {row.season_id} | {row.category}",
                "financial_impact_aed": round(float(row.est_markdown_loss_aed), 2),
                "recommendation": row.buying_action,
            }
        )
    for row in transfers_rec.head(10).itertuples(index=False):
        actions.append(
            {
                "action_type": "STOCK_TRANSFER",
                "target": f"{row.location_id_from} -> {row.location_id_to} ({row.sku_id})",
                "financial_impact_aed": round(float(row.recommended_transfer_qty * row.unit_cost_aed), 2),
                "recommendation": f"Transfer {row.recommended_transfer_qty} units before placing new PO",
            }
        )

    action_queue = pd.DataFrame(actions)

    clearance.to_parquet(processed_dir / "rec_clearance_list.parquet", index=False)
    transfers_rec.to_parquet(processed_dir / "rec_transfers.parquet", index=False)
    buying.to_parquet(processed_dir / "rec_buying_review.parquet", index=False)
    action_queue.to_parquet(processed_dir / "rec_action_queue.parquet", index=False)

    return {
        "clearance": clearance,
        "transfers": transfers_rec,
        "buying": buying,
        "action_queue": action_queue,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate retail inventory recommendations.")
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--config", type=Path, default=Path("config/config.yaml"))
    args = parser.parse_args()

    recs = generate_recommendations(args.processed_dir, args.config)
    for name, df in recs.items():
        print(f"Wrote rec_{name}: {len(df):,} rows")


if __name__ == "__main__":
    main()
