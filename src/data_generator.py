"""Generate synthetic 3-brand fashion retail & 3PL Parquet tables."""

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


def _generate_locations(cfg: dict[str, Any], rng: np.random.Generator) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    for wh in cfg["network"]["warehouses"]:
        rows.append(
            {
                "location_id": wh["location_id"],
                "location_name": wh["location_name"],
                "location_type": "3PL",
                "emirate": wh["emirate"],
                "mall_tier": wh["tier"],
                "store_sqft": int(rng.integers(25000, 45001)),
                "is_high_damage_flag": False,
            }
        )

    mall_tiers = ["Flagship Mall", "Core Mall", "Community Mall", "Outlet"]
    tier_weights = [0.20, 0.45, 0.25, 0.10]
    high_damage_ids = set(cfg["network"].get("high_damage_stores", []))

    store_idx = 1
    for emirate, count in cfg["network"]["emirate_distribution"].items():
        for _ in range(int(count)):
            loc_id = f"STR_{store_idx:02d}"
            tier = str(rng.choice(mall_tiers, p=tier_weights))
            sqft_range = {
                "Flagship Mall": (3800, 6200),
                "Core Mall": (2200, 3800),
                "Community Mall": (1500, 2600),
                "Outlet": (3000, 5000),
            }[tier]
            rows.append(
                {
                    "location_id": loc_id,
                    "location_name": f"{emirate} {tier} #{store_idx}",
                    "location_type": "Store",
                    "emirate": emirate,
                    "mall_tier": tier,
                    "store_sqft": int(rng.integers(sqft_range[0], sqft_range[1] + 1)),
                    "is_high_damage_flag": loc_id in high_damage_ids,
                }
            )
            store_idx += 1

    return pd.DataFrame(rows)


def _generate_products(cfg: dict[str, Any], rng: np.random.Generator) -> pd.DataFrame:
    target_skus = int(cfg["project"]["target_sku_count"])
    brands = cfg["brands"]
    seasons = cfg["seasons"]
    categories = cfg["categories"]
    size_curves = cfg["size_curves"]

    cat_names = [c["category"] for c in categories]
    cat_probs = np.array([c["sku_share"] for c in categories], dtype=float)
    cat_probs /= cat_probs.sum()
    cat_map = {c["category"]: c for c in categories}

    brand_probs = np.array([1.0 / len(brands)] * len(brands), dtype=float)
    season_probs = np.array([1.0 / len(seasons)] * len(seasons), dtype=float)
    colors = ["Black", "Navy", "Charcoal", "Ivory", "Olive", "Camel", "Burgundy", "Slate"]

    rows: list[dict[str, Any]] = []
    style_counter = 1
    sku_counter = 1

    while len(rows) < target_skus:
        brand = brands[int(rng.choice(len(brands), p=brand_probs))]
        season = seasons[int(rng.choice(len(seasons), p=season_probs))]
        cat_name = str(rng.choice(cat_names, p=cat_probs))
        cat_cfg = cat_map[cat_name]
        curve_cfg = size_curves[cat_cfg["size_system"]]

        style_id = f"STY_{style_counter:04d}"
        style_counter += 1
        color = str(rng.choice(colors))
        is_core_style = bool(rng.random() < (0.55 if brand["brand_id"] == "BRD_MC" else 0.32))

        base_cost = float(cat_cfg["base_cost_aed"]) * float(brand["price_multiplier"])
        cost_jitter = float(rng.uniform(0.85, 1.18))
        unit_cost = round(base_cost * cost_jitter, 2)
        rrp = round(unit_cost * float(cat_cfg["markup_multiple"]), 2)

        sizes = curve_cfg["sizes"]
        core_sizes = set(curve_cfg["core_sizes"])
        buy_weights = np.array(curve_cfg["buy_weights"], dtype=float)
        buy_weights /= buy_weights.sum()
        demand_weights = np.array(curve_cfg["demand_weights"], dtype=float)
        demand_weights /= demand_weights.sum()

        for size, b_w, d_w in zip(sizes, buy_weights, demand_weights):
            if len(rows) >= target_skus:
                break
            rows.append(
                {
                    "sku_id": f"SKU_{sku_counter:05d}",
                    "style_id": style_id,
                    "brand_id": brand["brand_id"],
                    "brand_name": brand["brand_name"],
                    "segment": brand["segment"],
                    "category": cat_name,
                    "season_id": season["season_id"],
                    "season_age_status": season["age_status"],
                    "is_core_style": is_core_style,
                    "color": color,
                    "size": size,
                    "is_core_size": size in core_sizes,
                    "buy_weight": float(b_w),
                    "demand_weight": float(d_w),
                    "unit_cost_aed": unit_cost,
                    "rrp_aed": rrp,
                }
            )
            sku_counter += 1

    products = pd.DataFrame(rows)

    # Inject missing unit_cost anomalies for data_cleaner.py to audit & impute
    miss_rate = float(cfg["anomalies"]["missing_cost_rate"])
    miss_mask = rng.random(len(products)) < miss_rate
    products.loc[miss_mask, "unit_cost_aed"] = np.nan
    return products


def _generate_receipts_and_transfers(
    cfg: dict[str, Any],
    products: pd.DataFrame,
    locations: pd.DataFrame,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    brand_overbuy = {b["brand_id"]: float(b["overbuy_factor"]) for b in cfg["brands"]}
    season_dates = {
        s["season_id"]: (pd.Timestamp(s["start_date"]), pd.Timestamp(s["end_date"]))
        for s in cfg["seasons"]
    }
    warehouses = locations.loc[locations["location_type"] == "3PL", "location_id"].tolist()
    stores = locations.loc[locations["location_type"] == "Store", "location_id"].tolist()

    receipt_rows: list[dict[str, Any]] = []
    transfer_rows: list[dict[str, Any]] = []

    rec_id = 1
    trn_id = 1
    po_id = 1000

    # Sample a realistic subset of SKUs per receipt/transfer wave for fast, crisp scale
    for _, sku in products.iterrows():
        s_start, s_end = season_dates[sku["season_id"]]
        span_days = max(1, (s_end - s_start).days)
        overbuy = brand_overbuy[sku["brand_id"]]

        wh_id = warehouses[0] if sku["brand_id"] != "BRD_JL" else warehouses[1]
        base_po_qty = int(rng.integers(25, 95) * overbuy)
        rec_date = s_start + pd.Timedelta(days=int(rng.integers(0, max(1, span_days // 2))))
        cost_val = float(sku["unit_cost_aed"]) if pd.notna(sku["unit_cost_aed"]) else float(sku["rrp_aed"]) / 3.4

        receipt_rows.append(
            {
                "receipt_id": f"REC_{rec_id:07d}",
                "receipt_date": rec_date,
                "location_id": wh_id,
                "sku_id": sku["sku_id"],
                "po_number": f"PO_{po_id + (rec_id % 450)}",
                "qty_received": base_po_qty,
                "unit_cost_aed": round(cost_val, 2),
            }
        )
        rec_id += 1

        # Allocate ~65% of warehouse receipts to 3–6 retail stores
        n_stores = int(rng.integers(3, 7))
        chosen_stores = rng.choice(stores, size=n_stores, replace=False)
        alloc_total = max(1, int(base_po_qty * 0.65))
        weights = rng.dirichlet(np.ones(n_stores))
        qtys = np.maximum(1, np.floor(alloc_total * weights).astype(int))

        for st_id, q_ship in zip(chosen_stores, qtys):
            ship_date = rec_date + pd.Timedelta(days=int(rng.integers(2, 18)))
            in_transit = bool(rng.random() < 0.04)
            recv_date = pd.NaT if in_transit else ship_date + pd.Timedelta(days=int(rng.integers(1, 6)))
            q_recv = 0 if in_transit else max(0, int(q_ship - (1 if rng.random() < 0.03 else 0)))
            transfer_rows.append(
                {
                    "transfer_id": f"TRN_{trn_id:07d}",
                    "ship_date": ship_date,
                    "receive_date": recv_date,
                    "from_location": wh_id,
                    "to_location": str(st_id),
                    "sku_id": sku["sku_id"],
                    "qty_shipped": int(q_ship),
                    "qty_received": int(q_recv),
                    "status": "IN_TRANSIT" if in_transit else "RECEIVED",
                }
            )
            trn_id += 1

    receipts = pd.DataFrame(receipt_rows)
    transfers = pd.DataFrame(transfer_rows)

    # Inject duplicate anomalies for data_cleaner.py
    dup_rate = float(cfg["anomalies"]["duplicate_row_rate"])
    if len(receipts) > 0:
        rec_dups = receipts.sample(frac=dup_rate, random_state=int(cfg["project"]["random_seed"]))
        receipts = pd.concat([receipts, rec_dups], ignore_index=True)
    if len(transfers) > 0:
        trn_dups = transfers.sample(frac=dup_rate, random_state=int(cfg["project"]["random_seed"]))
        transfers = pd.concat([transfers, trn_dups], ignore_index=True)

    return receipts, transfers


def _generate_sales_and_snapshots(
    cfg: dict[str, Any],
    products: pd.DataFrame,
    locations: pd.DataFrame,
    transfers: pd.DataFrame,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    as_of = pd.Timestamp(cfg["project"]["as_of_date"])
    brand_overbuy = {b["brand_id"]: float(b["overbuy_factor"]) for b in cfg["brands"]}
    high_damage_ids = set(cfg["network"].get("high_damage_stores", []))
    rules = cfg["rules"]

    sku_lookup = products.set_index("sku_id")
    store_transfers = transfers[transfers["status"] == "RECEIVED"].copy()

    sales_rows: list[dict[str, Any]] = []
    snapshot_rows: list[dict[str, Any]] = []

    sale_id = 1
    month_ends = pd.date_range(end=as_of, periods=int(cfg["project"]["snapshot_months"]), freq="ME")

    # Group transfers by store-sku for realistic baseline sales & snapshots
    grouped = store_transfers.groupby(["to_location", "sku_id"], as_index=False)["qty_received"].sum()

    for row in grouped.itertuples(index=False):
        loc_id = row.to_location
        sku_id = row.sku_id
        shipped_qty = int(row.qty_received)
        sku = sku_lookup.loc[sku_id]

        # Demand imbalance: Urban One sells slower; core sizes sell faster
        brand_vel = 0.52 if sku["brand_id"] == "BRD_UO" else (0.78 if sku["brand_id"] == "BRD_JL" else 0.88)
        season_vel = {"Current": 1.15, "Mid_Season": 0.95, "Aged_Carryover": 0.55, "Aged_Legacy": 0.25}[
            sku["season_age_status"]
        ]
        size_vel = 1.35 if bool(sku["is_core_size"]) else 0.62

        expected_sold = shipped_qty * brand_vel * season_vel * size_vel * float(rng.uniform(0.65, 1.25))
        qty_sold = int(min(shipped_qty, rng.poisson(max(0.2, expected_sold))))

        if qty_sold > 0:
            discount_pct = 0.0
            if sku["season_age_status"] == "Aged_Legacy":
                discount_pct = float(rng.choice([0.30, 0.50, 0.60]))
            elif sku["season_age_status"] == "Aged_Carryover":
                discount_pct = float(rng.choice([0.0, 0.30, 0.50], p=[0.4, 0.4, 0.2]))
            elif sku["brand_id"] == "BRD_UO" and rng.random() < 0.35:
                discount_pct = 0.30

            rrp = float(sku["rrp_aed"])
            selling_price = round(rrp * (1.0 - discount_pct), 2)
            sale_date = as_of - pd.Timedelta(days=int(rng.integers(1, 180)))

            sales_rows.append(
                {
                    "sale_id": f"SAL_{sale_id:08d}",
                    "sale_date": sale_date,
                    "store_id": loc_id,
                    "sku_id": sku_id,
                    "qty_sold": qty_sold,
                    "selling_price_aed": selling_price,
                    "discount_pct": discount_pct,
                    "is_full_price": discount_pct == 0.0,
                }
            )
            sale_id += 1

        on_hand = max(0, shipped_qty - qty_sold)
        damage_rate = float(rng.uniform(0.045, 0.09)) if loc_id in high_damage_ids else float(rng.uniform(0.0, 0.015))
        damaged_qty = int(min(on_hand, np.floor(on_hand * damage_rate)))

        age_base = {
            "Current": int(rng.integers(15, 85)),
            "Mid_Season": int(rng.integers(75, 165)),
            "Aged_Carryover": int(rng.integers(155, 250)),
            "Aged_Legacy": int(rng.integers(220, 420)),
        }[sku["season_age_status"]]
        days_since_sale = 15 if qty_sold > 0 and sku["season_age_status"] == "Current" else int(rng.integers(65, 240))

        # Latest snapshot + historical monthly snapshots
        for idx, m_end in enumerate(month_ends):
            scale = 1.0 if idx == len(month_ends) - 1 else float(rng.uniform(0.75, 1.30))
            snap_oh = int(round(on_hand * scale))
            snap_dmg = int(min(snap_oh, damaged_qty if idx == len(month_ends) - 1 else int(damaged_qty * 0.6)))
            snapshot_rows.append(
                {
                    "month_end_date": m_end,
                    "location_id": loc_id,
                    "sku_id": sku_id,
                    "on_hand_qty": snap_oh,
                    "damaged_qty": snap_dmg,
                    "in_transit_qty": int(rng.integers(0, 6)) if idx == len(month_ends) - 1 else 0,
                    "days_since_last_receipt": max(1, age_base - (len(month_ends) - 1 - idx) * 30),
                    "days_since_last_sale": days_since_sale if idx == len(month_ends) - 1 else days_since_sale + 20,
                }
            )

    snapshots = pd.DataFrame(snapshot_rows)

    # Inject negative on-hand stock anomalies in the latest snapshot for data_cleaner.py
    neg_rate = float(cfg["anomalies"]["negative_stock_rate"])
    latest_mask = snapshots["month_end_date"] == month_ends[-1]
    neg_indices = snapshots.loc[latest_mask].sample(frac=neg_rate, random_state=int(cfg["project"]["random_seed"])).index
    snapshots.loc[neg_indices, "on_hand_qty"] = -np.abs(rng.integers(1, 8, size=len(neg_indices)))

    # Add 3PL warehouse stock snapshots
    wh_ids = locations.loc[locations["location_type"] == "3PL", "location_id"].tolist()
    wh_rows: list[dict[str, Any]] = []
    for sku in products.sample(n=min(2500, len(products)), random_state=42).itertuples(index=False):
        wh_id = wh_ids[0] if sku.brand_id != "BRD_JL" else wh_ids[1]
        oh = int(rng.integers(10, 120) * brand_overbuy[sku.brand_id])
        wh_rows.append(
            {
                "month_end_date": month_ends[-1],
                "location_id": wh_id,
                "sku_id": sku.sku_id,
                "on_hand_qty": oh,
                "damaged_qty": int(rng.integers(0, 3)),
                "in_transit_qty": int(rng.integers(0, 25)),
                "days_since_last_receipt": int(rng.integers(10, 260)),
                "days_since_last_sale": int(rng.integers(20, 180)),
            }
        )
    snapshots = pd.concat([snapshots, pd.DataFrame(wh_rows)], ignore_index=True)

    return pd.DataFrame(sales_rows), snapshots


def generate_all(config_path: Path, output_dir: Path) -> None:
    cfg = load_config(config_path)
    rng = np.random.default_rng(int(cfg["project"]["random_seed"]))
    output_dir.mkdir(parents=True, exist_ok=True)

    locations = _generate_locations(cfg, rng)
    products = _generate_products(cfg, rng)
    receipts, transfers = _generate_receipts_and_transfers(cfg, products, locations, rng)
    daily_sales, stock_snapshots = _generate_sales_and_snapshots(cfg, products, locations, transfers, rng)

    tables = {
        "products": products,
        "locations": locations,
        "receipts": receipts,
        "transfers": transfers,
        "daily_sales": daily_sales,
        "stock_snapshots": stock_snapshots,
    }
    for name, df in tables.items():
        df.to_parquet(output_dir / f"{name}.parquet", index=False)
        print(f"Wrote {name}.parquet -> {len(df):,} rows, {df.shape[1]} cols")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic fashion retail Parquet tables.")
    parser.add_argument("--config", type=Path, default=Path("config/config.yaml"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/raw"))
    args = parser.parse_args()
    generate_all(args.config, args.output_dir)


if __name__ == "__main__":
    main()
