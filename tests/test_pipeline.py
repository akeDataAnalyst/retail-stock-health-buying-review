"""Automated pytest checks for the retail stock-health pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data_cleaner import clean_and_validate
from src.data_generator import generate_all
from src.kpi_engine import build_kpi_marts
from src.recommendations import generate_recommendations

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"


@pytest.fixture(scope="module")
def pipeline_outputs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """Run the full pipeline in an isolated temp directory so repo data stays untouched."""
    base_dir = tmp_path_factory.mktemp("retail_pipeline_test")
    raw_dir = base_dir / "raw"
    processed_dir = base_dir / "processed"

    generate_all(CONFIG_PATH, raw_dir)
    clean_and_validate(raw_dir, processed_dir, CONFIG_PATH)
    build_kpi_marts(processed_dir, CONFIG_PATH)
    generate_recommendations(processed_dir, CONFIG_PATH)

    return {"raw_dir": raw_dir, "processed_dir": processed_dir}


def test_data_cleaning_deduplication_and_quarantine(pipeline_outputs: dict[str, Path]) -> None:
    raw_dir = pipeline_outputs["raw_dir"]
    proc_dir = pipeline_outputs["processed_dir"]

    raw_receipts = pd.read_parquet(raw_dir / "receipts.parquet")
    clean_receipts = pd.read_parquet(proc_dir / "receipts_clean.parquet")
    assert clean_receipts["receipt_id"].is_unique
    assert len(clean_receipts) <= len(raw_receipts)

    raw_transfers = pd.read_parquet(raw_dir / "transfers.parquet")
    clean_transfers = pd.read_parquet(proc_dir / "transfers_clean.parquet")
    assert clean_transfers["transfer_id"].is_unique
    assert len(clean_transfers) <= len(raw_transfers)

    products_clean = pd.read_parquet(proc_dir / "products_clean.parquet")
    assert products_clean["unit_cost_aed"].notna().all()
    assert (products_clean["unit_cost_aed"] > 0).all()
    assert (products_clean["rrp_aed"] > 0).all()
    assert products_clean["cost_was_imputed"].sum() > 0

    snapshots_clean = pd.read_parquet(proc_dir / "snapshots_clean.parquet")
    neg_quarantine = pd.read_parquet(proc_dir / "exceptions_negative_stock.parquet")
    assert (snapshots_clean["on_hand_qty"] >= 0).all()
    assert (snapshots_clean["damaged_qty"] <= snapshots_clean["on_hand_qty"]).all()
    assert len(neg_quarantine) > 0
    assert (neg_quarantine["on_hand_qty"] < 0).all()


def test_aging_band_totals_reconcile(pipeline_outputs: dict[str, Path]) -> None:
    proc_dir = pipeline_outputs["processed_dir"]
    sku_loc = pd.read_parquet(proc_dir / "mart_sku_location_health.parquet")
    unit_mart = pd.read_parquet(proc_dir / "mart_unit_report.parquet")

    valid_bands = {"0-90 Days", "91-180 Days", ">180 Days"}
    assert set(sku_loc["aging_band"].dropna().unique()).issubset(valid_bands)

    band_sum_sku = float(sku_loc["stock_cost_aed"].sum())
    total_sku = float(
        sku_loc.loc[sku_loc["aging_band"].isin(valid_bands), "stock_cost_aed"].sum()
    )
    assert np.isclose(band_sum_sku, total_sku, rtol=1e-6, atol=1e-2)

    unit_band_total = (
        unit_mart["aged_0_90_cost_aed"]
        + unit_mart["aged_91_180_cost_aed"]
        + unit_mart["aged_180_cost_aed"]
    )
    assert np.allclose(
        unit_band_total.to_numpy(),
        unit_mart["stock_cost_aed"].to_numpy(),
        rtol=1e-5,
        atol=1e-2,
    )


def test_kpi_bounds_and_brand_reconciliation(pipeline_outputs: dict[str, Path]) -> None:
    proc_dir = pipeline_outputs["processed_dir"]
    sku_loc = pd.read_parquet(proc_dir / "mart_sku_location_health.parquet")
    brand_mart = pd.read_parquet(proc_dir / "mart_brand_buying_review.parquet")

    assert not sku_loc.empty
    assert not brand_mart.empty

    assert (brand_mart["sell_through_pct"].between(0.0, 100.0)).all()
    assert (brand_mart["full_price_share_pct"].between(0.0, 100.0)).all()
    assert (brand_mart["gmroi"] >= 0.0).all()

    expected_gap = brand_mart["on_hand_units"] - brand_mart["units_sold"]
    assert (brand_mart["bought_vs_sold_units"] == expected_gap).all()

    # Confirm the underperforming brand (Urban One) shows weaker GMROI than Maison Classic
    brand_gmroi = brand_mart.groupby("brand_name")["gmroi"].mean()
    assert brand_gmroi["Urban One"] < brand_gmroi["Maison Classic"]


def test_recommendation_rules_and_outputs(pipeline_outputs: dict[str, Path]) -> None:
    proc_dir = pipeline_outputs["processed_dir"]

    clearance = pd.read_parquet(proc_dir / "rec_clearance_list.parquet")
    transfers = pd.read_parquet(proc_dir / "rec_transfers.parquet")
    buying = pd.read_parquet(proc_dir / "rec_buying_review.parquet")
    actions = pd.read_parquet(proc_dir / "rec_action_queue.parquet")

    assert not clearance.empty
    assert clearance["est_markdown_loss_aed"].is_monotonic_decreasing
    assert clearance["markdown_plan"].notna().all()

    if not transfers.empty:
        assert (transfers["location_id_from"] != transfers["location_id_to"]).all()
        assert (transfers["recommended_transfer_qty"] >= 1).all()

    assert "buying_action" in buying.columns
    assert buying["buying_action"].isin(
        [
            "Cut next-season buy & reduce depth on slow categories",
            "Maintain core buy; reorder core sizes only",
        ]
    ).all()

    assert not actions.empty
    assert set(actions["action_type"]).issubset({"DAMAGE_AUDIT", "BUYING_CUT", "STOCK_TRANSFER"})
    assert (actions["financial_impact_aed"] >= 0).all()
