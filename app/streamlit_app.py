"""Streamlit dashboard for Retail Stock Health & Buying Review."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

PROCESSED_DIR = Path("data/processed")

st.set_page_config(
    page_title="Retail Stock Health & Buying Review",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .stApp {
            background-color: #0e1117;
            color: #f3f4f6;
        }
        [data-testid="stSidebar"] {
            background-color: #161b22;
            border-right: 1px solid #2d333b;
        }
        [data-testid="stMetric"] {
            background-color: #161b22;
            border: 1px solid #2d333b;
            padding: 12px 16px;
            border-radius: 8px;
        }
        .block-container {
            padding-top: 1.5rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_data() -> dict[str, pd.DataFrame]:
    required = [
        "mart_sku_location_health.parquet",
        "mart_brand_buying_review.parquet",
        "mart_unit_report.parquet",
        "exceptions_negative_stock.parquet",
        "rec_clearance_list.parquet",
        "rec_transfers.parquet",
        "rec_buying_review.parquet",
        "rec_action_queue.parquet",
    ]
    missing = [name for name in required if not (PROCESSED_DIR / name).exists()]
    if missing:
        raise FileNotFoundError(f"Missing processed Parquet files: {', '.join(missing)}")

    return {
        "sku_health": pd.read_parquet(PROCESSED_DIR / "mart_sku_location_health.parquet"),
        "brand_mart": pd.read_parquet(PROCESSED_DIR / "mart_brand_buying_review.parquet"),
        "unit_mart": pd.read_parquet(PROCESSED_DIR / "mart_unit_report.parquet"),
        "neg_stock": pd.read_parquet(PROCESSED_DIR / "exceptions_negative_stock.parquet"),
        "clearance": pd.read_parquet(PROCESSED_DIR / "rec_clearance_list.parquet"),
        "transfers": pd.read_parquet(PROCESSED_DIR / "rec_transfers.parquet"),
        "buying": pd.read_parquet(PROCESSED_DIR / "rec_buying_review.parquet"),
        "actions": pd.read_parquet(PROCESSED_DIR / "rec_action_queue.parquet"),
    }


def _prep_table(df: pd.DataFrame, limit: int = 200) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    view = df.head(limit).copy().reset_index(drop=True)
    view.columns = [str(c) for c in view.columns]
    for col in view.columns:
        if pd.api.types.is_datetime64_any_dtype(view[col]):
            view[col] = view[col].dt.strftime("%Y-%m-%d")
        elif isinstance(view[col].dtype, pd.CategoricalDtype):
            view[col] = view[col].astype(str)
        elif view[col].dtype == object:
            view[col] = view[col].map(lambda v: str(v) if isinstance(v, (dict, list, tuple, set)) else v)
    return view


def _apply_filters(
    df: pd.DataFrame,
    brands: list[str],
    locations: list[str],
    seasons: list[str],
    categories: list[str],
) -> pd.DataFrame:
    out = df.copy()
    if brands and "brand_name" in out.columns:
        out = out[out["brand_name"].isin(brands)]
    if locations and "location_id" in out.columns:
        out = out[out["location_id"].isin(locations)]
    if seasons and "season_id" in out.columns:
        out = out[out["season_id"].isin(seasons)]
    if categories and "category" in out.columns:
        out = out[out["category"].isin(categories)]
    return out


def _plot_layout(fig, title: str, height: int = 380):
    fig.update_layout(
        title={"text": title, "x": 0.0, "font": {"size": 15, "color": "#f3f4f6"}},
        template="plotly_dark",
        paper_bgcolor="#161b22",
        plot_bgcolor="#0e1117",
        height=height,
        margin={"l": 20, "r": 20, "t": 55, "b": 20},
    )
    return fig


def main() -> None:
    try:
        data = load_data()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.info(
            "Run `python src/data_generator.py`, `python src/data_cleaner.py`, "
            "`python src/kpi_engine.py`, and `python src/recommendations.py` first."
        )
        return

    sku_df = data["sku_health"]

    st.sidebar.title("Stock Control Filters")
    page = st.sidebar.radio(
        "View",
        [
            "Monthly Unit Report",
            "Clearance List",
            "Brand Buying Review",
            "Exceptions",
        ],
    )

    brand_opts = sorted(sku_df["brand_name"].dropna().unique().tolist())
    loc_opts = sorted(sku_df["location_id"].dropna().unique().tolist())
    season_opts = sorted(sku_df["season_id"].dropna().unique().tolist())
    cat_opts = sorted(sku_df["category"].dropna().unique().tolist())

    sel_brands = st.sidebar.multiselect("Brand", brand_opts, default=[])
    sel_locs = st.sidebar.multiselect("Store / 3PL Location", loc_opts, default=[])
    sel_seasons = st.sidebar.multiselect("Season", season_opts, default=[])
    sel_cats = st.sidebar.multiselect("Category", cat_opts, default=[])

    filtered_sku = _apply_filters(sku_df, sel_brands, sel_locs, sel_seasons, sel_cats)

    st.title("Retail Stock Health & Buying Review")
    st.caption("3-brand fashion group (25 stores, 2 3PL hubs, 8,000 SKUs, 4 seasons) - AED operational view")

    total_cost = float(filtered_sku["stock_cost_aed"].sum())
    aged_180_cost = float(filtered_sku.loc[filtered_sku["aging_band"] == ">180 Days", "stock_cost_aed"].sum())
    inactive_share = (
        float(filtered_sku["inactive_cost_aed"].sum()) / total_cost * 100.0 if total_cost > 0 else 0.0
    )
    broken_curve_rate = float(filtered_sku["is_broken_size_curve"].mean() * 100.0) if len(filtered_sku) else 0.0
    md_exposure = float(filtered_sku["est_markdown_loss_aed"].sum())

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("On-Hand Cost (AED)", f"{total_cost:,.0f}")
    c2.metric(">180 Days Stock (AED)", f"{aged_180_cost:,.0f}")
    c3.metric("Inactive Stock Share", f"{inactive_share:.1f}%")
    c4.metric("Broken Size-Curve Rate", f"{broken_curve_rate:.1f}%")
    c5.metric("Est. Markdown Loss (AED)", f"{md_exposure:,.0f}")

    st.divider()

    if page == "Monthly Unit Report":
        unit_df = data["unit_mart"].copy()
        if sel_locs:
            unit_df = unit_df[unit_df["location_id"].isin(sel_locs)]

        aging_by_unit = (
            filtered_sku.groupby(["location_id", "aging_band"], as_index=False)["stock_cost_aed"]
            .sum()
            .sort_values("stock_cost_aed", ascending=False)
        )
        fig_age = px.bar(
            aging_by_unit,
            x="location_id",
            y="stock_cost_aed",
            color="aging_band",
            color_discrete_map={"0-90 Days": "#2ea043", "91-180 Days": "#d29922", ">180 Days": "#f85149"},
        )
        st.plotly_chart(_plot_layout(fig_age, "Stock Cost by Location & Aging Band (AED)"), width="stretch")

        col_a, col_b = st.columns(2)
        with col_a:
            dmg_df = (
                unit_df[unit_df["location_type"] == "Store"]
                .sort_values("damaged_share_pct", ascending=False)
                .head(10)
            )
            fig_dmg = px.bar(dmg_df, x="location_id", y="damaged_share_pct", color="damaged_share_pct")
            st.plotly_chart(_plot_layout(fig_dmg, "Top 10 Stores by Damaged Stock Share (%)"), width="stretch")
        with col_b:
            wos_df = (
                filtered_sku.groupby("location_id", as_index=False)["weeks_of_supply"]
                .median()
                .sort_values("weeks_of_supply", ascending=False)
                .head(10)
            )
            fig_wos = px.bar(wos_df, x="location_id", y="weeks_of_supply")
            st.plotly_chart(_plot_layout(fig_wos, "Top 10 Locations by Median Weeks of Supply"), width="stretch")

        st.subheader("Monthly Unit Summary Table")
        unit_view = _prep_table(unit_df.sort_values("stock_cost_aed", ascending=False), limit=200)
        st.dataframe(unit_view, hide_index=True, key="tbl_unit_summary")

    elif page == "Clearance List":
        clr_df = _apply_filters(data["clearance"], sel_brands, sel_locs, sel_seasons, sel_cats)
        seg_summary = (
            filtered_sku.groupby("stock_health_segment", as_index=False)
            .agg(
                sku_loc_rows=("sku_id", "count"),
                stock_cost_aed=("stock_cost_aed", "sum"),
                est_markdown_loss_aed=("est_markdown_loss_aed", "sum"),
            )
        )
        fig_seg = px.bar(
            seg_summary,
            x="stock_health_segment",
            y="est_markdown_loss_aed",
            color="stock_health_segment",
        )
        st.plotly_chart(_plot_layout(fig_seg, "Estimated Markdown Loss by Health Segment (AED)"), width="stretch")

        st.subheader("Prioritized Clearance & Markdown Queue")
        clr_view = _prep_table(clr_df, limit=500)
        st.dataframe(clr_view, hide_index=True, key="tbl_clearance")
        st.download_button(
            "Export Clearance CSV",
            data=clr_df.to_csv(index=False).encode("utf-8"),
            file_name="clearance_plan.csv",
            mime="text/csv",
        )

    elif page == "Brand Buying Review":
        buy_df = _apply_filters(data["buying"], sel_brands, [], sel_seasons, sel_cats)
        brand_grp = (
            buy_df.groupby("brand_name", as_index=False)
            .agg(
                on_hand_units=("on_hand_units", "sum"),
                units_sold=("units_sold", "sum"),
                bought_vs_sold_units=("bought_vs_sold_units", "sum"),
                gmroi=("gmroi", "mean"),
                sell_through_pct=("sell_through_pct", "mean"),
                full_price_share_pct=("full_price_share_pct", "mean"),
            )
        )
        col_l, col_r = st.columns(2)
        with col_l:
            fig_gm = px.bar(brand_grp, x="brand_name", y="gmroi", color="brand_name")
            st.plotly_chart(_plot_layout(fig_gm, "Average GMROI by Brand"), width="stretch")
        with col_r:
            fig_gap = px.bar(brand_grp, x="brand_name", y="bought_vs_sold_units", color="brand_name")
            st.plotly_chart(_plot_layout(fig_gap, "Net Unsold Gap (On-Hand minus Sold Units)"), width="stretch")

        st.subheader("Brand Buying Decisions & KPIs")
        buy_view = _prep_table(buy_df.sort_values("bought_vs_sold_units", ascending=False), limit=200)
        st.dataframe(buy_view, hide_index=True, key="tbl_buying_review")

    else:
        st.subheader("Prioritized Planner Action Queue")
        act_view = _prep_table(data["actions"], limit=200)
        st.dataframe(act_view, hide_index=True, key="tbl_actions")
        st.download_button(
            "Export Action Queue CSV",
            data=data["actions"].to_csv(index=False).encode("utf-8"),
            file_name="planner_action_queue.csv",
            mime="text/csv",
        )

        col_x, col_y = st.columns(2)
        with col_x:
            st.subheader("Quarantined Negative Stock Rows")
            neg_df = data["neg_stock"]
            if sel_locs:
                neg_df = neg_df[neg_df["location_id"].isin(sel_locs)]
            neg_view = _prep_table(neg_df, limit=200)
            st.dataframe(neg_view, hide_index=True, key="tbl_neg_stock")
        with col_y:
            st.subheader("Recommended Store-to-Store Transfers")
            trn_df = data["transfers"]
            if sel_brands:
                trn_df = trn_df[trn_df["brand_name"].isin(sel_brands)]
            trn_view = _prep_table(trn_df, limit=200)
            st.dataframe(trn_view, hide_index=True, key="tbl_transfers")

    st.divider()
    st.caption("Developed by Aklilu Abera | Supply Chain Data Analyst | Inventory Controller")

if __name__ == "__main__":
    main()
