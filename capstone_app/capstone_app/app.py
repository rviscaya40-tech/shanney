"""
Capstone Project 1 - Interactive Data Mining Dashboards (one app, three projects)

  1. Fuel Inventory Patterns and Stock Levels in Gasoline Stations
  2. Equipment Maintenance Patterns and Utilization (NIA, Libertad del Sur)
  3. Water Gallon Delivery Ordering and Demand Monitoring System

Each project has the six required modules:
  Data Exploration | Data Mining Analysis | Interactive Visualization |
  Interpretation and Insights | Decision Support | Reporting

Run:  streamlit run app.py
"""

import io
import math
import sqlite3
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

st.set_page_config(page_title="Capstone Data Mining Dashboards", layout="wide")

DB_PATH = "water_orders.db"

# ---------------------------------------------------------------------------
# Required columns (match the dataset tables in the proposal)
# ---------------------------------------------------------------------------
FUEL_COLS = ["date", "fuel_grade", "opening_stock_l", "delivery_l", "sales_l",
             "closing_stock_l", "tank_capacity_l", "price_per_l"]
EQUIP_COLS = ["equipment_id", "equipment_type", "acquisition_year", "maintenance_date",
              "maintenance_type", "failure_component", "repair_cost", "downtime_days",
              "usage_hours", "project_site"]
WATER_COLS = ["order_id", "order_datetime", "customer_id", "zone", "gallons_ordered",
              "order_type", "status"]


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------
def template_csv(cols):
    return pd.DataFrame(columns=cols).to_csv(index=False).encode("utf-8")


def mape(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    m = y != 0
    return float(np.mean(np.abs((y[m] - p[m]) / y[m])) * 100) if m.any() else float("nan")


def metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return {"MAE": float(np.mean(np.abs(y - p))),
            "RMSE": float(np.sqrt(np.mean((y - p) ** 2))),
            "MAPE %": mape(y, p)}


def load_data(label, cols, demo_fn, key):
    """Sidebar data source: CSV upload or synthetic demo data."""
    src = st.sidebar.radio("Data source", ["Demo (synthetic) data", "Upload CSV"], key=f"src_{key}")
    st.sidebar.download_button("Download CSV template", template_csv(cols),
                               file_name=f"{key}_template.csv", key=f"tpl_{key}")
    if src == "Demo (synthetic) data":
        st.sidebar.warning("Synthetic data for testing only. Not real findings.")
        return demo_fn()
    up = st.sidebar.file_uploader(f"Upload {label} CSV", type="csv", key=f"up_{key}")
    if up is None:
        st.info("Upload a CSV that follows the template, or switch to demo data.")
        return None
    df = pd.read_csv(up)
    missing = [c for c in cols if c not in df.columns]
    if missing:
        st.error(f"Missing required columns: {', '.join(missing)}")
        return None
    return df


# ---------------------------------------------------------------------------
# Forecasting (seasonal naive, Holt-Winters, Random Forest with lag features)
# ---------------------------------------------------------------------------
def _features(hist, date):
    return [hist[-1], hist[-7], float(np.mean(hist[-7:])), date.dayofweek, date.month]


def _rf_fit(values, dates):
    X, y = [], []
    for i in range(7, len(values)):
        X.append(_features(list(values[:i]), dates[i]))
        y.append(values[i])
    model = RandomForestRegressor(n_estimators=200, random_state=42, min_samples_leaf=2)
    model.fit(np.array(X), np.array(y))
    return model


def _rf_forecast(model, values, last_date, steps):
    hist = list(values)
    out = []
    for i in range(1, steps + 1):
        d = last_date + pd.Timedelta(days=i)
        p = float(max(model.predict(np.array([_features(hist, d)]))[0], 0))
        out.append(p)
        hist.append(p)
    return np.array(out)


def _hw_forecast(values, index, steps):
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    fit = ExponentialSmoothing(pd.Series(values, index=index), trend="add", seasonal="add",
                               seasonal_periods=7).fit()
    return np.maximum(np.asarray(fit.forecast(steps)), 0)


def _naive_forecast(values, steps):
    last = np.asarray(values[-7:], float)
    return np.array([last[i % 7] for i in range(steps)])


def forecast_pipeline(series, horizon=7):
    """Holdout evaluation on the last 20% (min 7 days), then a future forecast
    with the model that has the lowest MAE."""
    s = series.sort_index().asfreq("D")
    s = s.interpolate().bfill().ffill()
    if len(s) < 28:
        return None
    n_test = max(7, int(len(s) * 0.2))
    train, test = s.iloc[:-n_test], s.iloc[-n_test:]
    preds = {"Seasonal naive (baseline)": _naive_forecast(train.values, n_test)}
    try:
        preds["Holt-Winters"] = _hw_forecast(train.values, train.index, n_test)
    except Exception:
        pass
    rf = _rf_fit(train.values, train.index)
    preds["Random Forest"] = _rf_forecast(rf, train.values, train.index[-1], n_test)

    rows = []
    for name, p in preds.items():
        rows.append({"Model": name, **metrics(test.values, p)})
    res = pd.DataFrame(rows).sort_values("MAE").reset_index(drop=True)
    best = res.iloc[0]["Model"]

    if best == "Holt-Winters":
        fut = _hw_forecast(s.values, s.index, horizon)
    elif best == "Random Forest":
        fut = _rf_forecast(_rf_fit(s.values, s.index), s.values, s.index[-1], horizon)
    else:
        fut = _naive_forecast(s.values, horizon)
    fut_idx = pd.date_range(s.index[-1] + pd.Timedelta(days=1), periods=horizon)
    return {"series": s, "test": test, "preds": preds, "results": res, "best": best,
            "future": pd.Series(fut, index=fut_idx)}


def forecast_chart(fc, title):
    fig = go.Figure()
    s, test = fc["series"], fc["test"]
    fig.add_trace(go.Scatter(x=s.index, y=s.values, name="Actual", mode="lines"))
    fig.add_trace(go.Scatter(x=test.index, y=fc["preds"][fc["best"]], name=f"Test fit ({fc['best']})",
                             mode="lines", line=dict(dash="dot")))
    fig.add_trace(go.Scatter(x=fc["future"].index, y=fc["future"].values, name="Forecast",
                             mode="lines+markers"))
    fig.update_layout(title=title, height=380, margin=dict(l=10, r=10, t=40, b=10))
    return fig


def results_table(fc):
    return fc["results"].round(2)


def download_buttons(report_md, tables, key):
    st.download_button("Download summary report (.md)", report_md.encode("utf-8"),
                       file_name=f"{key}_report.md", key=f"md_{key}")
    for name, df in tables.items():
        st.download_button(f"Download {name} (.csv)", df.to_csv(index=False).encode("utf-8"),
                           file_name=f"{key}_{name.replace(' ', '_').lower()}.csv",
                           key=f"csv_{key}_{name}")


# ---------------------------------------------------------------------------
# Demo (synthetic) data generators
# ---------------------------------------------------------------------------
@st.cache_data
def demo_fuel():
    rng = np.random.default_rng(1)
    dates = pd.date_range("2025-01-01", periods=365)
    base = {"Diesel": 1800, "Unleaded": 1200, "Premium": 500}
    cap = {"Diesel": 10000, "Unleaded": 8000, "Premium": 5000}
    price = {"Diesel": 58.0, "Unleaded": 63.0, "Premium": 68.0}
    rows = []
    for g in base:
        stock = cap[g] * 0.7
        for d in dates:
            dow_factor = 1.15 if d.dayofweek in (4, 5) else 0.92
            sales = max(rng.normal(base[g] * dow_factor, base[g] * 0.08), 0)
            delivery = cap[g] * 0.6 if stock < cap[g] * 0.3 else 0
            opening = stock
            expected = opening + delivery - sales
            loss = rng.uniform(250, 600) if rng.random() < 0.012 else rng.normal(0, 15)
            closing = max(min(expected - loss, cap[g]), 0)
            rows.append([d, g, round(opening, 1), round(delivery, 1), round(sales, 1),
                         round(closing, 1), cap[g], price[g]])
            stock = closing
    return pd.DataFrame(rows, columns=FUEL_COLS)


@st.cache_data
def demo_equipment():
    rng = np.random.default_rng(2)
    types = ["Excavator", "Backhoe", "Dump truck", "Pay loader", "Grader"]
    units = [(f"EQ-{i:02d}", types[i % len(types)], int(rng.integers(2004, 2021))) for i in range(12)]
    comps = ["Hydraulic hose", "Engine", "Tires", "Bucket teeth", "Battery", "Transmission", "Brakes"]
    sites = ["Canal A", "Canal B", "Dam site", "Lateral C"]
    rows = []
    for uid, t, yr in units:
        for _ in range(int(rng.integers(8, 20))):
            date = pd.Timestamp("2023-01-01") + pd.Timedelta(days=int(rng.integers(0, 1000)))
            mtype = rng.choice(["Preventive", "Corrective", "Breakdown"], p=[0.4, 0.4, 0.2])
            comp = rng.choice(comps)
            rows.append([uid, t, yr, date, mtype, comp, round(float(rng.gamma(2, 6000)), 0),
                         int(rng.integers(1, 20)), round(float(rng.uniform(40, 220)), 1),
                         rng.choice(sites)])
    return pd.DataFrame(rows, columns=EQUIP_COLS)


@st.cache_data
def demo_water():
    rng = np.random.default_rng(3)
    zones = ["Zone 1", "Zone 2", "Zone 3", "Zone 4"]
    custs = [f"C{i:03d}" for i in range(80)]
    rows, oid = [], 1
    for d in pd.date_range("2025-06-01", periods=180):
        lam = 14 if d.dayofweek in (4, 5, 6) else 9
        for _ in range(rng.poisson(lam)):
            t = d + pd.Timedelta(hours=int(rng.integers(7, 19)), minutes=int(rng.integers(0, 60)))
            rows.append([oid, t, rng.choice(custs), rng.choice(zones, p=[0.35, 0.3, 0.2, 0.15]),
                         int(rng.choice([1, 2, 3, 4, 5], p=[0.35, 0.3, 0.15, 0.1, 0.1])),
                         rng.choice(["Refill", "New gallon"], p=[0.9, 0.1]), "Delivered"])
            oid += 1
    return pd.DataFrame(rows, columns=WATER_COLS)


# ===========================================================================
# PROJECT 1: FUEL INVENTORY
# ===========================================================================
def fuel_anomalies(df, contamination):
    out = []
    for g, part in df.groupby("fuel_grade"):
        part = part.sort_values("date").copy()
        part["expected_close_l"] = part.opening_stock_l + part.delivery_l - part.sales_l
        part["variance_l"] = part.closing_stock_l - part.expected_close_l
        feats = part[["variance_l", "sales_l"]].fillna(0)
        iso = IsolationForest(contamination=contamination, random_state=42)
        part["iso_flag"] = iso.fit_predict(feats) == -1
        mu, sd = part.variance_l.mean(), part.variance_l.std() or 1.0
        part["z_variance"] = (part.variance_l - mu) / sd
        part["anomaly"] = part.iso_flag & (part.z_variance.abs() > 2)
        out.append(part)
    return pd.concat(out)


def project_fuel():
    st.header("Fuel Inventory Patterns and Stock Levels in Gasoline Stations")
    raw = load_data("fuel inventory", FUEL_COLS, demo_fuel, "fuel")
    if raw is None:
        return
    df = raw.copy()
    df["date"] = pd.to_datetime(df["date"])
    st.sidebar.subheader("Filters")
    grades = sorted(df.fuel_grade.unique())
    sel_grades = st.sidebar.multiselect("Fuel grade", grades, default=grades)
    dmin, dmax = df.date.min().date(), df.date.max().date()
    dr = st.sidebar.date_input("Date range", (dmin, dmax), min_value=dmin, max_value=dmax)
    if len(dr) == 2:
        df = df[(df.date.dt.date >= dr[0]) & (df.date.dt.date <= dr[1])]
    df = df[df.fuel_grade.isin(sel_grades)]
    if df.empty:
        st.warning("No data for the selected filters.")
        return

    st.sidebar.subheader("Model settings")
    horizon = st.sidebar.slider("Forecast horizon (days)", 3, 14, 7, key="f_h")
    contamination = st.sidebar.slider("Anomaly sensitivity (contamination)", 0.005, 0.10, 0.02, 0.005)
    lead = st.sidebar.number_input("Supplier lead time (days)", 1, 14, 2)
    zsl = st.sidebar.selectbox("Service level", ["90% (z=1.28)", "95% (z=1.65)", "99% (z=2.33)"], index=1)
    z = float(zsl.split("z=")[1].rstrip(")"))

    t = st.tabs(["Data Exploration", "Data Mining Analysis", "Interactive Visualization",
                 "Interpretation and Insights", "Decision Support", "Reporting"])

    # --- Data Exploration
    with t[0]:
        c = st.columns(4)
        c[0].metric("Records", f"{len(df):,}")
        c[1].metric("Fuel grades", df.fuel_grade.nunique())
        c[2].metric("Days covered", df.date.nunique())
        c[3].metric("Missing cells", int(df[FUEL_COLS].isna().sum().sum()))
        st.dataframe(df.head(50), use_container_width=True)
        st.write("Summary statistics")
        st.dataframe(df.describe().T.round(2), use_container_width=True)
        st.write("Missing values per column")
        st.dataframe(df[FUEL_COLS].isna().sum().rename("missing").to_frame())

    # --- Data Mining Analysis
    forecasts = {}
    with t[1]:
        st.subheader("Time-series forecasting of daily sales (liters)")
        for g in sel_grades:
            s = df[df.fuel_grade == g].groupby("date").sales_l.sum()
            fc = forecast_pipeline(s, horizon)
            if fc is None:
                st.warning(f"{g}: at least 28 days of data are needed for forecasting.")
                continue
            forecasts[g] = fc
            st.markdown(f"**{g}** - best model: {fc['best']}")
            st.dataframe(results_table(fc), use_container_width=True)
        st.subheader("Anomaly detection on stock variance")
        st.caption("Variance = measured closing stock minus (opening + deliveries - sales). "
                   "Flagged by Isolation Forest and confirmed by |z| > 2.")
        an = fuel_anomalies(df, contamination)
        flagged = an[an.anomaly][["date", "fuel_grade", "opening_stock_l", "delivery_l", "sales_l",
                                  "closing_stock_l", "variance_l", "z_variance"]].round(1)
        st.write(f"Flagged records: {len(flagged)}")
        st.dataframe(flagged, use_container_width=True)

    # --- Interactive Visualization
    with t[2]:
        gsel = st.selectbox("Fuel grade to view", sel_grades, key="f_view")
        part = df[df.fuel_grade == gsel].sort_values("date")
        avg_sales = part.sales_l.mean()
        sd_sales = part.sales_l.std() or 0
        rop = avg_sales * lead + z * sd_sales * math.sqrt(lead)
        fig = px.line(part, x="date", y="closing_stock_l", title=f"{gsel}: closing stock vs reorder point")
        fig.add_hline(y=rop, line_dash="dash", annotation_text="Reorder point")
        st.plotly_chart(fig, use_container_width=True)
        if gsel in forecasts:
            st.plotly_chart(forecast_chart(forecasts[gsel], f"{gsel}: sales forecast (liters)"),
                            use_container_width=True)
        heat = part.assign(week=part.date.dt.isocalendar().week.astype(int), dow=part.date.dt.day_name())
        pv = heat.pivot_table(index="dow", columns="week", values="sales_l", aggfunc="sum")
        order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        pv = pv.reindex([d for d in order if d in pv.index])
        st.plotly_chart(px.imshow(pv, aspect="auto", title=f"{gsel}: sales heatmap (day of week x week)"),
                        use_container_width=True)
        an_g = an[an.fuel_grade == gsel]
        fig2 = px.scatter(an_g, x="date", y="variance_l", color="anomaly",
                          title=f"{gsel}: stock variance (anomalies highlighted)")
        st.plotly_chart(fig2, use_container_width=True)

    # --- Interpretation and Insights
    with t[3]:
        for g, fc in forecasts.items():
            r = fc["results"]
            base = r[r.Model.str.contains("baseline")].iloc[0]
            best = r.iloc[0]
            gain = (base.MAE - best.MAE) / base.MAE * 100 if base.MAE else 0
            st.write(f"- **{g}**: the best model on the held-out period was **{fc['best']}** "
                     f"(MAE {best.MAE:.1f} L, MAPE {best['MAPE %']:.1f}%). Compared with the seasonal "
                     f"baseline MAE of {base.MAE:.1f} L, the change is {gain:+.1f}%.")
        dow = df.assign(day=df.date.dt.day_name()).groupby("day").sales_l.mean()
        if not dow.empty:
            st.write(f"- Average sales are highest on **{dow.idxmax()}** and lowest on **{dow.idxmin()}** "
                     f"in the selected data.")
        st.write(f"- {len(flagged)} stock variance records were flagged. These are candidates for "
                 f"checking (measurement error, spillage, leakage, recording errors) and should be "
                 f"validated by the station manager before conclusions are drawn.")

    # --- Decision Support
    recs = []
    with t[4]:
        st.caption("Reorder point = average daily sales x lead time + z x std dev x sqrt(lead time). "
                   "Order quantity fills the tank to capacity, allowing for expected demand during lead time.")
        for g in sel_grades:
            part = df[df.fuel_grade == g].sort_values("date")
            cur = float(part.closing_stock_l.iloc[-1])
            cap = float(part.tank_capacity_l.iloc[-1])
            avg = float(part.sales_l.mean())
            sd = float(part.sales_l.std() or 0)
            fut_avg = float(forecasts[g]["future"].mean()) if g in forecasts else avg
            rop = fut_avg * lead + z * sd * math.sqrt(lead)
            days_cover = cur / fut_avg if fut_avg else float("nan")
            qty = max(cap - cur + fut_avg * lead, 0) if cur <= rop else 0
            recs.append({"fuel_grade": g, "current_stock_l": round(cur), "forecast_daily_l": round(fut_avg),
                         "days_of_cover": round(days_cover, 1), "reorder_point_l": round(rop),
                         "order_now": cur <= rop, "suggested_order_l": round(min(qty, cap))})
        rec_df = pd.DataFrame(recs)
        for _, r in rec_df.iterrows():
            if r.order_now:
                st.error(f"{r.fuel_grade}: stock is at or below the reorder point. "
                         f"Suggested order: {r.suggested_order_l:,} L.")
            else:
                st.success(f"{r.fuel_grade}: stock is above the reorder point "
                           f"({r.days_of_cover} days of cover).")
        st.dataframe(rec_df, use_container_width=True)
        st.write("Priority anomalies to investigate")
        st.dataframe(flagged.sort_values("z_variance", key=abs, ascending=False).head(10),
                     use_container_width=True)

    # --- Reporting
    with t[5]:
        rep = (f"# Fuel Inventory Report\nGenerated: {datetime.now():%Y-%m-%d %H:%M}\n\n"
               f"Period: {df.date.min().date()} to {df.date.max().date()}\n"
               f"Records: {len(df)}\n\n## Replenishment recommendations\n{rec_df.to_markdown(index=False)}\n\n"
               f"## Flagged anomalies\n{len(flagged)} records flagged.\n") if not rec_df.empty else "No data."
        st.text_area("Report preview", rep, height=300)
        download_buttons(rep, {"recommendations": rec_df, "anomalies": flagged}, "fuel")


# ===========================================================================
# PROJECT 2: NIA EQUIPMENT MAINTENANCE
# ===========================================================================
def run_association_rules(df, cols, min_support, min_conf):
    from mlxtend.frequent_patterns import apriori, association_rules
    t = df.copy()
    t["month"] = pd.to_datetime(t["maintenance_date"]).dt.month_name().str[:3]
    use = [c for c in cols if c in t.columns] + ["month"]
    basket = pd.get_dummies(t[use].astype(str), prefix=use, prefix_sep="=").astype(bool)
    freq = apriori(basket, min_support=min_support, use_colnames=True)
    if freq.empty:
        return pd.DataFrame()
    rules = association_rules(freq, metric="confidence", min_threshold=min_conf)
    if rules.empty:
        return rules
    rules["antecedents"] = rules.antecedents.apply(lambda s: ", ".join(sorted(s)))
    rules["consequents"] = rules.consequents.apply(lambda s: ", ".join(sorted(s)))
    return rules[["antecedents", "consequents", "support", "confidence", "lift"]] \
        .sort_values("lift", ascending=False).round(3).reset_index(drop=True)


def unit_summary(df):
    d = df.copy()
    d["maintenance_date"] = pd.to_datetime(d["maintenance_date"])
    year_now = d.maintenance_date.dt.year.max()
    g = d.groupby("equipment_id").agg(
        equipment_type=("equipment_type", "first"),
        acquisition_year=("acquisition_year", "first"),
        n_repairs=("maintenance_date", "count"),
        total_cost=("repair_cost", "sum"),
        total_downtime=("downtime_days", "sum"),
        total_usage_hours=("usage_hours", "sum"),
        last_maintenance=("maintenance_date", "max"),
    ).reset_index()
    g["age"] = year_now - g.acquisition_year
    return g


def project_equipment():
    st.header("Equipment Maintenance Patterns and Utilization - NIA, Libertad del Sur")
    raw = load_data("equipment maintenance", EQUIP_COLS, demo_equipment, "equip")
    if raw is None:
        return
    df = raw.copy()
    df["maintenance_date"] = pd.to_datetime(df["maintenance_date"])
    st.sidebar.subheader("Filters")
    types = sorted(df.equipment_type.unique())
    sel_types = st.sidebar.multiselect("Equipment type", types, default=types)
    sites = sorted(df.project_site.dropna().unique())
    sel_sites = st.sidebar.multiselect("Project site", sites, default=sites)
    dmin, dmax = df.maintenance_date.min().date(), df.maintenance_date.max().date()
    dr = st.sidebar.date_input("Date range", (dmin, dmax), min_value=dmin, max_value=dmax, key="e_dr")
    if len(dr) == 2:
        df = df[(df.maintenance_date.dt.date >= dr[0]) & (df.maintenance_date.dt.date <= dr[1])]
    df = df[df.equipment_type.isin(sel_types) & df.project_site.isin(sel_sites)]
    if df.empty:
        st.warning("No data for the selected filters.")
        return

    st.sidebar.subheader("Model settings")
    min_sup = st.sidebar.slider("Min support", 0.01, 0.5, 0.05, 0.01)
    min_conf = st.sidebar.slider("Min confidence", 0.1, 1.0, 0.5, 0.05)
    rule_cols = st.sidebar.multiselect("Rule attributes",
                                       ["equipment_type", "maintenance_type", "failure_component", "project_site"],
                                       default=["equipment_type", "maintenance_type", "failure_component"])
    k = st.sidebar.slider("Number of clusters (k)", 2, 6, 3)

    t = st.tabs(["Data Exploration", "Data Mining Analysis", "Interactive Visualization",
                 "Interpretation and Insights", "Decision Support", "Reporting"])

    units = unit_summary(df)

    with t[0]:
        c = st.columns(4)
        c[0].metric("Maintenance records", f"{len(df):,}")
        c[1].metric("Equipment units", df.equipment_id.nunique())
        c[2].metric("Total repair cost", f"{df.repair_cost.sum():,.0f}")
        c[3].metric("Avg downtime (days)", f"{df.downtime_days.mean():.1f}")
        st.dataframe(df.head(50), use_container_width=True)
        st.dataframe(df.describe().T.round(2), use_container_width=True)
        st.write("Missing values per column")
        st.dataframe(df[EQUIP_COLS].isna().sum().rename("missing").to_frame())

    rules = pd.DataFrame()
    with t[1]:
        st.subheader("Association rule mining (Apriori)")
        try:
            rules = run_association_rules(df, rule_cols, min_sup, min_conf)
            if rules.empty:
                st.info("No rules found. Lower the minimum support or confidence.")
            else:
                st.write(f"Rules found: {len(rules)} (sorted by lift)")
                st.dataframe(rules.head(100), use_container_width=True)
        except ImportError:
            st.error("mlxtend is not installed. Run: pip install mlxtend")

        st.subheader("K-means clustering of equipment units")
        feats = ["n_repairs", "total_cost", "total_downtime", "total_usage_hours", "age"]
        if len(units) <= k:
            st.warning("Not enough equipment units for this k. Reduce k.")
            units["cluster"] = 0
            sil = db = float("nan")
        else:
            X = StandardScaler().fit_transform(units[feats].fillna(0))
            km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
            units["cluster"] = km.labels_
            sil = silhouette_score(X, km.labels_)
            db = davies_bouldin_score(X, km.labels_)
            c = st.columns(2)
            c[0].metric("Silhouette score", f"{sil:.3f}")
            c[1].metric("Davies-Bouldin index", f"{db:.3f}")
            ks = range(2, min(8, len(units) - 1) + 1)
            inertia = [KMeans(n_clusters=i, n_init=10, random_state=42).fit(X).inertia_ for i in ks]
            st.plotly_chart(px.line(x=list(ks), y=inertia, markers=True,
                                    labels={"x": "k", "y": "Inertia"}, title="Elbow method"),
                            use_container_width=True)
        profile = units.groupby("cluster")[feats].mean().round(1)
        profile["units"] = units.groupby("cluster").size()
        st.write("Cluster profiles (mean values)")
        st.dataframe(profile, use_container_width=True)

    with t[2]:
        m = df.assign(month=df.maintenance_date.dt.to_period("M").astype(str)) \
              .groupby("month").agg(repairs=("repair_cost", "count"), cost=("repair_cost", "sum")).reset_index()
        st.plotly_chart(px.bar(m, x="month", y="repairs", title="Repairs per month"), use_container_width=True)
        st.plotly_chart(px.line(m, x="month", y="cost", title="Repair cost per month"), use_container_width=True)
        fc = df.groupby(["equipment_type", "failure_component"]).size().reset_index(name="count")
        st.plotly_chart(px.bar(fc, x="equipment_type", y="count", color="failure_component",
                               title="Failure component by equipment type"), use_container_width=True)
        st.plotly_chart(px.scatter(units, x="total_usage_hours", y="n_repairs", color=units.cluster.astype(str),
                                   hover_data=["equipment_id", "equipment_type"],
                                   title="Equipment clusters: usage vs repairs"), use_container_width=True)
        uid = st.selectbox("Unit history", sorted(df.equipment_id.unique()))
        st.dataframe(df[df.equipment_id == uid].sort_values("maintenance_date"), use_container_width=True)

    with t[3]:
        top_comp = df.failure_component.value_counts()
        st.write(f"- The most frequently recorded component is **{top_comp.index[0]}** "
                 f"({top_comp.iloc[0]} records).")
        by_type = df.groupby("equipment_type").downtime_days.mean()
        st.write(f"- Average downtime is highest for **{by_type.idxmax()}** ({by_type.max():.1f} days).")
        if not rules.empty:
            r = rules.iloc[0]
            st.write(f"- Strongest rule by lift: **{r.antecedents} -> {r.consequents}** "
                     f"(support {r.support}, confidence {r.confidence}, lift {r.lift}). "
                     f"A lift above 1 means the items occur together more than expected by chance. "
                     f"Maintenance staff should confirm whether the rule makes practical sense.")
        for cl, row in profile.iterrows():
            st.write(f"- Cluster {cl}: {int(row.units)} units, on average {row.n_repairs} repairs, "
                     f"{row.total_usage_hours} usage hours, {row.total_downtime} downtime days.")

    with t[4]:
        d = df.sort_values(["equipment_id", "maintenance_date"]).copy()
        d["gap"] = d.groupby("equipment_id").maintenance_date.diff().dt.days
        gaps = d.groupby("equipment_id").gap.mean().rename("avg_days_between_service")
        due = units.merge(gaps, on="equipment_id", how="left")
        due["days_since_last"] = (df.maintenance_date.max() - due.last_maintenance).dt.days
        due["due_for_service"] = due.days_since_last >= due.avg_days_between_service.fillna(1e9)
        due["utilization_flag"] = np.where(due.total_usage_hours < due.total_usage_hours.quantile(0.25), "Under-utilized",
                                           np.where(due.total_usage_hours > due.total_usage_hours.quantile(0.75),
                                                    "High utilization", "Normal"))
        st.write("Units due for preventive maintenance (days since last service vs average interval)")
        st.dataframe(due[due.due_for_service][["equipment_id", "equipment_type", "days_since_last",
                                               "avg_days_between_service"]].round(0), use_container_width=True)
        st.write("Parts to consider stocking (most frequent components)")
        parts = df.failure_component.value_counts().head(5).rename_axis("component").reset_index(name="records")
        st.dataframe(parts, use_container_width=True)
        st.write("Utilization review")
        st.dataframe(due[["equipment_id", "equipment_type", "total_usage_hours", "utilization_flag"]],
                     use_container_width=True)
        high_cost = units.sort_values("total_cost", ascending=False).head(5)
        st.write("Highest repair cost units (review for rehabilitation or replacement)")
        st.dataframe(high_cost[["equipment_id", "equipment_type", "age", "n_repairs", "total_cost"]],
                     use_container_width=True)

    with t[5]:
        rep = (f"# Equipment Maintenance Report\nGenerated: {datetime.now():%Y-%m-%d %H:%M}\n\n"
               f"Records: {len(df)} | Units: {df.equipment_id.nunique()}\n\n"
               f"## Cluster profiles\n{profile.to_markdown()}\n\n"
               f"## Top rules\n{rules.head(10).to_markdown(index=False) if not rules.empty else 'None'}\n\n"
               f"## Units due for service\n{', '.join(due[due.due_for_service].equipment_id) or 'None'}\n")
        st.text_area("Report preview", rep, height=300)
        download_buttons(rep, {"rules": rules, "equipment_clusters": units, "service_due": due}, "equipment")


# ===========================================================================
# PROJECT 3: WATER GALLON DELIVERY
# ===========================================================================
def db_init():
    con = sqlite3.connect(DB_PATH)
    con.execute("""CREATE TABLE IF NOT EXISTS orders (
        order_id INTEGER PRIMARY KEY AUTOINCREMENT, order_datetime TEXT, customer_id TEXT,
        zone TEXT, gallons_ordered INTEGER, order_type TEXT, status TEXT)""")
    con.commit()
    con.close()


def db_add(customer, zone, gallons, otype):
    con = sqlite3.connect(DB_PATH)
    con.execute("INSERT INTO orders (order_datetime, customer_id, zone, gallons_ordered, order_type, status) "
                "VALUES (?,?,?,?,?,?)",
                (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), customer, zone, gallons, otype, "Pending"))
    con.commit()
    con.close()


def db_update_status(order_id, status):
    con = sqlite3.connect(DB_PATH)
    con.execute("UPDATE orders SET status=? WHERE order_id=?", (status, order_id))
    con.commit()
    con.close()


def db_load():
    con = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query("SELECT * FROM orders", con)
    con.close()
    return df


def rfm_segments(df, k):
    now = df.order_datetime.max() + pd.Timedelta(days=1)
    r = df.groupby("customer_id").agg(
        recency=("order_datetime", lambda x: (now - x.max()).days),
        frequency=("order_id", "count"),
        gallons=("gallons_ordered", "sum")).reset_index()
    if len(r) <= k:
        r["segment"] = "Not enough customers"
        return r, float("nan")
    X = StandardScaler().fit_transform(np.log1p(r[["recency", "frequency", "gallons"]]))
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
    r["cluster"] = km.labels_
    sil = silhouette_score(X, km.labels_)
    score = pd.DataFrame(X, columns=["r", "f", "g"]).assign(cluster=km.labels_).groupby("cluster") \
        .apply(lambda d: d.f.mean() + d.g.mean() - d.r.mean())
    ranked = score.sort_values(ascending=False).index.tolist()
    names = {}
    for i, cl in enumerate(ranked):
        if k == 3:
            names[cl] = ["Regular", "Occasional", "Lapsing / at risk"][i]
        else:
            names[cl] = f"Segment {i + 1} (rank {i + 1} of {k})"
    r["segment"] = r.cluster.map(names)
    return r, sil


def order_entry_tab():
    st.subheader("Place an order")
    with st.form("order_form", clear_on_submit=True):
        c = st.columns(4)
        customer = c[0].text_input("Customer code")
        zone = c[1].selectbox("Zone", ["Zone 1", "Zone 2", "Zone 3", "Zone 4"])
        gallons = c[2].number_input("Gallons", 1, 50, 2)
        otype = c[3].selectbox("Order type", ["Refill", "New gallon"])
        if st.form_submit_button("Submit order"):
            if customer.strip():
                db_add(customer.strip(), zone, int(gallons), otype)
                st.success("Order saved.")
            else:
                st.error("Customer code is required. Use a code, not a real name, to protect privacy.")
    st.subheader("Order queue")
    data = db_load()
    if data.empty:
        st.info("No orders yet.")
        return
    st.dataframe(data.sort_values("order_id", ascending=False), use_container_width=True)
    c = st.columns(3)
    oid = c[0].selectbox("Order ID", data.order_id.tolist())
    status = c[1].selectbox("New status", ["Pending", "Out for delivery", "Delivered", "Cancelled"])
    if c[2].button("Update status"):
        db_update_status(int(oid), status)
        st.rerun()


def project_water():
    st.header("Water Gallon Delivery Ordering and Demand Monitoring System")
    db_init()
    main = st.tabs(["Order Management", "Demand Dashboard"])
    with main[0]:
        order_entry_tab()
    with main[1]:
        water_dashboard()


def water_dashboard():
    src = st.sidebar.radio("Data source", ["Demo (synthetic) data", "Saved orders (database)", "Upload CSV"],
                           key="src_water")
    st.sidebar.download_button("Download CSV template", template_csv(WATER_COLS),
                               file_name="water_template.csv", key="tpl_water")
    if src == "Demo (synthetic) data":
        st.sidebar.warning("Synthetic data for testing only. Not real findings.")
        raw = demo_water()
    elif src == "Saved orders (database)":
        raw = db_load()
        if raw.empty:
            st.info("The database is empty. Add orders in Order Management or use demo data.")
            return
    else:
        up = st.sidebar.file_uploader("Upload order CSV", type="csv", key="up_water")
        if up is None:
            st.info("Upload a CSV that follows the template, or switch the data source.")
            return
        raw = pd.read_csv(up)
        missing = [c for c in WATER_COLS if c not in raw.columns]
        if missing:
            st.error(f"Missing required columns: {', '.join(missing)}")
            return
    df = raw.copy()
    df["order_datetime"] = pd.to_datetime(df["order_datetime"])
    df["date"] = df.order_datetime.dt.normalize()

    st.sidebar.subheader("Filters")
    zones = sorted(df.zone.dropna().unique())
    sel_zones = st.sidebar.multiselect("Zone", zones, default=zones, key="w_z")
    dmin, dmax = df.date.min().date(), df.date.max().date()
    dr = st.sidebar.date_input("Date range", (dmin, dmax), min_value=dmin, max_value=dmax, key="w_dr")
    if len(dr) == 2:
        df = df[(df.date.dt.date >= dr[0]) & (df.date.dt.date <= dr[1])]
    df = df[df.zone.isin(sel_zones)]
    if df.empty:
        st.warning("No data for the selected filters.")
        return

    st.sidebar.subheader("Model settings")
    horizon = st.sidebar.slider("Forecast horizon (days)", 3, 14, 7, key="w_h")
    k = st.sidebar.slider("Customer segments (k)", 2, 5, 3, key="w_k")
    lapse_days = st.sidebar.number_input("Lapsing if no order for (days)", 7, 120, 30)
    cap_rider = st.sidebar.number_input("Gallons per rider per day", 10, 200, 40)
    buffer = st.sidebar.slider("Stock buffer %", 0, 30, 10)

    t = st.tabs(["Data Exploration", "Data Mining Analysis", "Interactive Visualization",
                 "Interpretation and Insights", "Decision Support", "Reporting"])

    daily = df.groupby("date").gallons_ordered.sum().asfreq("D").fillna(0)

    with t[0]:
        c = st.columns(4)
        c[0].metric("Orders", f"{len(df):,}")
        c[1].metric("Customers", df.customer_id.nunique())
        c[2].metric("Total gallons", f"{df.gallons_ordered.sum():,}")
        c[3].metric("Pending", int((df.status == "Pending").sum()))
        st.dataframe(df.head(50), use_container_width=True)
        st.dataframe(df.describe().T.round(2), use_container_width=True)
        st.write("Missing values per column")
        st.dataframe(df[WATER_COLS].isna().sum().rename("missing").to_frame())

    with t[1]:
        st.subheader("Time-series forecasting of daily gallons ordered")
        fc = forecast_pipeline(daily, horizon)
        if fc is None:
            st.warning("At least 28 days of orders are needed for forecasting.")
        else:
            st.write(f"Best model: **{fc['best']}**")
            st.dataframe(results_table(fc), use_container_width=True)
        st.subheader("K-means customer segmentation (recency, frequency, gallons)")
        seg, sil = rfm_segments(df, k)
        if not math.isnan(sil):
            st.metric("Silhouette score", f"{sil:.3f}")
        if "cluster" in seg:
            st.dataframe(seg.groupby("segment").agg(customers=("customer_id", "count"),
                                                   avg_recency_days=("recency", "mean"),
                                                   avg_orders=("frequency", "mean"),
                                                   avg_gallons=("gallons", "mean")).round(1),
                         use_container_width=True)

    with t[2]:
        if fc:
            st.plotly_chart(forecast_chart(fc, "Daily gallons: actual and forecast"), use_container_width=True)
        z = df.groupby("zone").gallons_ordered.sum().reset_index()
        st.plotly_chart(px.bar(z, x="zone", y="gallons_ordered", title="Gallons by zone"), use_container_width=True)
        h = df.assign(dow=df.order_datetime.dt.day_name(), hour=df.order_datetime.dt.hour) \
              .pivot_table(index="dow", columns="hour", values="order_id", aggfunc="count")
        order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        h = h.reindex([d for d in order if d in h.index])
        st.plotly_chart(px.imshow(h, aspect="auto", title="Orders by day of week and hour"),
                        use_container_width=True)
        if "cluster" in seg:
            st.plotly_chart(px.scatter(seg, x="frequency", y="gallons", color="segment",
                                       hover_data=["customer_id", "recency"], title="Customer segments"),
                            use_container_width=True)

    with t[3]:
        if fc:
            r = fc["results"]
            base = r[r.Model.str.contains("baseline")].iloc[0]
            best = r.iloc[0]
            st.write(f"- The best model on the held-out period was **{fc['best']}** (MAE {best.MAE:.1f} gallons, "
                     f"MAPE {best['MAPE %']:.1f}%), compared with a baseline MAE of {base.MAE:.1f}.")
        dow = df.assign(day=df.order_datetime.dt.day_name()).groupby("day").gallons_ordered.sum()
        st.write(f"- Order volume is highest on **{dow.idxmax()}** and lowest on **{dow.idxmin()}** in the selected data.")
        zsum = df.groupby("zone").gallons_ordered.sum()
        st.write(f"- **{zsum.idxmax()}** has the largest share of gallons ({zsum.max() / zsum.sum():.0%}).")
        if "cluster" in seg:
            for name, n in seg.segment.value_counts().items():
                st.write(f"- {name}: {n} customers.")

    with t[4]:
        if fc:
            tomorrow = float(fc["future"].iloc[0])
            prep = math.ceil(tomorrow * (1 + buffer / 100))
            riders = math.ceil(prep / cap_rider)
            c = st.columns(3)
            c[0].metric("Forecast gallons tomorrow", f"{tomorrow:.0f}")
            c[1].metric("Gallons to prepare", prep)
            c[2].metric("Riders needed", riders)
            st.write("Forecast for the coming days")
            st.dataframe(fc["future"].round(0).rename("forecast_gallons").rename_axis("date").reset_index(),
                         use_container_width=True)
        st.write("Rider allocation guide (share of gallons by zone)")
        share = (df.groupby("zone").gallons_ordered.sum() / df.gallons_ordered.sum()).round(3) \
            .rename("share").reset_index()
        st.dataframe(share, use_container_width=True)
        lapsing = seg[seg.recency >= lapse_days][["customer_id", "recency", "frequency", "gallons"]] \
            if "recency" in seg else pd.DataFrame()
        st.write(f"Customers with no order in {lapse_days}+ days (follow-up list)")
        st.dataframe(lapsing.sort_values("recency", ascending=False), use_container_width=True)

    with t[5]:
        rep = (f"# Water Delivery Demand Report\nGenerated: {datetime.now():%Y-%m-%d %H:%M}\n\n"
               f"Orders: {len(df)} | Customers: {df.customer_id.nunique()} | Gallons: {df.gallons_ordered.sum()}\n\n"
               f"## Forecast\n{fc['future'].round(0).to_frame('gallons').to_markdown() if fc else 'Not enough data'}\n\n"
               f"## Lapsing customers\n{len(lapsing)} customers with no order in {lapse_days}+ days.\n")
        st.text_area("Report preview", rep, height=300)
        tables = {"daily_orders": daily.rename("gallons").rename_axis("date").reset_index(),
                  "customer_segments": seg, "lapsing_customers": lapsing}
        if fc:
            tables["forecast"] = fc["future"].rename("gallons").rename_axis("date").reset_index()
        download_buttons(rep, tables, "water")


# ===========================================================================
# Main
# ===========================================================================
def main():
    st.sidebar.title("Capstone Dashboards")
    choice = st.sidebar.selectbox("Project", [
        "1. Fuel Inventory (Gasoline Stations)",
        "2. Equipment Maintenance (NIA)",
        "3. Water Gallon Delivery"])
    st.sidebar.markdown("---")
    if choice.startswith("1"):
        project_fuel()
    elif choice.startswith("2"):
        project_equipment()
    else:
        project_water()


if __name__ == "__main__":
    main()
