# Capstone Project 1: Data Mining Dashboards

One Streamlit app with three projects:

1. **Analysis of Fuel Inventory Patterns and Stock Levels in Gasoline Stations Using Data Mining**
2. **Discovering Equipment Maintenance Patterns and Utilization in the National Irrigation Administration (NIA), Libertad del Sur Using Data Mining**
3. **Development of a Water Gallon Delivery Ordering and Demand Monitoring System for Daily Order Management**

Each project has the six required modules: Data Exploration, Data Mining Analysis, Interactive Visualization, Interpretation and Insights, Decision Support, and Reporting.

## How to run

```bash
python -m venv venv
venv\Scripts\activate          # Windows  (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt
streamlit run app.py
```

The app opens at http://localhost:8501. Use the sidebar to choose a project.

## Data

- **Demo (synthetic) data** is generated inside the app so you can test everything. It is made up and is NOT real findings. Do not use it in your results chapter.
- **Upload CSV**: use the "Download CSV template" button in the sidebar for the exact columns, then upload your real data (after getting permission from the data owner).
- Project 3 can also read orders saved in the app's SQLite database (`water_orders.db`, created on first run).

### Required columns

| Project | Columns |
| --- | --- |
| Fuel | date, fuel_grade, opening_stock_l, delivery_l, sales_l, closing_stock_l, tank_capacity_l, price_per_l |
| Equipment | equipment_id, equipment_type, acquisition_year, maintenance_date, maintenance_type, failure_component, repair_cost, downtime_days, usage_hours, project_site |
| Water | order_id, order_datetime, customer_id, zone, gallons_ordered, order_type, status |

## Data mining techniques used

| Project | Primary | Complementary |
| --- | --- | --- |
| Fuel | Time-series forecasting: seasonal naive baseline, Holt-Winters, Random Forest (MAE, RMSE, MAPE on a time-based holdout) | Anomaly detection: Isolation Forest + z-score on stock variance |
| Equipment | Association rules: Apriori (support, confidence, lift) | K-means clustering (silhouette, Davies-Bouldin, elbow) |
| Water | Time-series forecasting (same pipeline) | K-means on recency, frequency, gallons |

Holt-Winters needs `statsmodels`; if it is missing, the app still runs with the other models.

## Project 3: ordering module

The **Order Management** tab lets staff add orders (customer code, zone, gallons, type) and update their status (Pending, Out for delivery, Delivered, Cancelled). Use customer codes, not real names, to protect privacy (Data Privacy Act of 2012, RA 10173). The ordering module is the data capture layer; the demand dashboard is the data mining part.

## Notes

- Decision Support settings (lead time, service level, rider capacity, buffer) are adjustable in the sidebar. Check the defaults with your partner organization.
- Reports can be downloaded as Markdown and CSV from the Reporting tab.
- This is a starter app for Capstone 1. Replace the demo data with real data, tune the models, and have the owners validate the flagged anomalies, rules, and segments.
