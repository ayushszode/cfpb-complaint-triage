# Power BI report: Complaint triage monitoring

Power BI cannot run the Python model. Python scores the complaints and saves the results
(`out/scored_complaints.csv`), and Power BI reads that file. Build this in Power BI Desktop (Windows).

## 1. Load the data (Power Query)

Get data > Text/CSV, then load:

| Table | File | Use |
|---|---|---|
| `scored_complaints` | `out/scored_complaints.csv` | main table, one row per complaint |
| `monthly_summary` | `out/monthly_summary.csv` | optional, pre-counted by month |

In Power Query set the types: `date_received` and `month` = Date, `p_high` = Decimal number,
`flagged` and `baseline_flag` = Whole number, everything else = Text. Do not remove the
`split` column: it says whether a row was used for training, validation or testing.

**Important:** every performance number (recall, precision) must be shown for `split = "test"` only.
Rows in `train` were seen by the model, so they look better than they should. Put a page-level
filter `split is test` on the model performance page and say so on the page.

## 2. Model (star schema)

Create two small tables, then relate them to `scored_complaints`:

```DAX
dim_date =
ADDCOLUMNS (
    CALENDAR ( MIN ( scored_complaints[date_received] ), MAX ( scored_complaints[date_received] ) ),
    "Year", YEAR ( [Date] ),
    "Month start", DATE ( YEAR ( [Date] ), MONTH ( [Date] ), 1 ),
    "Month", FORMAT ( [Date], "MMM yyyy" )
)
```
Mark `dim_date` as a date table (Table tools > Mark as date table, column `Date`).
For `dim_product_group`, use Power Query: reference `scored_complaints`, keep only
`product_group`, remove duplicates.

Relationships (one to many, single direction):
- `dim_date[Date]` to `scored_complaints[date_received]`
- `dim_product_group[product_group]` to `scored_complaints[product_group]`

## 3. Measures (create a `_Measures` table and keep them there)

```DAX
Complaints = COUNTROWS ( scored_complaints )

Flagged = CALCULATE ( [Complaints], scored_complaints[flagged] = 1 )

Flag rate = DIVIDE ( [Flagged], [Complaints] )

True high risk = CALCULATE ( [Complaints], scored_complaints[risk_true] = "high" )

Caught high risk =
CALCULATE ( [Complaints], scored_complaints[risk_true] = "high", scored_complaints[flagged] = 1 )

Recall (model) = DIVIDE ( [Caught high risk], [True high risk] )

Precision (model) = DIVIDE ( [Caught high risk], [Flagged] )

Caught by keyword rule =
CALCULATE ( [Complaints], scored_complaints[risk_true] = "high", scored_complaints[baseline_flag] = 1 )

Recall (keyword rule) = DIVIDE ( [Caught by keyword rule], [True high risk] )

Complaints last year = CALCULATE ( [Complaints], SAMEPERIODLASTYEAR ( dim_date[Date] ) )

Change vs last year = DIVIDE ( [Complaints] - [Complaints last year], [Complaints last year] )

Complaints, rolling 3 months =
CALCULATE ( [Complaints], DATESINPERIOD ( dim_date[Date], MAX ( dim_date[Date] ), -3, MONTH ) )

Average high-risk score = AVERAGE ( scored_complaints[p_high] )
```

## 4. Report pages

1. **Overview**: cards for Complaints, Flagged, Flag rate. Line chart of Complaints and Flagged by
   `dim_date[Month start]`. Bar chart of Complaints by `dim_product_group[product_group]`.
   Slicers for year and product group.
2. **Model performance (test only)**: cards for Recall (model), Recall (keyword rule), Precision (model).
   Clustered bar comparing the two recall measures by product group. A matrix with `risk_true` on rows and
   `risk_pred` on columns showing Complaints (the confusion matrix). Page filter: `split` is `test`.
3. **Review queue**: table of `p_high`, `product_group`, `issue`, `narrative_snippet`, sorted by `p_high`
   descending, filtered to `flagged = 1`. Add data bars on `p_high`. Slicers for product group and month.
   Add a drill-through from the Overview bar chart (product group) to this page.
4. **Method and data quality**: a text box listing the data source, how many complaints were kept
   (only those with text), how the risk labels were defined, the flag cut-off and why, and the limits
   (US data, labels are a proxy, a person checks every flag). Add a small table defining each measure.

## 5. Checks before you show it

- Total Complaints equals the row count of `scored_complaints.csv` (50,000 in the real run).
- With `split = "test"`, the real run should show: 7,500 complaints, 190 true high risk, 170 caught
  (Recall (model) 89.5%), 3,270 false alarms (precision 4.9%), keyword rule recall 70.5%. If your
  numbers differ, the report filter or a relationship is wrong; these match `out/metrics.json`.
- No performance number is shown for train or validation rows.
- Take screenshots of pages 1 to 3 for your GitHub README.
