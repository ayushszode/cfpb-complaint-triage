# Complaint triage: NLP on public consumer financial complaints

A small system that reads consumer complaint text and ranks complaints that may need urgent
human review (for example fraud or identity theft) above routine ones (for example a billing
question). It is a triage aid for a person to check, not a tool that decides legal issues.

- **Data:** public CFPB Consumer Complaint Database (US). Only complaints where the consumer chose
  to share their text have a narrative, so only those are used.
- **Two outputs per complaint:** a risk group (high / medium / low) and a product group.
- **Method:** keyword baseline vs TF-IDF + logistic regression. Trained on earlier complaints,
  tested on later ones. The flag cut-off is chosen on validation data and applied unchanged to test data.
- **Outputs:** metrics, error examples, a web dashboard, a Streamlit app, and files for a Power BI report.

**Live app:** https://cmjlpstakoskkgsxoegw2q.streamlit.app

![Project overview](docs/pipeline.png)

![Results dashboard](docs/dashboard.png)

The dashboard is a single web page: open `dashboard/index.html` in a browser (it works offline and follows
light or dark mode).

## Status

| Part | State |
|---|---|
| Data prep, labelling, training, evaluation, tests (18) | Done, run on the real CFPB data. Results below, in `out/metrics.json` |
| Web dashboard (`dashboard/index.html`) | Built and checked in a real browser (light, dark, phone width, hover, keyboard) |
| Streamlit app (`app.py`) | Live on Streamlit Community Cloud: https://cmjlpstakoskkgsxoegw2q.streamlit.app (screenshot below; it can take a few seconds to wake up). The code paths were also tested against the real trained models with a stand-in for Streamlit |
| Power BI report | Not built. `powerbi/POWER_BI_GUIDE.md` has the data model, DAX and pages |

## How to run

```
pip install -r requirements.txt          # Python 3.11 or newer

# 1. Make a sample. These are the two CFPB narrative exports used in the real run.
python 01_prepare.py --input CCDB_Export_4_November_2022_through_August_2023.csv \
                             CCDB_Export_5_September_2023_through_March_2024.csv \
                     --out-dir out --sample 50000 --keep-frac 0.15

# 2. Review out/issue_mapping_template.csv (optional), then add the labels
python 02_label.py --input out/sample.csv.gz --mapping out/issue_mapping_template.csv

# 3. Train, evaluate and export
python 03_train.py --labelled out/labelled.csv.gz --out-dir out --models-dir models

# 4. Run the app, and rebuild the web dashboard from the result files
streamlit run app.py
python dashboard/build_dashboard.py

# Tests (use made-up data, not real complaints)
pip install -r requirements-dev.txt
python -m pytest
```

**Data.** The main "complaints.csv" download from
https://www.consumerfinance.gov/data-research/consumer-complaints/ has NO complaint text. The text is
only in the "Narratives Archive" exports (linked from the same page, a few months per file).
Export 4 and 5 hold 1,933,027 complaints, of which 702,905 have a narrative. The data files are not
in this repository (they are large and published by the CFPB); download them yourself.

## Step 2: check the labels yourself

The risk group is **our definition**, built from the product and issue the consumer picked.
`02_label.py` uses keyword rules in `triage/labels.py` (fraud, theft and unauthorised activity = high;
disputes, errors, billing and collection pressure = medium; everything else = low).
Open `out/issue_mapping_template.csv`, look at the most common issues, and fill the `risk_group` column
for any pair you want to set yourself. Filled rows override the rules. Note why you changed it.
The script prints the top issues in the high group so you can check they make sense.

## What gets saved

| File | Contents |
|---|---|
| `out/metrics.json` | all test results, split dates, cut-off |
| `out/confusion_risk_test.csv` | confusion matrix on test data |
| `out/top_terms_risk.csv` | words that push towards each risk group |
| `out/error_examples.csv` | missed high-risk complaints and false alarms. Read these |
| `out/scored_complaints.csv` | every complaint with its score and flag (Power BI fact table). Generated, not in the repo |
| `out/monthly_summary.csv` | counts by month, split and product group |
| `models/*.joblib`, `models/threshold.json` | trained models (about 10 MB), the flag cut-off and the review-tier cut-offs |

## Streamlit app

![Review queue tab of the Streamlit app](docs/app_review_queue.png)

*The Review queue tab on the hosted app: the 200 highest-scoring test complaints, with the true label shown beside each score. The score ranks complaints; it is not a verdict.*

`streamlit run app.py` has three tabs: rate a pasted complaint, a review queue of the highest-scoring test
complaints, and how it works. Instead of a hard yes or no, the app shows a **review priority** (top 2%,
top 5%, top 10%, low priority, not flagged) and what each tier achieved on the test set, because the model
works best as a ranking. If the saved model cannot be loaded (usually a scikit-learn version difference),
it says so and shows the retrain command. The hosted copy uses `requirements.txt` (scikit-learn pinned to the
version the models were trained with) and `out/review_queue_test.csv`, the 1,000 highest-scoring test complaints.

## Power BI

See `powerbi/POWER_BI_GUIDE.md` for the data model, DAX measures and four report pages.

## Limits

- The data is US. UK firms work under FCA rules, so this shows a method, not a UK compliance tool.
- Each complaint has one product and one issue chosen by the consumer. The risk labels come from our
  mapping, so the model learns our definition of risk, not an official one.
- Only complaints with shared text are used, and the text has redaction marks (XXXX).
- Never use company response fields as inputs: they come after the complaint.
- The test set is the newest 15% by date. Results may be different on other periods.
- The saved models in `models/` were trained with scikit-learn 1.9.1. If your version is different and the
  app cannot load them, just retrain (about 2 minutes, no downloads needed):
  `python 03_train.py --labelled out/labelled.csv.gz --out-dir out --models-dir models`, then check that
  `out/metrics.json` shows about the same numbers as the Results section below.

## Results (real run, CFPB narratives archive, Nov 2022 to Mar 2024)

Data: 1,933,027 complaints in the two archive exports; 702,905 with a narrative; a random sample of
50,000 with text of 50+ characters. Split by date: train 35,000 (Nov 2022 to mid Nov 2023),
validation 7,500, test 7,500 (2 Feb to 31 Mar 2024). The test set has 190 high-risk complaints (2.5%).
All numbers below are on the TEST split and come from `out/metrics.json`.

**Task:** from the complaint text alone, find complaints about fraud, identity theft or unauthorised
activity ("high risk"). Label = our rule on the Issue / Sub-issue the consumer picked (3.0% of the sample).

| Measure (test data) | Keyword rule | Model |
|---|---|---|
| Share of all complaints flagged | 29.7% | 29.7% (same size, for a fair comparison) |
| Recall, high risk | 70.5% | 78.9% |
| Precision-recall AUC (ranking quality) | n/a | 0.205 (a random ranking scores 0.025) |
| Cut-off for 90% recall (chosen on validation) | n/a | flags 45.9% of complaints, recall 89.5% on test, precision 4.9% |

If staff read only the highest-scored complaints, the share that really are high risk (precision) is:

| Read the top | Complaints | Precision | Better than reading at random |
|---|---|---|---|
| 2% | 150 | 26.7% | 10.5 times |
| 5% | 375 | 19.5% | 7.7 times |
| 10% | 750 | 12.8% | 5.1 times |

Other results: risk group (low / medium / high) macro-F1 0.568; product group macro-F1 0.625.
Tuning the model strength `C` on validation data made no real difference (validation PR-AUC 0.19 to 0.24).

### What these numbers mean (and do not mean)

- The model ranks better than a keyword rule, but it is a **triage aid, not an accurate fraud detector**.
  Catching 90% of high-risk complaints costs flagging almost half of all complaints, so the
  useful way to use it is a ranked review queue (the top few percent), not a hard yes / no.
- The main limit is the label. It is the category the consumer clicked, not what the text says.
  Many people write "I am a victim of identity theft" but file under "Incorrect information on your
  report", which our rule counts as not high risk. Of the 3,270 false alarms on the test set, 34% mention
  fraud or identity-theft words, against 10.5% of the complaints the model did not flag. So part of the
  "false alarm" count is the label being too narrow, not the model being wrong. About two thirds of
  false alarms do not mention those words, so the model also makes real errors.
  I did not hand-label complaints, so I cannot say how much of the precision gap this explains.
- On the test set, credit reporting is 72% of complaints but only 0.7% of them (37 of 5,440) are
  high risk, so a flag there is rarely right (the model flags 40% of them at the 90% recall cut-off).
  Money transfer is the opposite (59 of 121, or 49%, are high risk).
- The model reads the text only. Product and issue fields are not inputs.
