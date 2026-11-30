# 🏦 Bank Marketing Campaign Prediction — Phase 2 Capstone

**CodeTrade AI/ML Internship · Phase 2 · Week 9 (Days 41–45 of 120)**  
**Author:** Mihir Solanki  
**Dataset:** Portuguese Retail Bank Telemarketing (`bank-full.csv`, 45,211 calls × 17 columns; 11.70% positive)  
**Final Result:** **0.7977 Test ROC-AUC** (`+0.0255` over Strong Logistic Regression Baseline `0.7722`; `-0.0023` from `0.8000` Day 1 target) | **60.87% Top-20% Subscriber Capture Rate** (**4.38×** Top-Decile Lift)

---

## 📋 Framing Template (Day 1 + Day 3 Part F Update)

| Field | Specification |
| :--- | :--- |
| **PROBLEM** | Help bank marketing managers identify which retail banking clients are most likely to subscribe to a term deposit when contacted, so call center agents focus limited outreach hours on high-intent leads rather than dialing at random. |
| **DECISION** | Outbound call center supervisors sort daily lead lists by predicted subscription probability and dial strictly the **top 20% highest-scoring clients** under the revised capacity rule; selected high-error segments are flagged for senior review. |
| **USER** | Outbound telemarketing campaign planners and call center operations supervisors. |
| **TARGET** | `y` — binary indicator (`yes` = 1, `no` = 0) recording whether the contacted client subscribed to a term deposit. |
| **UNIT** | One outbound phone call made to a retail banking client during a campaign wave. |
| **METRIC** | **ROC-AUC** (primary ranking metric across imbalanced 88.3/11.7 classes) and **Top-20% Capture Rate / Decile Lift** (Part F operational capacity metric). |
| **BASELINE** | Trivial Majority Class: **0.5000** ROC-AUC. Strong Baseline (Scaled + One-Hot Logistic Regression on 15 pre-call features): **0.7722** ROC-AUC. A comparable top-20% capture result was not recorded for this baseline. |
| **GOOD ENOUGH** | **ROC-AUC ≥ 0.8000** (Day 1) and **Top-20% Capture Rate ≥ 50.0%** (Day 3 Part F). |
| **FAILURE** | Validation ROC-AUC `< 0.6500` after feature engineering without leaky features, or Top-20% Capture Rate `< 30.0%` (`< 1.5×` lift). |

---

## Dataset provenance

The dataset is the **Bank Marketing** collection from the UCI Machine Learning Repository (Moro, S., Cortez, P., & Rita, P., 2014). It was collected by a Portuguese banking institution and records telephone direct-marketing campaigns conducted from May 2008 through November 2010. Each row is one outbound phone call; `y` records whether the client subscribed to a term deposit. Known limitations include post-call `duration` leakage, `pdays=-1` as a sentinel, agent-recorded `unknown` categories, no unique client identifier, and no complete year stamp in this CSV.

## 🚀 Quickstart — Run From a Fresh Clone

```bash
# 1. Install pinned dependencies
pip install -r requirements.txt

# 2. Run batch inference on the included sample inference file (25 clients, no target/duration)
python predict.py --input data/sample_inference_input.csv --output outputs/sample_predictions.csv
```

* `predict.py` loads [`outputs/models/final_model.joblib`](outputs/models/final_model.joblib), strips `duration`/`y` if accidentally present, computes the exact Day 3 pre-call features via [`src/features.py`](src/features.py), and outputs a ranked call queue with `predicted_prob_yes`, `call_rank`, `priority_tier`, and `senior_review_flag`.

---

## 📊 Final Results & Honest Comparison

All models were evaluated on the exact same held-out 20% stratified test set (`9,043` calls: `1,058` subscribers, `7,985` non-subscribers, `random_state=42`). **`duration` (call length) is strictly excluded** from every model because it is unknown before dialing (post-call leakage sanity ceiling: `0.8069` AUC).

| Model / Benchmark | Features | Test ROC-AUC | vs. Strong Baseline | Top-20% Capture |
| :--- | :---: | :---: | :---: | :---: |
| Trivial Baseline (Majority Class) | 0 | 0.5000 | — | 20.00% |
| **Strong Baseline (Logistic Regression Pipeline)** | 15 pre-call | **0.7722** | **—** | Not recorded |
| Untuned Random Forest (Day 2) | 15 pre-call | 0.7894 | +0.0172 | Not recorded |
| Untuned Random Forest + Feature Eng. (Day 3) | 22 pre-call | 0.7844 | +0.0122 | 60.30% |
| **Final Tuned Random Forest (Day 4 Champion)** | **22 pre-call** | **0.7977** | **+0.0255** | **60.87%** |
| Day 1 `GOOD ENOUGH` Target | — | 0.8000 | +0.0278 | ≥ 50.00% |

* **Gap to Day 1 Target:** **`-0.0023` ROC-AUC** (`0.7977` vs `0.8000` — **99.2%** of the distance from trivial covered).
* **Part F Operational Target:** **Exceeded** (`60.87%` vs `50.00%` target; **4.38×** lift in the top 10% decile).
* **Noise Audit:** Day 4 tuning gain (`+0.0133`, `0.7844 → 0.7977`) is **inside** Day 2's 5-split noise spread (`0.0157` for RF; `0.0241` for LR), showing that this tuning gain was not larger than the observed split variation.

---

## 🔍 Error Analysis Highlight

Overall test error at `0.50` threshold is **15.53%** (`1,404 / 9,043`), with a **5.41× disparity** across campaign months ($N \ge 30$):
* **Hardest Slices:** `month='oct'` (`53.42%`, $N=146$), `age_band='60+'` (`51.60%`, $N=219$), `month='dec'` (`50.00%`, $N=36$), `month='mar'` (`44.19%`, $N=86$), `pdays_band='1-90'` (`43.28%`, $N=134$), `job='student'` (`41.11%`, $N=180$), and `poutcome='success'` (`34.64%`, $N=306$).
* **Easiest Slices:** `contact='unknown'` (`4.06%`, $N=2,634$), `housing='yes'` (`9.38%`, $N=4,948$), `month='may'` (`9.87%`, $N=2,704$).
* **Why & Mitigation:** Training counts do not establish simple under-representation. In October, age 60+, and student slices, model error exceeds the within-slice majority-only error, so class balance alone is not a sufficient explanation. `predict.py` sets `senior_review_flag=True` for selected peak months, previous-success outcomes, age 60+, and student leads. This proposed routing rule still needs a shadow test.

---

## Dataset and reproducibility

The full training file is stored at `data/bank-full.csv` and should be included in the Git repository (4.6 MB). The `.gitignore` explicitly allows this file and the inference sample while ignoring other CSV files. All five canonical notebooks under `notebooks/` read from this same path. `data/sample_inference_input.csv` is a 25-row inference smoke-test file without `y` or `duration`. **Important:** its 25 rows are drawn from the original UCI dataset (verified against the source file), so it tests the CLI and preprocessing path but is not evidence of performance on genuinely new clients. Obtain a genuinely new CRM export for that test.

For a fresh checkout, run:

```bash
git clone <YOUR_REPOSITORY_URL> bank-marketing-capstone
cd bank-marketing-capstone
python -m pip install -r requirements.txt
python predict.py --input data/sample_inference_input.csv --output outputs/sample_predictions.csv
```

The portable submission ZIP intentionally omits `.git` history to keep the download smaller. After extracting it, initialize or copy the project into your GitHub repository, commit all files (including `data/bank-full.csv`), push, and then repeat the commands above from a genuinely fresh clone. The local review repository used for this audit had no GitHub remote configured.

## 📁 Repository Index

```
cp2/
├── predict.py                          # Standalone CLI inference script
├── requirements.txt                    # Pinned Python dependencies
├── README.md                           # Project overview, quickstart & final results
├── DECISION_LOG.md                     # Running log of all Days 1–4 decisions & trade-offs
├── RETROSPECTIVE.md                    # Day 5 honest retrospective
├── src/
│   ├── __init__.py
│   ├── features.py                     # Shared pre-call feature engineering (duration excluded)
│   └── utils.py                        # Evaluation & auditing helpers
├── notebooks/
│   ├── Day_01_Scoping_Bank_Marketing.ipynb
│   ├── Day_02_First_Model_Bank_Marketing.ipynb
│   ├── Day_03_Feature_Engineering_Bank_Marketing.ipynb
│   ├── Day_04_Tuning_and_Error_Analysis_Bank_Marketing.ipynb
│   └── Day_05_Handover_and_Presentation.ipynb
├── reports/
│   ├── FINAL_REPORT.pdf                # Two-page final technical report
│   ├── FINAL_REPORT.md                 # Editable report source
│   ├── PRESENTATION_SLIDES.pptx        # Five-slide presentation deck
│   ├── PRESENTATION_SLIDES.md          # Slide outline & speaker notes
│   ├── REVIEWER_QA.md                  # Answers to the 6 reviewer defense questions
│   └── SUBMISSION_AUDIT.md             # Requirement coverage, verification and remaining caveats
│   └── PEER_REVIEW_QUESTIONS.md        # 4-point repo self-audit & 3 peer questions
├── data/
│   ├── .gitkeep
│   ├── sample_inference_input.csv          # 25-row inference smoke-test sample (from source dataset)
│   └── bank-full.csv                   # Full raw dataset required to rerun training
└── outputs/
    ├── models/final_model.joblib       # Serialized champion pipeline
    └── plots/                          # Saved diagnostic figures
```
