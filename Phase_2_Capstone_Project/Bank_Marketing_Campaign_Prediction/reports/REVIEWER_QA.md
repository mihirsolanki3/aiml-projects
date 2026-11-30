# Reviewer Defense Q&A (Day 5 — Part D)

Concise, evidence-backed answers to the six practitioner questions from the Day 5 Capstone Guide.

---

### 1. What is your baseline, and how much did your model actually beat it by?
* **Trivial baseline (majority class):** `0.5000` Test ROC-AUC (`20.00%` top-20% capture).
* **Strong baseline (scaled + one-hot Logistic Regression on all 15 pre-call features):** `0.7722` Test ROC-AUC. A comparable top-20% capture result was not recorded for this baseline.
* **Final Tuned Random Forest:** `0.7977` Test ROC-AUC (`60.87%` top-20% capture).
* **Actual improvement over the strong baseline:** **`+0.0255` ROC-AUC**. The final model captures **`60.87%`** of subscribers in the top 20% of leads; a comparable baseline capture result was not recorded.

---

### 2. Is that improvement bigger than the variation you get from reshuffling your data?
* **Split-to-split noise measured on Day 2 (5 random 80/20 splits):** Random Forest spread = `0.0157` (`0.7737` to `0.7894`); Logistic Regression spread = `0.0241`.
* **Comparing gains against noise:**
  * The final model's **total gain over the strong baseline (`+0.0255`)** exceeds both the RF spread (`0.0157`) and LR spread (`0.0241`), and RF beat LR in **5 out of 5** random splits (`+0.0178` mean gap).
  * However, the **Day 4 tuning gain alone (`+0.0133`, from `0.7844` to `0.7977`)** is **smaller** than the `0.0157` split noise. We report that openly: the observed tuning gain is not larger than split variation, so this run does not establish a robust tuning benefit.

---

### 3. Where is your model wrong, and is it wrong in a pattern?
* **Yes — strongly patterned by campaign base rate.** Overall test error at a `0.50` threshold is `15.53%` (`1,404 / 9,043`).
* **Worst slices ($N \ge 30$):** `month='oct'` (`53.42%`, $N=146$), `age_band='60+'` (`51.60%`, $N=219$), `month='dec'` (`50.00%`, $N=36$), `month='mar'` (`44.19%`, $N=86$), `pdays` 1–90 (`43.28%`, $N=134$), `job='student'` (`41.11%`, $N=180$), and `poutcome='success'` (`34.64%`, $N=306$).
* **Best slices:** `contact='unknown'` (`4.06%`, $N=2,634$), `housing='yes'` (`9.38%`, $N=4,948$), and `month='may'` (`9.87%`, $N=2,704$).
* **Tested explanation:** Training counts were 592 for October, 969 for age 60+, and 758 for students, so simple under-representation is not established. In these three slices, model error exceeds the within-slice majority-only error (October 53.42% vs 43.84%; age 60+ 51.60% vs 42.92%; students 41.11% vs 27.78%). Class balance alone is insufficient; the precise cause needs further investigation.

---

### 4. What decision did you make that you are least confident about?
* **Using an 80/20 stratified random split instead of a time-based split.** The dataset spans May 2008 – November 2010, and rows are ordered roughly chronologically, but the CSV omits the calendar year. Because exact year boundaries cannot be reconstructed without guessing, we chose a stratified random split. *How I would verify:* Obtain the internal CRM timestamped extract and re-run evaluation on a strict out-of-time holdout (e.g., all 2010 campaigns as test).

---

### 5. What would you do differently if you started again on Monday?
* **Skip hand-crafted interaction ratios on Day 3 and immediately test a gradient-boosted baseline + calibration check.** Our 6 hand-engineered features produced individual 5-fold CV deltas within `±0.0017` (pure noise for Random Forest), because decision trees already partition axis-aligned interactions. Spending Day 3 testing richer external/domain signals or probability calibration for top-decile precision would have yielded more insight sooner.

---

### 6. If this went into production tomorrow, what would break first?
* **Two concrete failure modes:**
  1. **Schema / unseen category drift or `duration` accidental pass-through:** If an upstream CRM export changes `"admin."` formatting or includes post-call `duration`, naive scripts break or leak. *(Mitigated in `predict.py` via explicit `REQUIRED_RAW_COLUMNS` validation, automatic `duration` stripping, and `OneHotEncoder(handle_unknown='ignore')`).*
  2. **Stale `TRAIN_JOB_MEDIANS` and macro interest-rate drift:** Our model was trained on 2008–2010 Portuguese bank balances (`TRAIN_JOB_MEDIANS` ~340–780 EUR) during a financial crisis. In 2026 inflation/rate environments, `balance_relative_to_job` and `is_peak_month` promotional calendars will shift silently, degrading top-20% precision without throwing a code error. Production requires scheduled monthly recalibration and lift monitoring.
