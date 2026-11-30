# Bank Marketing Campaign Prediction — 5-Minute Defense Presentation

**Target Duration:** 5 Minutes Strictly (5 Concise Slides · ~60 Seconds Per Slide)  
**Cut List Enforced:** Zero week-by-week history, zero textbook Random Forest explanations, zero decorative charts.

---

## Slide 1 (Minute 1): The Business Problem & Decision
* **Who Uses It:** Outbound telemarketing campaign planners and call center supervisors.
* **The Problem:** The bank dials thousands of retail clients to offer term deposits, but 88.3% decline—wasting finite agent hours on unprioritized call lists.
* **The Decision Changed:** Instead of dialing randomly, supervisors sort daily leads from highest to lowest subscription likelihood. Under the revised **top-20% call-capacity rule**, agents can only dial the **top 20% of clients**, making top-tier ranking essential to protect deposit volume.

> *Speaker Note (~55s):* Start strictly with the business reality—no ML jargon. Frame the strict top-20% call-capacity cap so the audience immediately understands why ranking matters.

---

## Slide 2 (Minute 2): What We Built & What We Compared Against
* **What We Built:** A duration-excluded Random Forest pipeline trained on 36,168 historical calls (22 pre-call demographic, balance, and campaign-history features), evaluated on 9,043 held-out calls.
* **Crucial Integrity Guard:** Excluded `duration` (call length)—known only *after* a call ends. Including it fakes `0.8069` AUC on data unavailable at dialing time.
* **What We Compared Against:**
  1. Trivial Majority-Class Floor: `0.5000` ROC-AUC (`20.0%` top-20% capture).
  2. **Strong Baseline (Scaled + One-Hot Logistic Regression):** `0.7722` ROC-AUC. A comparable top-20% capture figure was not recorded for this baseline.

> *Speaker Note (~55s):* State the model in one sentence. Emphasize that we measured against a genuine strong Logistic Regression baseline, not a 0.5000 dummy classifier.

---

## Slide 3 (Minute 3): The Result — Honest Numbers & Top-20% Impact
| Model | Test ROC-AUC | vs. Strong Baseline | Top-20% Capture Rate |
| :--- | :---: | :---: | :---: |
| Strong Baseline (Logistic Regression) | 0.7722 | — | Not recorded |
| **Final Tuned Random Forest** | **0.7977** | **+0.0255** | **60.87%** *(4.38× Top-Decile Lift)* |
| Day 1 Target (`GOOD ENOUGH`) | 0.8000 | +0.0278 | ≥ 50.00% |

* **Honest Gap:** Reached **0.7977** vs **0.8000** target (`-0.0023` gap; 99.2% covered). Tuning gain (`+0.0133`) is within our Day 2 split-to-split noise (`0.0157`), showing that this tuning gain was not larger than the observed split variation.
* **The One Chart:** `outputs/plots/plot_10_day3_gains_and_importance.png` — *By dialing just the top 20% of model-ranked leads, the bank captures **60.87%** of all term deposit subscribers.*

> *Speaker Note (~65s):* Point to the Cumulative Gains chart. One sentence explains it. State the `0.0023` gap and the noise comparison honestly.

---

## Slide 4 (Minute 4 — The One People Remember): Where the Model Is Wrong
* **Headline vs. Reality:** Overall error rate is **15.53%**. Within campaign-month slices, October is **5.41×** as error-prone as May:
  * `month='may'` ($N=2,704$): **9.87% error** (90% decline—easy for any model).
  * `month='oct'` ($N=146$): **53.42% error** | `age='60+'` ($N=219$): **51.60% error** | `pdays` 1–90 ($N=134$): **43.28% error** | `poutcome='success'` ($N=306$): **34.64% error**.
* **What the evidence says:** Training counts do not show obvious under-representation (October: 592; age 60+: 969; students: 758). In October, age 60+, and student slices, model error is higher than a within-slice majority-only benchmark. Class balance alone does not explain the weakness; its precise cause remains unestablished.
* **Operational safeguard:** `predict.py` flags selected peak months, previous-success outcomes, age 60+, and student leads for senior review. This is a proposed rule, not a proven intervention; validate it in a shadow campaign.

> *Speaker Note (~65s):* This is the insight reviewers remember. Explain the measured weakness in October, age 60+, and student slices, and be clear that the cause is not fully established. Describe the script flag as a proposed safeguard that still needs a shadow test.

---

## Slide 5 (Minute 5): Limitations & Next Steps
* **What We Could Not Establish:**
  1. Client-level overlap across splits (no unique client ID in UCI dataset).
  2. Multi-year macro drift (2008–2010 data lacks year stamps).
* **What We Would Do Next:**
  1. Enrich pre-call inputs with real-time savings velocity and competing deposit rates.
  2. Run a controlled shadow A/B test on the top 20% call queue using `predict.py` and monitor calibration drift weekly.

> *Speaker Note (~45s):* Close crisply on evidence boundaries and production readiness. Total elapsed time: ~4m 45s.
