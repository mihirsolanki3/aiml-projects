# Capstone Retrospective — Phase 2 (Day 5 — Part F)

*Written honestly before cohort presentations to capture lessons from inside the week.*

---

### 1. What was the single biggest time sink this week, and was it worth it?
Running and verifying 5-fold cross-validation across six individual candidate features on Day 3 (`35+` Random Forest fits on 36,168 rows) and a 20-configuration `RandomizedSearchCV` on Day 4 (`60` CV fold fits plus a final refit) took the bulk of compute and notebook execution time. **Yes, it was worth it:** without that disciplined one-at-a-time CV loop, we would have assumed our domain features boosted AUC, when in reality every single one fell inside the `±0.0075` fold noise. Measuring saved us from fooling ourselves.

### 2. Which day's decision most shaped the final result?
**Day 1's decision to quarantine `duration`** alongside **Day 3's Part F re-scoping to Top-20% Capture Rate**. Excluding `duration` dropped our apparent ceiling from `0.8069` down to realistic pre-call territory (`0.73–0.79`), forcing us to confront what the bank actually knows before dialing. Then, shifting evaluation to Cumulative Gains at 20% capacity turned a `0.7977` AUC model (just shy of `0.8000`) into a clear operational win (**60.87%** of all subscribers captured in **20%** of calls).

### 3. What did you believe on Day 1 that turned out to be wrong?
On Day 1, I believed that unmasking `pdays = -1` and adding domain ratios (`balance_per_campaign`, `is_peak_month`) would push Random Forest well past `0.8000` ROC-AUC (`+0.010` to `+0.015` gain). In practice, Random Forest trees already isolate those axis-aligned splits from the raw columns (`-0.0004` CV delta), and the bigger surprise was Day 4's error analysis: our highest-error slices (`oct` at 53.4%, `60+` at 51.6%) include difficult, more balanced groups, but the model error in October, age 60+, and student slices also exceeds a within-slice majority-only benchmark. Class balance alone does not explain the pattern; the cause remains unresolved.

### 4. What will you do differently in the Phase 3 capstone?
1. **Check slice base-rates on Day 1** during EDA so balanced high-entropy segments are flagged early rather than discovered on Day 4.
2. **Build `src/features.py` and `predict.py` incrementally from Day 2**, instead of waiting until Day 5 to factor feature logic out of notebooks.
3. **Pin exact metrics directly from executed notebook outputs** into reports from the start so there is never a rounding mismatch across days.
