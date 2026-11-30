# Peer Review Self-Audit & Cohort Exchange Questions (Day 5 — Part E)

## 1. Four-Point Repository Audit (Applied to Our Own Repo)

| Audit Question (from Day 5 PDF) | Self-Audit Result | Evidence in Repo |
| :--- | :---: | :--- |
| **Can you tell what the project was for, from the README alone?** | ✅ **Yes** | `README.md` opens with the full 9-line Framing Template (Problem, Decision, User, Target, Unit, Metric, Baseline, Good Enough, Failure). |
| **Is the baseline reported next to the result?** | ✅ **Yes** | Both Trivial (`0.5000`) and Strong Logistic Regression (`0.7722`) baselines appear directly alongside the Final Tuned RF (`0.7977`) in `README.md` and `reports/FINAL_REPORT.md`. |
| **Can you find where preprocessing happens, and is it inside the split?** | ✅ **Yes** | `StandardScaler` and `OneHotEncoder` live inside a scikit-learn `ColumnTransformer` + `Pipeline` fitted strictly on `X_train` / inside CV folds. `TRAIN_JOB_MEDIANS` in `src/features.py` were computed solely on `X_train`. |
| **Is there a decision in the log you would have made differently?** | 🔍 **Examined** | Keeping the Day 3 engineered set after its combined CV delta was `-0.0004` is a trade-off: no CV AUC gain was demonstrated. It was retained for the revised Part F evaluation, where the Day 3 model captured `60.30%` of subscribers in the top 20%; a comparable Day 2 capture value was not recorded. |

---

## 2. Three Substantive Questions for Peer Repo Review
*(Prepared questions for the required peer exchange. The supplied archive does not contain evidence that another cohort member’s repository was actually reviewed; complete this exchange separately before presenting:*

1. **Leakage & Split Hygiene:** *"Which feature in your dataset is closest to leaking the target after the decision point, and can you point to the exact line where all preprocessing (scalers, encoders, and group aggregations) is fitted strictly inside your train/CV split?"*
2. **Baseline & Noise Calibration:** *"Your model beats a trivial baseline, but how does it compare against a well-preprocessed linear/logistic baseline on the exact same features—and is that improvement larger than the score spread across at least three random splits?"*
3. **Error Slicing & Production Failure:** *"In your test error table, which data slice ($N \ge 30$) has the highest error rate, why does the model fail there, and what breaks first if your `predict.py` script receives shifted categories or missing values in production tomorrow?"*
