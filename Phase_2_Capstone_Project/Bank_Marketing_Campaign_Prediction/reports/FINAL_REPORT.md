# Bank Marketing Campaign Prediction — Final Technical Report

**Author:** Mihir Solanki · **CodeTrade AI/ML Internship, Phase 2** · **26 November 2026**

## 1. The Problem
A retail bank runs telephone campaigns to offer term deposits. Call-centre supervisors need a ranked lead list so agents spend limited time contacting clients most likely to subscribe. The revised requirement limits calls to the top 20% of leads.

## 2. What Was Built
The project uses the UCI Bank Marketing `bank-full.csv` dataset: 45,211 call records, with `y` as the yes/no subscription target (11.70% positive). Evaluation uses a fixed 80/20 stratified split (`random_state=42`; 36,168 train and 9,043 test). The post-call `duration` field is excluded because it is unavailable when leads are ranked; a duration-only leakage check scored 0.8069 AUC and is not used for modelling. The final model is a tuned Random Forest using 22 pre-call features, with inference transformations shared in `src/features.py`.

## 3. Results

| Model / benchmark | Test ROC-AUC | Difference vs. strong baseline | Top-20% capture |
|---|---:|---:|---:|
| Trivial majority baseline | 0.5000 | — | 20% random-ranking expectation |
| Day 1 Logistic Regression | 0.7335 | — | Not measured |
| Day 2 strong Logistic Regression | 0.7722 | — | Not recorded comparably |
| Day 2 untuned Random Forest | 0.7894 | +0.0172 | Not recorded |
| Day 3 engineered Random Forest | 0.7844 | +0.0122 | 60.30% |
| **Final tuned Random Forest** | **0.7977** | **+0.0255** | **60.87%** |
| Day 1 ROC-AUC target | 0.8000 | Target | Revised target: 50% |

The final model is **0.0023 below** the Day 1 AUC target, covering approximately **99.2%** of the distance from 0.5000 to 0.8000. It exceeds the revised operational target by capturing 60.87% of subscribers in the top 20% of calls. Tuning gained **+0.0133** AUC (0.7844 to 0.7977), below the Day 2 Random Forest split range of **0.0157** (0.7737–0.7894). The 20-configuration search had a best-to-worst CV spread of 0.0126 (0.7889 to 0.7763).

## 4. What It Gets Wrong
At a 0.50 threshold, the model makes 1,404 errors among 9,043 test rows (15.53%). Highest-error slices with at least 30 rows are October (53.42%, N=146), age 60+ (51.60%, N=219), December (50.00%, N=36), March (44.19%, N=86), students (41.11%, N=180), recent prior contact (`pdays` 1–90: 43.28%, N=134), and previous-campaign success (34.64%, N=306). Within campaign months, October's error rate is 5.41 times May's (9.87%, N=2,704). The lowest reported slice is `contact=unknown` (4.06%, N=2,634).

Training counts do not establish simple under-representation for October (592), age 60+ (969), or students (758). In these groups, model error exceeds a within-slice majority-only benchmark. Class balance alone therefore does not explain the weakness. The inference script flags selected months, previous-success outcomes, age 60+, and students for senior review; this proposed safeguard still needs a shadow test.

## 5. Decisions
- **Exclude `duration`:** It is known only after the call. The higher leakage-check score was rejected because it cannot support a pre-call decision.
- **Use ROC-AUC plus top-20% capture:** ROC-AUC measures overall ranking; the revised capacity limit requires measuring subscriber capture in the call queue. Accuracy was rejected because 88.3% of records are negative.
- **Treat feature gains as inconclusive:** Six feature groups changed CV AUC by -0.0017 to +0.0004; the combined set changed it by -0.0004. No general AUC gain was demonstrated. The engineered set was retained for Part F evaluation, where the Day 3 model captured 60.30% of subscribers in the top 20%; a comparable Day 2 capture result was not recorded.
- **Time-box tuning and select the tuned Random Forest:** Twenty configurations with three-fold CV were used. The final model scored 0.7977 AUC and 60.87% top-20% capture. Logistic Regression remains the simpler benchmark but has lower test AUC. The tuning gain is inside measured split variation, not proof of a robust improvement beyond noise.

## 6. Limitations and Next Steps
The Day 1 preliminary Logistic Regression CV fitted its scaler before cross-validation. The Day 3/4 CV code also calculated job-category medians once from all training rows before cross-validation, rather than refitting them inside each fold. Those CV estimates should be treated cautiously until this transformation is moved inside the CV pipeline and the searches are rerun; the held-out test set was not used to calculate the medians. The dataset has no unique client ID or complete year stamps, preventing client-grouped and strict out-of-time validation. Next steps: validate on timestamped CRM data, shadow-test the senior-review rule, and monitor capture and calibration before deployment.
