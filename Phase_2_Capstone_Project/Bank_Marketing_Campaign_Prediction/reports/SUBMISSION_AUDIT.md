# Final Submission Audit — Bank Marketing Campaign Prediction

**Review basis:** all five supplied capstone PDFs (Days 1–5), the newly supplied `cp2.zip`, and the previously prepared clean submission archive.
**Audit date:** 26 November 2026.

## Overall assessment

The project contains the main modelling workflow, a saved Random Forest artifact, a command-line inference script, a README, a two-page report, a five-slide presentation, a decision log, a retrospective, and reviewer Q&A. The selected model can score and rank the supplied sample file.

**The project is substantially complete, but it is not fully verified as a fresh-clone / new-client handover.** The original archive had a dataset-tracking defect, the CV preprocessing described below needs correction and rerunning, the sample file is drawn from the source dataset, the repository has no remote configured, and peer review is not evidenced.

## Requirement-by-requirement coverage

| Capstone day | Coverage | Findings against the supplied task sheet |
|---|---|---|
| **Day 1 — Scoping** | Substantially present | Framing template, UCI dataset provenance, five dataset checks, target distribution, duplicate checks, leakage review, EDA, and baseline outputs are present. The `duration` field is correctly excluded from deployable pre-call models. The CSV has no unique client ID and lacks complete year stamps, so client-grouped and strict chronological validation cannot be done from this file. The Day 1 preliminary LR CV scaler was fitted before CV rather than within each fold. |
| **Day 2 — First model** | Present | Trivial and strong Logistic Regression baselines, untuned Random Forest, same-test-set comparison, CV, and five-split noise analysis are present. Recorded test AUCs are 0.7722 (strong LR) and 0.7894 (RF). |
| **Day 3 — Feature engineering** | Present, with CV caveat | Six feature groups and a combined feature evaluation are logged. Individual reported CV deltas range from -0.0017 to +0.0004; the combined delta is -0.0004. The Day 3 test AUC is 0.7844 and top-20% capture is 60.30%. The job-category median feature is calculated once from all of `X_train` before CV; it is not refitted within each fold. |
| **Day 4 — Tuning and error analysis** | Present, with CV caveat | A 20-configuration `RandomizedSearchCV` search with three-fold CV is recorded. The final held-out test AUC is 0.7977; the tuning gain is +0.0133 versus a Day 2 RF split range of 0.0157. Error slicing reports row counts and examines high-error groups. The search uses pre-engineered data whose job medians were calculated outside the CV folds. |
| **Day 5 — Handover** | Mostly present | README, pinned requirements, inference script, model artifact, two-page PDF report, five-slide presentation, reviewer Q&A, decision log, retrospective, and peer-review questions are present. A true fresh GitHub clone and actual peer exchange are not evidenced. The included 25-row inference sample is drawn from the original dataset, so it proves the script runs but not generalization to genuinely new clients. |

## Checks performed in this re-review

- Unzipped and inspected both the newly uploaded `cp2.zip` and the prepared clean submission archive.
- Confirmed the source dataset contains 45,211 rows and the inference sample contains 25 rows. All 25 sample rows match records in the original dataset.
- Ran `python predict.py --input data/sample_inference_input.csv --output /tmp/capstone_predictions.csv`: it completed and wrote 25 ranked predictions.
- Confirmed the saved model expects 22 engineered columns and `src/features.py` produces 22 columns.
- Re-evaluated the saved artifact on the locked 80/20 stratified test split: ROC-AUC 0.7976526 (0.7977 rounded) and top-20% capture 60.8696% (60.87% rounded).
- Confirmed the final report PDF has 2 pages and the PowerPoint contains 5 slides.
- Checked notebook JSON and code-cell syntax; no stored notebook error outputs were found. However, some Day 3, Day 4, and Day 5 code cells have no execution count, so this is not proof that every notebook ran top-to-bottom.
- The current audit runtime has scikit-learn 1.8.0, while the artifact and requirements pin 1.9.1. Loading the artifact succeeded but emitted `InconsistentVersionWarning`; rerun the smoke test in the exact pinned environment.

## Corrections included in this rechecked package

1. Removed duplicate root-level notebook copies; the five canonical notebooks are under `notebooks/`.
2. Removed the duplicate root-level dataset; the single canonical dataset is `data/bank-full.csv`.
3. Corrected `.gitignore` to explicitly allow `data/bank-full.csv` and `data/sample_inference_input.csv` while ignoring other CSVs. The dataset must still be added and committed to Git before pushing.
4. Renamed `sample_new_clients.csv` to `sample_inference_input.csv` and corrected README / Day 5 wording so the sample is not falsely described as genuinely unseen.
5. Corrected the stale duration leakage score in the decision log from 0.8123 to the recorded duration-threshold sanity-check AUC of 0.8069.
6. Updated the README and Day 5 notebook to disclose that the 25-row sample comes from the source dataset.
7. Corrected the Day 3 / presentation wording to describe the actual revised top-20% capacity cap, rather than the contradictory phrase “50% call-budget cut.”
8. Corrected the retrospective so it does not claim the highest-error slices are explained by 50/50 conversion; the evidence shows the cause remains unresolved.

## Important outstanding issues — do not hide these

### 1. Fold-safe preprocessing for cross-validation

- Day 1's preliminary Logistic Regression CV scales `X_train` before the CV folds.
- Day 3 calculates `balance_relative_to_job` using job medians from all of `X_train` before CV.
- Day 4 tuning uses the already-engineered `X_train_eng`, so the same job medians are visible to each validation fold.

The locked test set was not used to calculate those medians, so the final held-out test score is not contaminated by this particular issue. But the CV feature comparisons and tuning estimates are not fully fold-safe. The correct fix is to put the scaler and job-median calculation inside sklearn pipeline transformers, rerun Day 1 / Day 3 / Day 4 CV, and update the feature log, best parameters, and report if results change. **Do not claim the CV process is leakage-free until this is done.**

### 2. Git tracking and fresh-clone test

In the newly uploaded original Git archive, `data/bank-full.csv` was ignored and was not tracked, despite the README claiming it was in Git. This package fixes the ignore rules, but the dataset still needs to be added and committed. The corrected local Git repository now tracks `data/bank-full.csv`, and a fresh local clone from that repository successfully ran `predict.py` on the sample. The supplied repository still has no remote configured. Before submitting a repository link: configure the GitHub remote, push, clone that remote into a genuinely fresh folder, install `requirements.txt`, and run the README quickstart.

### 3. New-client inference validation

All 25 rows in the supplied inference sample match records in the original UCI dataset. This is a valid CLI smoke test, not a genuinely unseen-client test. If your instructor expects the script to be run on a file never used in the project, obtain a new pre-call CRM export (without `y` or `duration`) and run `predict.py` on that file. Do not invent or relabel source-dataset rows as new clients.

### 4. Peer review and notebook execution

The peer-review questions are prepared, but there is no evidence another cohort member's repository was reviewed. Complete the peer exchange if required. Also run each canonical notebook from a clean kernel in order; the stored execution counts show that some Day 3–5 cells remain unexecuted.

### 5. Environment reproducibility

The requirements file pins scikit-learn 1.9.1, while this audit runtime uses 1.8.0 and warns on model loading. Use the exact pinned environment for final validation.

## Submission recommendation

Submit the project only with the outstanding limitations stated honestly. The report's held-out test result and operational top-20% capture are supported by the saved artifact, but the CV tuning evidence must not be presented as fully fold-safe. If there is time, the highest-priority technical fix is the fold-safe CV transformer and rerun; the highest-priority handover fix is committing the dataset and completing a fresh-clone smoke test.
