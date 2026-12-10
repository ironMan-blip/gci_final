# Right-Time Upgrade: Churn Prediction PoC for Company A

Final assignment for **GCI World 2026 (September cohort)**. Submitted on Omnicampus as `ironMan3`. Due 28 Nov 2026, 11:30 UTC.

## The brief

Act as a new associate at an IT consulting firm. Company A is an anonymous telecom provider with a large dataset and little in-house ML skill. The job is to:

1. Run EDA on the client's data.
2. Build at least one ML model and report its name, metric and score.
3. Define the client's core business problem, using the data and outside market research.
4. Propose a data-driven business plan with a measured impact.
5. Present it in **at most 15 slides** (PDF) that executives with no ML background can follow. Cite every source on the slides.

The full brief is in `05. Final Assignment (due Nov 28)/Final Assignment/README.docx`. Column descriptions are in `ENG_Company _A_ Dataset Overview.docx` in the same folder.

## The answer in one paragraph

Churn **more than doubles at the 11–12 month contract cliff** (65% in month 11 vs 29% in month 9). It also **rises with handset age** (42% for handsets under 6 months old, 60% for handsets over 3 years old). A gradient-boosted tree model ranks customers by churn risk with **ROC-AUC 0.694**. In its top 20% it finds churners **1.47× better than chance**. The proposal is the **Right-Time Upgrade** programme: each month, contact the highest-risk customers before month 11 and offer a discounted handset in exchange for a new 12-month contract. Targeting the top 45% gives an estimated **net +$410k a year per 100k customers (ROI 20%)**. Random targeting at the same scale **loses $88k**, so the model is what makes the programme pay.

## Repository layout

```
gci_final/
├── ironMan3.ipynb            # Submitted notebook (copy of final_assignment.ipynb)
├── ironMan3.pdf              # Submitted slides (copy of slides.pdf)
├── references.txt            # Reference list pasted into the Omnicampus form
├── SUBMISSION_GUIDE.txt      # Field-by-field guide to the Omnicampus form
├── 05. Final Assignment (due Nov 28)-…-001.zip   # Original course download
└── 05. Final Assignment (due Nov 28)/
    ├── final_assignment_tutorial.pdf             # Course tutorial (PDF)
    └── Final Assignment/
        ├── README.docx                           # Official assignment brief
        ├── ENG_Company _A_ Dataset Overview.docx # Column dictionary
        ├── telecom/
        │   ├── Client.csv     # Customer info: 100,000 rows, joined on Customer_ID
        │   └── Record.csv     # Usage history and the `churn` target: 100,000 rows
        ├── tutorial.ipynb     # Course tutorial notebook
        ├── build_notebook.py  # Builds final_assignment.ipynb from code
        ├── final_assignment.ipynb  # The analysis (EDA → model → business case)
        ├── make_slides.py     # Renders the 15-slide deck from figures/ + results.json
        ├── slides.pdf         # The deck
        └── figures/           # PNG charts and results.json, written by the notebook
```

## Class diagram

The project has no Python classes. This diagram shows its parts (data, pipeline steps, models, outputs) as classes, and how they connect.

```mermaid
classDiagram
    direction LR

    class Client_csv {
        100,000 rows
        Customer_ID
        hnd_price, eqpdays, refurb_new
        crclscod, asl_flag, area
        avg3mou, avg6mou, totrev ...
        ethnic - excluded from model
    }
    class Record_csv {
        100,000 rows
        Customer_ID
        rev_Mean, mou_Mean, totmrc_Mean
        change_mou, drop_blk_Mean, custcare_Mean ...
        months - tenure
        churn - target, 49.6%
    }
    class CustomerTable {
        1 row per Customer_ID
        inner join
    }
    class EDA {
        contract cliff: months 11-12
        handset age: eqpdays
        cheap handsets, asl_flag, usage trend
    }
    class FeatureEngineering {
        eqp_to_tenure
        contract_window - months 10-13
        recent_vs_life_mou
        drop_rate, overage_share
        rev_per_min, active_ratio
    }
    class LogisticRegression {
        baseline, C=0.5
        ROC-AUC 0.650
    }
    class HistGradientBoosting {
        lr 0.05, max_iter 600, early stopping
        ROC-AUC 0.694 - CV 0.691
        lift @ top 20% = 1.47x
    }
    class BusinessCase {
        contact top 45% by risk
        save 25%, contact $5, subsidy $100
        net +$410k / 100k customers, ROI 20%
    }
    class build_notebook_py {
        writes final_assignment.ipynb
    }
    class final_assignment_ipynb {
        writes figures/*.png
        writes figures/results.json
    }
    class make_slides_py {
        reads figures/ + results.json
        writes slides.pdf - 15 slides
    }
    class Submission {
        ironMan3.ipynb
        ironMan3.pdf
        references.txt
    }

    Client_csv --> CustomerTable : Customer_ID
    Record_csv --> CustomerTable : Customer_ID
    CustomerTable --> EDA
    CustomerTable --> FeatureEngineering
    FeatureEngineering --> LogisticRegression
    FeatureEngineering --> HistGradientBoosting
    HistGradientBoosting --> BusinessCase : churn scores
    build_notebook_py --> final_assignment_ipynb : generates
    final_assignment_ipynb ..> EDA : runs
    final_assignment_ipynb ..> BusinessCase : runs
    final_assignment_ipynb --> make_slides_py : figures + results.json
    make_slides_py --> Submission : slides.pdf
    final_assignment_ipynb --> Submission : notebook copy
```

## Data

| File | Rows | Contents |
|---|---|---|
| `Client.csv` | 100,000 | Plan, handset (`hnd_price`, `eqpdays`, `refurb_new`), credit class, area, household and demographic fields, lifetime usage totals |
| `Record.csv` | 100,000 | Monthly means for revenue, minutes, overage, dropped/blocked calls, care calls and so on; `months` (tenure); `churn` (1 = left 31–60 days after the observation date) |

The two files are inner-joined on `Customer_ID` (one row per customer). The churn rate is **49.6%**, so the classes are balanced. Mean ARPU is $58.7 and the median is $48.2. Some column meanings are unclear in the client's dictionary (for example `recv_sms_Mean`), and the analysis works with that ambiguity as the brief asks.

## Analysis pipeline (`final_assignment.ipynb`)

1. **Setup and loading.** Merge the two files and check that `Customer_ID` is unique.
2. **EDA.**
   - Missing values (`figures/missing.png`).
   - **Finding 1: the contract cliff.** Churn by tenure peaks at months 11–12 (`tenure.png`).
   - **Finding 2: ageing handsets.** Churn rises steadily with `eqpdays` (`eqpdays.png`). 45% of customers have handsets older than 1 year, and they churn at 55% vs 45% for the rest.
   - **Finding 3: cheap handsets, no spending limit and falling usage.** Low-price handsets churn at 57% vs 45% for premium ones. Accounts with no spending limit (`asl_flag`) also churn more (`device_segments.png`). Churn by usage-trend quintile is in `quintiles.png`.
   - A correlation check found many near-duplicate revenue/minutes columns (|r| > 0.95). No single column correlates with churn above about 0.11, so there is no obvious target leakage.
3. **Problem definition.** Binary classification of `churn`. The predicted probability is used to **rank** customers. The primary metric is ROC-AUC. Secondary metrics are accuracy, precision, recall, F1 and lift in the top 20%.
4. **Feature engineering.** New features: handset age ÷ tenure, contract-window flag (months 10–13), 3- vs 6-month usage and revenue trends, recent vs lifetime minutes, drop rate, overage share, revenue per minute and active-subscriber ratio. The **ethnicity code is excluded** so that offers are never allocated on a protected attribute.
5. **Models.** Stratified 70/30 train/test split, `random_state=42`.
   - **Logistic Regression** (baseline): median imputation, scaling, one-hot encoding, `C=0.5`.
   - **HistGradientBoostingClassifier** (scikit-learn): native categorical and missing-value handling, learning rate 0.05, up to 600 iterations, early stopping.
   - 5-fold stratified cross-validation of the boosted model on the training set: **ROC-AUC 0.691 ± 0.002**.
6. **Evaluation.** ROC curves and decile churn (`model_eval.png`), and the confusion matrix (`confusion.png`).
7. **Drivers.** Permutation importance (`importance.png`) and churn by segment.
8. **Business case.** ROI by targeting share (`roi_curve.png`) and a sensitivity grid (`sensitivity.png`).
9. **Conclusion.**

The notebook writes every chart to `figures/` and every headline number to `figures/results.json`. The slides read from those files, so the numbers in the deck always match the notebook.

## Results (test set, 30,000 customers)

| Model | ROC-AUC | Accuracy | Precision | Recall | F1 | Lift @ top 20% | Churners captured @ top 20% |
|---|---|---|---|---|---|---|---|
| Random targeting | 0.497 | 0.500 | 0.496 | 0.503 | 0.499 | 0.99× | 19.8% |
| Logistic Regression | 0.650 | 0.608 | 0.604 | 0.608 | 0.606 | 1.35× | 27.0% |
| **Hist Gradient Boosting** | **0.694** | **0.638** | **0.632** | **0.645** | **0.638** | **1.47×** | **29.4%** |

- Churn by score decile runs from **79% (top decile)** down to **19% (bottom decile)**.
- **Top drivers** (permutation importance): change in minutes, months in service, handset age, monthly recurring charge, recent vs lifetime minutes, handset price.
- **Segments:** customers in the contract window *and* on an old handset churn at 62%. Customers in neither group churn at 39%.

## Business case

Assumptions (all varied in the sensitivity analysis):

| Parameter | Value |
|---|---|
| Value of a saved customer | own monthly revenue × 12 months × 50% margin |
| Save rate among contacted churners | 25% |
| Contact cost | $5 per customer |
| Device subsidy | $100, paid to the 40% who accept |

Results, scaled from the test set to 100,000 customers:

- Best cutoff: **contact the top 45%**.
- Benefit $2.44M, cost $2.03M, **net +$410k, ROI 20%**. About **7,270 churners saved**.
- Random targeting at the same 45% share: **net −$88k**.
- Break-even save rate: **about 21%**. The programme stays profitable at a $100 subsidy when the save rate is 25% or more. At a $50 subsidy it is profitable from a 15% save rate.
- Next step: a 3-month pilot to measure the real save rate before roll-out.

## Slide deck (`slides.pdf` / `ironMan3.pdf`, 15 slides)

1. Title
2. Executive summary
3. Market analysis: a saturated market where growth comes from keeping customers
4. Data and approach
5. Finding 1: the 11–12 month contract cliff
6. Finding 2: handset age
7. Finding 3: low-end devices and falling usage
8. Problem definition
9. Modelling: baseline vs gradient-boosted trees
10. Result: 1.5× better than chance in the top 20%
11. What drives the score
12. Proposal: the Right-Time Upgrade programme
13. Impact: +$410k a year per 100k customers
14. Next steps: 3-month pilot, risks
15. References

## How to reproduce

Requirements: Python 3.9+, `pandas`, `numpy`, `scikit-learn` (≥ 1.4, for `categorical_features="from_dtype"`), `matplotlib`, `seaborn`, `nbformat`, `jupyter`.

```bash
cd "05. Final Assignment (due Nov 28)/Final Assignment"
pip install pandas numpy scikit-learn matplotlib seaborn nbformat jupyter

python build_notebook.py                     # (optional) rebuild final_assignment.ipynb from code
jupyter nbconvert --to notebook --execute --inplace final_assignment.ipynb   # writes figures/ + results.json
python make_slides.py                        # writes slides.pdf

# refresh the submission copies at the repo root
cp final_assignment.ipynb ../../ironMan3.ipynb
cp slides.pdf ../../ironMan3.pdf
```

On Google Colab, mount Drive and `%cd` into the `Final Assignment` folder before running the notebook. `build_notebook.py` is the source of truth for the notebook: edit it rather than the `.ipynb`.

## Submission

Follow `SUBMISSION_GUIDE.txt`. In short: upload `ironMan3.ipynb` and `ironMan3.pdf` to https://edu.omnicamp.us/en/courses/170/reports/125/, and paste `references.txt` into the References field. Before you paste it, replace `<PASTE CHAT URL HERE>` with the generative-AI chat URL.

## References

See `references.txt`. Sources: CTIA 2025 survey, GSMA *Mobile Economy North America 2025*, Verizon and AT&T Q1 2025 results, Reichheld & Sasser (1990), Reviews.org smartphone-lifespan data (2026), scikit-learn (Pedregosa et al. 2011), LightGBM (Ke et al. 2017), Random Forests (Breiman 2001), and the GCI course materials.
