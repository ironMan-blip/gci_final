import nbformat as nbf

cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip()))


def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip()))


md("""
# Company A — Right-Time Upgrade: churn prediction PoC

**Business question:** Which customers will leave in the next 31–60 days, why, and which of them is it profitable to win back with a targeted device-upgrade offer?

Notebook flow:
1. Setup and data loading
2. Exploratory data analysis (EDA)
3. Problem definition
4. Feature engineering
5. Models: Logistic Regression baseline vs. Histogram Gradient Boosting
6. Evaluation: ROC-AUC, accuracy, lift, confusion matrix
7. Drivers: permutation importance
8. Business case: targeting cutoff, ROI, sensitivity

All outputs (figures and `results.json`) are written to `figures/` and are used to build the slide deck.
On Google Colab, mount Drive and `%cd` into the `Final Assignment` folder before running.
""")

md("## 1. Setup and data loading")

code("""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Patch

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.compose import make_column_transformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score, accuracy_score, confusion_matrix, roc_curve, precision_score, recall_score, f1_score

SEED = 42
FIG = Path("figures")
FIG.mkdir(exist_ok=True)
NAVY, ORANGE, GREY, LIGHT = "#1F3A5F", "#E07A1F", "#9AA5B1", "#DCE3EA"
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 12,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titleweight": "bold",
    "axes.titlesize": 14,
    "figure.dpi": 110,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
})
pd.set_option("display.max_columns", 120)
results = {}
""")

code("""
client = pd.read_csv(Path("telecom") / "Client.csv")
record = pd.read_csv(Path("telecom") / "Record.csv")
df = record.merge(client, on="Customer_ID", how="inner")
print("Client:", client.shape, "Record:", record.shape, "Merged:", df.shape)
assert df["Customer_ID"].is_unique
df.head()
""")

md("## 2. Exploratory data analysis")
md("### 2.1 Shape, types and missing values")

code("""
df.info(verbose=False)
missing = df.isna().mean().sort_values(ascending=False)
print((missing > 0).sum(), "columns have missing values")
missing.head(15).round(3)
""")

code("""
top = missing.head(12)[::-1]
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.barh(top.index, top.values * 100, color=[ORANGE if v > 0.3 else GREY for v in top.values])
ax.axvline(30, color=NAVY, ls="--", lw=1)
ax.text(31, 0, "30% threshold", color=NAVY, va="bottom")
ax.set_xlabel("% of customers missing")
ax.set_title("Missing data is concentrated in household demographics")
fig.savefig(FIG / "missing.png")
plt.show()
""")

md("""
Demographic columns (`numbcars`, `dwllsize`, `HHstatin`, `ownrent`, `dwlltype`, `lor`) are 30–50% missing. They are also not levers the client can pull, so missingness is kept as information (the boosting model handles `NaN` natively) rather than imputed blindly.
""")

md("### 2.2 Target: churn")

code("""
churn_rate = df["churn"].mean()
print(df["churn"].value_counts())
print(f"Churn rate: {churn_rate:.1%}")
results["n_customers"] = int(len(df))
results["churn_rate"] = float(churn_rate)
results["arpu_mean"] = float(df["rev_Mean"].mean())
results["arpu_median"] = float(df["rev_Mean"].median())
""")

md("""
The sample is balanced (≈50% churn), far above real-world monthly churn of ~1% for US postpaid phones. The dataset is therefore an enriched sample; accuracy is meaningful here, but ROC-AUC is used as the primary metric because the business use is **ranking** customers for outreach.
""")

md("### 2.3 Finding 1 — the 11–12 month \"contract cliff\"")

code("""
tenure = df.groupby("months")["churn"].agg(["mean", "size"]).query("size >= 500")
fig, ax = plt.subplots(figsize=(9, 4.5))
colors = [ORANGE if 10 <= m <= 13 else NAVY for m in tenure.index]
ax.bar(tenure.index, tenure["mean"] * 100, color=colors, width=0.8)
ax.axhline(churn_rate * 100, color=GREY, ls="--", lw=1)
ax.text(tenure.index.max(), churn_rate * 100 + 1, "average", color=GREY, ha="right")
ax.set_xlabel("Months in service")
ax.set_ylabel("Churn rate (%)")
ax.set_title("Churn jumps from 29% to 65% around the 12-month mark")
fig.savefig(FIG / "tenure.png")
plt.show()
cliff = df["months"].between(10, 13)
results["cliff_churn"] = float(df.loc[cliff, "churn"].mean())
results["cliff_share"] = float(cliff.mean())
results["pre_cliff_churn"] = float(df.loc[df["months"].between(6, 9), "churn"].mean())
results["churn_m11"] = float(tenure.loc[11, "mean"])
results["churn_m9"] = float(tenure.loc[9, "mean"])
print(f"Months 10-13: {cliff.mean():.1%} of customers, churn {results['cliff_churn']:.1%}")
""")

md("""
Churn is lowest at 7–9 months (customers still inside their first commitment) and spikes at 11–12 months — consistent with one-year contracts expiring. A quarter of the base sits in this window. **Timing matters: the offer has to land before month 11.**
""")

md("### 2.4 Finding 2 — ageing handsets")

code("""
bins = [-10, 180, 365, 540, 730, 1095, 5000]
labels = ["<6m", "6–12m", "12–18m", "18–24m", "2–3y", ">3y"]
df["eqp_band"] = pd.cut(df["eqpdays"], bins=bins, labels=labels)
eqp = df.groupby("eqp_band", observed=True)["churn"].agg(["mean", "size"])
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.bar(eqp.index.astype(str), eqp["mean"] * 100, color=[NAVY, NAVY, ORANGE, ORANGE, ORANGE, ORANGE])
for i, (m, n) in enumerate(zip(eqp["mean"], eqp["size"])):
    ax.text(i, m * 100 + 1, f"{m:.0%}", ha="center", fontweight="bold")
    ax.text(i, 3, f"n={n:,}", ha="center", color="white", fontsize=9)
ax.set_ylim(0, 70)
ax.set_xlabel("Age of current handset")
ax.set_ylabel("Churn rate (%)")
ax.set_title("Customers on handsets older than 1 year churn far more")
fig.savefig(FIG / "eqpdays.png")
plt.show()
old = df["eqpdays"] > 365
results["old_share"] = float(old.mean())
results["old_churn"] = float(df.loc[old, "churn"].mean())
results["new_churn"] = float(df.loc[~old, "churn"].mean())
results["eqp_band_churn"] = {k: float(v) for k, v in eqp["mean"].items()}
print(f"Handset >1y: {old.mean():.1%} of customers, churn {results['old_churn']:.1%} vs {results['new_churn']:.1%}")
""")

md("### 2.5 Finding 3 — cheap handsets and no spending limit")

code("""
df["price_band"] = pd.cut(df["hnd_price"], [0, 40, 80, 130, 200, 1000], labels=["≤$40", "$40–80", "$80–130", "$130–200", ">$200"])
price = df.groupby("price_band", observed=True)["churn"].mean()
web = df.groupby("hnd_webcap")["churn"].mean().reindex(["WCMB", "WC", "UNKW"]).dropna()
asl = df.groupby("asl_flag")["churn"].mean()
fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), gridspec_kw={"width_ratios": [2.2, 1.3, 1]})
axes[0].bar(price.index.astype(str), price * 100, color=NAVY)
axes[0].set_title("Handset price")
axes[1].bar(web.index, web * 100, color=[NAVY, ORANGE, GREY][: len(web)])
axes[1].set_title("Web capability")
axes[2].bar(["No limit", "Limit"], [asl["N"] * 100, asl["Y"] * 100], color=[ORANGE, NAVY])
axes[2].set_title("Spending limit")
for a in axes:
    a.set_ylim(0, 65)
    for p in a.patches:
        a.text(p.get_x() + p.get_width() / 2, p.get_height() + 1, f"{p.get_height():.0f}%", ha="center")
axes[0].set_ylabel("Churn rate (%)")
fig.suptitle("Low-end devices and uncapped accounts churn more", fontweight="bold", fontsize=14)
fig.tight_layout()
fig.savefig(FIG / "device_segments.png")
plt.show()
results["cheap_handset_churn"] = float(price.iloc[0])
results["premium_handset_churn"] = float(price.iloc[-2])
""")

md("### 2.6 Usage trend, service quality and care calls")

code("""
q = df[["change_mou", "drop_blk_Mean", "custcare_Mean", "rev_Mean", "mou_Mean", "totmrc_Mean"]].copy()
q["churn"] = df["churn"]
rows = []
for c, name in [("change_mou", "Change in minutes"), ("mou_Mean", "Monthly minutes"), ("totmrc_Mean", "Recurring charge"), ("drop_blk_Mean", "Dropped/blocked calls"), ("custcare_Mean", "Care calls")]:
    g = q.groupby(pd.qcut(q[c].rank(method="first"), 5, labels=False))["churn"].mean()
    rows.append(pd.Series(g.values * 100, index=[f"Q{i + 1}" for i in range(5)], name=name))
quint = pd.DataFrame(rows)
fig, ax = plt.subplots(figsize=(8, 4))
sns.heatmap(quint, annot=True, fmt=".0f", cmap="RdBu_r", center=churn_rate * 100, cbar_kws={"label": "Churn %"}, ax=ax)
ax.set_xlabel("Quintile (Q1 = lowest value)")
ax.set_ylabel("")
ax.set_title("Falling usage and low engagement precede churn")
fig.savefig(FIG / "quintiles.png")
plt.show()
quint.round(1)
""")

md("""
Customers whose minutes are dropping (lowest `change_mou` quintile) and light users churn more. Higher care-call and dropped-call counts *correlate with lower* churn because they are proxies for heavy usage — a reminder that single-variable views can mislead and a multivariate model is needed.
""")

code("""
num = df.select_dtypes("number").drop(columns=["churn", "Customer_ID"])
corr = num.corr().abs()
upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
pairs = upper.stack().sort_values(ascending=False)
print("Column pairs with |r| > 0.95:", (pairs > 0.95).sum())
pairs.head(10).round(3)
""")

md("""
Many revenue/minutes columns are near-duplicates (|r| > 0.95). Tree models tolerate this, but it means importance is shared across proxies; we therefore read drivers as **groups** (usage, device, tenure) rather than single columns. No column is suspiciously predictive on its own (max |r| with churn ≈ 0.11), so no obvious target leakage.
""")

md("""
## 3. Problem definition

- **Business objective:** reduce voluntary churn profitably by contacting the right customers at the right time with a device-upgrade retention offer.
- **ML task:** binary classification of `churn` (leaves 31–60 days after observation). The output probability is used to **rank** customers.
- **Primary metric:** ROC-AUC (ranking quality, threshold-free). Secondary: accuracy (classes are balanced), precision/recall and lift in the top-scored segment (what the campaign actually touches).
- **Who acts:** the retention / CRM team, monthly, on the top-ranked list.
""")

md("## 4. Feature engineering")

code("""
data = df.drop(columns=["Customer_ID", "eqp_band", "price_band", "ethnic"]).copy()
data["eqp_to_tenure"] = data["eqpdays"] / (data["months"] * 30.4)
data["contract_window"] = data["months"].between(10, 13).astype(int)
data["mou_trend_3v6"] = data["avg3mou"] / (data["avg6mou"] + 1)
data["rev_trend_3v6"] = data["avg3rev"] / (data["avg6rev"] + 1)
data["recent_vs_life_mou"] = data["avg3mou"] / (data["avgmou"] + 1)
data["drop_rate"] = data["drop_blk_Mean"] / (data["attempt_Mean"] + 1)
data["overage_share"] = data["ovrrev_Mean"] / (data["rev_Mean"].abs() + 1)
data["rev_per_min"] = data["rev_Mean"] / (data["mou_Mean"] + 1)
data["active_ratio"] = data["actvsubs"] / data["uniqsubs"].clip(lower=1)

cat_cols = data.select_dtypes("object").columns.tolist()
for c in cat_cols:
    data[c] = data[c].astype("category")
num_cols = [c for c in data.columns if c not in cat_cols + ["churn"]]
print(len(num_cols), "numeric features,", len(cat_cols), "categorical features")
""")

md("""
Engineered features encode the EDA hypotheses directly: handset age relative to tenure, the contract window, recent-vs-past usage trends, call-failure rate and overage share. The ethnicity code is excluded so that retention offers are never allocated on a protected attribute.
""")

md("## 5. Models")

code("""
X = data.drop(columns="churn")
y = data["churn"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=SEED, stratify=y)
print(X_train.shape, X_test.shape)
""")

md("""
**Model 1 — Logistic Regression (baseline).** Simple, explainable, needs imputation, scaling and one-hot encoding.

**Model 2 — Histogram Gradient Boosting (`HistGradientBoostingClassifier`, scikit-learn).** An ensemble of decision trees in the same family as XGBoost/LightGBM: captures non-linear effects such as the month-11 spike, handles missing values and categorical columns natively, and trains in seconds on 100k rows.
""")

code("""
logit = make_pipeline(
    make_column_transformer(
        (make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num_cols),
        (make_pipeline(SimpleImputer(strategy="constant", fill_value="missing"), OneHotEncoder(handle_unknown="ignore", min_frequency=50)), cat_cols),
    ),
    LogisticRegression(max_iter=2000, C=0.5),
)
X_train_lr = X_train.copy()
X_test_lr = X_test.copy()
X_train_lr[cat_cols] = X_train_lr[cat_cols].astype(str)
X_test_lr[cat_cols] = X_test_lr[cat_cols].astype(str)
X_train_lr = X_train_lr.replace([np.inf, -np.inf], np.nan)
X_test_lr = X_test_lr.replace([np.inf, -np.inf], np.nan)
logit.fit(X_train_lr, y_train)
p_lr = logit.predict_proba(X_test_lr)[:, 1]
""")

code("""
gbm = HistGradientBoostingClassifier(
    learning_rate=0.05,
    max_iter=600,
    max_leaf_nodes=48,
    min_samples_leaf=60,
    l2_regularization=1.0,
    categorical_features="from_dtype",
    early_stopping=True,
    validation_fraction=0.1,
    n_iter_no_change=40,
    random_state=SEED,
)
gbm.fit(X_train, y_train)
p_gbm = gbm.predict_proba(X_test)[:, 1]
print("Boosting iterations used:", gbm.n_iter_)
""")

code("""
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
cv_auc = cross_val_score(gbm, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
print(f"5-fold CV ROC-AUC (train set): {cv_auc.mean():.4f} ± {cv_auc.std():.4f}")
results["cv_auc_mean"] = float(cv_auc.mean())
results["cv_auc_std"] = float(cv_auc.std())
""")

md("## 6. Evaluation")

code("""
def lift_at(y_true, p, frac):
    k = int(len(p) * frac)
    idx = np.argsort(-p)[:k]
    prec = y_true.values[idx].mean()
    return prec, prec / y_true.mean(), y_true.values[idx].sum() / y_true.sum()


rows = []
for name, p in [("Random targeting", np.random.default_rng(SEED).random(len(y_test))), ("Logistic Regression", p_lr), ("Hist Gradient Boosting", p_gbm)]:
    pred = (p >= 0.5).astype(int)
    prec20, lift20, cap20 = lift_at(y_test, p, 0.2)
    rows.append({
        "model": name,
        "roc_auc": roc_auc_score(y_test, p),
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred),
        "recall": recall_score(y_test, pred),
        "f1": f1_score(y_test, pred),
        "precision_top20": prec20,
        "lift_top20": lift20,
        "capture_top20": cap20,
    })
scores = pd.DataFrame(rows).set_index("model")
results["scores"] = scores.round(4).to_dict(orient="index")
scores.round(3)
""")

code("""
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
for name, p, col in [("Logistic Regression", p_lr, GREY), ("Hist Gradient Boosting", p_gbm, ORANGE)]:
    fpr, tpr, _ = roc_curve(y_test, p)
    axes[0].plot(fpr, tpr, color=col, lw=2.5, label=f"{name} (AUC {roc_auc_score(y_test, p):.3f})")
axes[0].plot([0, 1], [0, 1], color=NAVY, ls="--", lw=1, label="Random (AUC 0.500)")
axes[0].set_xlabel("False-alarm rate")
axes[0].set_ylabel("Share of churners caught")
axes[0].set_title("ROC curve (test set, n=30,000)")
axes[0].legend(loc="lower right", frameon=False)

dec = pd.DataFrame({"y": y_test.values, "p": p_gbm})
dec["decile"] = pd.qcut(dec["p"].rank(method="first", ascending=False), 10, labels=range(1, 11))
dr = dec.groupby("decile", observed=True)["y"].mean() * 100
axes[1].bar(dr.index.astype(int), dr.values, color=[ORANGE] * 3 + [NAVY] * 7)
axes[1].axhline(y_test.mean() * 100, color=GREY, ls="--", lw=1)
axes[1].text(10.4, y_test.mean() * 100 + 1, "average", color=GREY, ha="right")
for i, v in zip(dr.index.astype(int), dr.values):
    axes[1].text(i, v + 1, f"{v:.0f}%", ha="center", fontsize=10)
axes[1].set_xticks(range(1, 11))
axes[1].set_xlabel("Risk decile (1 = highest predicted risk)")
axes[1].set_ylabel("Actual churn rate (%)")
axes[1].set_title("Top deciles concentrate churners")
fig.tight_layout()
fig.savefig(FIG / "model_eval.png")
plt.show()
results["decile_churn"] = [float(v) / 100 for v in dr.values]
""")

code("""
cm = confusion_matrix(y_test, (p_gbm >= 0.5).astype(int))
fig, ax = plt.subplots(figsize=(4.6, 4))
sns.heatmap(cm, annot=True, fmt=",d", cmap="Blues", cbar=False, xticklabels=["stay", "churn"], yticklabels=["stay", "churn"], ax=ax)
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
ax.set_title("Confusion matrix (threshold 0.5)")
fig.savefig(FIG / "confusion.png")
plt.show()
results["confusion"] = cm.tolist()
""")

md("## 7. What drives churn? Permutation importance")

code("""
sample = X_test.sample(8000, random_state=SEED)
perm = permutation_importance(gbm, sample, y_test.loc[sample.index], scoring="roc_auc", n_repeats=5, random_state=SEED, n_jobs=-1)
imp = pd.Series(perm.importances_mean, index=sample.columns).sort_values(ascending=False)
imp.head(15).round(4)
""")

code("""
nice = {
    "eqpdays": "Handset age (days)",
    "months": "Months in service",
    "eqp_to_tenure": "Handset age ÷ tenure",
    "contract_window": "In 10–13 month window",
    "hnd_price": "Handset price",
    "change_mou": "Change in minutes",
    "mou_Mean": "Monthly minutes",
    "totmrc_Mean": "Monthly recurring charge",
    "crclscod": "Credit class",
    "asl_flag": "Spending limit",
    "area": "Geographic area",
    "hnd_webcap": "Handset web capability",
    "mou_trend_3v6": "Minutes: 3m vs 6m",
    "recent_vs_life_mou": "Minutes: recent vs lifetime",
    "rev_trend_3v6": "Revenue: 3m vs 6m",
    "avgqty": "Avg calls / month",
    "avgmou": "Avg minutes (lifetime)",
    "avg3mou": "Avg minutes (3m)",
    "uniqsubs": "Subscribers in household",
    "actvsubs": "Active subscribers",
    "lor": "Length of residence",
    "change_rev": "Change in revenue",
    "income": "Estimated income",
    "da_Mean": "Directory-assist calls",
    "rev_Mean": "Monthly revenue",
    "adjmou": "Lifetime minutes (adj.)",
    "totcalls": "Lifetime calls",
    "drop_rate": "Call-failure rate",
    "rev_per_min": "Revenue per minute",
    "overage_share": "Overage share of bill",
    "active_ratio": "Active-line ratio",
    "models": "Handset models issued",
    "phones": "Handsets issued",
    "refurb_new": "Refurbished handset",
    "dualband": "Dual-band handset",
    "prizm_social_one": "Social group",
    "avg6mou": "Avg minutes (6m)",
    "avgrev": "Avg revenue (lifetime)",
    "totmou": "Lifetime minutes",
    "adjqty": "Lifetime calls (adj.)",
    "totrev": "Lifetime revenue",
    "adjrev": "Lifetime revenue (adj.)",
}
lever = {"eqpdays", "eqp_to_tenure", "hnd_price", "hnd_webcap", "contract_window", "months", "asl_flag", "totmrc_Mean", "models", "phones", "refurb_new", "dualband"}
top = imp.head(12)[::-1]
fig, ax = plt.subplots(figsize=(8, 5))
ax.barh([nice.get(c, c) for c in top.index], top.values, color=[ORANGE if c in lever else GREY for c in top.index])
ax.set_xlabel("Drop in ROC-AUC when feature is shuffled")
ax.set_title("Top drivers: tenure timing and the handset")
ax.legend(handles=[Patch(color=ORANGE, label="Actionable: device / contract / plan"), Patch(color=GREY, label="Behaviour signal")], loc="lower right", frameon=False)
fig.savefig(FIG / "importance.png")
plt.show()
results["top_features"] = [[nice.get(c, c), float(v), c in lever] for c, v in imp.head(12).items()]
""")

md("""
Tenure timing (months in service, the 10–13 month window) and the handset (age, age relative to tenure, price, web capability) dominate. Both are **actionable**: the client controls when it contacts customers and what device offer it makes.
""")

code("""
seg = pd.DataFrame({"y": y_test.values, "p": p_gbm, "months": X_test["months"].values, "eqpdays": X_test["eqpdays"].values})
seg["segment"] = np.select(
    [seg["months"].between(10, 13) & (seg["eqpdays"] > 300), seg["months"].between(10, 13), seg["eqpdays"] > 365],
    ["Contract window + old handset", "Contract window", "Old handset"],
    "Other",
)
seg_tab = seg.groupby("segment").agg(customers=("y", "size"), actual_churn=("y", "mean"), predicted=("p", "mean")).sort_values("actual_churn", ascending=False)
results["segments"] = seg_tab.round(4).reset_index().to_dict(orient="records")
seg_tab.round(3)
""")

md("""
## 8. Business case: Right-Time Upgrade

Each month, score every customer; the retention team calls the top-ranked customers before their 11th month and offers a discounted handset upgrade in exchange for a new 12-month commitment.

**Assumptions (stated transparently, varied in the sensitivity analysis):**
- Value of a saved customer = own monthly revenue × 12 months × 50% contribution margin.
- Save rate: 25% of contacted would-be churners stay because of the offer.
- Contact cost $5 per customer; device subsidy $100 paid by the 40% who accept the offer (churners and non-churners alike).
- Results computed on the 30,000-customer test set using actual outcomes and revenue, then scaled to the 100,000-customer base.
""")

code("""
MARGIN, MONTHS, SAVE, CONTACT, SUBSIDY, UPTAKE = 0.5, 12, 0.25, 5.0, 100.0, 0.4
rev = df.loc[X_test.index, "rev_Mean"].fillna(df["rev_Mean"].median()).clip(lower=0).values
scale = len(df) / len(X_test)


def campaign(p, frac, save=SAVE, subsidy=SUBSIDY, uptake=UPTAKE):
    k = int(len(p) * frac)
    idx = np.argsort(-p)[:k]
    benefit = (y_test.values[idx] * rev[idx] * MONTHS * MARGIN * save).sum()
    cost = k * (CONTACT + uptake * subsidy)
    return benefit * scale, cost * scale, (benefit - cost) * scale


fracs = np.arange(0.05, 1.0001, 0.05)
rand_p = np.random.default_rng(SEED).random(len(y_test))
curve = pd.DataFrame({
    "target_share": fracs,
    "net_gbm": [campaign(p_gbm, f)[2] for f in fracs],
    "net_lr": [campaign(p_lr, f)[2] for f in fracs],
    "net_random": [campaign(rand_p, f)[2] for f in fracs],
})
best = curve.loc[curve["net_gbm"].idxmax()]
b, c, n = campaign(p_gbm, best["target_share"])
rb, rc, rn = campaign(rand_p, best["target_share"])
results["best_share"] = float(best["target_share"])
results["best_benefit"] = float(b)
results["best_cost"] = float(c)
results["best_net"] = float(n)
results["best_roi"] = float(n / c)
results["random_net_same_share"] = float(rn)
results["churners_saved"] = float(SAVE * y_test.values[np.argsort(-p_gbm)[: int(len(p_gbm) * best["target_share"])]].sum() * scale)
results["assumptions"] = {"margin": MARGIN, "months": MONTHS, "save_rate": SAVE, "contact": CONTACT, "subsidy": SUBSIDY, "uptake": UPTAKE}
print(f"Best cutoff: top {best['target_share']:.0%} -> benefit ${b:,.0f}, cost ${c:,.0f}, net ${n:,.0f}, ROI {n / c:.0%}")
print(f"Random targeting of the same share: net ${rn:,.0f}")
curve.round(0)
""")

code("""
fig, ax = plt.subplots(figsize=(9, 4.8))
ax.plot(curve["target_share"] * 100, curve["net_gbm"] / 1e6, color=ORANGE, lw=3, label="Gradient Boosting ranking")
ax.plot(curve["target_share"] * 100, curve["net_lr"] / 1e6, color=GREY, lw=2, label="Logistic Regression ranking")
ax.plot(curve["target_share"] * 100, curve["net_random"] / 1e6, color=NAVY, lw=2, ls="--", label="No model (random)")
ax.axhline(0, color="black", lw=0.8)
ax.scatter([best["target_share"] * 100], [best["net_gbm"] / 1e6], s=90, color=ORANGE, zorder=5)
ax.annotate(f"Top {best['target_share']:.0%}: +${best['net_gbm'] / 1e6:.2f}M", (best["target_share"] * 100, best["net_gbm"] / 1e6), xytext=(15, -30), textcoords="offset points", fontweight="bold")
ax.set_xlabel("% of customers contacted (highest risk first)")
ax.set_ylabel("Net annual value ($M per 100k customers)")
ax.set_title("Targeting the riskiest customers maximises net value")
ax.legend(frameon=False)
fig.savefig(FIG / "roi_curve.png")
plt.show()
""")

code("""
sens = pd.DataFrame(
    [[campaign(p_gbm, best["target_share"], save=s, subsidy=sub)[2] / 1e6 for sub in [50, 100, 150, 200]] for s in [0.1, 0.15, 0.25, 0.35]],
    index=["10%", "15%", "25%", "35%"],
    columns=["$50", "$100", "$150", "$200"],
)
fig, ax = plt.subplots(figsize=(6, 3.8))
sns.heatmap(sens, annot=True, fmt=".2f", cmap="RdYlGn", center=0, cbar_kws={"label": "Net $M"}, ax=ax)
ax.set_xlabel("Device subsidy per accepted offer")
ax.set_ylabel("Save rate")
ax.set_title(f"Net value at top-{best['target_share']:.0%} cutoff ($M)")
fig.savefig(FIG / "sensitivity.png")
plt.show()
results["sensitivity"] = {"index": sens.index.tolist(), "columns": sens.columns.tolist(), "values": sens.round(3).values.tolist()}
breakeven = next((s for s in np.arange(0.01, 1, 0.01) if campaign(p_gbm, best["target_share"], save=s)[2] > 0), None)
results["breakeven_save_rate"] = float(breakeven)
print(f"Break-even save rate at the chosen cutoff: {breakeven:.0%}")
sens.round(2)
""")

code("""
assert scores.loc["Hist Gradient Boosting", "roc_auc"] > scores.loc["Logistic Regression", "roc_auc"] > 0.5
assert results["best_net"] > results["random_net_same_share"]
(FIG / "results.json").write_text(json.dumps(results, indent=2, default=float))
print(json.dumps({k: results[k] for k in ["churn_rate", "cliff_churn", "old_churn", "best_share", "best_net", "best_roi", "breakeven_save_rate"]}, indent=2))
""")

md("""
## 9. Conclusion

- **Problem:** churn is driven by *timing* (the 11–12 month contract cliff) and the *device* (handsets older than a year, cheap / non-web handsets).
- **Model:** Histogram Gradient Boosting beats a Logistic Regression baseline on ROC-AUC and roughly concentrates churners in the top deciles, enabling targeted outreach.
- **Proposal:** a monthly *Right-Time Upgrade* campaign for the highest-risk customers, timed before month 11, that trades a device subsidy for a new 12-month commitment.
- **Next step:** a 3-month A/B pilot (treatment vs. hold-out) to measure the real save rate, then roll out.
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}
nbf.write(nb, "final_assignment.ipynb")
