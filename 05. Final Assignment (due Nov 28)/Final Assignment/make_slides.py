import json
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

FIG = Path("figures")
R = json.loads((FIG / "results.json").read_text())
G = R["scores"]["Hist Gradient Boosting"]
L = R["scores"]["Logistic Regression"]
NAVY, ORANGE, GREY, LIGHT, INK, PAPER = "#1F3A5F", "#E07A1F", "#6B7785", "#EEF2F6", "#1B1F24", "#FFFFFF"
W, H = 13.333, 7.5
plt.rcParams["font.family"] = ["Helvetica Neue", "Arial", "sans-serif"]
plt.rcParams["text.parse_math"] = False
TOTAL = 15


def new(n, title, kicker=None, cite=None):
    fig = plt.figure(figsize=(W, H), facecolor=PAPER)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    ax.add_patch(Rectangle((0, H - 0.12), W, 0.12, color=NAVY))
    if kicker:
        ax.text(0.6, H - 0.55, kicker.upper(), color=ORANGE, fontsize=11, fontweight="bold")
    ax.text(0.6, H - 1.05, title, color=INK, fontsize=24, fontweight="bold", va="center")
    ax.plot([0.6, W - 0.6], [0.55, 0.55], color="#D5DBE1", lw=0.8)
    ax.text(W - 0.6, 0.3, f"{n} / {TOTAL}", color=GREY, fontsize=9, ha="right")
    ax.text(0.6, 0.3, "Company A · Right-Time Upgrade PoC", color=GREY, fontsize=9)
    if cite:
        ax.text(3.6, 0.3, "Sources: " + cite, color=GREY, fontsize=8.5)
    return fig, ax


def img(fig, name, x, y, w, h):
    a = fig.add_axes([x / W, y / H, w / W, h / H])
    im = plt.imread(FIG / name)
    a.imshow(im)
    a.axis("off")
    a.set_aspect("equal", anchor="C")
    return a


def card(ax, x, y, w, h, head, body, color=NAVY, fill=LIGHT, size=12.5, wrap=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fill, ec="none"))
    ax.add_patch(Rectangle((x, y + h - 0.08), w, 0.08, color=color))
    ax.text(x + 0.22, y + h - 0.38, head, fontsize=size + 1.5, fontweight="bold", color=color, va="top")
    wrap = wrap or int(w * 8.2 * 12.5 / size)
    lines = []
    for para in body.split("\n"):
        lines += textwrap.wrap(para, wrap) or [""]
    ax.text(x + 0.22, y + h - 0.85, "\n".join(lines), fontsize=size, color=INK, va="top", linespacing=1.45)


def bullets(ax, x, y, items, size=14, wrap=60, gap=0.18, color=INK):
    for it in items:
        lines = textwrap.wrap(it, wrap)
        ax.text(x, y, "■", color=ORANGE, fontsize=size * 0.6, va="top")
        ax.text(x + 0.3, y + 0.03, "\n".join(lines), fontsize=size, color=color, va="top", linespacing=1.35)
        y -= len(lines) * size * 0.0235 + gap
    return y


def big(ax, x, y, value, label, color=ORANGE, size=34, wrap=24):
    ax.text(x, y, value, fontsize=size, fontweight="bold", color=color, va="top")
    ax.text(x, y - size * 0.021, "\n".join(textwrap.wrap(label, wrap)), fontsize=11.5, color=GREY, va="top", linespacing=1.3)


def box(ax, x, y, w, h, text, fc=NAVY, tc="white", size=12.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.1", fc=fc, ec="none"))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=tc, fontsize=size, fontweight="bold", linespacing=1.3)


def arrow(ax, x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=18, color=GREY, lw=1.6))


pdf = PdfPages("slides.pdf")
m = lambda v: f"${v / 1e6:.2f}M"
pct = lambda v: f"{v:.0%}"

fig = plt.figure(figsize=(W, H), facecolor=NAVY)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")
ax.add_patch(Rectangle((0.6, 4.55), 1.2, 0.08, color=ORANGE))
ax.text(0.6, 4.1, "Right-Time Upgrade", color="white", fontsize=46, fontweight="bold", va="center")
ax.text(0.6, 3.25, "Predicting churn to win back customers before their contract cliff", color="#C9D4E0", fontsize=20, va="center")
ax.text(0.6, 2.2, "Data-driven business proposal for Company A  ·  Proof of Concept", color="white", fontsize=14)
ax.text(0.6, 1.75, "GCI World 2026 · Final Assignment", color="#C9D4E0", fontsize=12)
ax.text(0.6, 0.6, "Prepared by the IT consulting team · November 2026", color="#8FA3B8", fontsize=11)
pdf.savefig(fig)
plt.close(fig)

fig, ax = new(2, "Executive summary", "The one-page answer")
card(ax, 0.6, 3.75, 3.9, 2.35, "The problem",
     f"Churn is {pct(R['churn_rate'])} of the sampled base. It peaks at {pct(R['churn_m11'])} in month 11 (contract expiry) and rises with handset age: {pct(R['eqp_band_churn']['>3y'])} for phones over 3 years old.")
card(ax, 4.72, 3.75, 3.9, 2.35, "The model",
     f"Histogram Gradient Boosting scores every customer's churn risk. ROC-AUC {G['roc_auc']:.3f} vs {L['roc_auc']:.3f} for Logistic Regression; the top-20% list is {G['precision_top20']:.0%} churners (lift ×{G['lift_top20']:.2f}).", color=ORANGE)
card(ax, 8.84, 3.75, 3.9, 2.35, "The proposal",
     "Each month, call the highest-risk customers before month 11 and offer a discounted handset upgrade in exchange for a new 12-month commitment.")
ax.add_patch(FancyBboxPatch((0.6, 0.95), 12.14, 2.45, boxstyle="round,pad=0.02,rounding_size=0.12", fc=NAVY, ec="none"))
ax.text(0.95, 3.0, "EXPECTED IMPACT · PER 100,000 CUSTOMERS PER YEAR", color="#C9D4E0", fontsize=11, fontweight="bold")
for i, (v, lab) in enumerate([
    (f"+{m(R['best_net'])}", "net value after all campaign costs"),
    (f"{R['churners_saved']:,.0f}", "would-be churners retained"),
    (pct(R['best_roi']), "return on campaign spend"),
    (f"−{m(-R['random_net_same_share'])}", "same campaign without the model (random targeting) loses money"),
]):
    ax.text(0.95 + i * 3.0, 2.45, v, color=ORANGE if i == 0 else "white", fontsize=32, fontweight="bold", va="top")
    ax.text(0.95 + i * 3.0, 1.62, "\n".join(textwrap.wrap(lab, 28)), color="#C9D4E0", fontsize=11.5, va="top", linespacing=1.3)
pdf.savefig(fig)
plt.close(fig)

fig, ax = new(3, "A saturated market: growth now comes from keeping customers", "Market analysis", "[1] CTIA 2025 · [2] GSMA 2025 · [3][4] carrier Q1 2025 results · [5] Reichheld & Sasser 1990 · [6] Reviews.org 2026")
big(ax, 0.6, 5.95, "579M", "US wireless connections in 2024: 1.7 per person, so there is little room left to grow [1]", NAVY)
big(ax, 3.7, 5.95, "0.8–0.9%", "postpaid phone churn per month at AT&T and Verizon, ≈10% of the base a year [3][4]", ORANGE)
big(ax, 6.8, 5.95, "−289k", "postpaid phones Verizon lost in Q1 2025 after raising prices, its worst quarter since 2017 [3]", NAVY)
big(ax, 9.9, 5.95, "32 mo", "average time owners now keep a smartphone, up from 29 months a year earlier [6]", ORANGE)
ax.plot([0.6, W - 0.6], [3.85, 3.85], color="#D5DBE1", lw=0.8)
ax.text(0.6, 3.5, "What this means for Company A", fontsize=16, fontweight="bold", color=INK, va="top")
bullets(ax, 0.6, 2.95, [
    "Zero-sum market: each customer won is taken from a rival, and each customer lost goes to one. Retention is the cheapest way to grow.",
    "Retaining 5% more customers can raise profits by 25–95% [5]; mobile adds about $1.6T a year to the North American economy [2].",
    "People keep phones longer, so the handset upgrade at contract renewal is the moment that decides whether they stay.",
], size=13.5, wrap=150, gap=0.16)
pdf.savefig(fig)
plt.close(fig)

fig, ax = new(4, "Data and approach", "What we worked with")
steps = [("Client.csv\n+ Record.csv", NAVY), ("Merge on\nCustomer_ID\n100k × 100", NAVY), ("EDA:\nwhere & when\nchurn happens", ORANGE), ("Features +\n2 models", ORANGE), ("Risk score\nper customer", NAVY), ("Campaign\nROI & cutoff", NAVY)]
for i, (t, c) in enumerate(steps):
    x = 0.6 + i * 2.1
    box(ax, x, 4.55, 1.75, 1.35, t, fc=c, size=12.5)
    if i < len(steps) - 1:
        arrow(ax, x + 1.78, 5.22, x + 2.08, 5.22)
card(ax, 0.6, 0.95, 3.9, 3.1, "Dataset",
     f"{R['n_customers']:,} customers, one row each. About 100 columns: usage, billing, call quality, tenure, handset and household demographics. Target: churn 31–60 days after the observation date.")
card(ax, 4.72, 0.95, 3.9, 3.1, "Data quality",
     "Household demographics are 30–50% missing and are not levers the client can pull. Many revenue and minutes columns are near-duplicates (|r| > 0.95). No single column leaks the target (max |r| with churn is 0.11).", color=ORANGE)
card(ax, 8.84, 0.95, 3.9, 3.1, "Caveat on the base rate",
     f"Churn in the sample is {pct(R['churn_rate'])}, against roughly 1% a month in the market [3]. The sample is enriched with churners, so we report impact per 100k scored customers and use the model to rank risk, not to forecast an absolute churn rate.", color=GREY)
pdf.savefig(fig)
plt.close(fig)

fig, ax = new(5, "Finding 1: churn more than doubles at the 11–12 month contract cliff", "EDA")
img(fig, "tenure.png", 0.5, 0.75, 8.1, 5.0)
big(ax, 9.0, 5.75, pct(R["churn_m9"]), "churn at month 9, while customers are still committed", NAVY, 32)
big(ax, 9.0, 4.2, pct(R["churn_m11"]), "churn at month 11, when the first-year contract ends", ORANGE, 32)
bullets(ax, 9.0, 2.6, [f"{pct(R['cliff_share'])} of customers are in months 10–13 right now.", "The offer has to reach customers in months 9–10, before the cliff."], size=13, wrap=34)
pdf.savefig(fig)
plt.close(fig)

fig, ax = new(6, "Finding 2: the older the handset, the higher the churn", "EDA")
img(fig, "eqpdays.png", 0.5, 0.75, 7.6, 5.0)
big(ax, 8.6, 5.75, pct(R["old_share"]), "of customers use a handset older than 1 year", NAVY, 32)
big(ax, 8.6, 4.2, f"{R['old_churn']:.0%} vs {R['new_churn']:.0%}", "churn for handsets older vs newer than 1 year", ORANGE, 32)
bullets(ax, 8.6, 2.6, ["Churn rises steadily with handset age.", "An old phone gives a customer a reason to shop around at renewal, and a free upgrade from a rival is a common pitch."], size=13, wrap=40)
pdf.savefig(fig)
plt.close(fig)

fig, ax = new(7, "Finding 3: low-end devices and falling usage are early warnings", "EDA")
img(fig, "device_segments.png", 0.4, 2.35, 7.4, 3.55)
img(fig, "quintiles.png", 7.9, 2.35, 5.1, 3.55)
bullets(ax, 0.6, 2.05, [
    f"Customers on handsets priced at $40 or less churn at {R['cheap_handset_churn']:.0%}, against {R['premium_handset_churn']:.0%} for $130–200 handsets. Accounts without a spending limit also churn more.",
    "Shrinking minutes and low recurring charges signal disengagement. High care-call and dropped-call counts mostly mark heavy users, so they look 'safe' on their own. A model is needed to separate these effects.",
], size=12.5, wrap=145, gap=0.12)
pdf.savefig(fig)
plt.close(fig)

fig, ax = new(8, "Problem definition: who will leave next, and is saving them worth it?", "From insight to ML task")
rows = [
    ("Business objective", "Cut voluntary churn profitably by reaching the right customers, at the right time, with the right offer"),
    ("Target variable", "churn: 1 if the customer leaves 31–60 days after observation. This is the outcome the client loses money on, and EDA shows it can be predicted from timing and device signals"),
    ("ML task", "Binary classification. The output probability is used to rank customers by risk"),
    ("Primary metric", "ROC-AUC: how well the ranking separates leavers from stayers at every cutoff. It fits a campaign that contacts the top-ranked customers"),
    ("Secondary metrics", "Accuracy (meaningful because classes are balanced), precision, recall and F1 at 0.5, and lift in the top 20%"),
    ("Who acts, and how", "The CRM / retention team receives a ranked list each month and calls customers with an upgrade offer"),
]
y = 5.95
for k, v in rows:
    ax.add_patch(Rectangle((0.6, y - 0.72), 12.14, 0.72, color=LIGHT if rows.index((k, v)) % 2 == 0 else PAPER))
    ax.text(0.85, y - 0.36, k, fontsize=13.5, fontweight="bold", color=NAVY, va="center")
    ax.text(3.9, y - 0.36, "\n".join(textwrap.wrap(v, 100)), fontsize=12.5, color=INK, va="center", linespacing=1.3)
    y -= 0.8
pdf.savefig(fig)
plt.close(fig)

fig, ax = new(9, "Modelling: a simple baseline vs. gradient-boosted trees", "How the model was built", "[7] Pedregosa et al. 2011 · [8] Ke et al. 2017 · [9] Breiman 2001")
card(ax, 0.6, 3.3, 3.9, 2.85, "1 · Features",
     "Raw usage, billing, tenure and device columns, plus engineered signals: handset age ÷ tenure, a 10–13 month contract-window flag, 3- vs 6-month usage trend, call-failure rate and overage share. The ethnicity code is excluded for fairness.", size=12)
card(ax, 4.72, 3.3, 3.9, 2.85, "2 · Logistic Regression",
     "Baseline. A linear, interpretable model. Needs median imputation, scaling and one-hot encoding. It cannot represent the month-11 spike without hand-built bins.", color=GREY, size=12)
card(ax, 8.84, 3.3, 3.9, 2.85, "3 · Hist Gradient Boosting",
     "Chosen model (scikit-learn [7], same family as LightGBM [8]). Hundreds of small trees, each correcting the ones before it. Captures non-linear spikes, handles missing values and categories natively, and trains in seconds.", color=ORANGE, size=12)
ax.text(0.6, 2.85, "Validation: stratified 70/30 train–test split (seed 42), 5-fold cross-validation on the training set, early stopping on a 10% validation slice, and permutation importance on the test set [9].", fontsize=12.5, color=INK, va="top", wrap=True)
hdr = ["Model", "ROC-AUC", "Accuracy", "Precision", "Recall", "F1", "Top-20% precision"]
data = [["Random targeting", "0.500", "50.0%", "—", "—", "—", f"{R['churn_rate']:.1%}"]]
for nm, s in [("Logistic Regression", L), ("Hist Gradient Boosting", G)]:
    data.append([nm, f"{s['roc_auc']:.3f}", f"{s['accuracy']:.1%}", f"{s['precision']:.1%}", f"{s['recall']:.1%}", f"{s['f1']:.3f}", f"{s['precision_top20']:.1%}"])
xs = [0.6, 4.0, 5.45, 6.9, 8.35, 9.8, 11.0]
y = 2.2
for j, h in enumerate(hdr):
    ax.text(xs[j] + 0.1, y, h, fontsize=11.5, fontweight="bold", color=GREY, va="center")
for i, r in enumerate(data):
    yy = y - 0.42 * (i + 1)
    best = i == 2
    if best:
        ax.add_patch(Rectangle((0.6, yy - 0.2), 12.14, 0.4, color="#FCEBDC"))
    for j, v in enumerate(r):
        ax.text(xs[j] + 0.1, yy, v, fontsize=12.5, fontweight="bold" if best else "normal", color=INK, va="center")
pdf.savefig(fig)
plt.close(fig)

fig, ax = new(10, f"Result: the model finds churners {G['lift_top20']:.1f}× better than chance in its top 20%", "Model evaluation")
img(fig, "model_eval.png", 0.4, 0.75, 8.6, 5.15)
ax.text(9.3, 5.85, "Hist Gradient Boosting", fontsize=13, fontweight="bold", color=NAVY, va="top")
ax.text(9.3, 5.45, f"ROC-AUC  {G['roc_auc']:.3f}", fontsize=24, fontweight="bold", color=ORANGE, va="top")
ax.text(9.3, 4.85, f"5-fold CV  {R['cv_auc_mean']:.3f} ± {R['cv_auc_std']:.3f}\nAccuracy  {G['accuracy']:.1%}   F1  {G['f1']:.3f}", fontsize=12.5, color=INK, va="top", linespacing=1.5)
bullets(ax, 9.3, 3.85, [
    f"Top-decile customers churn at {R['decile_churn'][0]:.0%}; bottom-decile at {R['decile_churn'][-1]:.0%}.",
    "Cross-validation and test scores agree, so the model is not overfitting.",
    "An AUC near 0.7 is typical for behavioural churn data. It is good enough to rank, but not to judge individuals, which is why we target groups.",
], size=12, wrap=36, gap=0.14)
pdf.savefig(fig)
plt.close(fig)

fig, ax = new(11, "What drives the score: tenure timing and the handset", "Model insight → business lever")
img(fig, "importance.png", 0.4, 0.75, 7.6, 5.15)
ax.text(8.4, 5.85, "How to read it", fontsize=14, fontweight="bold", color=NAVY, va="top")
ax.text(8.4, 5.45, "Shuffle one column and see how much worse\nthe ranking gets. A bigger drop means it matters more.", fontsize=11.5, color=GREY, va="top", linespacing=1.3)
bullets(ax, 8.4, 4.55, [
    "Months in service and handset age are the top actionable drivers, which confirms Findings 1 and 2.",
    "Falling minutes is the strongest warning signal. It tells us who to call, not what to offer.",
    "Recurring charge and handset price point to plan and device fit. The upgrade offer can move both.",
], size=12.5, wrap=38, gap=0.16)
pdf.savefig(fig)
plt.close(fig)

fig, ax = new(12, "Proposal: the Right-Time Upgrade programme", "Business proposal")
flow = [("1  SCORE", "Run the model every month\non all active customers"), ("2  SELECT", f"Top {R['best_share']:.0%} by risk,\nprioritising months 9–10\nand handsets > 1 year"), ("3  OFFER", "Retention call: $100 off\nan upgrade for a new\n12-month commitment"), ("4  LEARN", "Hold out 10% as control.\nMeasure saves, retrain\nevery quarter")]
for i, (h, t) in enumerate(flow):
    x = 0.6 + i * 3.1
    box(ax, x, 4.7, 2.75, 0.62, h, fc=ORANGE if i == 2 else NAVY, size=14)
    ax.text(x + 1.375, 4.5, t, ha="center", va="top", fontsize=12.5, color=INK, linespacing=1.35)
    if i < 3:
        arrow(ax, x + 2.8, 5.01, x + 3.07, 5.01)
seg = {s["segment"]: s for s in R["segments"]}
cw = seg["Contract window + old handset"]
card(ax, 0.6, 0.95, 5.95, 2.25, "Why this offer, for these customers",
     f"It answers both drivers at once. Customers in the contract window with an old handset churn at {cw['actual_churn']:.0%}, and the model predicts {cw['predicted']:.0%} for them. The upgrade fixes the device problem, and the new commitment resets the contract clock.", size=12.5)
card(ax, 6.79, 0.95, 5.95, 2.25, "Why the model is needed",
     f"A blanket offer to everyone loses money, because half of the recipients would have stayed anyway. Ranking by risk puts the subsidy where churners are concentrated: {G['precision_top20']:.0%} of the top 20% would leave, against {R['churn_rate']:.0%} on average.", color=ORANGE, size=12.5)
pdf.savefig(fig)
plt.close(fig)

a = R["assumptions"]
fig, ax = new(13, f"Impact: +{m(R['best_net'])} a year per 100k customers, and the model is what makes it pay", "Quantified business impact")
img(fig, "roi_curve.png", 0.4, 2.0, 7.2, 3.95)
img(fig, "sensitivity.png", 7.75, 2.0, 5.2, 3.95)
ax.text(0.6, 1.75, "Assumptions", fontsize=12.5, fontweight="bold", color=NAVY, va="top")
ax.text(0.6, 1.42, f"Saved customer = own monthly revenue (avg ${R['arpu_mean']:.0f}) × {a['months']} months × {a['margin']:.0%} margin · save rate {a['save_rate']:.0%} of contacted churners · ${a['contact']:.0f} per call · ${a['subsidy']:.0f} subsidy taken by {a['uptake']:.0%} of those contacted\nAt the top-{R['best_share']:.0%} cutoff: benefit {m(R['best_benefit'])} − cost {m(R['best_cost'])} = net +{m(R['best_net'])} (ROI {R['best_roi']:.0%}). Break-even save rate is {R['breakeven_save_rate']:.0%}. Random targeting at the same size: −{m(-R['random_net_same_share'])}.", fontsize=11, color=INK, va="top", linespacing=1.5)
pdf.savefig(fig)
plt.close(fig)

fig, ax = new(14, "Next steps: a 3-month pilot proves the save rate before roll-out", "Roadmap and risks")
phases = [("Month 0–1", "Set up", "Connect the monthly data feed, rescore customers, set up a 10% control group, and agree the offer terms with Finance"), ("Month 1–3", "Pilot", "Run the campaign in 2–3 regions. Measure the real save rate and offer uptake against the control group"), ("Month 4+", "Scale", "Go nationwide if the save rate is above 21%. Tune the cutoff and subsidy with the sensitivity grid, and retrain each quarter")]
for i, (t, h, b) in enumerate(phases):
    x = 0.6 + i * 4.1
    ax.text(x, 5.9, t, fontsize=11.5, color=GREY, fontweight="bold", va="top")
    card(ax, x, 3.35, 3.85, 2.3, h, b, color=[NAVY, ORANGE, NAVY][i], size=12.5)
ax.text(0.6, 2.95, "Risks and mitigations", fontsize=14, fontweight="bold", color=NAVY, va="top")
bullets(ax, 0.6, 2.5, [
    f"Save rate below break-even ({R['breakeven_save_rate']:.0%}): the pilot measures it before any large spend, and the subsidy can be lowered to $50.",
    "The sample is enriched with churners: recalibrate the model on Company A's true base rate before setting budgets.",
    "Subsidy cannibalisation (customers who would have upgraded anyway): the control group captures this effect.",
], size=12.5, wrap=150, gap=0.12)
pdf.savefig(fig)
plt.close(fig)

fig, ax = new(15, "References", "Sources")
refs = [
    "[1] CTIA (2025). 2025 Annual Wireless Industry Survey highlights, via Benton Institute. https://www.benton.org/headlines/ctia-2025-annual-survey-highlights",
    "[2] GSMA Intelligence (2025). The Mobile Economy North America 2025. https://www.gsma.com/solutions-and-impact/connectivity-for-good/mobile-economy/northamerica/",
    "[3] RCR Wireless News (24 Apr 2025). Verizon takes hit on postpaid churn but hits back with record Q1 earnings. https://www.rcrwireless.com/20250424/business/verizon-q1",
    "[4] Benzinga (Apr 2025). AT&T adds 324 thousand postpaid subscribers in Q1, outpaces Verizon's 289 thousand loss. https://www.benzinga.com/news/earnings/25/04/44947739/",
    "[5] Reichheld, F. F., & Sasser, W. E. (1990). Zero Defections: Quality Comes to Services. Harvard Business Review, 68(5), 105–111.",
    "[6] MacTech / Reviews.org (16 Sep 2026). The average smartphone lifespan has jumped 10% year over year, reaching 32 months. https://www.mactech.com/2026/09/16/the-average-smartphone-lifespan-has-jumped-10-year-over-year-reaching-32-months/",
    "[7] Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. Journal of Machine Learning Research, 12, 2825–2830.",
    "[8] Ke, G. et al. (2017). LightGBM: A Highly Efficient Gradient Boosting Decision Tree. Advances in Neural Information Processing Systems 30.",
    "[9] Breiman, L. (2001). Random Forests. Machine Learning, 45(1), 5–32 (permutation importance).",
    "[10] GCI World 2026 Final Assignment tutorial notebook and Company A dataset overview (course materials).",
]
y = 6.0
for r in refs:
    lines = textwrap.wrap(r, 175)
    ax.text(0.6, y, "\n".join(lines), fontsize=10.5, color=INK, va="top", linespacing=1.3)
    y -= 0.24 * len(lines) + 0.14
pdf.savefig(fig)
plt.close(fig)

pdf.close()
