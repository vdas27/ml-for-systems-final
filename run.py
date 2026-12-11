"""Train on January, freeze models, score February–December, and write the report.

Usage: python run.py --day-of-month 15     (see README.md)
"""
import argparse
import json
import platform
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import average_precision_score, f1_score

from data_source import add_sampling_arguments, sample_months, smoke_samples

SIGNALS = ("Low confidence", "AE reconstruction", "CADE-style distance")
BUDGET = 0.10  # share of each month's flows an operator would review
OUTCOMES = ("Correct", "Known-service error", "Held-out service")
OUTCOME_COLORS = {"Correct": "#b4b4b4", "Known-service error": "#f47230",
                  "Held-out service": "#257de0"}
# The two signals the main figure compares.
CONFIDENCE, CADE = "Low confidence", "CADE-style distance"
GROUPS = ("Both", "Confidence only", "CADE only", "Neither")


def flag_top(scores, rng, budget=BUDGET):
    """Mark the highest-scoring `budget` share of flows, breaking ties at random."""
    order = np.lexsort((rng.random(len(scores)), -scores))
    flagged = np.zeros(len(scores), dtype=bool)
    flagged[order[:int(np.ceil(budget * len(scores)))]] = True
    return flagged


def evaluate(scored, labels, known, month, rng):
    """Monthly accuracy, per-service F1, detection metrics and per-flow flags for one month."""
    prediction = np.asarray(known)[scored[:, 0].astype(int)]
    seen = np.isin(labels, known)
    wrong = prediction != labels
    monthly = {
        "month": month, "flows": len(labels), "known_flows": int(seen.sum()),
        "held_out_share": (~seen).mean(), "mixed_accuracy": (~wrong).mean(),
        "known_accuracy": (~wrong[seen]).mean() if seen.any() else np.nan,
    }
    present = [label for label in known if np.any(labels == label)]
    f1 = f1_score(labels[seen], prediction[seen], labels=present, average=None,
                  zero_division=0) if present else []
    service_rows = [
        {"month": month, "service": label, "f1": value, "support": int((labels == label).sum())}
        for label, value in zip(present, f1)
    ]
    monthly["known_macro_f1"] = np.mean(f1) if present else np.nan
    flows = {"month": month,
             "outcome": np.select([~seen, wrong], OUTCOMES[2:0:-1], OUTCOMES[0])}
    rows = []
    for signal, values in zip(SIGNALS, scored[:, 1:].T):
        monthly[f"{signal} mean (known)"] = values[seen].mean() if seen.any() else np.nan
        monthly[f"{signal} mean (mixed)"] = values.mean()
        flagged_all = flag_top(values, rng)
        flows[signal] = values
        flows[f"{signal} flagged"] = flagged_all
        for task, truth, scores, flagged in (
            ("All errors", wrong, values, flagged_all),
            ("Known-service errors", wrong[seen], values[seen], flag_top(values[seen], rng)),
            ("Held-out services", ~seen, values, flagged_all),
        ):
            positives = truth.sum()
            hits = int(truth[flagged].sum())
            rows.append({
                "month": month, "signal": signal, "task": task,
                "positive_rate": truth.mean() if len(truth) else np.nan,
                "average_precision": average_precision_score(truth, scores)
                if 0 < positives < len(truth) else np.nan,
                "precision_at_10pct": hits / flagged.sum() if flagged.any() else np.nan,
                "recall_at_10pct": hits / positives if positives else np.nan,
            })
    return monthly, service_rows, rows, pd.DataFrame(flows)


def correlations(monthly):
    rows = []
    for population in ("known", "mixed"):
        for signal in SIGNALS:
            pair = monthly[[f"{population}_accuracy", f"{signal} mean ({population})"]].dropna()
            x, y = pair.to_numpy().T
            valid = len(x) >= 3 and np.ptp(x) > 0 and np.ptp(y) > 0
            rows.append({"population": population, "signal": signal, "months": len(x),
                         "pearson_r": pearsonr(x, y).statistic if valid else np.nan,
                         "spearman_r": spearmanr(x, y).statistic if valid else np.nan})
    return pd.DataFrame(rows)


def signal_overlap(flows):
    """Compare which flows low confidence and CADE flag, month by month and pooled."""
    conf, cade = flows[f"{CONFIDENCE} flagged"], flows[f"{CADE} flagged"]
    flows = flows.assign(group=np.select([conf & cade, conf, cade], GROUPS[:3], GROUPS[3]))
    monthly = []
    for month, frame in flows.groupby("month", sort=True):
        a, b = frame[f"{CONFIDENCE} flagged"], frame[f"{CADE} flagged"]
        both = (a & b).sum()
        monthly.append({
            "month": month,
            "shared_share": both / b.sum(),  # share of CADE's flags that confidence also flags
            "jaccard": both / (a | b).sum(),
            "score_spearman": spearmanr(frame[CONFIDENCE], frame[CADE]).statistic,
            "chance_shared_share": BUDGET,
        })
    counts = pd.crosstab(flows.group, flows.outcome).reindex(index=GROUPS, columns=OUTCOMES,
                                                             fill_value=0)
    groups = counts.div(counts.sum(axis=1), axis=0).add_prefix("share ")
    groups.insert(0, "share of flows", counts.sum(axis=1) / len(flows))
    for outcome in OUTCOMES[1:]:
        groups[f"caught of all {outcome.lower()}s"] = counts[outcome] / counts[outcome].sum()
    return pd.DataFrame(monthly), groups.reset_index(names="group"), flows


def plot_overlap(flows, overlap, groups, output, seed):
    """The main figure: do low confidence and CADE flag the same flows?"""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), layout="constrained",
                             gridspec_kw={"width_ratios": [1, 1.25, 1]})
    ranks = flows.groupby("month")[[CONFIDENCE, CADE]].rank(pct=True)
    sample = flows.sample(min(len(flows), 6000), random_state=seed).index
    ax = axes[0]
    for outcome in OUTCOMES:
        rows = sample[flows.loc[sample, "outcome"] == outcome]
        ax.scatter(ranks.loc[rows, CONFIDENCE], ranks.loc[rows, CADE], s=6, alpha=.5,
                   color=OUTCOME_COLORS[outcome], linewidths=0)
    for line in (ax.axvline, ax.axhline):
        line(1 - BUDGET, color="#333333", lw=1, ls="--")
    ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal",
           xlabel="Low-confidence rank within month (1 = most suspicious)",
           ylabel="CADE distance rank within month",
           title="(a) Per-flow suspicion ranks, Feb–Dec\n(6,000-flow random sample)")
    ax.text(.95, .97, "both\nflag", ha="center", va="top", fontsize=8,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})

    ax = axes[1]
    left = np.zeros(len(groups))
    for outcome in OUTCOMES:
        share = groups[f"share {outcome}"].to_numpy()
        ax.barh(groups.group, share, left=left, color=OUTCOME_COLORS[outcome],
                label=outcome, edgecolor="white", linewidth=1.5)
        for y, (x0, w) in enumerate(zip(left, share)):
            if w > .08:
                ax.text(x0 + w / 2, y, f"{w:.0%}", ha="center", va="center", fontsize=8)
        left += share
    ax.set_yticks(range(len(groups)),
                  [f"{g}\n({s:.1%} of flows)" for g, s in zip(groups.group, groups["share of flows"])])
    ax.invert_yaxis()
    ax.set(xlim=(0, 1), xlabel="Composition of the group",
           title=f"(b) Outcomes of flows, grouped by which signal\nflags them (top {BUDGET:.0%} per month)")
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncol=3,
               frameon=False, title="Actual outcome")

    ax = axes[2]
    ax.plot(overlap.month, overlap.shared_share, marker="o", color="#257de0",
            label="CADE flags also flagged\nby low confidence")
    ax.plot(overlap.month, overlap.chance_shared_share, ls="--", color="gray",
            label=f"Expected by chance ({BUDGET:.0%})")
    ax.set(ylim=(0, .3), ylabel="Share of CADE's flagged flows",
           title="(c) Share of CADE's flags that low\nconfidence also flags, by month")
    ax.tick_params(axis="x", rotation=45)
    ax.legend(fontsize=8)
    fig.savefig(output / "signal-overlap.png", dpi=150)
    plt.close(fig)


def plot(monthly, services, detection, output):
    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    for key in ("known_accuracy", "mixed_accuracy", "known_macro_f1"):
        ax.plot(monthly.month, monthly[key], marker="o", label=key.replace("_", " "))
    ax.set(ylabel="Score", ylim=(0, 1), title="Frozen January classifier")
    ax.tick_params(axis="x", rotation=45)
    ax.legend()
    fig.savefig(output / "accuracy.png", dpi=150)
    plt.close(fig)

    grid = services.pivot(index="service", columns="month", values="f1")
    fig, ax = plt.subplots(figsize=(9, max(5, .23 * len(grid))), layout="constrained")
    image = ax.imshow(np.ma.masked_invalid(grid.to_numpy()), aspect="auto",
                      vmin=0, vmax=1, cmap="viridis")
    ax.set_xticks(range(len(grid.columns)), grid.columns, rotation=45)
    ax.set_yticks(range(len(grid.index)), grid.index)
    fig.colorbar(image, ax=ax, label="F1")
    fig.savefig(output / "service-f1.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(3, 1, figsize=(9, 9), sharex=True, layout="constrained")
    for (task, frame), ax in zip(detection.groupby("task", sort=False), axes):
        for signal, rows in frame.groupby("signal", sort=False):
            ax.plot(rows.month, rows.average_precision, marker="o", label=signal)
        baseline = frame.drop_duplicates("month")
        ax.plot(baseline.month, baseline.positive_rate, "--", color="gray",
                label="Positive rate")
        ax.set(title=task, ylabel="Average precision", ylim=(0, 1))
    axes[0].legend(ncol=2)
    axes[-1].tick_params(axis="x", rotation=45)
    fig.savefig(output / "detection.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(11, 6), layout="constrained")
    for row, population in enumerate(("known", "mixed")):
        for column, signal in enumerate(SIGNALS):
            ax = axes[row, column]
            ax.scatter(monthly[f"{signal} mean ({population})"],
                       monthly[f"{population}_accuracy"], color="#195c80")
            ax.set(xlabel=signal, ylabel=f"{population.capitalize()} accuracy")
    fig.savefig(output / "score-accuracy.png", dpi=150)
    plt.close(fig)


def task_tables(summary):
    """One table per detection task, signals sorted best first, random baseline in the heading."""
    blocks = []
    for task in ("Known-service errors", "Held-out services", "All errors"):
        rows = summary[summary.task == task].sort_values("average_precision", ascending=False)
        table = rows.rename(columns={
            "signal": "Signal", "average_precision": "Average precision",
            "precision_at_10pct": f"Precision at {BUDGET:.0%}",
            "recall_at_10pct": f"Recall at {BUDGET:.0%}",
        }).drop(columns=["task", "positive_rate"])
        blocks.append(f"**{task}** (random baseline: {rows.positive_rate.iloc[0]:.3f})\n\n"
                      + table.to_markdown(index=False, floatfmt=".3f"))
    return "\n\n".join(blocks)


def overlap_strength(ratio):
    if ratio < .9:
        return "less often than two unrelated rankings would"
    if ratio < 1.5:
        return "about as often as chance"
    if ratio < 3:
        return "more often than chance, but far from fully"
    return "much more often than chance"


def write_report(output, r, args):
    """Render REPORT.md from the computed results. Every number below comes from `r`."""
    monthly, services, summary, corr = r["monthly"], r["services"], r["summary"], r["corr"]
    first, last, later = monthly.iloc[0], monthly.iloc[-1], monthly.iloc[1:]
    lowest = later.loc[later.known_accuracy.idxmin()]
    steps = later.known_accuracy.diff()
    drop_at = steps.idxmin() if steps.notna().any() else later.index[0]
    before, after = monthly.loc[drop_at - 1], monthly.loc[drop_at]
    tail = monthly.loc[drop_at:]
    f1 = services.pivot(index="service", columns="month", values="f1")
    service_change = (f1[after.month] - f1[before.month]).dropna().sort_values()
    worst = ", ".join(f"{name} ({change:+.2f})" for name, change in service_change.head(5).items())
    broad = int((service_change < -.2).sum())

    def stat(task, signal, column):
        row = summary[(summary.task == task) & (summary.signal == signal)]
        return float(row[column].iloc[0])

    best = summary.dropna(subset=["average_precision"]).sort_values(
        "average_precision", ascending=False).drop_duplicates("task").set_index("task")
    held_best = best.loc["Held-out services"]

    def below_random(task):
        rows = summary[(summary.task == task)
                       & (summary.average_precision < summary.positive_rate)]
        if rows.empty:
            return "Every signal ranked these flows better than random."
        names = " and ".join(f"{row.signal} ({row.average_precision:.3f})"
                             for row in rows.itertuples())
        return (f"{names} scored *below* the {rows.positive_rate.iloc[0]:.3f} random "
                "baseline: on the classifier's own mistakes, ranking by unfamiliarity "
                "does worse than not ranking at all.")

    def c(population, signal, frame=corr, column="pearson_r"):
        row = frame[(frame.population == population) & (frame.signal == signal)]
        return float(row[column].iloc[0])

    overlap, groups = r["overlap"], r["groups"].set_index("group")
    shared = overlap.shared_share.mean()
    ratio = shared / BUDGET
    conf_only, cade_only, both = (groups.loc[g] for g in ("Confidence only", "CADE only", "Both"))
    caught_held = groups["caught of all held-out services"]
    held_share = later.held_out_share.mean()
    correct_share = 1 - stat("All errors", CONFIDENCE, "positive_rate")
    seconds = r["training_seconds"]

    warning = ("**Synthetic smoke test. These results are only for pipeline verification.**\n\n"
               if args.smoke else "")
    if args.smoke:
        coverage = "This fixture uses generated sequences."
    elif args.day_of_month:
        coverage = f"Each month is represented by the capture from day {args.day_of_month}."
    elif args.days_per_month:
        coverage = f"Each month uses up to {args.days_per_month} evenly spaced daily captures."
    else:
        coverage = "Each month uses all available daily captures."
    command = "python run.py --smoke" if args.smoke else (
        "python run.py" + (f" --day-of-month {args.day_of_month}" if args.day_of_month else ""))

    report = f"""# How Fast Do Traffic Classifiers Age? Detecting Drift Without Labels

{warning}*CMSC 25422 final project. Everything on this page is generated by `{command}`;
see the [README](../README.md) for setup.*

**Summary.** We trained a small classifier that names the service behind a TLS
connection from its first 30 packets, using one day of January 2022 traffic from a
Czech ISP, and ran it unchanged for the rest of the year. Accuracy on the services it
knows fell from {first.known_accuracy:.0%} in January to {last.known_accuracy:.0%} in
December, mostly in one step between {before.month} and {after.month}. Among label-free
warning signals, the classifier's own low confidence was the best at finding its
mistakes. The CADE-style detector, built to spot unfamiliar traffic, flagged a mostly
*different* set of flows: {shared:.0%} of CADE's flagged flows were also flagged
by low confidence, compared with {BUDGET:.0%} expected if the two were unrelated. Neither signal
was good at singling out the services the classifier had never seen.

## Question

Traffic classifiers are deployed for months, but the traffic they see keeps changing.
A drifted model fails silently: it keeps making confident predictions while accuracy
falls, and confirming that needs fresh labels, which are expensive and increasingly
unavailable under encryption. We ask three questions, using true labels only for scoring:

1. **How fast does the classifier age?** Monthly accuracy and per-service F1.
2. **Which signal finds the problem flows?** Each signal ranks every flow by suspicion;
   how many of the top-ranked flows are mistakes?
3. **Which signal predicts monthly accuracy?** Correlation of each month's mean score
   with that month's accuracy.

Behind these sits the question from our proposal: *is spotting brand-new services
(CADE's strength) the same problem as spotting flows the classifier gets wrong?*
The [main figure](#main-result-do-the-two-signals-flag-the-same-flows) answers it directly.

## Data and design

**Data.** [CESNET-TLS-Year22](https://doi.org/10.1038/s41597-024-03927-4) holds a
year of TLS flows from the CESNET ISP, labelled with one of 180 services. Each flow
is described by the sizes, directions and inter-arrival times of its first 30 packets.
The full dataset has hundreds of millions of flows, so we draw a fixed sample first
(`sample.py`), commit it as `cache/sample.npz`, and every later step reads from it.
{coverage} The January sample determines the 50 most frequent services (excluding
background traffic). We draw up to {args.train_cap:,} flows per service from January
and {args.test_cap:,} per service from each later month, using seeded reservoir
sampling. The [sampling manifest](manifest.json) records the dataset commit, the
files read and their SHA-256 hashes, so the sample can be rebuilt exactly.

**Open-set setup.** A seeded draw holds out {len(r["hidden"])} of the 50 services
from all training, so they appear later as never-seen traffic:
{", ".join(r["hidden"])}. Of the January flows from the other 40 services, 80%
({r["january"][0]:,}) train the models and 20% ({r["january"][1]:,}) are kept as a
within-month reference.

**Features.** Packet sizes and times are log-transformed, the 30-packet sequences
are zero-padded, and each channel is scaled with January statistics. Neither host
names nor SNI are used.

**Models (all trained on January only, then frozen).**

| Model | Architecture | Warning score for each flow |
|:--|:--|:--|
| Classifier | 1D CNN: two convolution layers (32 and 64 filters), 40 outputs | Low confidence: 1 − top softmax probability |
| Autoencoder | MLP 90 → 96 → 16 → 96 → 90 | Reconstruction error (MSE) |
| CADE-style autoencoder | Same shape, plus a contrastive loss that pulls flows of the same service together | Distance to the nearest January service centroid, in units of that service's median absolute deviation |

All three models trained for {args.epochs} epochs in
**{sum(seconds.values()) / 60:.1f} minutes** on a laptop CPU ({r["machine"]}, 4 threads):
classifier {seconds["classifier"]:.0f} s, autoencoder {seconds["autoencoder"]:.0f} s,
CADE {seconds["cade"]:.0f} s. The classifier is deliberately small. It is scaffolding for the drift detectors.

**Flagging.** To mimic an operator with limited review time, each month every signal
flags its top {BUDGET:.0%} most suspicious flows (ties broken at random with a fixed seed).

## Main result: do the two signals flag the same flows?

For every February–December flow we know three things: whether low confidence flagged
it, whether CADE flagged it, and what it actually was (correctly classified, a
known-service error, or a held-out service the classifier could not have known).

![Low confidence and CADE flag different flows](signal-overlap.png)

{r["groups_table"]}

*Shares in each row sum to 1 across the three outcomes. The "caught" columns give the
share of all known-service errors (or held-out flows) that land in each group.*

**The signals largely disagree.** Low confidence and CADE flag the same flows
{overlap_strength(ratio)}. On average {shared:.0%} of CADE's flagged flows are also
flagged by low confidence, against {BUDGET:.0%} expected by chance
(panel c){", and this holds in every month" if (overlap.shared_share < BUDGET).all() else ""}. The per-flow scores are essentially unrelated, with a mean
within-month Spearman correlation of {overlap.score_spearman.mean():+.2f} (panel a).

**They find different things.** Flows flagged only by low confidence are
{conf_only["share Known-service error"]:.0%} known-service errors. Flows flagged only
by CADE are {cade_only["share Known-service error"]:.0%} known-service errors,
{cade_only["share Held-out service"]:.0%} held-out services and
{cade_only["share Correct"]:.0%} correctly classified flows. That correct share is higher
than the {correct_share:.0%} of all flows that are correct, so CADE spends much of its
budget on flows that look unusual but are handled correctly.

**Neither catches new services well.** Held-out services make up {held_share:.0%} of a
typical month. With a {BUDGET:.0%} budget, random flagging would catch {BUDGET:.0%} of
them and a perfect detector {min(1, BUDGET / held_share):.0%}. CADE's flagged set catches
{caught_held["Both"] + caught_held["CADE only"]:.0%} and low confidence's
{caught_held["Both"] + caught_held["Confidence only"]:.0%}; {caught_held["Neither"]:.0%}
are flagged by neither. The one hint of complementarity is the small group that
**both** signals flag ({both["share of flows"]:.1%} of flows). It is
{both["share Held-out service"]:.0%} held-out services, against a {held_share:.0%} base
rate. Requiring agreement concentrates new services, but at a tiny volume.

## Q1. How fast does the classifier age?

Known-service accuracy was {first.known_accuracy:.1%} on the January reference and
{last.known_accuracy:.1%} in December ({(last.known_accuracy - first.known_accuracy) * 100:+.1f}
percentage points). The largest month-to-month drop was from {before.month}
({before.known_accuracy:.1%}) to {after.month} ({after.known_accuracy:.1%}). From
{after.month} to December, accuracy stayed between {tail.known_accuracy.min():.1%} and
{tail.known_accuracy.max():.1%}. In other words, the classifier aged in a step rather
than a slow slide. Accuracy on the mixed sample, which includes the
{last.held_out_share:.0%} held-out flows that are always wrong, was
{last.mixed_accuracy:.1%} in December. The lowest later month was {lowest.month}.

![Monthly classifier scores](accuracy.png)

The {before.month} → {after.month} drop was broad ({broad} of {len(service_change)}
known services lost more than 0.2 F1) but led by a few services: {worst}. The heatmap
shows the step as a vertical edge.

![Per-service F1 by month](service-f1.png)

## Q2. Which signal finds the problem flows?

Each month every signal ranks all flows. *Average precision* summarizes the ranking
over all thresholds; the dashed line is the score of a random ranking. *Precision at
{BUDGET:.0%}* is the share of flagged flows that are real problems.

- **All errors:** {best.loc["All errors"].signal} was best
  (mean average precision {best.loc["All errors"].average_precision:.3f}).
- **Known-service errors:** {best.loc["Known-service errors"].signal} was best
  ({best.loc["Known-service errors"].average_precision:.3f}). Of the flows it flagged,
  {stat("Known-service errors", CONFIDENCE, "precision_at_10pct"):.1%} were wrong,
  compared with a
  {stat("Known-service errors", CONFIDENCE, "positive_rate"):.1%} error rate overall.
  {below_random("Known-service errors")}
- **Held-out services:** {held_best.signal} was best ({held_best.average_precision:.3f}),
  only slightly above the {stat("Held-out services", held_best.signal, "positive_rate"):.3f}
  random baseline. CADE scored {stat("Held-out services", CADE, "average_precision"):.3f}.

![Monthly detection performance](detection.png)

### February–December averages

{task_tables(summary)}

*The random baseline is the share of flows that are positives for the task, which is
the average precision and precision at {BUDGET:.0%} that a random ranking would score.*

## Q3. Which signal predicts monthly accuracy?

A deployment can track each signal's monthly mean without labels. If it tracks
accuracy, it can serve as an alarm. Higher scores mean more suspicion, so a
**negative** correlation is the useful direction.

{corr.to_markdown(index=False, floatfmt=".3f")}

![Monthly score versus accuracy](score-accuracy.png)

Low confidence has a strong negative Pearson correlation on the mixed sample
({c("mixed", CONFIDENCE):+.2f}). CADE's is positive ({c("mixed", CADE):+.2f}), which
is the wrong direction. However, with {len(later)} months, one outlying month dominates
the linear fit. Omitting {later.month.iloc[0]} changes the mixed-sample correlation to
{c("mixed", CONFIDENCE, r["corr_without_first"]):+.2f} for low confidence and
{c("mixed", CADE, r["corr_without_first"]):+.2f} for CADE. The rank (Spearman)
correlations, which are less sensitive to one month, are moderate at best
({c("mixed", CONFIDENCE, column="spearman_r"):+.2f} for low confidence). Low confidence is useful for ranking individual
flows, but the evidence that a monthly mean can estimate accuracy is weak.

## Conclusion

Spotting new services and spotting the classifier's mistakes are **not the same
problem** in this data, and they call for different signals. The classifier's own
uncertainty is the best label-free pointer to its errors on familiar services:
{stat("Known-service errors", CONFIDENCE, "precision_at_10pct"):.0%} of the known-service
flows it flags are wrong, against a {stat("Known-service errors", CONFIDENCE, "positive_rate"):.0%}
base rate. The CADE-style distance flags a set of flows that overlaps low confidence's
less than chance would, and {cade_only["share Correct"]:.0%} of the flows only CADE
flags are classified correctly. None of the three signals reliably isolates the held-out services. The
classifier's sharpest aging came as a single step. A monthly monitor would see it in
mean confidence, but eleven months are too few to say how well that generalizes.

## Limitations

- **Sample, not population.** Per-service caps and one capture day per month change the
  traffic mix. Results describe this sample. They cannot estimate ISP-wide error rates
  or alert volumes, and day-of-week effects may contribute to month-to-month changes.
- **Labels shape the sample.** True service labels are used to choose and cap the
  services in each later month. Scores never see those labels, but a real deployment
  would also face services outside the 50.
- **Simulated novelty.** Held-out services stand in for new services. They existed all
  year, so they are less novel than a real launch would be. Results may vary with which
  10 services are held out.
- **Simplified CADE.** We adapt CADE's contrastive training and distance score to
  packet sequences with a small MLP and no tuning. The original also includes an
  explanation module. A stronger encoder might separate new services better.
- **Causes are not identified.** A temporal evaluation shows *when* accuracy dropped,
  not *why*.
- Average precision skips months without both positive and negative flows.

## Sources and contributions

- Luxemburk et al., [CESNET-TLS-Year22](https://doi.org/10.1038/s41597-024-03927-4)
  (CC BY 4.0). Data access uses the
  [daily parquet conversion](https://huggingface.co/datasets/Lystea/CESNET-TLS-YEAR22-PARQUET).
- Yang et al., [CADE: Detecting and Explaining Concept Drift Samples for Security
  Applications](https://www.usenix.org/conference/usenixsecurity21/presentation/yang-limin),
  USENIX Security 2021.
- Vivan worked on data and classifier work, Quentin the autoencoders
  and the held-out evaluation, and Jarrett the reporting metrics and plots.
- OpenAI Codex assisted with implementing the experiment, evaluation, figures,
  and report generation. Claude Code assisted with the signal-overlap
  analysis, sample caching, training-time measurement, and report revisions.
"""
    (output / "REPORT.md").write_text(report, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_sampling_arguments(parser)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--smoke", action="store_true",
                        help="Run on a tiny synthetic fixture to check the pipeline")
    args = parser.parse_args()
    if args.days_per_month < 0 or min(args.train_cap, args.test_cap, args.epochs) < 1:
        parser.error("Days per month must be nonnegative and caps and epochs must be positive")
    output = args.output or Path("smoke-results" if args.smoke else "results")
    from sklearn.model_selection import train_test_split
    import torch
    from models import fit_reference, score, train

    torch.set_num_threads(4)
    months = list(smoke_samples(args.seed)) if args.smoke else sample_months(args)
    first_month, x, labels, vocabulary, source = months[0]
    rng = np.random.default_rng(args.seed)
    hidden = sorted(rng.choice(vocabulary, 10, replace=False).tolist())
    known = sorted(set(vocabulary) - set(hidden))
    use = np.isin(labels, known)
    x, labels = x[use], labels[use]
    y = np.searchsorted(known, labels)
    if np.any(np.bincount(y, minlength=len(known)) < 5):
        raise ValueError("Each known service needs at least five January flows. Increase the sample.")
    train_idx, reference_idx = train_test_split(
        np.arange(len(x)), test_size=.2, random_state=args.seed, stratify=y,
    )
    scale = np.maximum(x[train_idx].std(axis=(0, 2), keepdims=True), 1e-6)
    x_train = x[train_idx] / scale
    models, seconds = train(x_train, y[train_idx], 1 if args.smoke else args.epochs, args.seed)
    print(f"January training took {sum(seconds.values()) / 60:.1f} minutes", flush=True)
    reference = fit_reference(models[2], x_train, y[train_idx])

    evaluation = [(first_month, x[reference_idx], labels[reference_idx])]
    evaluation += [(month, features, truth) for month, features, truth, _, _ in months[1:]]
    monthly, service_rows, detection, flows = [], [], [], []
    for month, features, truth in evaluation:
        scored = score(models, reference, features / scale)
        metrics, service, alarms, flow_frame = evaluate(scored, truth, known, month, rng)
        monthly.append(metrics)
        service_rows.extend(service)
        detection.extend(alarms)
        if month != first_month:
            flows.append(flow_frame)

    output.mkdir(parents=True, exist_ok=True)
    monthly, service_rows, detection = map(pd.DataFrame, (monthly, service_rows, detection))
    later = detection[detection.month != first_month]
    metrics = ["positive_rate", "average_precision", "precision_at_10pct", "recall_at_10pct"]
    summary = later.groupby(["task", "signal"], as_index=False)[metrics].mean()
    corr = correlations(monthly.iloc[1:])
    overlap, groups, flows = signal_overlap(pd.concat(flows, ignore_index=True))
    for name, frame in (("monthly", monthly), ("per-service-f1", service_rows),
                        ("detection", detection), ("detection-summary", summary),
                        ("correlations", corr), ("signal-overlap", overlap),
                        ("signal-overlap-groups", groups)):
        frame.to_csv(output / f"{name}.csv", index=False)

    machine = f"{platform.system()} {platform.machine()}"
    configuration = {key: value for key, value in vars(args).items()
                     if key not in {"data_dir", "output"}}
    source.update(configuration=configuration, known_services=known, held_out_services=hidden,
                  january_train=len(train_idx), january_reference=len(reference_idx),
                  training_seconds={k: round(v, 1) for k, v in seconds.items()},
                  training_machine=machine, torch_version=torch.__version__)
    (output / "manifest.json").write_text(json.dumps(source, indent=2, default=str) + "\n")
    plot(monthly, service_rows, detection, output)
    plot_overlap(flows, overlap, groups, output, args.seed)
    groups_table = groups.rename(columns={f"share {o}": o for o in OUTCOMES}).to_markdown(
        index=False, floatfmt=".1%")
    write_report(output, {
        "monthly": monthly, "services": service_rows, "summary": summary, "corr": corr,
        "corr_without_first": correlations(monthly.iloc[2:]), "overlap": overlap,
        "groups": groups, "groups_table": groups_table, "hidden": hidden,
        "january": (len(train_idx), len(reference_idx)), "training_seconds": seconds,
        "machine": machine,
    }, args)
    print(f"Report and results in {output}", flush=True)


if __name__ == "__main__":
    main()
