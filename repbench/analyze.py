"""Can complexity measures predict how well a representation supports a task?

Target: balanced accuracy averaged over models and CV folds, per task x representation.
Because chance level differs with the number of classes k, the main target is the gain
over chance:  gain = (bal_acc - 1/k) / (1 - 1/k)  (0 = chance, 1 = perfect).

Questions answered in report.md:
  1. Is there signal to explain? (spread of the target vs its CV noise)
  2. Which measures track the target? (Spearman, with permutation null and FDR)
  3. Do measures predict the target for *unseen tasks*? (leave-task-out models)
  4. Do measures pick the best representation for an unseen task? (within-task ranking)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

LIT = ["f1", "f3", "n1", "n2", "n3", "l2", "t2", "t4", "id"]
THESIS = ["overl_mean", "overl_std", "overl_q3", "feat_eff", "sd", "skew", "kurt",
          "corr_mean", "corr_std"]


def load(exp: Path):
    sc = pd.concat(pd.read_csv(p) for p in sorted((exp / "scores").glob("*.csv")))
    me = pd.concat(pd.read_csv(p) for p in sorted((exp / "measures").glob("*.csv")))
    sc["gain"] = (sc.bal_acc - 1 / sc.k) / (1 - 1 / sc.k)
    return sc, me


def _bh(p):
    p = np.asarray(p)
    order = np.argsort(p)
    q = p[order] * len(p) / np.arange(1, len(p) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty_like(q)
    out[order] = np.minimum(q, 1)
    return out


def _fmt(df: pd.DataFrame, digits=3) -> str:
    return df.round(digits).to_markdown()


def _figures(exp: Path, df: pd.DataFrame, pred: np.ndarray, pred_name: str) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fams = sorted(df.family.unique())
    colors = dict(zip(fams, plt.cm.tab10.colors))

    fig, ax = plt.subplots(figsize=(5, 5))
    for f in fams:
        m = df.family.values == f
        ax.scatter(pred[m], df.gain.values[m], s=14, alpha=0.7, color=colors[f], label=f)
    lim = [min(pred.min(), df.gain.min()) - 0.05, max(pred.max(), df.gain.max()) + 0.05]
    ax.plot(lim, lim, color="grey", lw=1, ls="--")
    ax.set(xlim=lim, ylim=lim, xlabel="predicted gain over chance (unseen task)",
           ylabel="measured gain over chance", title=f"Leave-task-out: {pred_name}")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(exp / "fig_predicted_vs_actual.png", dpi=150)
    plt.close(fig)

    order = df.groupby("representation").gain.median().sort_values().index
    fig, ax = plt.subplots(figsize=(7, 4))
    data = [df.gain[df.representation == r] for r in order]
    bp = ax.boxplot(data, vert=False, patch_artist=True, widths=0.6)
    ax.set_yticks(range(1, len(order) + 1), labels=list(order))
    for patch, r in zip(bp["boxes"], order):
        patch.set_facecolor(colors[df.family[df.representation == r].iloc[0]])
    ax.axvline(0, color="grey", lw=1, ls="--")
    ax.set(xlabel="gain over chance (0 = chance, 1 = perfect)",
           title="Performance per representation across tasks")
    fig.tight_layout()
    fig.savefig(exp / "fig_gain_by_representation.png", dpi=150)
    plt.close(fig)
    return ["## Figures", "", "![](fig_gain_by_representation.png)", "",
            "![](fig_predicted_vs_actual.png)", ""]


def analyze(exp: Path, n_perm: int = 2000, seed: int = 0) -> str:
    rng = np.random.default_rng(seed)
    sc, me = load(exp)
    keys = ["task_id", "representation"]
    tgt = sc.groupby(keys + ["k", "family"], as_index=False).agg(
        bal_acc=("bal_acc", "mean"), gain=("gain", "mean"))
    # CV noise: SD of the mean over folds (models averaged within each fold)
    fold = sc.groupby(keys + ["repeat", "fold"]).gain.mean().groupby(keys)
    noise = (fold.std() / np.sqrt(fold.count())).rename("se").reset_index()
    tgt = tgt.merge(noise, on=keys)
    df = tgt.merge(me.drop(columns=["k", "family"]), on=keys)
    measures = [m for m in LIT + THESIS if m in df and df[m].notna().all() and df[m].nunique() > 1]
    lines = [f"# Experiment report: {exp.name}", "",
             f"{df.task_id.nunique()} tasks x {df.representation.nunique()} representations "
             f"= {len(df)} rows; models: {', '.join(sorted(sc.model.unique()))}; "
             f"folds per score: {int(fold.count().median())}.", ""]

    # 1. signal vs noise
    var_total = df.gain.var()
    var_noise = (df.se ** 2).mean()
    lines += ["## 1. Is there something to explain?", "",
              f"* Gain over chance: mean {df.gain.mean():.3f}, SD {df.gain.std():.3f}, "
              f"range {df.gain.min():.3f} to {df.gain.max():.3f}.",
              f"* CV noise (mean SE) {np.sqrt(var_noise):.3f}: "
              f"**{1 - var_noise / var_total:.0%} of the variance is real signal** "
              f"(the thesis setup had about 50%).", ""]
    task_mean = df.groupby("task_id").gain.transform("mean")
    rep_mean = df.groupby("representation").gain.transform("mean")
    resid = df.gain - task_mean - rep_mean + df.gain.mean()
    lines += [f"* Share of variance from task choice {task_mean.var() / var_total:.0%}, from "
              f"representation {rep_mean.var() / var_total:.0%}, interaction/rest "
              f"{resid.var() / var_total:.0%}.", ""]
    lines += ["Mean gain by representation:", "",
              _fmt(df.groupby(["family", "representation"]).gain.agg(["mean", "std"])
                   .sort_values("mean", ascending=False)), ""]

    # 2. univariate association, permutation null keeps task structure (permute within task)
    rows = []
    for m in measures:
        rho = spearmanr(df[m], df.gain)[0]
        within = df.groupby("task_id").apply(
            lambda g: spearmanr(g[m], g.gain)[0], include_groups=False).mean()
        rows.append(dict(measure=m, source="literature" if m in LIT else "thesis",
                         rho_all=rho, rho_within_task=within))
    uni = pd.DataFrame(rows).set_index("measure")
    null = np.empty((n_perm, len(measures)))
    g = df.gain.to_numpy()
    groups = [np.flatnonzero(df.task_id.values == t) for t in df.task_id.unique()]
    ranks = df[measures].rank().to_numpy()
    for i in range(n_perm):
        perm = g.copy()
        for idx in groups:
            perm[idx] = g[rng.permutation(idx)]
        pr = pd.Series(perm).rank().to_numpy()
        null[i] = [np.corrcoef(ranks[:, j], pr)[0, 1] for j in range(len(measures))]
    uni["p_perm"] = [(np.abs(null[:, j]) >= abs(uni.rho_all.iloc[j])).mean()
                     for j in range(len(measures))]
    uni["q_fdr"] = _bh(np.maximum(uni.p_perm, 1 / n_perm))
    lines += ["## 2. Which measures track performance?", "",
              "rho_all: across all task x representation rows; rho_within_task: mean "
              "Spearman across representations inside a task (sign: negative = higher "
              "complexity, lower accuracy, as expected for most measures). p from a "
              f"within-task permutation null ({n_perm} permutations), q = BH-FDR.", "",
              _fmt(uni.sort_values("rho_all", key=np.abs, ascending=False)), ""]

    # 3. leave-task-out prediction
    def cv_predict(cols, model, target="gain"):
        pred = np.zeros(len(df))
        for tr, te in GroupKFold(n_splits=8).split(df, groups=df.task_id):
            m = model().fit(df.iloc[tr][cols], df[target].iloc[tr])
            pred[te] = m.predict(df.iloc[te][cols])
        return pred

    def score(pred, target="gain"):
        y = df[target].to_numpy()
        return dict(R2=1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum(),
                    spearman=spearmanr(pred, y)[0], MAE=np.abs(y - pred).mean())

    ridge = lambda: make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13)))
    forest = lambda: RandomForestRegressor(400, min_samples_leaf=3, random_state=0, n_jobs=-1)
    rep_dummies = pd.get_dummies(df.representation, prefix="rep").astype(float)
    df = pd.concat([df, rep_dummies], axis=1)
    sets = {"representation identity only": list(rep_dummies.columns),
            "literature measures": [m for m in LIT if m in measures],
            "thesis measures": [m for m in THESIS if m in measures],
            "all measures": measures,
            "1-NN error only (n3)": ["n3"] if "n3" in measures else []}
    res, preds = {}, {}
    for name, cols in sets.items():
        if not cols:
            continue
        for mname, model in (("ridge", ridge), ("forest", forest)):
            p = cv_predict(cols, model)
            res[(name, mname)] = score(p)
            preds[(name, mname)] = p
    res = pd.DataFrame(res).T
    lines += ["## 3. Predicting performance on unseen tasks", "",
              "Leave-task-out (8-fold GroupKFold over tasks). R2 below 0 = worse than "
              "predicting the mean.", "", _fmt(res), ""]

    # robustness: n3 (1-NN error) and l2 (linear training error) resemble the kNN and
    # logistic-regression members of the panel. Predict random-forest accuracy alone,
    # with and without those two measures.
    rf = sc[sc.model == "rf"].groupby(keys).gain.mean().rename("gain_rf").reset_index()
    df = df.merge(rf, on=keys)
    no_mimic = [m for m in measures if m not in ("n3", "l2")]
    rob = {}
    for name, cols in (("all measures", measures), ("all except n3, l2", no_mimic),
                       ("thesis measures", sets["thesis measures"])):
        rob[name] = score(cv_predict(cols, forest, "gain_rf"), "gain_rf")
    lines += ["Robustness: target = random-forest gain only (forest regressor, leave-task-out).",
              "", _fmt(pd.DataFrame(rob).T), ""]

    # 4. picking the best representation for an unseen task
    best_name = max(res.index, key=lambda i: res.loc[i, "spearman"])
    # fair fixed-choice baseline: the representation with the best mean gain on the
    # *other* tasks (same leave-task-out folds), used for every held-out task
    avg = np.zeros(len(df))
    chosen = []
    for tr, te in GroupKFold(n_splits=8).split(df, groups=df.task_id):
        means = df.iloc[tr].groupby("representation").gain.mean()
        chosen.append(means.idxmax())
        avg[te] = df.representation.iloc[te].map(means).to_numpy()
    fixed = "always the best-on-average representation (" + \
        ", ".join(f"{r} in {chosen.count(r)}/8 folds" for r in sorted(set(chosen))) + ")"
    pick_rows = []
    for label, p in (("best model: " + " / ".join(best_name), preds[best_name]),
                     ("lowest n3 (1-NN probe)", -df["n3"].to_numpy()),
                     (fixed, avg)):
        d = df.assign(p=p)
        top = d.loc[d.groupby("task_id").p.idxmax()]
        oracle = d.groupby("task_id").gain.max()
        regret = (oracle - top.set_index("task_id").gain).mean()
        hit = (top.set_index("task_id").gain == oracle).mean()
        within = d.groupby("task_id").apply(lambda g: spearmanr(g.p, g.gain)[0],
                                            include_groups=False).mean()
        pick_rows.append(dict(strategy=label, picks_best=hit, mean_regret=regret,
                              within_task_spearman=within))
    lines += ["## 4. Choosing a representation for an unseen task", "",
              "regret = gain of the truly best representation minus gain of the chosen one.",
              "", _fmt(pd.DataFrame(pick_rows).set_index("strategy")), ""]

    lines += _figures(exp, df, preds[best_name], " / ".join(best_name))
    report = "\n".join(lines)
    (exp / "report.md").write_text(report, encoding="utf-8")
    df.drop(columns=rep_dummies.columns).to_csv(exp / "table.csv", index=False)
    print(report)
    return report
