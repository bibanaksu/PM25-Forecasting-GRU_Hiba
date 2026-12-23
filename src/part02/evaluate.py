"""Turns saved runs into the required CSV files (no GRU training here)."""
import json, glob, itertools, platform, hashlib, shutil, optuna
from scipy import stats
from sklearn.linear_model import Ridge
from common import *
from run import best, info, ABL
OUT = "results/A3"; HW = "Intel Xeon 2.10 GHz, 1 vCPU, ~4 GB RAM, no GPU"
META = {"gru_pm25": ("G16", "neural"), "ridge_pm25": ("BL", "baseline"),
        "persistence": ("BL", "baseline"), "train_mean": ("BL", "baseline")}
SCH = ["temporal", "spatial", "standard"]; CVN = {"temporal": "temporal", "spatial": "spatial", "standard": "random_diagnostic"}
rng = np.random.default_rng(SEED)
def z(n): return np.load(f"work/jobs/{n}.npz")
def boot(v, B=2000):
    v = np.asarray(v); m = v[rng.integers(0, len(v), (B, len(v)))].mean(1); return np.percentile(m, [2.5, 97.5])
def metrics(t, p, per):
    e = p - t; big = t >= 1
    return dict(rmse=rmse(t, p), mae=float(np.abs(e).mean()), r2=float(1 - (e**2).sum() / ((t - t.mean())**2).sum()),
                mape=float(np.mean(np.abs(e[big]) / t[big]) * 100), smape=float(np.mean(2*np.abs(e)/(np.abs(t)+np.abs(p)+1e-9))*100),
                nrmse=rmse(t, p) / float(t.mean()), mase=float(np.abs(e).mean() / np.abs(per - t).mean()))
def preds(s, k):
    g, b = z(f"cv_{s}_{k}"), z(f"base_{s}_{k}"); va = g["val"]
    return va, {"gru_pm25": g["pred"], "ridge_pm25": b["ridge"], "persistence": b["persistence"], "train_mean": b["train_mean"]}

COLSR = ("model_id model_group model_family dataset_split cv_scheme cv_purpose cv_repetition cv_fold niveau metric is_primary value std "
 "ci_lower ci_upper n_samples train_size horizon_step forecast_origin baseline_metric_value config_rank robustness_variant "
 "delta_vs_reference random_state seed_group fit_time_sec search_time_sec inference_time_sec model_size_mb n_parameters n_trees "
 "hardware n_features fold_file notes").split()
R = []
def add(model, split, scheme, fold, m, level="fold", **kw):
    for k, v in m.items():
        R.append({**dict(model_id=model, model_group=META[model][0], model_family=META[model][1], dataset_split=split,
            cv_scheme=CVN[scheme], cv_purpose={"temporal": "selection", "spatial": "generalization", "standard": "diagnostic"}[scheme],
            cv_repetition=0, cv_fold=fold, niveau=level, metric=k, is_primary=k == "rmse", value=v, train_size=1.0, horizon_step=1,
            config_rank=1, random_state=SEED, hardware=HW, fold_file=f"folds_{scheme}.json"), **kw})

search = {}
for k in range(5):
    st = optuna.load_study(study_name=f"fold{k}", storage="sqlite:///work/optuna.db")
    search[k] = dict(sec=sum(t.duration.total_seconds() for t in st.trials if t.duration),
                     complete=sum(t.state.name == "COMPLETE" for t in st.trials),
                     pruned=sum(t.state.name == "PRUNED" for t in st.trials))
json.dump(search, open("work/search_summary.json", "w"))

fold_m = {}
for s in SCH:
    for k in range(5):
        va, P = preds(s, k); g = z(f"cv_{s}_{k}"); b = z(f"base_{s}_{k}"); tr = g["tr"]
        for n, p in P.items():
            m = metrics(y[va], p, P["persistence"]); fold_m[s, k, n] = m
            i = info(f"cv_{s}_{k}") if n == "gru_pm25" else info(f"base_{s}_{k}")
            extra = {}
            if n in ("gru_pm25", "ridge_pm25"):
                extra = dict(fit_time_sec=i["fit_sec"], inference_time_sec=i["inf_sec"], n_parameters=i["n_params"], n_features=15)
                if n == "gru_pm25": extra.update(model_size_mb=i["size_mb"], n_features=i["n_features"], search_time_sec=search[k]["sec"] if s == "temporal" else None,
                                                notes=f"epochs={i['epochs']}")
            add(n, "validation", s, k, m, n_samples=len(va), baseline_metric_value=fold_m.get((s, k, "persistence"), metrics(y[va], P["persistence"], P["persistence"]))["mae"],
                forecast_origin=str(df.date.iloc[va].min().date()) if s == "temporal" else None, **extra)
        add("gru_pm25", "train", s, k, metrics(y[tr], g["pred_tr"], b["persistence"][:0] if False else np.full(len(tr), y[tr].mean())) , n_samples=len(tr), notes="mase relative to train mean on this split")
        add("ridge_pm25", "train", s, k, metrics(y[tr], b["ridge_tr"], np.full(len(tr), y[tr].mean())), n_samples=len(tr), notes="mase relative to train mean on this split")
    for n in META:
        for mk in fold_m[s, 0, n]:
            v = [fold_m[s, k, n][mk] for k in range(5)]; lo, hi = boot(v)
            add(n, "validation", s, -1, {mk: np.mean(v)}, "global", std=np.std(v, ddof=1), ci_lower=lo, ci_upper=hi,
                n_samples=sum(len(preds(s, k)[0]) for k in range(5)))
# seeds, horizons, training size
for k in range(5):
    va, P = preds("temporal", k); ref = fold_m["temporal", k, "gru_pm25"]["rmse"]
    for sd in (0, 1, 2):
        m = metrics(y[va], z(f"seed_{sd}_{k}")["pred"], P["persistence"])
        add("gru_pm25", "validation", "temporal", k, m, cv_repetition=sd, random_state=sd, robustness_variant=f"seed_{sd}",
            delta_vs_reference=m["rmse"] - ref, seed_group="seed_set_A", n_samples=len(va))
    for h in (3, 7):
        g = z(f"horizon_{h}_{k}")
        add("gru_pm25", "validation", "temporal", k, metrics(y[va], g["pred"], P["persistence"]), horizon_step=h, n_samples=len(va),
            notes="mase relative to 1-day persistence")
    for f in (10, 25, 50, 75):
        add("gru_pm25", "validation", "temporal", k, metrics(y[va], z(f"size_{f}_{k}")["pred"], P["persistence"]),
            train_size=f / 100, n_samples=len(va), notes="most recent share of the fold history")
rob = [info(p.split("/")[-1][:-5]) for p in sorted(glob.glob("work/jobs/rob_*.json"))]
ref = {r["rank"]: r["rmse"] for r in rob if r["variant"] == "reference"}
for r in rob:
    add("gru_pm25", "validation", "temporal", 4, {"rmse": r["rmse"]}, config_rank=r["rank"], robustness_variant=r["variant"],
        delta_vs_reference=r["rmse"] - ref[r["rank"]], notes="inner validation split of fold 4 training data: " + json.dumps(r["cfg"]))
# independent future test
g, b = z("test_42"), z("base_test"); te = g["val"]
TP = {"gru_pm25": g["pred"], "ridge_pm25": b["ridge"], "persistence": b["persistence"], "train_mean": b["train_mean"]}
for n, p in TP.items():
    extra = {}
    if n == "gru_pm25":
        i = info("test_42"); extra = dict(fit_time_sec=i["fit_sec"], inference_time_sec=i["inf_sec"], model_size_mb=i["size_mb"], n_parameters=i["n_params"], n_features=i["n_features"])
    add(n, "future_test", "temporal", -1, metrics(y[te], p, TP["persistence"]), "global", n_samples=len(te), **extra)
for sd in (0, 1, 2):
    add("gru_pm25", "future_test", "temporal", -1, metrics(y[te], z(f"test_{sd}")["pred"], TP["persistence"]), "repetition",
        random_state=sd, robustness_variant=f"seed_{sd}", n_samples=len(te))
res = pd.DataFrame(R).reindex(columns=COLSR); res.to_csv(f"{OUT}/results.csv", index=False)

# ---------- hyperparameters
H = []
for k in range(5):
    for rank in (1, 2, 3):
        c = best(k, rank)
        extra = dict(window_size=7, horizon=1, batch_size=256, patience=5, optimizer="adam")
        if rank == 1: extra["epochs"] = info(f"cv_temporal_{k}")["epochs"]
        for n, v in {**c, **extra}.items():
            H.append(("gru_pm25", "G16", 0, k, rank, rank == 1, n, v))
    H.append(("ridge_pm25", "BL", 0, k, 1, True, "alpha", info(f"base_temporal_{k}")["alpha"]))
pd.DataFrame(H, columns="model_id model_group cv_repetition cv_fold config_rank is_selected hyperparameter value".split()).to_csv(f"{OUT}/hyperparameters.csv", index=False)

# ---------- importance and stability
FI, imp = [], {}
for s in SCH:
    for k in range(5):
        for n, job in (("gru_pm25", f"cv_{s}_{k}"), ("ridge_pm25", f"base_{s}_{k}")):
            d = info(job)["importance"]; ser = pd.Series(d); imp[n, s, k] = ser; rk = ser.rank(ascending=False, method="first")
            FI += [(n, META[n][0], 0, k, "permutation", True, f, v, int(rk[f]), CVN[s]) for f, v in d.items()]
pd.DataFrame(FI, columns="model_id model_group cv_repetition cv_fold method is_mandatory feature importance rank cv_scheme".split()).to_csv(f"{OUT}/feature_importance.csv", index=False)
def sim(a, b):
    j = lambda t: len(set(a.nlargest(t).index) & set(b.nlargest(t).index)) / len(set(a.nlargest(t).index) | set(b.nlargest(t).index))
    return stats.spearmanr(a, b[a.index]).statistic, j(3), j(5)
ST = []
def st_row(a, b, axis, pairs, note):
    v = np.mean([sim(p, q) for p, q in pairs], axis=0)
    ST.append(("G16" if a == "gru_pm25" else "BL", a, b, axis, v[0], v[2], bool(v[0] > 0.8), bool(v[2] > 0.6), f"{note}; jaccard_top3={v[1]:.2f}"))
mean_imp = {(n, s): sum(imp[n, s, k] for k in range(5)) / 5 for n in ("gru_pm25", "ridge_pm25") for s in SCH}
for n in ("gru_pm25", "ridge_pm25"):
    for s in SCH:
        st_row(n, n, "across_folds", [(imp[n, s, i], imp[n, s, j]) for i, j in itertools.combinations(range(5), 2)], f"{CVN[s]}, mean of 10 fold pairs")
    for a, b2 in itertools.combinations(SCH, 2):
        st_row(n, n, "across_schemes", [(mean_imp[n, a], mean_imp[n, b2])], f"{CVN[a]} vs {CVN[b2]}")
for s in SCH:
    st_row("gru_pm25", "ridge_pm25", "across_models", [(mean_imp["gru_pm25", s], mean_imp["ridge_pm25", s])], CVN[s])
pd.DataFrame(ST, columns="model_group model_a model_b comparison_axis spearman_rho jaccard_top5 rho_threshold_met jaccard_threshold_met notes".split()).to_csv(f"{OUT}/ranking_stability.csv", index=False)

# ---------- ablation (GRU saved runs; Ridge refitted here)
def ridge_pred(k, s, **kw):
    tr, va = folds(s)[k]; p = Prep(tr, **kw)
    fl = lambda i: np.concatenate([p.x(i)[0].reshape(len(i), -1), p.x(i)[1]], 1)
    out = Ridge(alpha=info(f"base_{s}_{k}")["alpha"]).fit(fl(tr), p.t_train).predict(fl(va))
    return np.clip(np.minimum(np.expm1(np.minimum(out, 20)), y[tr].max()) if p.log1p else out, 0, None)  # cap: linear model in log space can explode
A = []
AXIS = lambda v: "feature_group" if v.startswith("remove_") else "preprocessing"
for s, variants in (("temporal", list(ABL)), ("spatial", [v for v in ABL if v.startswith("remove_")])):
    for v in variants:
        for n in ("gru_pm25", "ridge_pm25"):
            rows = []
            for k in range(5):
                va, P = preds(s, k)
                p = z(f"abl_{s}_{v}_{k}")["pred"] if n == "gru_pm25" else ridge_pred(k, s, **ABL[v])
                m, f = metrics(y[va], p, P["persistence"]), fold_m[s, k, n]
                for mk in ("rmse", "mae", "r2"):
                    rows.append((mk, k, m[mk], m[mk] - f[mk]))
            for mk in ("rmse", "mae", "r2"):
                sub = [r for r in rows if r[0] == mk]; d = [r[3] for r in sub]; lo, hi = boot(d)
                A += [(n, META[n][0], AXIS(v), v, s, r[1], mk, r[2], r[3], None, None, SEED, "") for r in sub]
                A.append((n, META[n][0], AXIS(v), v, s, -1, mk, np.mean([r[2] for r in sub]), np.mean(d), lo, hi, SEED, f"std={np.std([r[2] for r in sub], ddof=1):.3f}"))
for n in ("gru_pm25", "ridge_pm25"):
    for s in SCH:
        for mk in ("rmse", "mae", "r2"):
            v = [fold_m[s, k, n][mk] for k in range(5)]
            A.append((n, META[n][0], "validation_scheme", "full_features" if s != "standard" else "random_diagnostic", CVN[s], -1, mk, np.mean(v), None, None, None, SEED, f"std={np.std(v, ddof=1):.3f}"))
pd.DataFrame(A, columns="model_id model_group ablation_axis variant cv_scheme cv_fold metric value delta_vs_full delta_ci_lower delta_ci_upper random_state notes".split()).to_csv(f"{OUT}/ablation.csv", index=False)

# ---------- comparisons
C = []
def row(cid, a, b, metric, ctype, **kw):
    C.append(dict(model_id=a, model_group="G16", comparison_id=cid, binome_id="A3", model_a=a, model_b=b, metric=metric,
                  is_primary_metric=metric == "rmse", comparison_type=ctype, horizon_step=1, train_size=1.0, **kw))
def practical(d, ref_mean): return dict(practically_relevant=bool(abs(d) >= 0.05 * ref_mean), practically_relevant_threshold=0.05,
                                        notes=f"relevant if |delta| >= 5% of mean PM2.5 ({0.05*ref_mean:.2f} ug/m3)")
PM = float(y[DEV].mean())
for s in SCH:
    for b_ in ("ridge_pm25", "persistence", "train_mean"):
        for mk in ("rmse", "mae", "r2"):
            a = np.array([fold_m[s, k, "gru_pm25"][mk] for k in range(5)]); c = np.array([fold_m[s, k, b_][mk] for k in range(5)]); d = a - c
            w = stats.wilcoxon(a, c, method="exact"); zval = stats.norm.isf(w.pvalue / 2)
            flips = rng.choice([-1, 1], (10000, 5)); pp = float((np.sum(np.abs((flips * d).mean(1)) >= abs(d.mean()) - 1e-12) + 1) / 10001)
            lo, hi = boot(d); pr = practical(d.mean(), PM) if mk != "r2" else {}
            row(f"{s}-{b_}-{mk}", "gru_pm25", b_, mk, "paired_wilcoxon", mean_a=a.mean(), mean_b=c.mean(), delta=d.mean(), delta_ci_lower=lo,
                delta_ci_upper=hi, effect_size_type="wilcoxon_r", effect_size=zval / np.sqrt(5), p_value=w.pvalue, correction_method="holm",
                test_used="wilcoxon", bootstrap_n=2000, is_baseline_comparison=b_ != "ridge_pm25", **pr)
            row(f"{s}-{b_}-{mk}-perm", "gru_pm25", b_, mk, "permutation", mean_a=a.mean(), mean_b=c.mean(), delta=d.mean(), p_value=pp,
                test_used="permutation", n_permutations=10000, correction_method="holm", is_baseline_comparison=b_ != "ridge_pm25")
# Holm within each family (test type x metric x scheme comparisons)
cm = pd.DataFrame(C); cm["p_value_corrected"] = np.nan
for _, idx in cm.groupby(["comparison_type", "metric"]).groups.items():
    p = cm.loc[idx, "p_value"].sort_values(); m = len(p)
    adj = np.maximum.accumulate([min(1, v * (m - i)) for i, v in enumerate(p)]); cm.loc[p.index, "p_value_corrected"] = adj
cm["significant"] = cm.p_value_corrected < 0.05
C = []
# day-block bootstrap of the RMSE difference (days are resampled together)
def block(va, p1, p2, B=2000):
    d = pd.DataFrame({"d": DATE[va], "a": (p1 - y[va])**2, "b": (p2 - y[va])**2, "n": 1}).groupby("d")[["a", "b", "n"]].sum().to_numpy()
    out = []
    for _ in range(B):
        s = d[rng.integers(0, len(d), len(d))].sum(0); out.append(np.sqrt(s[0] / s[2]) - np.sqrt(s[1] / s[2]))
    return np.percentile(out, [2.5, 97.5])
def dm(va, p1, p2):
    s = pd.Series((p1 - y[va])**2 - (p2 - y[va])**2).groupby(DATE[va]).mean().to_numpy(); n = len(s); c = s - s.mean()
    L = int(n ** (1/3)); v = c @ c / n + 2 * sum((1 - l/(L+1)) * (c[l:] @ c[:-l]) / n for l in range(1, L+1))
    return float(2 * stats.norm.sf(abs(s.mean() / np.sqrt(v / n))))
allv = np.concatenate([preds("temporal", k)[0] for k in range(5)])
pooled = {n: np.concatenate([preds("temporal", k)[1][n] for k in range(5)]) for n in META}
for label, va, P in (("temporal_pooled", allv, pooled), ("future_test", te, TP)):
    for b_ in ("ridge_pm25", "persistence", "train_mean"):
        a, c = rmse(y[va], P["gru_pm25"]), rmse(y[va], P[b_]); lo, hi = block(va, P["gru_pm25"], P[b_])
        row(f"{label}-{b_}-block", "gru_pm25", b_, "rmse", "bootstrap_diff", mean_a=a, mean_b=c, delta=a - c, delta_ci_lower=lo, delta_ci_upper=hi,
            p_value=dm(va, P["gru_pm25"], P[b_]), test_used="diebold_mariano", bootstrap_n=2000, is_baseline_comparison=b_ != "ridge_pm25", **practical(a - c, float(y[va].mean())))
mr = {s: np.mean([fold_m[s, k, "gru_pm25"]["rmse"] for k in range(5)]) for s in SCH}
for s in ("temporal", "spatial"):
    row(f"gap-{s}", "gru_pm25", "gru_pm25", "rmse", f"optimism_gap_{s}", mean_a=mr["standard"], mean_b=mr[s], delta=mr["standard"] - mr[s])
for h in (3, 7):
    a = np.array([rmse(y[preds('temporal', k)[0]], z(f"horizon_{h}_{k}")["pred"]) for k in range(5)]); c = np.array([fold_m["temporal", k, "gru_pm25"]["rmse"] for k in range(5)])
    lo, hi = boot(a - c); row(f"horizon-{h}", "gru_pm25", "gru_pm25", "rmse", "horizon_wise", mean_a=a.mean(), mean_b=c.mean(), delta=(a-c).mean(), delta_ci_lower=lo, delta_ci_upper=hi)
    C[-1]["horizon_step"] = h
curve = {f: np.mean([rmse(y[preds('temporal', k)[0]], z(f"size_{f}_{k}")["pred"]) for k in range(5)]) for f in (10, 25, 50, 75)}; curve[100] = mr["temporal"]
sizes = list(curve); plateau = next((s for i, s in enumerate(sizes[:-1]) if all((curve[s] - curve[t]) / curve[s] < 0.05 for t in sizes[i+1:])), 100)
for f in sizes[:-1]:
    row(f"size-{f}", "gru_pm25", "gru_pm25", "rmse", "bootstrap_diff", mean_a=curve[f], mean_b=curve[100], delta=curve[f] - curve[100], plateau_reached=bool(f >= plateau))
    C[-1]["train_size"] = f / 100
cm = pd.concat([cm, pd.DataFrame(C)])
order = ("model_id model_group comparison_id binome_id model_a model_b metric is_primary_metric comparison_type horizon_step train_size mean_a mean_b delta "
 "delta_ci_lower delta_ci_upper effect_size_type effect_size p_value p_value_corrected correction_method test_used n_permutations bootstrap_n significant "
 "practically_relevant practically_relevant_threshold is_baseline_comparison plateau_reached notes").split()
cm.reindex(columns=order).to_csv(f"{OUT}/comparisons.csv", index=False)

# ---------- experiments
import sklearn, scipy
vers = json.dumps({"tensorflow": tf.__version__, "keras": keras.__version__, "numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__, "scipy": scipy.__version__, "optuna": optuna.__version__})
ph = hashlib.sha1(open("src/common.py", "rb").read()).hexdigest()[:10]
E = []
for mid, desc, strat, n, sp, ff in [("gru_pm25", "GRU, 7-day window, horizon 1 (temporal search)", "optuna_tpe", 30, "G16_v1", "folds_temporal.json"),
    ("gru_pm25", "GRU spatial and random CV (fold-0 configuration)", "optuna_tpe", 30, "G16_v1", "folds_spatial.json;folds_standard.json"),
    ("gru_pm25", "GRU final model, 2025-2026 test", "optuna_tpe", 30, "G16_v1", "folds_temporal.json"),
    ("ridge_pm25", "Ridge baseline, same inputs", "grid", 5, "ridge_alpha", "all"), ("persistence", "Last observed PM2.5 in window", "none", 0, "-", "all"),
    ("train_mean", "Training-fold mean", "none", 0, "-", "all")]:
    E.append(dict(model_id=mid, model_group=META[mid][0], description=desc, pipeline_hash=ph, library_versions=vers, python_version=platform.python_version(),
                  hardware=HW, search_strategy=strat, n_trials=n, search_space_id=sp, fold_file=ff, start_time="2026-12-22", end_time="2026-12-23",
                  git_commit="see git log", notes="TensorFlow/Keras CPU"))
pd.DataFrame(E).to_csv(f"{OUT}/experiments.csv", index=False)

# ---------- error analysis, local cases, lag importance, checks
t = df.iloc[te][["row_id", "date", "id", "sensor_name", "target"]].copy()
for n, p in TP.items(): t[n] = p
dev_ids = set(df.id.iloc[DEV]); t["station_status"] = np.where(t.id.isin(dev_ids), "seen", "unseen")
t["level"] = pd.cut(t.target, [0, 10, 25, 50, 1e9], labels=["<10", "10-25", "25-50", ">50"], right=False)
t["month"] = t.date.dt.strftime("%Y-%m"); t["season"] = t.date.dt.month % 12 // 3
t["season"] = t.season.map({0: "DJF", 1: "MAM", 2: "JJA", 3: "SON"})
t.to_csv(f"{OUT}/test_predictions.csv", index=False)
EA = []
for by in ("month", "season", "level", "station_status", "sensor_name"):
    for key, g_ in t.groupby(by, observed=True):
        for n in TP:
            e = g_[n] - g_.target; EA.append((by, key, n, len(g_), float(np.sqrt((e**2).mean())), float(e.abs().mean()), float(e.mean())))
pd.DataFrame(EA, columns="group_by group model_id n rmse mae bias".split()).to_csv(f"{OUT}/error_analysis.csv", index=False)
m = keras.models.load_model("work/models/test_42.keras"); p = Prep(DEV); xs = p.x(te)
assert np.allclose(p.inv(m.predict(xs, batch_size=4096, verbose=0).ravel()), TP["gru_pm25"], atol=1e-3)
base = rmse(y[te], TP["gru_pm25"]); lag = {}
for step in range(7):
    a = xs[0].copy(); a[:, step] = a[rng.permutation(len(te)), step]
    lag[f"t-{7-step}"] = rmse(y[te], p.inv(m.predict([a, xs[1]], batch_size=4096, verbose=0).ravel())) - base
json.dump(lag, open("work/lag_importance.json", "w"))
fl = lambda s_, st_: np.concatenate([s_.reshape(len(s_), -1), st_], 1)
r = Ridge(alpha=info("base_test")["alpha"]).fit(fl(*p.x(DEV)), y[DEV])
pos = {"low (<10)": np.where(t.target < 10)[0], "medium (10-25)": np.where((t.target >= 10) & (t.target < 25))[0],
       "high (25-50)": np.where((t.target >= 25) & (t.target < 50))[0], "extreme (>50)": np.where(t.target >= 50)[0]}
cases = {k_: int(rng.choice(v)) for k_, v in pos.items() if len(v)}; cases["largest GRU error"] = int(np.argmax(np.abs(TP["gru_pm25"] - y[te])))
LC = []
for name, i in cases.items():
    one = [xs[0][i:i+1], xs[1][i:i+1]]
    for mid, f in (("gru_pm25", lambda a, b_: p.inv(m(([a, b_]), training=False).numpy().ravel())), ("ridge_pm25", lambda a, b_: np.clip(r.predict(fl(a, b_)), 0, None))):
        full = float(f(*one)[0]); eff = {}
        for j, fn_ in enumerate(p.seq_names[:9]):
            a = one[0].copy(); a[:, :, j] = 0; eff[fn_] = full - float(f(a, one[1])[0])
        top = sorted(eff, key=lambda q: -abs(eff[q]))[:3]
        LC.append((name, str(t.date.iloc[i].date()), t.sensor_name.iloc[i], float(y[te][i]), mid, full, "; ".join(f"{q} {eff[q]:+.2f}" for q in top)))
    LC.append((name, str(t.date.iloc[i].date()), t.sensor_name.iloc[i], float(y[te][i]), "persistence", float(TP["persistence"][i]), "last observed value"))
pd.DataFrame(LC, columns="case date station observed model_id predicted main_occlusion_effects".split()).to_csv(f"{OUT}/local_explanations.csv", index=False)
K = []
for k, (tr, _) in enumerate(folds("temporal")):
    c = df.iloc[tr][GASES].dropna(); cc = c.corr()
    K.append((k, len(c), len(c) / len(tr), cc.loc["NO2", "CO"], cc.loc["NO2", "O3"], cc.loc["CO", "O3"]))
pd.DataFrame(K, columns="fold n_complete share_complete r_NO2_CO r_NO2_O3 r_CO_O3".split()).to_csv(f"{OUT}/knn_stability.csv", index=False)
print("OK")
