"""All training experiments as small resumable jobs (work/jobs/<name>.json + .npz)."""
import sys, os, time, json, optuna
from sklearn.linear_model import Ridge
from common import *
os.makedirs("work/jobs", exist_ok=True); os.makedirs("work/models", exist_ok=True)
T = folds("temporal")

def best(k, rank=1):
    st = optuna.load_study(study_name=f"fold{k}", storage="sqlite:///work/optuna.db")
    done = sorted([t for t in st.trials if t.state.name == "COMPLETE"], key=lambda t: t.value)
    u = []
    for t in done:
        if t.params not in [a.params for a in u]: u.append(t)
    return u[rank - 1].params

def perm(fn, xs, names, static, idx, reps=3):
    """Permutation importance = increase in validation RMSE (ug/m3)."""
    rng = np.random.default_rng(SEED); base = rmse(y[idx], fn(xs)); out = {}
    for j, n in enumerate(names + static):
        d = []
        for _ in range(reps):
            a, b = xs[0].copy(), xs[1].copy(); o = rng.permutation(len(idx))
            if n in names: a[:, :, j] = a[o][:, :, j]
            else: b[:, :2] = b[o, :2]
            d.append(rmse(y[idx], fn([a, b])) - base)
        out[n] = float(np.mean(d))
    return out

def save(name, info, **arr):
    np.savez_compressed(f"work/jobs/{name}.npz", **arr); json.dump(info, open(f"work/jobs/{name}.json", "w"))

def gru_job(name, cfg, tr, va, epochs=None, seed=SEED, importance=False, keep=False, **kw):
    t0 = time.time()
    if epochs is None: epochs = early_stop(cfg, tr, seed=seed, **kw)[1]
    m, p, fit_sec = refit(cfg, tr, epochs, seed=seed, **kw)
    xv = p.x(va); t = time.time(); pred = p.inv(m.predict(xv, batch_size=4096, verbose=0).ravel()); inf = time.time() - t
    m.save("work/models/tmp.keras" if not keep else f"work/models/{name}.keras")
    size = os.path.getsize("work/models/tmp.keras" if not keep else f"work/models/{name}.keras") / 1e6
    info = dict(cfg=cfg, epochs=int(epochs), seed=seed, fit_sec=fit_sec, inf_sec=inf, total_sec=time.time() - t0,
                n_params=int(m.count_params()), size_mb=size, n_train=len(tr), n_val=len(va),
                n_features=xv[0].shape[2] + (2 if "calendar" not in kw.get("drop", ()) else 0)
                           + (2 if kw.get("coords") else 0) + (xv[1].shape[1] - 2 if kw.get("sameday") else 0))
    if importance:
        fn = lambda xs: p.inv(m(xs, training=False).numpy().ravel())
        info["importance"] = perm(fn, xv, p.seq_names, ["calendar"], va)
    save(name, info, val=va, pred=pred, tr=tr, pred_tr=predict(m, p, tr))

def base_job(name, tr, va, **kw):
    """Ridge (alpha tuned on inner split), persistence and train mean on the same folds."""
    def flat(p, i): a, b = p.x(i); return np.concatenate([a.reshape(len(i), -1), b], 1)
    fit, es = inner_split(tr); p0 = Prep(fit, **kw)
    A = [0.1, 1, 10, 100, 1000]
    al = min(A, key=lambda a: rmse(y[es], np.clip(Ridge(alpha=a).fit(flat(p0, fit), y[fit]).predict(flat(p0, es)), 0, None)))
    t = time.time(); p = Prep(tr, **kw); r = Ridge(alpha=al).fit(flat(p, tr), y[tr]); fs = time.time() - t
    xv = p.x(va); n = len(p.seq_names)
    fn = lambda xs: np.clip(r.predict(np.concatenate([xs[0].reshape(len(va), -1), xs[1]], 1)), 0, None)
    t = time.time(); pred = fn(xv); inf = time.time() - t
    vals = RAW[:, 0][W()[va]]; vals[W()[va] < 0] = np.nan
    last = pd.DataFrame(vals).ffill(axis=1).iloc[:, -1].fillna(y[tr].mean()).to_numpy()
    save(name, dict(alpha=al, fit_sec=fs, inf_sec=inf, n_train=len(tr), n_val=len(va),
                    n_params=int(r.coef_.size + 1), importance=perm(fn, xv, p.seq_names, ["calendar"], va)),
         val=va, ridge=pred, persistence=last, train_mean=np.full(len(va), y[tr].mean()), tr=tr,
         ridge_tr=np.clip(r.predict(flat(p, tr)), 0, None))

ABL = {**{f"remove_{g}": dict(drop=tuple(v)) for g, v in GROUPS.items()},
       "knn_imputer": dict(knn=True), "without_missing_indicator": dict(indicator=False),
       "log1p_target": dict(log1p=True), "outlier_clip_q99": dict(clip_target=0.99),
       "add_same_day_env": dict(sameday=True), "add_coordinates": dict(coords=True)}

def info(n): return json.load(open(f"work/jobs/{n}.json"))

def jobs():
    for s in ["temporal", "spatial", "standard"]:
        for k, (tr, va) in enumerate(folds(s)):
            c = best(k if s == "temporal" else 0)
            yield f"cv_{s}_{k}", lambda n: gru_job(n, c, tr, va, importance=True)
            yield f"base_{s}_{k}", lambda n: base_job(n, tr, va)
    for k, (tr, va) in enumerate(T):                       # seeds, horizons, training size
        c, ep = best(k), info(f"cv_temporal_{k}")["epochs"]
        for sd in (0, 1, 2):
            yield f"seed_{sd}_{k}", lambda n: gru_job(n, c, tr, va, ep, seed=sd)
        for h in (3, 7):
            tr_h = tr[DATE[tr] < DATE[va].min() - np.timedelta64(h, "D")]
            yield f"horizon_{h}_{k}", lambda n: gru_job(n, c, tr_h, va, ep, h=h)
        for f in (0.1, 0.25, 0.5, 0.75):                   # most recent share of the history
            yield f"size_{int(f*100)}_{k}", lambda n: gru_job(n, c, np.sort(tr)[-int(len(tr)*f):], va)
    for v, kw in ABL.items():
        for k, (tr, va) in enumerate(T):
            yield f"abl_temporal_{v}_{k}", lambda n: gru_job(n, best(k), tr, va, info(f"cv_temporal_{k}")["epochs"], **kw)
    for v in [a for a in ABL if a.startswith("remove_")]:
        for k, (tr, va) in enumerate(folds("spatial")):
            yield f"abl_spatial_{v}_{k}", lambda n: gru_job(n, best(0), tr, va, info(f"cv_spatial_{k}")["epochs"], **ABL[v])
    # robustness of the top-3 configurations (inner split of the largest training fold only)
    grid = {"hidden_size": [32, 64, 128], "dropout": [0.0, 0.1, 0.2, 0.3, 0.5]}
    for rank in (1, 2, 3):
        c = best(4, rank); var = [("reference", c)]
        for key, vals in grid.items():
            i = vals.index(c[key])
            for d, lab in ((1, "hp_up"), (-1, "hp_down")):
                if 0 <= i + d < len(vals): var.append((f"{lab}-{key}", {**c, key: vals[i + d]}))
        for lab, cc in var:
            def rob(n, cc=cc, rank=rank, lab=lab):
                r, ep = early_stop(cc, T[4][0]); save(n, dict(cfg=cc, rank=rank, variant=lab, rmse=r, epochs=ep))
            yield f"rob_{rank}_{lab}", rob
    for sd in (42, 0, 1, 2):                               # final models: independent future test
        def test(n, sd=sd):
            c = best(4)
            ep = info("test_42")["epochs"] if sd != 42 else None
            gru_job(n, c, DEV, TEST, ep, seed=sd, keep=(sd == 42))
        yield f"test_{sd}", test
    yield "base_test", lambda n: base_job(n, DEV, TEST)


if __name__ == "__main__":
    t0, last = time.time(), 0
    for name, fn in jobs():
        if os.path.exists(f"work/jobs/{name}.json"): continue
        if time.time() - t0 + last * 1.4 > float(sys.argv[1] if len(sys.argv) > 1 else 1e9): print("paused before", name); sys.exit()
        t = time.time(); fn(name); last = time.time() - t
        print(name, round(last), flush=True)
    print("ALL DONE")
