"""Shared loading, windowing, fold-safe preprocessing and GRU training."""
import os, json, time
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np, pandas as pd
from sklearn.impute import KNNImputer
from sklearn.model_selection import GroupKFold, KFold
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

SEED, WINDOW, TEST_START = 42, 7, pd.Timestamp("2025-01-01")
ENV = ["temperature_celsius", "pressure_mb", "wind_u", "wind_v", "NO2", "CO", "O3", "AOD"]
COLS = ["pm25"] + ENV
GASES = ["NO2", "CO", "O3"]
SEQ_NAMES = COLS + ["miss_NO2", "miss_CO", "miss_O3", "obs"]
GROUPS = {"AOD": ["AOD"], "NO2_CO_O3": GASES + ["miss_NO2", "miss_CO", "miss_O3"],
          "meteo": ["temperature_celsius", "pressure_mb", "wind_u", "wind_v"],
          "calendar": ["calendar"], "lags_rolling": ["pm25"]}

df = pd.read_csv("data/shared_cleaned_dataset.csv", parse_dates=["date"])
assert (df.row_id == np.arange(len(df))).all() and df.date.is_monotonic_increasing
y = df.target.to_numpy("float32")
RAW = df[["target"] + ENV].to_numpy("float64")
DATE = df.date.to_numpy()
DOY = df.date.dt.dayofyear.to_numpy()
_key = pd.MultiIndex.from_arrays([df.id, df.date])
DEV = np.where(df.date < TEST_START)[0]
TEST = np.where(df.date >= TEST_START)[0]

def windows(h=1):
    """Row ids of days t-h-6 .. t-h of the same station (-1 = day not observed)."""
    look = pd.Series(np.arange(len(df)), index=_key)
    return np.stack([look.reindex(pd.MultiIndex.from_arrays(
        [df.id, df.date - pd.Timedelta(days=L)])).fillna(-1).to_numpy(int)
        for L in range(h + WINDOW - 1, h - 1, -1)], axis=1)
_W = {}
def W(h=1):
    if h not in _W: _W[h] = windows(h)
    return _W[h]

def make_folds():
    """temporal / standard: kept from Part 1. spatial: rebuilt, grouped by physical site."""
    for name in ("temporal", "standard"):
        assert os.path.exists(f"folds/folds_{name}.json")
    groups = df.sensor_name.to_numpy()[DEV]
    out = [{"fold": k, "train_indices": DEV[a].tolist(), "validation_indices": DEV[b].tolist()}
           for k, (a, b) in enumerate(GroupKFold(5).split(DEV, groups=groups))]
    json.dump(out, open("folds/folds_spatial.json", "w"))

def folds(scheme):
    return [(np.array(f["train_indices"]), np.array(f["validation_indices"]))
            for f in json.load(open(f"folds/folds_{scheme}.json"))]

def inner_split(tr, frac=0.15):
    """Last 15% (by date) of a training fold, with a 1-day gap, for tuning / early stopping."""
    tr = np.sort(tr); cut = int(len(tr) * (1 - frac)); es = tr[cut:]
    fit = tr[:cut][DATE[tr[:cut]] < DATE[es[0]] - np.timedelta64(1, "D")]
    return fit, es

class Prep:
    """Imputer, scaler and target scaling learned from the training samples only."""
    def __init__(self, tr, h=1, drop=(), knn=False, indicator=True, log1p=False,
                 coords=False, sameday=False, clip_target=None):
        self.h, self.drop, self.indicator, self.log1p = h, set(drop), indicator, log1p
        self.coords, self.sameday = coords, sameday
        w = W(h)[tr]; rows = np.unique(np.concatenate([w[w >= 0], tr if sameday else w[w >= 0]]))
        A = RAW[rows]
        self.med = np.array([np.nanmedian(c) if np.isfinite(c).any() else 0.0 for c in A.T])
        self.knn = None
        if knn:
            sub = np.random.default_rng(SEED).choice(len(A), min(4000, len(A)), replace=False)
            self.knn = KNNImputer(n_neighbors=5, keep_empty_features=True).fit(A[sub, 1:])
        F = self._impute(A)
        self.mu, self.sd = F.mean(0), np.where(F.std(0) > 0, F.std(0), 1.0)
        F_all = self._impute(RAW)
        self.Z = ((F_all - self.mu) / self.sd).astype("float32")
        t = y[tr].astype("float64")
        if clip_target: t = np.minimum(t, np.quantile(t, clip_target))
        self.t_train = np.log1p(t) if log1p else t
        self.ym, self.ys = self.t_train.mean(), self.t_train.std()
        ll = df[["latitude", "longitude"]].to_numpy()
        self.ll = ((ll - ll[tr].mean(0)) / ll[tr].std(0)).astype("float32")
        self.seq_names = [n for n in SEQ_NAMES if n not in self.drop]

    def _impute(self, A):
        A = A.copy()
        if self.knn is not None:
            A[:, 1:] = self.knn.transform(A[:, 1:])
        return np.where(np.isnan(A), self.med, A)

    def x(self, idx):
        w = W(self.h)[idx]; obs = w >= 0
        seq = np.where(obs[:, :, None], self.Z[w], 0.0)
        miss = np.stack([np.where(obs, np.isnan(RAW[w, COLS.index(g)]), 0) for g in GASES], 2)
        if not self.indicator: miss = miss * 0
        full = np.concatenate([seq, miss, obs[:, :, None]], 2).astype("float32")
        seq = full[:, :, [i for i, n in enumerate(SEQ_NAMES) if n not in self.drop]]
        st = []
        if "calendar" not in self.drop:
            a = 2 * np.pi * DOY[idx] / 365.25; st += [np.sin(a), np.cos(a)]
        if self.coords: st += [self.ll[idx, 0], self.ll[idx, 1]]
        if self.sameday:
            st += [self.Z[idx, COLS.index(c)] for c in ENV if c not in self.drop]
        st = np.stack(st, 1) if st else np.zeros((len(idx), 1))
        return [seq, st.astype("float32")]

    def inv(self, p):
        p = p * self.ys + self.ym
        return np.clip(np.expm1(p) if self.log1p else p, 0, None)

def build(cfg, xs):
    a = keras.Input(xs[0].shape[1:]); b = keras.Input(xs[1].shape[1:]); h = a
    for i in range(cfg["num_layers"]):
        h = layers.GRU(cfg["hidden_size"], return_sequences=i < cfg["num_layers"] - 1)(h)
        h = layers.Dropout(cfg["dropout"])(h)
    h = layers.Dense(32, activation="relu")(layers.Concatenate()([h, b]))
    m = keras.Model([a, b], layers.Dense(1)(h))
    m.compile(keras.optimizers.Adam(cfg["learning_rate"], clipnorm=1.0),
              loss="mse" if cfg["loss"] == "mse" else keras.losses.Huber())
    return m

def predict(m, p, idx):
    return p.inv(m.predict(p.x(idx), batch_size=4096, verbose=0).ravel())

def rmse(a, b): return float(np.sqrt(np.mean((a - b) ** 2)))

def early_stop(cfg, tr, seed=SEED, max_epochs=30, patience=5, trial=None, **kw):
    """Fit on inner-fit, monitor RMSE (ug/m3) on inner validation. Returns best RMSE, epoch."""
    keras.backend.clear_session(); keras.utils.set_random_seed(seed)
    fit, es = inner_split(tr); p = Prep(fit, **kw); xf = p.x(fit)
    yf = ((p.t_train - p.ym) / p.ys).astype("float32")
    m = build(cfg, xf); xe = p.x(es); best, ep, wait = 1e9, 1, 0
    for e in range(max_epochs):
        m.fit(xf, yf, batch_size=256, epochs=1, verbose=0, shuffle=True)
        r = rmse(y[es], p.inv(m.predict(xe, batch_size=4096, verbose=0).ravel()))
        if r < best - 1e-3: best, ep, wait = r, e + 1, 0
        else: wait += 1
        if trial is not None:
            trial.report(r, e)
            if trial.should_prune():
                import optuna; raise optuna.TrialPruned()
        if wait >= patience: break
    return best, ep

def refit(cfg, tr, epochs, seed=SEED, **kw):
    keras.backend.clear_session(); keras.utils.set_random_seed(seed)
    p = Prep(tr, **kw); xf = p.x(tr); yf = ((p.t_train - p.ym) / p.ys).astype("float32")
    m = build(cfg, xf); t = time.time()
    m.fit(xf, yf, batch_size=256, epochs=epochs, verbose=0, shuffle=True)
    return m, p, time.time() - t
