"""Preprocessing protocol, steps 1 to 8. Run from the project root: python scripts/run_eda.py"""
import matplotlib
matplotlib.use("Agg")
import json, os
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import KFold, GroupKFold
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
SEED, MIN_OBS, TEST_START = 42, 100, pd.Timestamp("2025-01-01")
RAW = next(p for p in ["data/processed/combined_gee_pm25_clean.csv", "../data/processed/combined_gee_pm25_clean.csv"] if os.path.exists(p))
ROOT = RAW.split("data/")[0] or "./"
OUT = ROOT + "Results/protocol/"; os.makedirs(OUT, exist_ok=True); os.makedirs(ROOT + "folds", exist_ok=True)
df = pd.read_csv(RAW, parse_dates=["date"])
gas = ["NO2", "CO", "O3"]
env = ["temperature_celsius", "pressure_mb", "wind_u", "wind_v"] + gas + ["AOD"]

print("shape:", df.shape); print(df.dtypes)
print("ids:", df.id.nunique(), "| names:", df.sensor_name.nunique())
print("duplicate rows:", df.duplicated().sum(), "| duplicate (id,date):", df.duplicated(["id","date"]).sum())
multi = df.groupby(["sensor_name","id"]).agg(lat=("latitude","first"), lon=("longitude","first"), n=("date","size"), first=("date","min"), last=("date","max"))
multi = multi[multi.index.get_level_values(0).map(df.groupby("sensor_name").id.nunique()) > 1]; print(multi)
cont = df.groupby("id").date.agg(n="size", first="min", last="max")
cont["coverage_pct"] = (cont.n / ((cont["last"] - cont["first"]).dt.days + 1) * 100).round(1)
cont["largest_gap_days"] = df.sort_values(["id","date"]).groupby("id").date.apply(lambda s: s.diff().dt.days.max())
cont.to_csv(OUT + "station_continuity.csv"); print(cont[["n","coverage_pct","largest_gap_days"]].describe().round(1))
print("latitude", df.latitude.min(), df.latitude.max(), "| longitude", df.longitude.min(), df.longitude.max())
print("stations with changing coordinates:", (df.groupby("id")[["latitude","longitude"]].nunique().max(axis=1) > 1).sum())

miss = pd.DataFrame({"n_missing": df.isna().sum(), "pct": (df.isna().mean()*100).round(2)}); print(miss); miss.to_csv(OUT+"missing_by_variable.csv")
by_st = df.groupby("id")[env].agg(lambda s: s.isna().mean()*100).round(2); by_st.to_csv(OUT+"missing_by_station.csv")
by_m = df.groupby(df.date.dt.to_period("M"))[env].agg(lambda s: s.isna().mean()*100).round(2); by_m.to_csv(OUT+"missing_by_period.csv")
print("by year:\n", df.groupby(df.date.dt.year)[gas].agg(lambda s: s.isna().mean()*100).round(1))
print("by calendar month:\n", df.groupby(df.date.dt.month)[gas].agg(lambda s: s.isna().mean()*100).round(1))
print("stations >20% missing NO2:", (by_st.NO2 > 20).sum()); print(by_st[gas].sort_values("NO2", ascending=False).head(5))
by_m[gas].plot(figsize=(11,3), title="% missing by month"); plt.close("all")

dev = df[df.date < TEST_START].copy()
cols = ["pm25"] + env
rows = []
for c in cols:
    x = dev[c].dropna(); q1, q3 = x.quantile([.25,.75]); i = q3-q1
    med = x.median(); mad = (x-med).abs().median()
    rows.append((c, ((x<q1-1.5*i)|(x>q3+1.5*i)).sum(), (((x-x.mean())/x.std()).abs()>3).sum(), ((0.6745*(x-med)/mad).abs()>3.5).sum()))
uni = pd.DataFrame(rows, columns=["variable","IQR","zscore_3","robust_z_3.5"]); print(uni.to_string(index=False)); uni.to_csv(OUT+"outliers_univariate.csv", index=False)
full = dev.dropna(subset=cols).copy()
Z = StandardScaler().fit_transform(full[cols])
full["IQR"] = full.pm25 > dev.pm25.quantile(.75) + 1.5*(dev.pm25.quantile(.75)-dev.pm25.quantile(.25))
full["Z"] = (full.pm25 - dev.pm25.mean())/dev.pm25.std() > 3
full["IForest"] = IsolationForest(contamination=0.02, random_state=SEED).fit_predict(Z) == -1
full["LOF"] = LocalOutlierFactor(n_neighbors=30, contamination=0.02).fit_predict(Z) == -1
m = ["IQR","Z","IForest","LOF"]
print("flags:", full[m].sum().to_dict())
ov = pd.DataFrame({a: {b: round((full[a]&full[b]).sum()/max((full[a]|full[b]).sum(),1),2) for b in m} for a in m}); print("Jaccard overlap\n", ov)
day = dev.groupby("date").pm25.agg(["median","size"]); thr = dev.pm25.quantile(.75)
high = dev[dev.pm25 > 50].join(day, on="date")
high["context"] = np.where(high["size"]<3, "too few stations to judge", np.where(high["median"]>thr, "regional episode", "local / isolated"))
print("PM2.5>50:", len(high)); print(high.context.value_counts())
print(high.date.value_counts().head(6))
print(high.nlargest(10,"pm25")[["date","id","sensor_name","pm25","median","size","context"]].to_string(index=False))
high[["date","id","sensor_name","pm25","median","size","context"]].to_csv(OUT+"pm25_high_values_context.csv", index=False)
full[full[m].any(axis=1)][["date","id","sensor_name","pm25"]+m].to_csv(OUT+"outlier_flags.csv", index=False)

st = df.groupby(["id","sensor_name"]).pm25.agg(["size","mean","median","std","max"]).round(2); st.to_csv(OUT+"pm25_by_station.csv")
print(st.sort_values("mean").iloc[[0,1,2,-3,-2,-1]]); print("by year:\n", df.groupby(df.date.dt.year).agg(rows=("pm25","size"), stations=("id","nunique"), pm25=("pm25","median")).round(2))
print("by month:", df.groupby(df.date.dt.month).pm25.median().round(2).to_dict())
top = st.sort_values("size", ascending=False).head(12).reset_index().id
df[df.id.isin(top)].boxplot("pm25", by="id", figsize=(11,3), showfliers=False); plt.close("all")
n = df.groupby("id").size(); drop = n[n < MIN_OBS].index
print("excluded stations:", len(drop), "| rows:", df.id.isin(drop).sum(), "| smallest kept:", n[n>=MIN_OBS].min(), "| largest excluded:", n[drop].max())
n.rename("n_obs").to_frame().assign(kept=n>=MIN_OBS).to_csv(OUT+"station_selection.csv")

d = df[~df.id.isin(drop)].sort_values(["id","date"]).sort_values("date", kind="stable").reset_index(drop=True)
d["row_id"] = np.arange(len(d)); d = d.rename(columns={"pm25":"target"})
bounds = [("2019-05-04","2020-10-24"),("2020-10-25","2021-11-07"),("2021-11-08","2022-12-06"),("2023-03-30","2024-02-20"),("2024-02-21","2024-12-31")]
d["fold"] = -1; d["set"] = "training"
for k,(a,b) in enumerate(bounds):
    s = d.date.between(a,b); d.loc[s,"fold"] = k; d.loc[s,"set"] = "validation"
d.loc[d.date >= TEST_START, "set"] = "test"
dv = d[d.date < TEST_START]
temporal = [(dv[dv.date < pd.Timestamp(a) - pd.Timedelta(days=1)].row_id, dv[dv.fold==k].row_id) for k,(a,b) in enumerate(bounds)]
def load(name):
    return [(pd.Index(x["train_indices"]), pd.Index(x["validation_indices"])) for x in json.load(open(f"{ROOT}folds/folds_{name}.json"))]
folds = {n: load(n) for n in ["temporal","spatial","standard"]}
temporal = folds["temporal"]
for name, fl in folds.items():
    for tr, va in fl:
        assert not set(tr)&set(va) and set(tr)|set(va) <= set(dv.row_id)
        if name=="temporal": assert (d.loc[va,"date"].min()-d.loc[tr,"date"].max()).days >= 2
        if name=="spatial": assert not set(d.loc[tr,"sensor_name"])&set(d.loc[va,"sensor_name"])
    print(name, "(train, val):", [(len(a),len(b)) for a,b in fl])
order = ["row_id","date","fold","set","id","latitude","longitude","temperature_celsius","pressure_mb","wind_u","wind_v","NO2","CO","O3","AOD","sensor_name","target"]
d[order].to_csv(ROOT+"data/processed/shared_cleaned_dataset.csv", index=False)
print("columns:", order)
print(d["set"].value_counts()); print("test stations unseen in development:", len(set(d[d.set=="test"].id)-set(dv.id)))

def add_features(d):
    d = d.copy(); doy = d.date.dt.dayofyear
    d["doy_sin"], d["doy_cos"] = np.sin(2*np.pi*doy/365.25), np.cos(2*np.pi*doy/365.25)
    d["wind_speed"] = np.hypot(d.wind_u, d.wind_v)
    for c in ["target"] + env:
        s = d.set_index(["id","date"])[c]
        for L in ([1,2,7] if c=="target" else [1]):
            prev = s.copy(); prev.index = prev.index.set_levels(prev.index.levels[1] + pd.Timedelta(days=L), level=1)
            d[f"{c}_lag{L}"] = prev.reindex(s.index).to_numpy()
    past = d.sort_values(["id","date"]).set_index("date").groupby("id").target.rolling("7D", closed="left").mean()
    d["target_roll7"] = past.reindex(pd.MultiIndex.from_frame(d[["id","date"]])).to_numpy()
    return d
f = add_features(d)
base = ["latitude","longitude"] + env
groups = {"base": base, "+time": base+["doy_sin","doy_cos"]}
groups["+wind_speed"] = groups["+time"]+["wind_speed"]
groups["+env_lags"] = groups["+wind_speed"]+[c+"_lag1" for c in env]
groups["+pm25_lags"] = groups["+env_lags"]+["target_lag1","target_lag2","target_lag7","target_roll7"]
def make_pre(cols):
    return Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)), ("scale", StandardScaler())])
groups["selected"] = groups["+time"]+["target_lag1","target_lag2","target_lag7","target_roll7"]
chk = f[["id","date","target_lag1"]].merge(d[["id","date","target"]].assign(date=d.date+pd.Timedelta(days=1)), on=["id","date"], how="left")
assert np.allclose(chk.target_lag1, chk.target, equal_nan=True)   # lag1 is exactly yesterday
res = []
for name, c in groups.items():
    for k,(tr,va) in enumerate(temporal):
        pipe = Pipeline([("pre", make_pre(c)), ("ridge", Ridge(alpha=1.0))]).fit(f.loc[tr,c], f.loc[tr,"target"])
        res.append((name,k,mean_absolute_error(f.loc[va,"target"], pipe.predict(f.loc[va,c]))))
res = pd.DataFrame(res, columns=["features","fold","MAE"]); tab = res.pivot(index="features", columns="fold", values="MAE").loc[list(groups)]
tab["mean"] = tab.mean(axis=1); print(tab.round(3)); tab.to_csv(OUT+"feature_usefulness.csv")
print("lag1 available %:", round(f.target_lag1.notna().mean()*100,1))
