"""Part 1 standard files (corrected: GRU is group G16). Statistics use development rows only."""
import json, warnings, numpy as np, pandas as pd, ruptures as rpt
from scipy import stats
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.feature_selection import mutual_info_regression
from statsmodels.tsa.stattools import acf, pacf, adfuller, kpss
from statsmodels.stats.diagnostic import acorr_ljungbox
warnings.filterwarnings("ignore")
OUT = "results/A3"
d = pd.read_csv("data/shared_cleaned_dataset.csv", parse_dates=["date"]).rename(columns={"target": "pm25_ugm3"})
dev = d[d.date < "2025-01-01"]
UNIT = dict(latitude="degree", longitude="degree", temperature_celsius="degC", pressure_mb="mb", wind_u="m/s", wind_v="m/s",
            NO2="mol/m2 (as exported, verify)", CO="mol/m2 (as exported, verify)", O3="mol/m2 (as exported, verify)", AOD="dimensionless", pm25_ugm3="ug/m3")
FAM = dict(latitude="Spatial", longitude="Spatial", temperature_celsius="Meteorological", pressure_mb="Meteorological", wind_u="Meteorological",
           wind_v="Meteorological", NO2="NO2", CO="CO", O3="O3", AOD="AOD", pm25_ugm3="Target", id="ID", sensor_name="ID", date="Calendar")
num = [v for v in UNIT]
C = dev[num].corr(); full = dev[num].dropna(); S = (full - full.mean()) / full.std()
vif = dict(zip(num[:-1], np.diag(np.linalg.inv(S[num[:-1]].corr().to_numpy()))))
def ts_stats(col):
    out = []
    for _, g in dev.groupby("id"):
        x = g.set_index("date")[col].asfreq("D")
        if x.count() < 200: continue
        a = [x.autocorr(1), x.autocorr(24)]; o = x.dropna()
        if o.nunique() > 10: out.append(a + [pacf(o, nlags=1)[1], adfuller(o, maxlag=7)[1]])
    return np.nanmedian(out, axis=0) if out else [np.nan] * 4
rows = []
for v in ["date", "id", "sensor_name"] + num:
    x = dev[v]; r = dict(model_id="gru_pm25", model_group="G16", variable=v, family=FAM[v], unit=UNIT.get(v, "-"),
        type="numeric" if v in num else {"date": "datetime", "id": "id", "sensor_name": "categorical"}[v], n_total=len(dev),
        n_missing=int(x.isna().sum()), pct_missing=100 * x.isna().mean(), n_unique=x.nunique(), n_duplicates_key=int(dev.duplicated(["date", "id"]).sum()),
        n_sentinel_low=727, n_sentinel_high=8, n_removed_total=735, is_leakage_suspect=False,
        notes="development rows only; sentinel counts are from the raw merged file")
    if v in ("id", "sensor_name"): r["modalities"] = x.nunique()
    if v == "date": r["notes"] += f"; range {x.min().date()} to {x.max().date()}"
    if v in num:
        o = x.dropna(); q1, md, q3 = o.quantile([.25, .5, .75]); iqr = q3 - q1; A = o.to_numpy()[:, None]
        n_iqr = int(((o < q1 - 1.5*iqr) | (o > q3 + 1.5*iqr)).sum()); n_z = int((np.abs(stats.zscore(o)) > 3).sum())
        n_if = int((IsolationForest(contamination=.02, random_state=42).fit_predict(A) == -1).sum())
        n_lof = int((LocalOutlierFactor(n_neighbors=200, contamination=.02).fit_predict(A) == -1).sum())
        cc = C[v].drop(v).abs()
        r.update(min=o.min(), q1=q1, median=md, q3=q3, max=o.max(), mean=o.mean(), std=o.std(), skewness=o.skew(), kurtosis=o.kurt(), iqr=iqr,
                 n_out_iqr=n_iqr, pct_out_iqr=100*n_iqr/len(o), n_out_z=n_z, pct_out_z=100*n_z/len(o), n_out_if=n_if, pct_out_if=100*n_if/len(o),
                 n_out_lof=n_lof, pct_out_lof=100*n_lof/len(o), max_abs_corr=cc.max(), corr_partner=cc.idxmax(), vif=vif.get(v))
        if v != "pm25_ugm3":
            p = dev[[v, "pm25_ugm3"]].dropna(); pr = stats.pearsonr(p[v], p.pm25_ugm3)
            mi = mutual_info_regression(p[[v]].sample(5000, random_state=42), p.pm25_ugm3.loc[p[[v]].sample(5000, random_state=42).index], random_state=42)[0]
            r.update(target_assoc=f"pearson_r={pr[0]:.3f}; spearman={stats.spearmanr(p[v], p.pm25_ugm3)[0]:.3f}; mi={mi:.3f}", target_pval=pr[1])
        if v not in ("latitude", "longitude"):
            a1, a24, p1, adf = ts_stats(v); r.update(acf_lag1=a1, acf_lag24=a24, pacf_lag1=p1, adf_p=adf)
            if v == "pm25_ugm3": r["n_lags_recommended"] = 7
    rows.append(r)
pd.DataFrame(rows).to_csv(f"{OUT}/Exploratory_Data.csv", index=False)
T = []
for sid, g in d[d.date < "2025-01-01"].groupby("id"):
    s = g.set_index("date").pm25_ugm3.sort_index(); o = s.to_numpy(); n = len(o); x = s.asfreq("D"); dt = np.diff(s.index.values).astype("timedelta64[s]").astype(float)
    r = dict(model_id="gru_pm25", model_group="G16", variable="pm25_ugm3", node_id=sid, n_records=n, t_min=s.index.min().date(), t_max=s.index.max().date(),
             sampling_interval_median_sec=np.median(dt) if n > 1 else None, sampling_interval_std_sec=dt.std() if n > 1 else None,
             pct_missing_intervals=100*(1 - n/len(x)), n_days_above_25=int((o > 25).sum()), n_days_above_50=int((o > 50).sum()),
             pct_days_above_25=100*(o > 25).mean(), pct_days_above_50=100*(o > 50).mean(), cv_strategy_recommended="temporal",
             gap_between_train_test_sec=86400, n_cycles_observed=s.index.year.nunique(), notes="daily data; diurnal amplitude not applicable")
    for c, col in (("no2", "NO2"), ("co", "CO"), ("o3", "O3")):
        r[f"{c}_pct_missing_by_month"] = json.dumps({str(k): round(float(v), 1) for k, v in g.groupby(g.date.dt.to_period("M"))[col].apply(lambda z: z.isna().mean()*100).items()})
    if n >= 100:
        t = (s.index - s.index.min()).days.to_numpy(); lr = stats.linregress(t, o); ks = stats.ks_2samp(o[:n//2], o[n//2:]); m = s.groupby(s.index.month).median()
        r.update(acf_lag1=x.autocorr(1), acf_lag7=x.autocorr(7), acf_lag24=x.autocorr(24), pacf_lag1=pacf(o, nlags=1)[1],
                 ljung_box_p=acorr_ljungbox(o, lags=[7]).lb_pvalue.iloc[0], adf_p=adfuller(o)[1], kpss_p=kpss(o, nlags="auto")[1],
                 trend_slope_per_day=lr.slope, trend_pval=lr.pvalue, seasonal_amplitude=m.max() - m.min(), target_drift_stat=ks.statistic,
                 target_drift_pval=ks.pvalue, regime_breaks=len(rpt.Pelt(model="rbf", min_size=30, jump=5).fit(np.log1p(o)).predict(pen=10)) - 1)
    T.append(r)
pd.DataFrame(T).to_csv(f"{OUT}/Exploratory_temporal.csv", index=False)
t = pd.DataFrame(T)
print(json.dumps(dict(stations=len(t), acf1=t.acf_lag1.median(), acf7=t.acf_lag7.median(), adf_stat=float((t.adf_p.dropna() < .05).mean()),
    kpss_rej=float((t.kpss_p.dropna() < .05).mean()), drift=float((t.target_drift_pval.dropna() < .05).mean()), skew=dev.pm25_ugm3.skew(),
    kurt=dev.pm25_ugm3.kurt(), p25=float((dev.pm25_ugm3 > 25).mean()), p50=float((dev.pm25_ugm3 > 50).mean()), mean=dev.pm25_ugm3.mean(), med=dev.pm25_ugm3.median(),
    corr={k: round(v, 3) for k, v in C.pm25_ugm3.items()}, maxcorr=float(C.where(~np.eye(len(C), dtype=bool)).abs().max().max()), vifmax=max(vif.values()))))
