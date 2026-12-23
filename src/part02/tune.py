"""Optuna-TPE search, one study per temporal training fold (inner split only). Resumable."""
import sys, time, json, optuna
from common import *
optuna.logging.set_verbosity(optuna.logging.ERROR)
N_TRIALS, BUDGET = int(sys.argv[1]) if len(sys.argv) > 1 else 30, float(sys.argv[2]) if len(sys.argv) > 2 else 1e9
SPACE = {"hidden_size": [32, 64, 128], "num_layers": [1, 2, 3], "dropout": [0.0, 0.1, 0.2, 0.3, 0.5],
         "learning_rate": [1e-4, 5e-4, 1e-3], "loss": ["huber", "mse"]}
t0 = time.time()
os.makedirs("work", exist_ok=True)
for k, (tr, _) in enumerate(folds("temporal")):
    st = optuna.create_study(study_name=f"fold{k}", storage="sqlite:///work/optuna.db", load_if_exists=True,
                             sampler=optuna.samplers.TPESampler(seed=SEED + k, n_startup_trials=10),
                             pruner=optuna.pruners.MedianPruner(n_startup_trials=8, n_warmup_steps=6))
    def obj(tl):
        cfg = {n: tl.suggest_categorical(n, v) for n, v in SPACE.items()}
        t = time.time(); r, ep = early_stop(cfg, tr, max_epochs=25, patience=4, trial=tl)
        tl.set_user_attr("epochs", ep); tl.set_user_attr("sec", time.time() - t); return r
    while len([t for t in st.trials if t.state.is_finished()]) < N_TRIALS:
        if time.time() - t0 > BUDGET: print("paused at fold", k, len(st.trials)); sys.exit()
        st.optimize(obj, n_trials=1)
    print("fold", k, "done", round(st.best_value, 3), st.best_params, flush=True)
print("ALL DONE")
