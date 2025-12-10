# jarf_experiments.py
# Implements JARF
#
# Notes:
# - XGBoost baseline is used if 'xgboost' is installed; otherwise skipped.

import os, time, math, argparse, warnings, json
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import wilcoxon
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.tree import DecisionTreeClassifier
from sklearn.decomposition import PCA
from sklearn.datasets import fetch_openml
from sklearn.utils.validation import check_random_state

warnings.filterwarnings("ignore", category=RuntimeWarning)


try:
    from xgboost import XGBClassifier
    HAVE_XGB = True
except Exception:
    HAVE_XGB = False

try:
    from ccf import CanonicalCorrelationForest
    HAVE_CCF = True
except Exception:
    HAVE_CCF = False

try:
    from rerf.rerfClassifier import rerfClassifier
    HAVE_SPORF = True
except Exception:
    HAVE_SPORF = False


def robust_scale_per_feature(X: np.ndarray) -> np.ndarray:
    """Return robust per-feature scale: MAD/0.6745 ~ sigma under Normal."""
    med = np.median(X, axis=0)
    mad = np.median(np.abs(X - med), axis=0)
    scale = mad / 0.6745
    # Prevent zeros
    scale[scale == 0] = np.percentile(scale[scale > 0], 10) if np.any(scale > 0) else 1.0
    return scale

def quantile_bounds(X: np.ndarray, lo=0.5, hi=99.5) -> Tuple[np.ndarray, np.ndarray]:
    qlo = np.percentile(X, lo, axis=0)
    qhi = np.percentile(X, hi, axis=0)
    return qlo, qhi

def cohen_kappa(y_true, y_pred) -> float:
    return cohen_kappa_score(y_true, y_pred)

def macro_f1(y_true, y_pred) -> float:
    return f1_score(y_true, y_pred, average="macro")

def holm_correction(pvals: Dict[str, float], alpha=0.05) -> Dict[str, bool]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    signif = {}
    for i, (name, p) in enumerate(items):
        if p <= alpha / (m - i):
            signif[name] = True
        else:
            signif[name] = False
    return signif



class RotationForestClassifier(BaseEstimator, ClassifierMixin):
    def __init__(self, n_estimators=40, K=6, random_state=42):
        self.n_estimators = n_estimators
        self.K = K
        self.random_state = random_state

    def fit(self, X, y):
        rng = check_random_state(self.random_state)
        X = np.asarray(X, float); y = np.asarray(y)
        n, d = X.shape
        self.trees_, self.Rs_ = [], []
        for _ in range(self.n_estimators):
            idx = rng.permutation(d)
            subsets = np.array_split(idx, self.K)
            R = np.zeros((d, d))
            for sub in subsets:
                if len(sub) == 0:
                    continue
                pca = PCA(len(sub), random_state=rng).fit(X[:, sub])
                R[np.ix_(sub, sub)] = pca.components_.T
            t = DecisionTreeClassifier(random_state=rng).fit(X @ R, y)
            self.trees_.append(t); self.Rs_.append(R)
        return self

    def predict(self, X):
        X = np.asarray(X, float)
        preds = np.vstack([t.predict(X @ R) for t, R in zip(self.trees_, self.Rs_)]).T
        vals, counts = np.unique(preds, axis=1, return_counts=True)
        out = []
        for row in preds:
            u, c = np.unique(row, return_counts=True)
            out.append(u[np.argmax(c)])
        return np.array(out)


class JARFClassifier(BaseEstimator, ClassifierMixin):
    def __init__(self,
                 n_estimators_surrogate=50,
                 max_depth_surrogate=None,
                 n_estimators_final=200,
                 alpha=0.1,                  # epsilon_j = alpha * MAD/0.6745
                 grad_sample=10_000,
                 clip_lo=0.5, clip_hi=99.5,  # quantile clipping for probes
                 gamma=1e-3,
                 difference="centered",
                 use_trace_norm=True,
                 random_state=42):
        self.n_estimators_surrogate = n_estimators_surrogate
        self.max_depth_surrogate = max_depth_surrogate
        self.n_estimators_final = n_estimators_final
        self.alpha = alpha
        self.grad_sample = grad_sample
        self.clip_lo = clip_lo
        self.clip_hi = clip_hi
        self.gamma = gamma
        self.difference = difference
        self.use_trace_norm = use_trace_norm
        self.random_state = random_state

    def _rf(self, n, depth=None):
        return RandomForestClassifier(
            n_estimators=n,
            max_depth=depth,
            random_state=self.random_state,
            n_jobs=-1
        )

    def fit(self, X, y):
        rng = check_random_state(self.random_state)
        X = np.asarray(X, float); y = np.asarray(y)
        n, d = X.shape

        self.rf_sur_ = self._rf(self.n_estimators_surrogate, self.max_depth_surrogate).fit(X, y)

        m = min(self.grad_sample, n)
        idx = rng.choice(n, size=m, replace=False)
        Xs, ys = X[idx], y[idx]

        scale = robust_scale_per_feature(X)  # MAD/0.6745
        eps = self.alpha * scale

        qlo, qhi = quantile_bounds(X, self.clip_lo, self.clip_hi)

        G = self._finite_diff_grads(Xs, ys, eps, qlo, qhi)

        H0 = (G @ G.T) / float(m)

        H = H0 + self.gamma * np.eye(d)
        if self.use_trace_norm:
            tr = np.trace(H) / float(d)
            if tr > 0:
                H = H / tr

        self.H_ = H

        XH = X @ self.H_
        self.rf_final_ = self._rf(self.n_estimators_final).fit(XH, y)
        return self

    def _finite_diff_grads(self, Xs, ys, eps, qlo, qhi, chunk=10000):
        m, d = Xs.shape
        rows = np.arange(m)[:, None]
        cols = np.arange(d)[None, :]

        def build_batch(Xs_chunk):
            k = len(Xs_chunk)
            X_plus  = np.repeat(Xs_chunk[:, None, :], d, axis=1)
            X_minus = np.copy(X_plus)

            X_plus [rows[:k], cols, cols] += 0.5 * eps
            if self.difference == "centered":
                X_minus[rows[:k], cols, cols] -= 0.5 * eps
            else:
                X_minus[:] = Xs_chunk[:, None, :]

            X_plus  = np.minimum(np.maximum(X_plus,  qlo), qhi)
            X_minus = np.minimum(np.maximum(X_minus, qlo), qhi)
            return np.concatenate([X_plus.reshape(k*d, d),
                                   X_minus.reshape(k*d, d)], axis=0)

        G = np.zeros((d, m), dtype=float)

        start = 0
        while start < m:
            end = min(start + max(1, chunk//(2*max(1,d))), m)
            X_chunk = Xs[start:end]
            batch = build_batch(X_chunk)

            probs = self.rf_sur_.predict_proba(batch)
            k = end - start
            C = probs.shape[1]
            p_plus  = probs[:k*d].reshape(k, d, C)
            p_minus = probs[k*d:].reshape(k, d, C)
            y_chunk = ys[start:end]

            num = p_plus[rows[:k], cols, y_chunk[:, None]] - p_minus[rows[:k], cols, y_chunk[:, None]]
            denom = eps[None, :] if self.difference == "centered" else eps[None, :]
            g = (num / denom)
            G[:, start:end] = g.T
            start = end

        return G

    def predict(self, X):
        X = np.asarray(X, float)
        return self.rf_final_.predict(X @ self.H_)

    def predict_proba(self, X):
        X = np.asarray(X, float)
        return self.rf_final_.predict_proba(X @ self.H_)

    # convenience
    def transform(self, X):
        return np.asarray(X, float) @ self.H_



REAL_DATASETS = [
    "adult", "bank-marketing", "covertype", "phoneme", "electricity",
    "satimage", "spambase", "magic04", "letter", "vehicle"
]

def load_openml_dataset(name: str, random_state=42) -> Tuple[np.ndarray, np.ndarray]:
    ds = fetch_openml(name=name, as_frame=False, parser="auto")
    X = ds.data
    y_raw = ds.target
    y = LabelEncoder().fit_transform(y_raw)
    return X, y


def run_real_suite(args):
    out_dir = os.path.abspath(args.out)
    os.makedirs(out_dir, exist_ok=True)
    figs_dir = os.path.join(out_dir, "figs"); os.makedirs(figs_dir, exist_ok=True)

    methods: Dict[str, BaseEstimator] = {
        "RF": RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=args.seed),
        "JARF": JARFClassifier(
            n_estimators_surrogate=50,
            n_estimators_final=200,
            alpha=0.1,
            grad_sample=10_000,
            gamma=1e-3,
            difference="centered",
            random_state=args.seed,
        ),
        "RotF": RotationForestClassifier(n_estimators=40, K=6, random_state=args.seed),
    }
    if HAVE_XGB:
        methods["XGB"] = XGBClassifier(
            n_estimators=1000, learning_rate=0.1, max_depth=6,
            subsample=0.9, colsample_bytree=1.0, reg_lambda=1.0,
            n_jobs=-1, tree_method="hist", random_state=args.seed, eval_metric="mlogloss"
        )
    if HAVE_CCF:
        methods["CCF"] = CanonicalCorrelationForest(n_estimators=200, random_state=args.seed)
    if HAVE_SPORF:
        methods["SPORF"] = rerfClassifier(n_estimators=200, random_state=args.seed)

    rows_all = []
    time_rows = []

    for name in REAL_DATASETS:
        print(f"\n=== Dataset: {name} ===")
        X, y = load_openml_dataset(name, random_state=args.seed)

        cv = RepeatedStratifiedKFold(n_splits=2, n_repeats=5, random_state=args.seed)

        for mname, model in methods.items():
            print(f"  -> {mname}")
            kappas, f1s, accs, times = [], [], [], []

            for tr, te in cv.split(X, y):
                Xtr, Xte = X[tr], X[te]
                ytr, yte = y[tr], y[te]

                pipe = Pipeline([
                    ("sc", StandardScaler(with_mean=False)),
                    ("clf", model)
                ])

                t0 = time.perf_counter()
                pipe.fit(Xtr, ytr)
                t1 = time.perf_counter()
                yhat = pipe.predict(Xte)

                kappas.append(cohen_kappa(yte, yhat))
                f1s.append(macro_f1(yte, yhat))
                accs.append(accuracy_score(yte, yhat))
                times.append(t1 - t0)

            rows_all.append({
                "dataset": name, "method": mname,
                "kappa_mean": np.mean(kappas), "kappa_se": np.std(kappas, ddof=1)/math.sqrt(len(kappas)),
                "macroF1_mean": np.mean(f1s), "macroF1_se": np.std(f1s, ddof=1)/math.sqrt(len(f1s)),
                "acc_mean": np.mean(accs), "acc_se": np.std(accs, ddof=1)/math.sqrt(len(accs)),
            })
            time_rows.append({"dataset": name, "method": mname, "sec": np.median(times)})

    df = pd.DataFrame(rows_all)
    df_time = pd.DataFrame(time_rows)

    fig = plt.figure(figsize=(7.5, 4.5))
    ax = fig.gca()
    rf_map = df[df.method == "RF"].set_index("dataset")["kappa_mean"].to_dict()
    methods_list = [m for m in methods.keys()]
    for m in methods_list:
        if m == "RF": continue
        sub = df[df.method == m].copy()
        sub["delta_vs_rf"] = sub.apply(lambda r: rf_map[r["dataset"]] - r["kappa_mean"], axis=1)
        ax.scatter([m]*len(sub), sub["delta_vs_rf"], label=m, s=30)
    ax.axhline(0, color="k", linestyle="--", linewidth=1)
    ax.set_ylabel("Δκ = κ(RF) − κ(A)")
    ax.set_title("Effect size relative to RF (per dataset)")
    plt.tight_layout(); plt.savefig(os.path.join(figs_dir, "beeswarm_delta_vs_rf.png"), dpi=200); plt.close(fig)

    # Training time
    fig = plt.figure(figsize=(6.5, 4.2)); ax = fig.gca()
    med = df_time.groupby("method")["sec"].median().sort_values()
    med.plot.bar(ax=ax)
    ax.set_ylabel("Seconds (median across datasets)")
    ax.set_title("Training time per method")
    plt.tight_layout(); plt.savefig(os.path.join(figs_dir, "training_time_bar.png"), dpi=200); plt.close(fig)

    table_like = (
        df
        .pivot_table(index="dataset", columns="method", values="kappa_mean")
        .reindex(REAL_DATASETS)
        .round(3)
    )
    table_like.to_csv(os.path.join(out_dir, "real_kappa_table.csv"))
    df.to_csv(os.path.join(out_dir, "real_all_metrics.csv"), index=False)
    df_time.to_csv(os.path.join(out_dir, "times.csv"), index=False)
    print(f"\nSaved CSVs and figures to: {out_dir}")

def run_simulation(args):
    out_dir = os.path.abspath(args.out)
    os.makedirs(out_dir, exist_ok=True)
    figs_dir = os.path.join(out_dir, "figs"); os.makedirs(figs_dir, exist_ok=True)

    rng = check_random_state(args.seed)

    methods: Dict[str, BaseEstimator] = {
        "RF": RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=args.seed),
        "JARF": JARFClassifier(
            n_estimators_surrogate=50,
            n_estimators_final=200,
            alpha=0.1,
            grad_sample=10_000,
            gamma=1e-3,
            difference="centered",
            random_state=args.seed,
        ),
        "RotF": RotationForestClassifier(n_estimators=40, K=6, random_state=args.seed),
    }
    if HAVE_XGB:
        methods["XGB"] = XGBClassifier(
            n_estimators=600, learning_rate=0.1, max_depth=4,
            subsample=0.9, colsample_bytree=1.0, reg_lambda=1.0,
            n_jobs=-1, tree_method="hist", random_state=args.seed, eval_metric="logloss"
        )

    def make_data(n, d, theta_deg, sigma=0.2, seed=0):
        rng = check_random_state(seed)
        X = rng.normal(size=(n, d))
        theta = np.deg2rad(theta_deg)
        v = np.zeros(d); v[0] = np.cos(theta); v[1] = np.sin(theta)
        s = X @ v + rng.normal(scale=sigma, size=n)
        y = (s >= 0).astype(int)
        return X, y

    thetas = [0, 10, 15, 30, 45, 60]
    rows = []
    for th in thetas:
        kappas = {m: [] for m in methods.keys()}
        cv = RepeatedStratifiedKFold(n_splits=2, n_repeats=5, random_state=args.seed)
        X, y = make_data(n=6000, d=50, theta_deg=th, seed=args.seed)

        for tr, te in cv.split(X, y):
            Xtr, Xte = X[tr], X[te]; ytr, yte = y[tr], y[te]
            for mname, model in methods.items():
                pipe = Pipeline([("sc", StandardScaler(with_mean=False)), ("clf", model)])
                pipe.fit(Xtr, ytr)
                yhat = pipe.predict(Xte)
                kappas[mname].append(cohen_kappa(yte, yhat))

        for mname in methods:
            rows.append({"theta": th, "method": mname, "kappa_mean": np.mean(kappas[mname]),
                         "kappa_se": np.std(kappas[mname], ddof=1)/math.sqrt(len(kappas[mname]))})

    df = pd.DataFrame(rows)
    fig = plt.figure(figsize=(7.5, 4.5)); ax = fig.gca()
    for mname, sub in df.groupby("method"):
        ax.errorbar(sub["theta"], sub["kappa_mean"], yerr=sub["kappa_se"], marker="o", label=mname)
    ax.set_xlabel("Rotation angle (degrees)"); ax.set_ylabel("Cohen's κ")
    ax.set_title("Simulated rotated boundary")
    ax.legend(); plt.tight_layout()
    plt.savefig(os.path.join(figs_dir, "sim_kappa_vs_theta.png"), dpi=200); plt.close(fig)
    df.to_csv(os.path.join(out_dir, "sim_results.csv"), index=False)
    print(f"Saved simulation outputs to: {out_dir}")

def run_ablations(args):
    out_dir = os.path.abspath(args.out)
    os.makedirs(out_dir, exist_ok=True)

    datasets = REAL_DATASETS if args.all_datasets else [args.dataset]
    cv = RepeatedStratifiedKFold(n_splits=2, n_repeats=5, random_state=args.seed)

    variants: Dict[str, dict] = {
        "JARF_default": dict(),
        "Identity": dict(identity=True),
        "FD_forward": dict(difference="forward"),
        "No_clipping": dict(clip_lo=0.0, clip_hi=100.0),
        "Fixed_eps": dict(alpha=None, fixed_eps=0.1),
        "Alpha_0.05": dict(alpha=0.05),
        "Alpha_0.2": dict(alpha=0.2),
        "m_0.1n": dict(grad_sample_ratio=0.1),
        "m_0.5n": dict(grad_sample_ratio=0.5),
        "Include_categoricals": dict(include_cats=True),
        "No_gamma": dict(gamma=0.0),
        "No_trace_norm": dict(use_trace_norm=False),
    }

    rows = []
    for name in datasets:
        print(f"\n[Ablations] Dataset: {name}")
        X, y = load_openml_dataset(name, random_state=args.seed)


        base_rf_scores = []
        for tr, te in cv.split(X, y):
            Xtr, Xte = X[tr], X[te]; ytr, yte = y[tr], y[te]
            rf = Pipeline([("sc", StandardScaler(with_mean=False)),
                           ("clf", RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=args.seed))])
            rf.fit(Xtr, ytr)
            base_rf_scores.append(cohen_kappa(yte, rf.predict(Xte)))

        for vname, opts in variants.items():
            kappas, f1s, accs, times = [], [], [], []
            for tr, te in cv.split(X, y):
                Xtr, Xte = X[tr], X[te]; ytr, yte = y[tr], y[te]
                if opts.get("identity", False):
                    clf = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=args.seed)
                    pipe = Pipeline([("sc", StandardScaler(with_mean=False)), ("clf", clf)])
                else:
                    alpha = opts.get("alpha", 0.1)
                    fixed_eps = opts.get("fixed_eps", None)
                    grad_ratio = opts.get("grad_sample_ratio", None)
                    gamma = opts.get("gamma", 1e-3)
                    use_trace_norm = opts.get("use_trace_norm", True)
                    difference = opts.get("difference", "centered")
                    clip_lo = opts.get("clip_lo", 0.5); clip_hi = opts.get("clip_hi", 99.5)

                    m = int(grad_ratio * len(Xtr)) if grad_ratio is not None else 10_000
                    jarf = JARFClassifier(
                        n_estimators_surrogate=50,
                        n_estimators_final=200,
                        alpha=alpha if fixed_eps is None else 0.0,  # alpha ignored if fixed_eps is set
                        grad_sample=min(m, len(Xtr)),
                        gamma=gamma,
                        difference=difference,
                        use_trace_norm=use_trace_norm,
                        clip_lo=clip_lo, clip_hi=clip_hi,
                        random_state=args.seed,
                    )
                    if fixed_eps is not None:
                        def _custom_scale(_X):
                            return np.full(_X.shape[1], fixed_eps, dtype=float)
                        jarf._JARFClassifier__fixed_eps = fixed_eps  # marker
                        jarf._orig_scale_func = robust_scale_per_feature
                        def fixed_scale(X_in): return np.full(X_in.shape[1], fixed_eps)
                        globals()['robust_scale_per_feature'] = fixed_scale

                    pipe = Pipeline([("sc", StandardScaler(with_mean=False)), ("clf", jarf)])

                t0 = time.perf_counter()
                pipe.fit(Xtr, ytr)
                t1 = time.perf_counter()
                yhat = pipe.predict(Xte)

                kappas.append(cohen_kappa(yte, yhat))
                f1s.append(macro_f1(yte, yhat))
                accs.append(accuracy_score(yte, yhat))
                times.append(t1 - t0)

                if hasattr(globals().get('robust_scale_per_feature', None), '__call__') and hasattr(jarf, '_orig_scale_func'):
                    globals()['robust_scale_per_feature'] = jarf._orig_scale_func

            rows.append({
                "dataset": name, "variant": vname,
                "kappa_mean": np.mean(kappas), "kappa_se": np.std(kappas, ddof=1)/math.sqrt(len(kappas)),
                "macroF1_mean": np.mean(f1s), "macroF1_se": np.std(f1s, ddof=1)/math.sqrt(len(f1s)),
                "acc_mean": np.mean(accs), "acc_se": np.std(accs, ddof=1)/math.sqrt(len(accs)),
                "time_sec": np.mean(times),
            })

    df = pd.DataFrame(rows)
    deltas = []
    for name in datasets:
        base = df[(df.dataset == name) & (df.variant == "JARF_default")].iloc[0]
        for _, r in df[df.dataset == name].iterrows():
            deltas.append({
                "dataset": name, "variant": r["variant"],
                "Δκ": r["kappa_mean"] - base["kappa_mean"],
                "ΔMacroF1": r["macroF1_mean"] - base["macroF1_mean"],
                "ΔAcc": r["acc_mean"] - base["acc_mean"],
                "ΔTime": r["time_sec"] - base["time_sec"],
            })
    dfΔ = pd.DataFrame(deltas)
    table = dfΔ.groupby("variant")[["Δκ", "ΔMacroF1", "ΔAcc", "ΔTime"]].mean().reindex([
        "JARF_default","Identity","FD_forward","No_clipping","Fixed_eps",
        "Alpha_0.05","Alpha_0.2","m_0.1n","m_0.5n","Include_categoricals","No_gamma","No_trace_norm"
    ])
    table.to_csv(os.path.join(out_dir, "ablations_deltas.csv"))
    print(f"Saved ablations to: {out_dir}")

def main():
    parser = argparse.ArgumentParser(description="JARF experiments")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_real = sub.add_parser("real", help="Run 10 real datasets (5x2 CV), save tables and figures")
    p_real.add_argument("--out", default="runs/real", type=str)
    p_real.add_argument("--seed", default=42, type=int)

    p_sim = sub.add_parser("sim", help="Run rotated-hyperplane simulation")
    p_sim.add_argument("--out", default="runs/sim", type=str)
    p_sim.add_argument("--seed", default=42, type=int)

    p_ab = sub.add_parser("ablations", help="Run ablations on one or all datasets")
    p_ab.add_argument("--out", default="runs/ablations", type=str)
    p_ab.add_argument("--dataset", default="adult", type=str)
    p_ab.add_argument("--all-datasets", action="store_true")
    p_ab.add_argument("--seed", default=42, type=int)

    args = parser.parse_args()
    if args.cmd == "real":
        run_real_suite(args)
    elif args.cmd == "sim":
        run_simulation(args)
    elif args.cmd == "ablations":
        run_ablations(args)

if __name__ == "__main__":
    main()
