import numpy as np
import matplotlib.pyplot as plt

# Hand-coded Bayesian logistic regression (no modeling packages).
# Takes the same X_train, y_train, X_test, y_test that regression() uses.

K = 20            # PCA components
TAU = 1.0         # prior std on coefficients
N_ITER = 10000    # Metropolis-Hastings iterations
BURN = 2000       # burn-in to discard
THIN = 10         # keep every 10th sample
COST_RATIO = 5    # missed pneumonia costs 5x a false alarm


def to_binary(y):
    y = np.asarray(y)
    if y.dtype.kind in "OUS":
        return np.array([1 if "PNEU" in str(v).upper() else 0 for v in y])
    return y.astype(int)


def pca(X_train, X_test, k):
    mu, sd = X_train.mean(0), X_train.std(0) + 1e-6
    Z_train, Z_test = (X_train - mu) / sd, (X_test - mu) / sd
    _, _, Vt = np.linalg.svd(Z_train, full_matrices=False)
    P_train, P_test = Z_train @ Vt[:k].T, Z_test @ Vt[:k].T
    scale = P_train.std(0)
    add1 = lambda A: np.column_stack([np.ones(len(A)), A / scale])
    return add1(P_train), add1(P_test)


def log_post(beta, X, y):
    z = X @ beta
    loglik = np.sum(y * z - np.logaddexp(0, z))
    prior = -0.5 * beta[0] ** 2 / 100 - 0.5 * np.sum(beta[1:] ** 2) / TAU ** 2
    return loglik + prior


def metropolis(X, y, seed=0):
    rng = np.random.default_rng(seed)
    beta, step = np.zeros(X.shape[1]), 0.05
    lp = log_post(beta, X, y)
    samples, accepts = [], 0
    for t in range(N_ITER):
        prop = beta + step * rng.standard_normal(len(beta))
        lp_prop = log_post(prop, X, y)
        if np.log(rng.random()) < lp_prop - lp:
            beta, lp = prop, lp_prop
            accepts += 1
        samples.append(beta.copy())
        if t < BURN and (t + 1) % 250 == 0:      # tune step size during burn-in
            rate = accepts / 250
            step *= 1.2 if rate > 0.35 else (0.8 if rate < 0.25 else 1.0)
            accepts = 0
    return np.array(samples), accepts / (N_ITER - BURN)


def confusion(y, p, thr):
    pred = (p >= thr).astype(int)
    return np.array([[np.sum((y == 0) & (pred == 0)), np.sum((y == 0) & (pred == 1))],
                     [np.sum((y == 1) & (pred == 0)), np.sum((y == 1) & (pred == 1))]])


def bayesian(X_train, y_train, X_test, y_test, out="data/Out/results"):
    y_train, y_test = to_binary(y_train), to_binary(y_test)
    P_train, P_test = pca(X_train, X_test, K)

    samples, accept = metropolis(P_train, y_train)
    keep = samples[BURN::THIN]

    probs = 1 / (1 + np.exp(-(P_test @ keep.T)))   # (n_test, n_samples)
    p_mean = probs.mean(1)
    lo, hi = np.percentile(probs, [2.5, 97.5], axis=1)

    thr = 1 / (1 + COST_RATIO)
    pred = (p_mean >= thr).astype(int)
    flag = (lo < thr) & (hi > thr)
    err = pred != y_test

    results = {
        "acceptance_rate": round(accept, 3),
        "accuracy_0.5": round(np.mean((p_mean >= 0.5) == y_test), 3),
        "accuracy_cost": round(np.mean(pred == y_test), 3),
        "brier": round(np.mean((p_mean - y_test) ** 2), 3),
        "n_flagged": int(flag.sum()),
        "error_flagged": round(err[flag].mean(), 3) if flag.any() else None,
        "error_unflagged": round(err[~flag].mean(), 3) if (~flag).any() else None,
        "confusion_0.5": confusion(y_test, p_mean, 0.5),
        "confusion_cost": confusion(y_test, p_mean, thr),
    }

    # trace plots
    fig, axes = plt.subplots(4, 1, figsize=(8, 7), sharex=True)
    for j, ax in enumerate(axes):
        ax.plot(samples[:, j], lw=0.5); ax.axvline(BURN, color="r", ls="--"); ax.set_ylabel(f"beta{j}")
    plt.tight_layout(); plt.savefig(f"{out}/bayes_trace_plots.png", dpi=150); plt.close()

    # reliability diagram
    bins = np.clip(np.digitize(p_mean, np.linspace(0, 1, 11)) - 1, 0, 9)
    xs = [p_mean[bins == b].mean() for b in range(10) if np.any(bins == b)]
    ys = [y_test[bins == b].mean() for b in range(10) if np.any(bins == b)]
    plt.figure(figsize=(5, 5)); plt.plot([0, 1], [0, 1], "k--"); plt.plot(xs, ys, "o-")
    plt.xlabel("predicted probability"); plt.ylabel("observed pneumonia rate")
    plt.title("Reliability diagram"); plt.tight_layout()
    plt.savefig(f"{out}/bayes_reliability.png", dpi=150); plt.close()

    return results
