"""PCMCI+ wrappers, link bookkeeping and the two graph distances."""
from __future__ import annotations

import warnings

import numpy as np

warnings.filterwarnings("ignore")


def pcmciplus(data, tau_max, pc_alpha=0.01, link_assumptions=None, n_boot=0, blocklength=12, seed=0,
              fdr_method="none"):
    """data (T, N), already standardised. Returns graph (N, N, tau_max+1) of strings, the
    partial correlation matrix, p values, and bootstrap link frequencies when n_boot > 0."""
    from tigramite import data_processing as pp
    from tigramite.independence_tests.parcorr import ParCorr
    from tigramite.pcmci import PCMCI

    df = pp.DataFrame(np.asarray(data, dtype="f8"))
    pc = PCMCI(dataframe=df, cond_ind_test=ParCorr(significance="analytic"), verbosity=0)
    args = dict(tau_min=0, tau_max=tau_max, pc_alpha=pc_alpha, link_assumptions=link_assumptions,
                fdr_method=fdr_method)
    res = pc.run_pcmciplus(**args)
    out = {"graph": res["graph"], "val": res["val_matrix"], "p": res["p_matrix"]}
    if n_boot:
        boot = pc.run_bootstrap_of("run_pcmciplus", args, boot_samples=n_boot,
                                   boot_blocklength=blocklength, seed=seed)
        s = boot["summary_results"]
        out["boot_graph"] = s["most_frequent_links"]
        out["boot_freq"] = s["link_frequency"]
        out["boot_val"] = s["val_matrix_mean"]
    return out


def amip_assumptions(n_sst, n, tau_max):
    """Link assumptions for a prescribed-ocean experiment: SST nodes (the first n_sst) may only
    have SST parents; a same-month SST and atmosphere link can only point from the ocean."""
    la = {}
    for j in range(n):
        la[j] = {}
        for i in range(n):
            for tau in range(0, tau_max + 1):
                if tau == 0 and i == j:
                    continue
                i_sst, j_sst = i < n_sst, j < n_sst
                if j_sst and not i_sst:
                    continue                                  # atmosphere never drives prescribed SST
                if tau > 0:
                    la[j][(i, -tau)] = "-?>"
                elif i_sst and not j_sst:
                    la[j][(i, 0)] = "-?>"
                else:
                    la[j][(i, 0)] = "o?o"
        if j < n_sst:
            pass
    # the mirrored entries for same-month ocean -> atmosphere links
    for j in range(n_sst, n):
        for i in range(n_sst):
            la[i][(j, 0)] = "<?-"
    return la


def link_sets(graph, val, n_sst=0, lag_exact=True):
    """Signed link sets by category.
    lagged_sst_atm, lagged_atm_atm: (i, j, tau, sign) with tau >= 1
    contemp_atm: (i, j, sign) with i < j, same month, both atmosphere
    contemp_sst_atm: (i, j, sign) same month, i ocean and j atmosphere
    sst_sst: everything among ocean nodes (identical data in every AMIP run, never scored)
    """
    n, _, T = graph.shape
    out = {k: set() for k in ("lagged_sst_atm", "lagged_atm_atm", "lagged_atm_sst", "contemp_atm", "contemp_sst_atm", "sst_sst")}
    for i in range(n):
        for j in range(n):
            for tau in range(T):
                g = graph[i, j, tau]
                if g == "":
                    continue
                s = 1 if val[i, j, tau] > 0 else -1
                i_sst, j_sst = i < n_sst, j < n_sst
                if i_sst and j_sst:
                    out["sst_sst"].add((i, j, tau, s))
                elif tau == 0:
                    if i_sst or j_sst:
                        a, b = (i, j) if i_sst else (j, i)
                        out["contemp_sst_atm"].add((a, b, s))
                    elif i < j:
                        out["contemp_atm"].add((i, j, s))
                elif g == "-->":
                    key = (i, j, tau, s) if lag_exact else (i, j, s)
                    if i_sst:
                        out["lagged_sst_atm"].add(key)
                    elif j_sst:
                        out["lagged_atm_sst"].add(key)
                    else:
                        out["lagged_atm_atm"].add(key)
    return out


SCORED = ("lagged_sst_atm", "lagged_atm_atm", "contemp_atm")


def f1_distance(a, b, cats=SCORED):
    """1 - F1 between two link-set dictionaries over the scored categories."""
    A = set().union(*[{(c,) + l for l in a[c]} for c in cats])
    B = set().union(*[{(c,) + l for l in b[c]} for c in cats])
    if not A and not B:
        return 0.0
    tp = len(A & B)
    return 1.0 - 2 * tp / (len(A) + len(B))


def lagged_matrix(x, tau_max):
    """Rows t = tau_max..T-1; returns dict tau -> x shifted by tau, aligned."""
    T = x.shape[0]
    return {tau: x[tau_max - tau: T - tau] for tau in range(tau_max + 1)}


def parent_sets(graph, n_sst=0):
    """Lagged parents (and same-month ocean parents) of every node, from a PCMCI+ graph."""
    n, _, T = graph.shape
    par = {j: [] for j in range(n)}
    for j in range(n):
        for i in range(n):
            for tau in range(T):
                g = graph[i, j, tau]
                if tau >= 1 and g == "-->":
                    par[j].append((i, tau))
                elif tau == 0 and g == "-->" and i < n_sst <= j:
                    par[j].append((i, 0))
    return par


def fit_coefficients(x, par, tau_max, targets=None, contemp_pairs=()):
    """Refit the linear model implied by fixed parent sets on a standardised series x (T, N).
    Returns (theta, residuals): theta is the vector of standardised coefficients, in the order
    of `par`, followed by residual correlations for the same-month pairs."""
    lag = lagged_matrix(x, tau_max)
    y_all = lag[0]
    theta = []
    resid = np.zeros_like(y_all)
    targets = list(par) if targets is None else targets
    for j in range(x.shape[1]):
        if par.get(j) and j in targets:
            X = np.column_stack([lag[tau][:, i] for i, tau in par[j]])
            X = np.column_stack([X, np.ones(len(X))])
            beta, *_ = np.linalg.lstsq(X, y_all[:, j], rcond=None)
            theta.extend(beta[:-1])
            resid[:, j] = y_all[:, j] - X @ beta
        else:
            resid[:, j] = y_all[:, j] - y_all[:, j].mean()
    for i, j in contemp_pairs:
        theta.append(np.corrcoef(resid[:, i], resid[:, j])[0, 1])
    return np.array(theta), resid
