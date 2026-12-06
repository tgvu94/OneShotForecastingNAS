"""The knowledge search space of STKOpt [hong2025stkopt] (Table 1, p. 2241), its HYPERBAND schedule (Algorithm 1, p. 2240) and its
knowledge generator (Algorithm 2, p. 2243).  Pure numpy and statsmodels: no TensorFlow, so the driver logic has a test on a laptop.

Plan: Survey/experiments/stkopt-plan.md.  Readings that the paper leaves open (plan, Section 2.5):
  * the candidate graphs are the distance graph and the correlation graph (Appendix A.3.1); a configuration uses one or both
    (number of graphs 1..2) and each used graph has a type (binarized | weighted) and a sparsity coefficient eps;
  * eps is a share of node pairs: the eps share of the nearest pairs (distance) or of the most correlated pairs (correlation)
    keeps an edge; the weighted correlation graph has no eps (Appendix A.3.1 makes eps conditional on the binarized type);
  * the KDE is the one of BOHB [Falkner et al. 2018], which the paper cites for every part: bandwidth factor 3 and minimum
    bandwidth 1e-3 (the paper writes "b_w = 1e-3", which is the BOHB minimum bandwidth), q = 15 %, N_s = 64, rho = 1/3,
    N_min = d + 1;
  * HYPERBAND with B = 100, b = 30, eta = 3: s_max = 4, r_s = B * eta^-s * b epochs at the first rung of bracket s.
"""
import hashlib
import json
import math

import numpy as np

EPS_VALUES = (0.1, 0.2, 0.3, 0.4)
# name, kind, values.  kind: "int" (ordinal integer, KDE as continuous on [0, 1]), "ord" (ordered choice), "cat" (unordered)
PARAMS = (
    ("lc", "int", tuple(range(1, 13))),
    ("ld", "int", tuple(range(0, 8))),
    ("lw", "int", tuple(range(0, 5))),
    ("use_dist", "cat", (0, 1)),
    ("use_corr", "cat", (0, 1)),
    ("type_dist", "cat", ("binarized", "weighted")),
    ("eps_dist", "ord", EPS_VALUES),
    ("type_corr", "cat", ("binarized", "weighted")),
    ("eps_corr", "ord", EPS_VALUES),
)
NAMES = tuple(p[0] for p in PARAMS)
D = len(PARAMS)


def valid(cfg):
    return cfg["use_dist"] + cfg["use_corr"] >= 1


def canonical(cfg):
    """Inactive values fixed, so that two configurations that build the same input compare equal."""
    c = dict(cfg)
    if not c["use_dist"]:
        c["type_dist"], c["eps_dist"] = "binarized", EPS_VALUES[0]
    if not c["use_corr"]:
        c["type_corr"], c["eps_corr"] = "binarized", EPS_VALUES[0]
    if c["use_corr"] and c["type_corr"] == "weighted":
        c["eps_corr"] = EPS_VALUES[0]
    return c


def key(cfg):
    return json.dumps(canonical(cfg), sort_keys=True)


def rng_for(*parts):
    h = hashlib.sha1("/".join(str(p) for p in parts).encode()).hexdigest()
    return np.random.default_rng(int(h[:15], 16))


def random_config(rng):
    while True:
        cfg = {name: vals[rng.integers(len(vals))] for name, kind, vals in PARAMS}
        cfg = {k: (v.item() if hasattr(v, "item") else v) for k, v in cfg.items()}
        if valid(cfg):
            return canonical(cfg)


def encode(cfg):
    """Vector for the KDE: int and ord as the index scaled to [0, 1] (continuous), cat as the index (unordered)."""
    out = []
    for name, kind, vals in PARAMS:
        i = vals.index(cfg[name])
        out.append(i / (len(vals) - 1) if kind in ("int", "ord") else float(i))
    return np.array(out)


def decode(vec):
    cfg = {}
    for x, (name, kind, vals) in zip(vec, PARAMS):
        if kind in ("int", "ord"):
            i = int(round(float(np.clip(x, 0, 1)) * (len(vals) - 1)))
        else:
            i = int(round(x)) % len(vals)
        cfg[name] = vals[i]
    return cfg


VAR_TYPE = "".join("c" if kind in ("int", "ord") else "u" for _, kind, _ in PARAMS)


class KDEGenerator:
    """Algorithm 2 with the BOHB defaults (see the module docstring).  observations: list of (cfg, loss, budget)."""

    def __init__(self, rho=1 / 3, q=0.15, n_samples=64, bandwidth_factor=3.0, min_bandwidth=1e-3):
        self.rho, self.q, self.n_samples = rho, q, n_samples
        self.bw_factor, self.min_bw = bandwidth_factor, min_bandwidth
        self.n_min = D + 1

    def _fit(self, X):
        from statsmodels.nonparametric.kernel_density import KDEMultivariate
        kde = KDEMultivariate(data=X, var_type=VAR_TYPE, bw="normal_reference")
        kde.bw = np.clip(kde.bw, self.min_bw, None)
        return kde

    def model_budget(self, observations, weights=None):
        """The largest budget with at least N_min + 2 observations (BOHB), else None."""
        by_budget = {}
        for cfg, loss, budget in observations:
            by_budget.setdefault(budget, []).append((cfg, loss))
        ok = [b for b, obs in by_budget.items() if len(obs) >= self.n_min + 2]
        return (max(ok), by_budget[max(ok)]) if ok else (None, None)

    def sample(self, observations, rng, prior=None):
        """prior: optional list of (cfg, rank_in_[0,1]) pairs from other cities (the warm start of plan Section 4); they join the
        good and bad sets by rank when the city has too few observations of its own."""
        if rng.random() < self.rho:
            return random_config(rng), "random"
        budget, obs = self.model_budget(observations)
        pairs = []
        if obs is not None:
            losses = np.array([l for _, l in obs])
            ranks = losses.argsort().argsort() / max(len(losses) - 1, 1)
            pairs = [(c, r) for (c, _), r in zip(obs, ranks)]
        if prior and len(pairs) < self.n_min + 2:
            pairs = pairs + list(prior)
        if len(pairs) < self.n_min + 2:
            return random_config(rng), "random"
        pairs.sort(key=lambda p: p[1])
        n_good = max(self.n_min, int(round(self.q * len(pairs))))
        n_bad = max(self.n_min, len(pairs) - n_good)
        good = np.array([encode(c) for c, _ in pairs[:n_good]])
        bad = np.array([encode(c) for c, _ in pairs[-n_bad:]])
        kde_good, kde_bad = self._fit(good), self._fit(bad)
        best, best_score = None, -np.inf
        bw = kde_good.bw
        for _ in range(self.n_samples):
            datum = good[rng.integers(len(good))]
            vec = []
            for m, (x, (name, kind, vals)) in enumerate(zip(datum, PARAMS)):
                b = max(bw[m] * self.bw_factor, self.min_bw)
                if kind in ("int", "ord"):
                    vec.append(float(np.clip(rng.normal(x, b), 0, 1)))
                else:
                    vec.append(x if rng.random() < (1 - b) else float(rng.integers(len(vals))))
            cand = decode(vec)
            if not valid(cand):
                continue
            cand = canonical(cand)
            v = encode(cand)[None]
            score = max(kde_good.pdf(v), 1e-32) / max(kde_bad.pdf(v), 1e-32)
            if score > best_score:
                best, best_score = cand, score
        if best is None:
            return random_config(rng), "random"
        return best, "kde"


def schedule(B=100, b=30, eta=3, brackets=None):
    """Algorithm 1: a list of brackets; each bracket is (s, n_s, [(n_si, r_si), ...]).  r in epochs (int, at least 1)."""
    s_max = int(math.floor(math.log(B) / math.log(eta) + 1e-9))
    out = []
    for s in range(s_max, -1, -1):
        if brackets is not None and s not in brackets:
            continue
        n_s = int(math.ceil((s_max + 1) / (s + 1) * eta ** s))
        r_s = B * eta ** (-s) * b
        rungs = [(int(math.floor(n_s * eta ** (-i))), max(1, int(round(r_s * eta ** i)))) for i in range(s + 1)]
        out.append((s, n_s, rungs))
    return out


def total_epochs(sched):
    return sum(n * r for _, _, rungs in sched for n, r in rungs)


if __name__ == "__main__":
    sc = schedule()
    for s, n, rungs in sc:
        print(s, n, rungs)
    print("total epochs", total_epochs(sc), "evaluations", sum(n for _, _, rungs in sc for n, _ in rungs))
