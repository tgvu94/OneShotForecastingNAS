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
        good, bad = self._split(pairs)
        kde_good, kde_bad = self._fit(good), self._fit(bad)
        best, best_score = None, -np.inf
        for _ in range(self.n_samples):
            cand = self._draw(good, kde_good.bw, rng)
            if cand is None:
                continue
            v = encode(cand)[None]
            score = max(kde_good.pdf(v), 1e-32) / max(kde_bad.pdf(v), 1e-32)
            if score > best_score:
                best, best_score = cand, score
        if best is None:
            return random_config(rng), "random"
        return best, "kde"

    def _split(self, pairs):
        pairs = sorted(pairs, key=lambda p: p[1])
        n_good = max(self.n_min, int(round(self.q * len(pairs))))
        n_bad = max(self.n_min, len(pairs) - n_good)
        return np.array([encode(c) for c, _ in pairs[:n_good]]), np.array([encode(c) for c, _ in pairs[-n_bad:]])

    def _draw(self, good, bw, rng):
        """One sample of the widened good KDE l'(x); None if the configuration is not valid.  The order of the draws from rng is
        part of the replay check of pilot.stkopt_search."""
        datum = good[rng.integers(len(good))]
        vec = []
        for m, (x, (name, kind, vals)) in enumerate(zip(datum, PARAMS)):
            b = max(bw[m] * self.bw_factor, self.min_bw)
            if kind in ("int", "ord"):
                vec.append(float(np.clip(rng.normal(x, b), 0, 1)))
            else:
                vec.append(x if rng.random() < (1 - b) else float(rng.integers(len(vals))))
        cand = decode(vec)
        return canonical(cand) if valid(cand) else None


class MetaTPEGenerator(KDEGenerator):
    """Control A of plan Section 8: the task kernel of meta-learning TPE [watanabe2023metatpe] (Eqs. 6 to 11, Algorithm 1) inside the
    BOHB sampler above, with the similarity of its release (hpo-task-similarity 0.1.1).  One source task, set once by set_source;
    before the city has a model of its own, the draws read the source alone, as arm W does."""

    def __init__(self, eta=2.5, n_mc=1000, sim_min_bw=0.1, n_importance=256, **kw):
        super().__init__(**kw)
        self.eta, self.n_mc, self.sim_min_bw, self.n_importance = eta, n_mc, sim_min_bw, n_importance
        self.source = None
        self.last_similarity = None

    def set_source(self, pairs, rng):
        good, bad = self._split(pairs)
        kg = self._fit(good)
        self.source = dict(good=good, bad=bad, kde_good=kg, kde_bad=self._fit(bad), importance=self._importance(good, kg.bw, rng))

    @staticmethod
    def _domain(d):
        name, kind, vals = PARAMS[d]
        return 1.0 if kind in ("int", "ord") else float(len(vals))

    def _kernel(self, d, x, xi, bw):
        """Values of the kernel of dimension d at points x for centres xi: a Gaussian cut to [0, 1] for int and ord, the
        Aitchison-Aitken kernel over all values for cat (a mass, so its domain size is the count of values)."""
        from scipy.special import ndtr
        name, kind, vals = PARAMS[d]
        x, xi = np.asarray(x)[:, None], np.asarray(xi)[None, :]
        if kind in ("int", "ord"):
            b = max(float(bw[d]), self.sim_min_bw)
            mass = ndtr((1 - xi) / b) - ndtr(-xi / b)
            return np.exp(-0.5 * ((x - xi) / b) ** 2) / (b * math.sqrt(2 * math.pi) * mass)
        c = len(vals)
        lam = float(np.clip(bw[d], 0.0, (c - 1) / c))
        return np.where(np.isclose(x, xi), 1 - lam, lam / (c - 1))

    def _uniform(self, d, n, rng):
        name, kind, vals = PARAMS[d]
        return rng.random(n) if kind in ("int", "ord") else rng.integers(len(vals), size=n).astype(float)

    def _importance(self, good, bw, rng):
        """PED-ANOVA importance of each dimension (Eq. 11): the squared distance of the marginal good PDF from the uniform PDF."""
        imp = np.zeros(D)
        for d in range(D):
            L = self._domain(d)
            pdf = self._kernel(d, self._uniform(d, self.n_importance, rng), good[:, d], bw).mean(1)
            imp[d] = np.mean((pdf - 1 / L) ** 2) * L ** 2
        return imp

    def similarity(self, good, bw, rng):
        """(1 - d_TV) / (1 + d_TV) between the good KDEs of the city and of the source (Eqs. 7 and 8), on the
        floor(log_eta |good|) dimensions of the highest mean importance (Algorithm 1); 1 when that count is 0."""
        n_dims = min(int(np.log(len(good)) / np.log(self.eta)), D)
        if n_dims == 0:
            return 1.0
        imp = 0.5 * self._importance(good, bw, rng) + 0.5 * self.source["importance"]
        dims = np.argsort(-imp, kind="stable")[:n_dims]
        U = [self._uniform(d, self.n_mc, rng) for d in dims]
        sg, sbw = self.source["good"], self.source["kde_good"].bw
        p = np.ones((self.n_mc, len(good))); q = np.ones((self.n_mc, len(sg)))
        volume = 1.0
        for d, u in zip(dims, U):
            p *= self._kernel(d, u, good[:, d], bw)
            q *= self._kernel(d, u, sg[:, d], sbw)
            volume *= self._domain(d)
        tv = 0.5 * np.mean(np.abs(p.mean(1) - q.mean(1))) * volume
        return float(np.clip((1 - tv) / (1 + tv), 0.0, 1.0))

    def sample(self, observations, rng, prior=None):
        if self.source is None:
            raise ValueError("MetaTPEGenerator needs set_source before sample")
        if rng.random() < self.rho:
            return random_config(rng), "random"
        s = self.source
        tasks = [(s["good"], s["bad"], s["kde_good"], s["kde_bad"])]
        weights = [1.0]
        budget, obs = self.model_budget(observations)
        self.last_similarity = None
        if obs is not None:
            losses = np.array([l for _, l in obs])
            ranks = losses.argsort().argsort() / max(len(losses) - 1, 1)
            good, bad = self._split([(c, r) for (c, _), r in zip(obs, ranks)])
            kg, kb = self._fit(good), self._fit(bad)
            sim = self.similarity(good, kg.bw, rng)
            self.last_similarity = sim
            tasks = [(good, bad, kg, kb)] + tasks
            weights = [1 - sim / 2, sim / 2]          # Eq. 9 with T = 2 tasks
        cands = []
        for good, _, kg, _ in tasks:
            for _ in range(self.n_samples):
                cand = self._draw(good, kg.bw, rng)
                if cand is not None:
                    cands.append(cand)
        if not cands:
            return random_config(rng), "random"
        best, best_score = None, -np.inf
        for cand in cands:
            v = encode(cand)[None]
            num = sum(w * len(g) * kg.pdf(v) for w, (g, _, kg, _) in zip(weights, tasks))
            den = sum(w * len(b) * kb.pdf(v) for w, (_, b, _, kb) in zip(weights, tasks))
            score = max(float(num), 1e-32) / max(float(den), 1e-32)
            if score > best_score:
                best, best_score = cand, score
        return best, "meta"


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
