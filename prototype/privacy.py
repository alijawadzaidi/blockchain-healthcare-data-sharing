"""Illustrative privacy-configuration hooks on SYNTHETIC rows. No utility or privacy
measurements are made here; this only shows where a configuration plugs in."""
import random

def encryption_only(rows):
    return [dict(r) for r in rows]

def k_anonymity_generalise(rows, k=2):
    """Generalise age to a 10-year band and ZIP to a 3-digit prefix; suppress rows
    whose generalised group has fewer than k members."""
    gen = []
    for r in rows:
        g = dict(r)
        lo = (r["age"] // 10) * 10
        g["age"] = f"{lo}-{lo+9}"
        g["zip"] = r["zip"][:3] + "**"
        gen.append(g)
    from collections import Counter
    c = Counter((g["age"], g["zip"]) for g in gen)
    return [g for g in gen if c[(g["age"], g["zip"])] >= k]

def laplace_noise_numeric(rows, field, epsilon, sensitivity=1.0, seed=None):
    """Add Laplace(sensitivity/epsilon) noise to one numeric field (illustrative)."""
    rnd = random.Random(seed)
    scale = sensitivity / epsilon
    out = []
    for r in rows:
        g = dict(r)
        u = rnd.random() - 0.5
        noise = -scale * (1 if u >= 0 else -1) * __import__("math").log(1 - 2 * abs(u))
        g[field] = round(r[field] + noise, 2)
        out.append(g)
    return out

CONFIGS = {"encryption_only": encryption_only, "k_anonymity": k_anonymity_generalise,
           "differential_privacy": laplace_noise_numeric}
