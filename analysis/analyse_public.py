"""Re-derives every published-data number in the writeup.

Input: ple-bench.com leaderboard values read on 26 December 2026 (data/pairs.csv).
Output: data/public_numbers.json. Run: python analyse_public.py
"""
import html, json, pathlib, re
import numpy as np, pandas as pd
from scipy import stats

D = pathlib.Path(__file__).parent / "data"
H7 = ["claude-code", "opencode", "agy", "pi", "hermes", "codex", "openhands"]
SPONSORED = ["Claude Opus 5.5", "Gemini 4 Neon", "Gemini 4 Carbon", "Gemini 4 Hydrogen", "Gemini 4 Argon", "Gemini Helium",
             "Gemini 3.8 Flash", "Gemini 3.1 Pro", "Gemma 4 26B", "gpt-oss 120B", "GLM 5.2", "Llama 4 Maverick"]
num = lambda x: float(re.sub(r"[^0-9.]", "", x)) if re.search(r"\d", x) else None

def parse(name, path):
    t, out, dom = path.read_text(encoding="utf8"), [], None
    for part in re.split(r"(<tbody[^>]*>)", t):
        if part.startswith("<tbody"):
            dom = re.search(r'data-domain="([^"]*)"', part).group(1) or "overall"; continue
        for m in re.finditer(r'<td class="num[^>]*data-harness="([^"]+)" data-model="([^"]+)" data-score="([^"]+)"[^>]*>(.*?)</td>', part, re.S):
            h, mo, s, b = m.groups()
            sd = re.search(r'title="[^0-9"]*([0-9.]+) across runs', b)
            c = re.search(r'v-cost">(.*?\$[0-9.,]+)', b, re.S); tm = re.search(r'v-time">([^<]*)', b)
            out.append(dict(set=name, domain=dom, model=html.unescape(mo), harness=h, score=float(s), sd=float(sd.group(1)) if sd else None,
                            cost=num(c.group(1).split("$")[-1]) if c else None, cost_estimated="Estimated" in b,
                            minutes=num(html.unescape(tm.group(1))) if tm else None))
    return out

pages = {s: D / f"leaderboard_{s}_2026-12-26.html" for s in ("test", "dev")}
if all(f.exists() for f in pages.values()):
    d = pd.DataFrame(parse("test", pages["test"]) + parse("dev", pages["dev"])); d.to_csv(D / "pairs.csv", index=False)
else:  # the saved pages are not redistributed; pairs.csv holds the parsed values
    d = pd.read_csv(D / "pairs.csv")
p = d[d.domain == "overall"].pivot_table(index=["model", "harness"], columns="set", values=["score", "sd", "cost", "minutes"])
p.columns = [f"{a}_{b}" for a, b in p.columns]; p = p.reset_index()
q = p[p.harness.isin(H7) & (p.groupby("model").harness.transform("count") >= 7)].copy()
N = {"pairs_total": len(p), "models_on_7": int(q.model.nunique()), "cost_missing": int(q.cost_dev.isna().sum())}

def transfer(k):
    k = k.copy()
    for s in ("dev", "test"): k["c_" + s] = k["score_" + s] - k.groupby("model")["score_" + s].transform("mean")
    b = k.loc[k.groupby("model").score_dev.idxmax()].set_index("model"); rng = np.random.default_rng(1)
    i = rng.integers(0, len(b), (5000, len(b)))  # resample models
    boot = b.c_test.values[i].sum(1) / b.c_dev.values[i].sum(1)
    return dict(models=len(b), r=np.corrcoef(k.c_dev, k.c_test)[0, 1], dev_gain=100 * b.c_dev.mean(), test_gain=100 * b.c_test.mean(),
                kept=b.c_test.mean() / b.c_dev.mean(), kept_lo=np.percentile(boot, 2.5), kept_hi=np.percentile(boot, 97.5),
                sd_dev_run=100 * np.sqrt((k.sd_dev ** 2).mean()), spread_dev_median=100 * k.groupby("model").score_dev.agg(np.ptp).median(),
                dev_minus_test=100 * (k.score_dev - k.score_test).mean())
ms = q.groupby("model").score_test.mean(); strong = q[q.model.map(ms) >= .2]
N["transfer_strong"] = transfer(strong); N["transfer_top"] = transfer(q[q.model.map(ms) >= .4]); N["transfer_all"] = transfer(q)
sd = N["transfer_strong"]["sd_dev_run"]
N["mde_1run"] = 1.96 * sd * 2 ** .5; N["mde_3run"] = 1.96 * sd * (2 / 3) ** .5

def within(k, s):
    z = k.dropna(subset=["cost_" + s]).copy(); z["lc"] = np.log2(z["cost_" + s])
    z["x"] = z.lc - z.groupby("model").lc.transform("mean"); z["y"] = 100 * (z["score_" + s] - z.groupby("model")["score_" + s].transform("mean"))
    slope = lambda g: (g.x * g.y).sum() / (g.x ** 2).sum()
    ks = list(z.model.unique())  # cluster bootstrap over models, from per-model sums
    xy = (z.x * z.y).groupby(z.model).sum()[ks].values; xx = (z.x ** 2).groupby(z.model).sum()[ks].values
    i = np.random.default_rng(2).integers(0, len(ks), (5000, len(ks))); bs = xy[i].sum(1) / xx[i].sum(1)
    noc = z[z.harness != "codex"].copy()
    noc["x"] = noc.lc - noc.groupby("model").lc.transform("mean"); noc["y"] = 100 * (noc["score_" + s] - noc.groupby("model")["score_" + s].transform("mean"))
    return dict(n=len(z), models=len(ks), pts_per_doubling=slope(z), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), without_codex=slope(noc))
N["cost_dev"] = within(strong, "dev"); N["cost_test"] = within(strong, "test")

for s in ("dev", "test"):
    best, F = -1, []
    for _, r in p[p.model.isin(SPONSORED)].sort_values("cost_" + s).iterrows():
        if r["score_" + s] > best: best = r["score_" + s]; F.append([r.model, r.harness, r["cost_" + s], best])
    N["frontier_" + s] = F

# Eq. 1 decomposition, s = 0.4p + 0.6*G*O'. Inputs from Han et al. (2026), Table 3 and Sec. 5.3: Opus 5.5 in Claude Code, co-authored tasks.
P, G, S = .91, .413, .480
GO = (S - .4 * P) / .6; O = GO / G
N["eq1"] = dict(p=P, G=G, score=S, implied_O=O, lost_total=100 * (1 - S), lost_soft=100 * .4 * (1 - P), lost_gate=100 * .6 * (1 - G) * O,
                lost_optimality=100 * .6 * G * (1 - O), lost_both=100 * .6 * (1 - G) * (1 - O),
                per_constraint_25=G ** (1 / 25), need_for_90pct_25=.9 ** (1 / 25))
dm = d[(d.model.isin(ms.index[ms >= .2])) & d.harness.isin(H7)].groupby(["set", "domain"]).score.mean().unstack(0) * 100
N["domain_mean_strong"] = {k: dict(v) for k, v in dm.round(1).T.items()}
N["sponsored_mean"] = {m: dict(dev=100 * g.score_dev.mean(), test=100 * g.score_test.mean(), cost_dev=g.cost_dev.mean()) for m, g in p[p.model.isin(SPONSORED) & p.harness.isin(H7)].groupby("model")}
(D / "public_numbers.json").write_text(json.dumps(N, indent=1, default=float)); print(json.dumps(N, indent=1, default=lambda x: round(float(x), 4)))
