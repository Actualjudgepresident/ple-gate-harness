"""Bookkeeping for dev runs: what is left to run, estimated spend, merged results.

A run <arm>__<model>__<n> may be spread over several folders (<name>.<time>) after interruptions.
A task counts once it was measured; the first measurement is kept, so a poor score is never re-rolled.
"""
import json, os, pathlib, re, sys

# US$ per million tokens (input, output, cached input): ai.google.dev/gemini-api/docs/pricing, 26 Dec 2026
PRICE = {"gemini-4-neon": (3, 15, .15), "gemini-helium": (1.5, 7.5, .075), "gemini-3.8-flash": (.75, 3.75, .075)}
# leaderboard mean over stock harnesses, dev set, US$ per task: used until a run has its own figure
GUESS = {"gemini-4-neon": 11.14, "gemini-helium": 3.01, "gpt-oss-120b": .15}
TEXT = pathlib.Path(os.environ["PLE_DEV_SET"]).read_text(encoding="utf8")
IDS = re.findall(r"^- id: (\S+)", TEXT, re.M); DEV = len(IDS)
# tasks that start a world of office applications: large images, up to 12 GB of memory
WORLD = [b.split()[0] for b in TEXT.split("\n- id: ")[1:] if ".apps_data/" in b]
SETS = {"smoke": ["lv-cable-sizing", "wind-diaphragm-shear"], "light": [i for i in IDS if i not in WORLD], "world": WORLD, "all": IDS}


def load(root, name):
    out = []
    for f in sorted(pathlib.Path(root).glob(f"{name}.*/results.json")):
        out.append(json.loads(f.read_text(encoding="utf8")))
    return out


def names(root):
    return sorted({p.name.rsplit(".", 1)[0] for p in pathlib.Path(root).glob("*__*__*.*")})


def cost(model, t):
    k, p = t.get("tokens") or {}, PRICE.get(model)
    if not p: return 0.0
    i, o, c = (k.get(x) or 0 for x in ("input", "output", "cache"))
    return ((i - c) * p[0] + o * p[1] + c * p[2]) / 1e6


def merge(root, name):
    runs = load(root, name); best, spend = {}, 0.0; model = name.split("__")[1]
    for r in runs:
        for t in r["tasks"]:
            spend += cost(model, t)
            if t["measured"] and t["id"] not in best: best[t["id"]] = t
    return runs, best, spend


def todo(root, name, want):
    best = merge(root, name)[1]; ids = IDS if want == "all" else want.split(","); left = [i for i in ids if i not in best]
    return "none" if not left else "all" if left == IDS else ",".join(left)


def main():
    cmd, root = sys.argv[1], sys.argv[2]
    if cmd == "todo": print(todo(root, sys.argv[3], sys.argv[4]))
    elif cmd == "select":  # a named set or a comma-separated list, as JSON
        ids = SETS.get(sys.argv[3]) or [i.strip() for i in sys.argv[3].split(",") if i.strip()]
        if unknown := [i for i in ids if i not in IDS]: sys.exit(f"unknown task: {', '.join(unknown)}")
        print(json.dumps(ids))
    elif cmd == "brief":  # one line without task content; exit 1 if nothing was measured
        f = pathlib.Path(root) / "results.json"
        if not f.exists(): sys.exit("no results.json: the evaluator stopped early; the reason is in the encrypted log")
        r = json.loads(f.read_text(encoding="utf8")); model = pathlib.Path(root).name.split("__")[1]
        for t in r["tasks"]: print(f"{t['id']}: {'score ' + format(t['score'], '.3f') if t['measured'] else 'not measured'} ({t['kind']}), ~${cost(model, t):.2f}")
        sys.exit(not all(t["measured"] for t in r["tasks"]))
    elif cmd == "chosen":  # the run folder whose measurement of each task counts
        seen = set()
        for f in sorted(pathlib.Path(root).glob(f"{sys.argv[3]}.*/results.json")):
            new = {t["id"] for t in json.loads(f.read_text(encoding="utf8"))["tasks"] if t["measured"]} - seen; seen |= new
            if new: print(f.parent.as_posix())
    elif cmd == "regrade":  # exit 0 when a judge failed in this run folder
        f = pathlib.Path(root) / "results.json"
        sys.exit(not (f.exists() and any(t["kind"] == "grader failed" for t in json.loads(f.read_text(encoding="utf8"))["tasks"])))
    elif cmd == "budget":
        limit, name, ids = float(sys.argv[3]), sys.argv[4], sys.argv[5]; model = name.split("__")[1]
        spent = sum(merge(root, n)[2] for n in names(root))
        done = [cost(model, t) for n in names(root) if n.split("__")[1] == model for t in merge(root, n)[1].values()]
        each = max(GUESS.get(model, 0), sum(done) / len(done) if done else 0); need = each * (DEV if ids == "all" else len(ids.split(",")))
        print(f"model spend so far ~${spent:.0f}, this run ~${need:.0f}, limit ${limit:.0f}")
        if spent + need > limit: sys.exit(f"Stopped before {name}. To go on: BUDGET_USD={spent + need + 20:.0f} bash run.sh ...")
    elif cmd == "status":
        total = 0
        for n in names(root):
            _, best, spend = merge(root, n); total += spend; s = [t["score"] for t in best.values()]
            print(f"{n:38} {len(best):2} tasks measured  mean {100 * sum(s) / max(len(s), 1):5.1f}  ~${spend:.2f}")
        print(f"estimated model spend ~${total:.2f} (without judge and gpt-oss)")
    elif cmd == "merge":
        out = pathlib.Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True)
        for n in names(root):
            runs, best, _ = merge(root, n)
            if n.startswith("smoke-") or not runs: continue
            left = [i for i in IDS if i not in best]
            r = {**runs[0], "tasks": list(best.values()), "unmeasured": left, "complete": not left}
            r["score"] = sum(t["score"] for t in best.values()) / DEV; (out / f"{n}.json").write_text(json.dumps(r, indent=1), encoding="utf8"); print(f"{n}: {len(best)} of {DEV} tasks")


main()
