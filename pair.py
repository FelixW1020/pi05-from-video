"""Two runs on the same starting positions.   pair.py BASE.jsonl OTHER.jsonl   (rollouts of robots.evaluate)"""
import json, os, random, sys
L = lambda p: {(x["task"], x["seed"]): x for x in map(json.loads, open(os.path.expanduser(p))) if "error" not in x}
a, b = map(L, sys.argv[1:3]); k = sorted(set(a) & set(b)); d = [b[q]["success"] - a[q]["success"] for q in k]; n = len(k); r = random.Random(0); s = sorted(sum(r.choices(d, k=n)) / n for _ in range(4000))
print(f"{n} pairs: {sum(a[q]['success'] for q in k)} -> {sum(b[q]['success'] for q in k)}   difference {100 * sum(d) / n:+.0f} points [{100 * s[100]:+.0f}, {100 * s[3899]:+.0f}]   won {d.count(1)}, lost {d.count(-1)}")
if k[0][0] == "aloha":
    for w, x in (("base", a), ("other", b)): print(f"  {w}: touched {sum(x[q]['score'] >= .25 for q in k)}, lifted {sum(x[q]['score'] >= .5 for q in k)}, second hand {sum(x[q]['score'] >= .75 for q in k)}, handed over {sum(x[q]['score'] >= 1 for q in k)}")
