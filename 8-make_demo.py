"""Builds demo.html: a single-file interactive explorer over the same data and counting rules
as judge_audit.py. All data is embedded; the page makes no network requests."""
import json, pandas as pd
from judge_audit import load, canon, is_expert, HUMAN, GPT4

CATS = ["Writing", "Roleplay", "Reasoning", "Math", "Coding", "Extraction", "STEM", "Humanities"]
SHORT = {"alpaca-13b": "Alpaca-13B", "claude-v1": "Claude-v1", "gpt-3.5-turbo": "GPT-3.5",
         "gpt-4": "GPT-4", "llama-13b": "LLaMA-13B", "vicuna-13b-v1.2": "Vicuna-13B"}
TRUNC = None


def category(q):  # MT-Bench: 8 categories x 10 questions, ids 81-160 in this order (checked against the question text)
    return (q - 81) // 10


def clip(s):
    return str(s).strip()  # full text, nothing cut


def build():
    h = pd.read_parquet(HUMAN); g = pd.read_parquet(GPT4)
    cols = ["question_id", "model_a", "model_b", "turn", "winner", "judge"]
    human, gpt = load(list(h[cols].itertuples(index=False, name=None)),
                      list(g[cols].itertuples(index=False, name=None)))
    # answers + prompts per canonical comparison, from the GPT-4 rows
    text = {}
    for r in g.itertuples(index=False):
        m, _ = canon(r.model_a, r.model_b, "model_a")
        t = int(r.turn)
        for model, conv in ((r.model_a, r.conversation_a), (r.model_b, r.conversation_b)):
            idx = 1 if t == 1 else 3
            text[(r.question_id, model, t)] = clip(conv[idx]["content"])
        text[(r.question_id, "prompt", t)] = clip(r.conversation_a[0 if t == 1 else 2]["content"])
        text[(r.question_id, "prompt1", t)] = clip(r.conversation_a[0]["content"])
        for model, conv in ((r.model_a, r.conversation_a), (r.model_b, r.conversation_b)):
            text[(r.question_id, model, "t1")] = clip(conv[1]["content"])
    models = sorted(SHORT)
    pairs = sorted({k[1] for k in human})
    pidx = {p: i for i, p in enumerate(pairs)}
    judges = {}
    recs, cases = [], []
    for (q, m, t), votes in sorted(human.items()):
        gv = gpt.get((q, m, t))
        gcode = None if gv is None else {"A": 0, "B": 1, "tie": 2}[gv]
        vs = [{"A": 0, "B": 1, "tie": 2}[v] for _, v in votes]
        js = [judges.setdefault(j, len(judges)) for j, _ in votes]
        recs.append([q, pidx[m], t, gcode, vs, js])
        if gv in ("A", "B") and vs:
            cnt = [vs.count(0), vs.count(1), vs.count(2)]
            top = max(range(3), key=lambda i: cnt[i])
            if cnt[top] > len(vs) / 2 and top != gcode:
                cases.append({"q": q, "p": pidx[m], "t": t, "g": gcode, "h": cnt,
                              "prompt": text[(q, "prompt", t)], "prompt1": text[(q, "prompt1", t)] if t == 2 else "",
                              "a1": text[(q, m[0], "t1")] if t == 2 else "", "b1": text[(q, m[1], "t1")] if t == 2 else "",
                              "a": text[(q, m[0], t)], "b": text[(q, m[1], t)]})
    return {"cats": CATS, "pairs": [[SHORT[a], SHORT[b]] for a, b in pairs],
            "recs": recs, "cases": cases}


TEMPLATE = open("demo_template.html", encoding="utf-8").read()

if __name__ == "__main__":
    data = json.dumps(build(), separators=(",", ":")).replace("<", "\\u003c").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    open("demo.html", "w", encoding="utf-8").write(TEMPLATE.replace("/*DATA*/null", data))
    print("demo.html", len(data) // 1024, "KB data")
