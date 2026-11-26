"""AI Judge Audit: partial reanalysis of the public MT-Bench human-judgment data
(Zheng et al., 2023, arXiv:2306.05685).

The agreement counting follows the dataset authors' public Colab notebook
(linked from the dataset card): pooled counts over vote pairs, split by turn,
human votes from judges named "expert*" only. The same logic exists in
FastChat's compute_agreement.py (Apache-2.0); this is an independent
implementation. Added here: question-level bootstrap intervals and a check for repeated judges."""
import itertools, json, os, random
from collections import defaultdict

HUMAN = "data/human.parquet"
GPT4 = "data/gpt4_pair.parquet"
A, B, TIE = "A", "B", "tie"


def canon(model_a, model_b, winner):
    """Models in sorted order, winner flipped if the stored order was swapped.
    Any 'tie...' value (including GPT-4 'tie (inconsistent)') becomes tie."""
    if not isinstance(winner, str):
        raise ValueError(f"winner must be a string, got {winner!r}")
    if winner.startswith("tie"):
        v = TIE
    elif winner in ("model_a", "model_b"):
        v = A if winner == "model_a" else B
    else:
        raise ValueError(f"unknown winner value {winner!r}")
    if model_a <= model_b:
        return (model_a, model_b), v
    return (model_b, model_a), {A: B, B: A, TIE: TIE}[v]


def is_expert(judge):
    return isinstance(judge, str) and judge.startswith("expert")


def load(rows_h, rows_g):
    """rows: (question_id, model_a, model_b, turn, winner, judge).
    Returns human[(q, models, turn)] = [(judge, verdict)] for expert judges,
    gpt[(q, models, turn)] = verdict."""
    human, gpt = defaultdict(list), {}
    for q, a, b, t, w, j in rows_h:
        if is_expert(j):
            m, v = canon(a, b, w)
            human[(q, m, t)].append((j, v))
    for q, a, b, t, w, j in rows_g:
        m, v = canon(a, b, w)
        if (q, m, t) in gpt:
            raise ValueError(f"more than one GPT-4 verdict for {(q, m, t)}")
        gpt[(q, m, t)] = v
    return human, gpt


def _count(pairs, setup):
    """pairs of (v1, v2) -> (agree, total). S2 drops pairs that contain a tie."""
    if setup == "S2":
        pairs = [p for p in pairs if TIE not in p]
    return sum(x == y for x, y in pairs), len(pairs)


def per_question(human, gpt, kind, setup, turns=(1, 2), same_judge_ok=False):
    """Agreement counts grouped by question id: {q: [agree, total]}."""
    out = defaultdict(lambda: [0, 0])
    for (q, m, t), votes in human.items():
        if t not in turns:
            continue
        if kind == "gpt_human":
            if (q, m, t) not in gpt:
                continue
            pairs = [(gpt[(q, m, t)], v) for _, v in votes]
        else:
            pairs = [(x[1], y[1]) for x, y in itertools.combinations(votes, 2)
                     if same_judge_ok or x[0] != y[0]]
        a, n = _count(pairs, setup)
        out[q][0] += a
        out[q][1] += n
    return out


def pooled(by_q):
    a = sum(v[0] for v in by_q.values()); n = sum(v[1] for v in by_q.values())
    return (a / n if n else None), n


def cluster_bootstrap(by_q, n=2000, seed=0):
    """Resample questions (the 80 prompts) with replacement; pooled ratio each time."""
    qs = list(by_q)
    if not qs or sum(v[1] for v in by_q.values()) == 0:
        return None, None
    rng = random.Random(seed)
    stats = []
    for _ in range(n):
        a = t = 0
        for _ in qs:
            v = by_q[qs[rng.randrange(len(qs))]]
            a += v[0]; t += v[1]
        if t:
            stats.append(a / t)
    stats.sort()
    return stats[int(0.025 * len(stats))], stats[int(0.975 * len(stats)) - 1]


def inconsistency(rows_g):
    tot, inc = defaultdict(int), defaultdict(int)
    for q, a, b, t, w, j in rows_g:
        for key in ("all", f"turn {t}"):
            tot[key] += 1
            inc[key] += w == "tie (inconsistent)"
    return {k: (inc[k], tot[k]) for k in tot}


def run():
    import pandas as pd
    for f in (HUMAN, GPT4):
        if not os.path.exists(f):
            raise FileNotFoundError(f"{f} missing. Run: python fetch_data.py")
    h = pd.read_parquet(HUMAN); g = pd.read_parquet(GPT4)
    cols = ["question_id", "model_a", "model_b", "turn", "winner", "judge"]
    rh = list(h[cols].itertuples(index=False, name=None))
    rg = list(g[cols].itertuples(index=False, name=None))
    human, gpt = load(rh, rg)
    res = {"rows": {"human_votes_all": len(rh),
                    "human_votes_expert": sum(len(v) for v in human.values()),
                    "human_votes_author": sum(not is_expert(r[5]) for r in rh),
                    "gpt4_verdicts": len(rg), "questions": len({k[0] for k in human}),
                    "comparisons_with_repeat_judge": sum(
                        len({j for j, _ in v}) != len(v) for v in human.values())}}
    for s in ("S1", "S2"):
        res[s] = {}
        for kind in ("gpt_human", "human_human"):
            for label, turns in (("pooled", (1, 2)), ("turn1", (1,)), ("turn2", (2,))):
                bq = per_question(human, gpt, kind, s, turns)
                est, n = pooled(bq)
                entry = {"estimate": est, "n_vote_pairs": n}
                if label == "pooled":
                    entry["ci_question_bootstrap"] = cluster_bootstrap(bq)
                    entry["estimate_if_same_judge_pairs_kept"] = pooled(
                        per_question(human, gpt, kind, s, turns, True))[0]
                res[s][f"{kind}_{label}"] = entry
    res["gpt4_inconsistent"] = inconsistency(rg)
    return res


if __name__ == "__main__":
    out = run()
    json.dump(out, open("results.json", "w"), indent=2, default=int)
    print(json.dumps(out, indent=2, default=int))
