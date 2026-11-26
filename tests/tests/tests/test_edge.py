import json, os, random, re, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import judge_audit as ja
from judge_audit import A, B, TIE

ROOT = os.path.join(os.path.dirname(__file__), "..")
HAVE_DATA = os.path.exists(os.path.join(ROOT, ja.HUMAN))


def synth_rows(seed, n_q=12):
    """Random synthetic human + gpt4 rows with a few experts per comparison."""
    rng = random.Random(seed)
    models = ["m1", "m2", "m3"]
    rh, rg = [], []
    for q in range(n_q):
        for t in (1, 2):
            a, b = rng.sample(models, 2)
            for j in range(rng.randint(1, 4)):
                rh.append((q, a, b, t, rng.choice(["model_a", "model_b", "tie"]), f"expert_{q}_{j}"))
            rg.append((q, a, b, t, rng.choice(["model_a", "model_b", "tie", "tie (inconsistent)"]), "gpt4_pair"))
    return rh, rg


def summarize(rh, rg):
    human, gpt = ja.load(rh, rg)
    return {(k, s): ja.per_question(human, gpt, k, s) for k in ("gpt_human", "human_human") for s in ("S1", "S2")}


class BadInput(unittest.TestCase):
    def test_unknown_winner_rejected(self):
        with self.assertRaises(ValueError):
            ja.canon("a", "b", "model_c")

    def test_non_string_winner_rejected(self):
        for bad in (None, float("nan"), 3):
            with self.assertRaises(ValueError):
                ja.canon("a", "b", bad)

    def test_duplicate_gpt_verdict_rejected(self):
        g = [(1, "a", "b", 1, "model_a", "g"), (1, "b", "a", 1, "model_a", "g")]
        with self.assertRaises(ValueError):
            ja.load([], g)

    def test_non_string_judge_is_not_expert(self):
        self.assertFalse(ja.is_expert(None))
        self.assertFalse(ja.is_expert(float("nan")))

    def test_judge_name_matching_is_case_sensitive_prefix(self):
        self.assertTrue(ja.is_expert("expert_17"))
        self.assertFalse(ja.is_expert("author_2"))
        self.assertFalse(ja.is_expert("an_expert"))
        self.assertFalse(ja.is_expert("Expert_1"))


class Empty(unittest.TestCase):
    def test_empty_everything(self):
        human, gpt = ja.load([], [])
        bq = ja.per_question(human, gpt, "human_human", "S1")
        self.assertEqual(ja.pooled(bq), (None, 0))
        self.assertEqual(ja.cluster_bootstrap(bq), (None, None))

    def test_all_ties_under_s2_gives_none(self):
        rh = [(1, "a", "b", 1, "tie", "expert_1"), (1, "a", "b", 1, "tie", "expert_2")]
        human, gpt = ja.load(rh, [])
        bq = ja.per_question(human, gpt, "human_human", "S2")
        self.assertEqual(ja.pooled(bq)[0], None)
        self.assertEqual(ja.cluster_bootstrap(bq), (None, None))

    def test_only_author_votes_leaves_nothing(self):
        human, _ = ja.load([(1, "a", "b", 1, "model_a", "author_1")], [])
        self.assertEqual(human, {})

    def test_missing_data_file_message(self):
        old = ja.HUMAN
        ja.HUMAN = "data/does_not_exist.parquet"
        try:
            with self.assertRaises(FileNotFoundError) as cm:
                ja.run()
            self.assertIn("fetch_data.py", str(cm.exception))
        finally:
            ja.HUMAN = old


class Extremes(unittest.TestCase):
    def test_perfect_agreement_is_one(self):
        rh = [(q, "a", "b", 1, "model_a", f"expert_{q}_{j}") for q in range(5) for j in range(3)]
        rg = [(q, "a", "b", 1, "model_a", "g") for q in range(5)]
        human, gpt = ja.load(rh, rg)
        for kind in ("gpt_human", "human_human"):
            for s in ("S1", "S2"):
                self.assertEqual(ja.pooled(ja.per_question(human, gpt, kind, s))[0], 1.0)

    def test_total_disagreement_is_zero(self):
        rh = [(q, "a", "b", 1, "model_a", f"expert_{q}") for q in range(5)]
        rg = [(q, "a", "b", 1, "model_b", "g") for q in range(5)]
        human, gpt = ja.load(rh, rg)
        self.assertEqual(ja.pooled(ja.per_question(human, gpt, "gpt_human", "S2"))[0], 0.0)

    def test_tie_vs_win_counts_as_disagreement_in_s1(self):
        rh = [(1, "a", "b", 1, "tie", "expert_1")]
        rg = [(1, "a", "b", 1, "model_a", "g")]
        human, gpt = ja.load(rh, rg)
        self.assertEqual(dict(ja.per_question(human, gpt, "gpt_human", "S1")), {1: [0, 1]})

    def test_inconsistent_vs_human_tie_counts_as_agreement_in_s1(self):
        rh = [(1, "a", "b", 1, "tie", "expert_1")]
        rg = [(1, "a", "b", 1, "tie (inconsistent)", "g")]
        human, gpt = ja.load(rh, rg)
        self.assertEqual(dict(ja.per_question(human, gpt, "gpt_human", "S1")), {1: [1, 1]})


class Metamorphic(unittest.TestCase):
    """Relabelling or reordering the input must not change any count."""

    def test_row_order_invariance(self):
        for seed in range(20):
            rh, rg = synth_rows(seed)
            base = summarize(rh, rg)
            rng = random.Random(seed + 100)
            rh2, rg2 = rh[:], rg[:]
            rng.shuffle(rh2); rng.shuffle(rg2)
            self.assertEqual(summarize(rh2, rg2), base)

    def test_model_order_flip_invariance(self):
        flip = {"model_a": "model_b", "model_b": "model_a", "tie": "tie", "tie (inconsistent)": "tie (inconsistent)"}
        for seed in range(20):
            rh, rg = synth_rows(seed)
            base = summarize(rh, rg)
            rng = random.Random(seed)
            def maybe(rows):
                out = []
                for q, a, b, t, w, j in rows:
                    out.append((q, b, a, t, flip[w], j) if rng.random() < 0.5 else (q, a, b, t, w, j))
                return out
            self.assertEqual(summarize(maybe(rh), maybe(rg)), base)

    def test_judge_renaming_invariance(self):
        rh, rg = synth_rows(3)
        base = summarize(rh, rg)
        rh2 = [(q, a, b, t, w, "expert_x" + str(hash(j) % 7 + i * 0)) for i, (q, a, b, t, w, j) in enumerate(rh)]
        # renaming can merge judges; only the all-distinct renaming must match
        rh3 = [(q, a, b, t, w, f"expert_renamed_{i}") for i, (q, a, b, t, w, j) in enumerate(rh)]
        self.assertEqual(summarize(rh3, rg), base)

    def test_question_relabel_invariance(self):
        rh, rg = synth_rows(5)
        base = summarize(rh, rg)
        m = lambda q: q * 7 + 1000
        rh2 = [(m(q), a, b, t, w, j) for q, a, b, t, w, j in rh]
        rg2 = [(m(q), a, b, t, w, j) for q, a, b, t, w, j in rg]
        a2, b2 = summarize(rh2, rg2), base
        self.assertEqual({k: sorted(v.values()) for k, v in a2.items()}, {k: sorted(v.values()) for k, v in b2.items()})

    def test_counts_never_exceed_totals(self):
        for seed in range(20):
            for bq in summarize(*synth_rows(seed)).values():
                for a, n in bq.values():
                    self.assertTrue(0 <= a <= n)


class Bootstrap(unittest.TestCase):
    def test_interval_orders_and_contains_estimate_on_synthetic(self):
        for seed in range(10):
            human, gpt = ja.load(*synth_rows(seed, 40))
            bq = ja.per_question(human, gpt, "gpt_human", "S1")
            est = ja.pooled(bq)[0]
            lo, hi = ja.cluster_bootstrap(bq, 500, 0)
            self.assertLessEqual(lo, hi)
            self.assertTrue(lo - 0.05 <= est <= hi + 0.05)

    def test_different_seeds_give_similar_intervals(self):
        human, gpt = ja.load(*synth_rows(1, 60))
        bq = ja.per_question(human, gpt, "gpt_human", "S1")
        a, b = ja.cluster_bootstrap(bq, 2000, 1), ja.cluster_bootstrap(bq, 2000, 2)
        self.assertLess(abs(a[0] - b[0]) + abs(a[1] - b[1]), 0.05)

    def test_coverage_on_simulated_truth(self):
        """Simulate questions with a known agreement rate p; 95% intervals should cover p most of the time."""
        rng = random.Random(7)
        p, hit, trials = 0.7, 0, 60
        for _ in range(trials):
            bq = {}
            for q in range(80):
                n = rng.randint(3, 8)
                bq[q] = [sum(rng.random() < p for _ in range(n)), n]
            lo, hi = ja.cluster_bootstrap(bq, 400, rng.randrange(10**6))
            hit += lo <= p <= hi
        self.assertGreaterEqual(hit / trials, 0.85)


@unittest.skipUnless(HAVE_DATA, "data not downloaded")
class RealData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.chdir(ROOT)
        cls.a = ja.run()
        cls.b = ja.run()

    def test_run_is_deterministic(self):
        self.assertEqual(json.dumps(self.a, sort_keys=True, default=int), json.dumps(self.b, sort_keys=True, default=int))

    def test_saved_results_match_fresh_run(self):
        saved = json.load(open("results.json"))
        fresh = json.loads(json.dumps(self.a, default=int))
        self.assertEqual(saved, fresh)

    def test_estimates_are_probabilities_and_inside_intervals(self):
        for s in ("S1", "S2"):
            for k in ("gpt_human_pooled", "human_human_pooled"):
                e = self.a[s][k]
                self.assertTrue(0 <= e["estimate"] <= 1)
                lo, hi = e["ci_question_bootstrap"]
                self.assertTrue(lo <= e["estimate"] <= hi)

    def test_pooled_is_sum_of_turns(self):
        for s in ("S1", "S2"):
            for k in ("gpt_human", "human_human"):
                self.assertEqual(self.a[s][k + "_pooled"]["n_vote_pairs"],
                                 self.a[s][k + "_turn1"]["n_vote_pairs"] + self.a[s][k + "_turn2"]["n_vote_pairs"])

    def test_s2_never_has_more_pairs_than_s1(self):
        for k in ("gpt_human_pooled", "human_human_pooled"):
            self.assertLessEqual(self.a["S2"][k]["n_vote_pairs"], self.a["S1"][k]["n_vote_pairs"])

    def test_every_comparison_balanced_across_questions(self):
        self.assertEqual(self.a["rows"]["questions"], 80)

    def test_data_files_match_pinned_checksums(self):
        import hashlib, re as _re
        src = open(os.path.join(ROOT, "fetch_data.py")).read()
        for name, digest in _re.findall(r'"(\w+\.parquet)": "([0-9a-f]{64})"', src):
            self.assertEqual(hashlib.sha256(open(os.path.join(ROOT, "data", name), "rb").read()).hexdigest(), digest)


@unittest.skipUnless(os.path.exists(os.path.join(ROOT, "report.html")), "report not built")
class Report(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.html = open(os.path.join(ROOT, "report.html")).read()
        cls.res = json.load(open(os.path.join(ROOT, "results.json")))

    def test_numbers_on_page_match_results(self):
        for s in ("S1", "S2"):
            for k in ("gpt_human_pooled", "human_human_pooled"):
                self.assertIn(f"{self.res[s][k]['estimate']*100:.1f}%", self.html)
                self.assertIn(f"{self.res[s][k]['n_vote_pairs']:,}", self.html)

    def test_no_overclaiming_phrases(self):
        low = self.html.lower()
        for bad in ("better than", "indistinguishable", "at least as often", "proves", "outperform", "replicat"):
            if bad == "replicat":
                self.assertNotIn("exact replication of", low)
            else:
                self.assertNotIn(bad, low)
        self.assertIn("partial reanalysis", low)

    def test_no_external_requests(self):
        self.assertNotRegex(self.html, r'(src|href)\s*=\s*"https?://')
        self.assertNotIn("<script", self.html)
        self.assertNotIn("@import", self.html)

    def test_no_personal_or_internal_strings(self):
        for bad in ("gmail", "+91", "vault", "/downloads", "instinct"):
            self.assertNotIn(bad, self.html.lower())
        self.assertNotRegex(self.html, r"[\w.]+@[\w.]+\.\w+")

    def test_html_is_well_formed_enough(self):
        from html.parser import HTMLParser
        stack, void = [], {"meta", "br", "link"}
        class P(HTMLParser):
            def handle_starttag(s, t, a):
                if t not in void: stack.append(t)
            def handle_endtag(s, t):
                assert stack and stack.pop() == t, f"mismatched </{t}>"
        P().feed(self.html)
        self.assertEqual(stack, [])


class ReadmeChecks(unittest.TestCase):
    def test_readme_numbers_match_results(self):
        res = json.load(open(os.path.join(ROOT, "results.json")))
        rd = open(os.path.join(ROOT, "README.md")).read()
        for s in ("S1", "S2"):
            for k in ("gpt_human_pooled", "human_human_pooled"):
                self.assertIn(f"{res[s][k]['estimate']*100:.1f}%", rd)
                self.assertIn(f"{res[s][k]['n_vote_pairs']:,}", rd)
        self.assertIn(f"{res['gpt4_inconsistent']['all'][0]} of 2,400", rd)

    def test_readme_has_attribution_and_limits(self):
        rd = open(os.path.join(ROOT, "README.md")).read()
        for needle in ("Attribution", "Apache-2.0", "CC-BY-4.0", "Limits", "not an exact replication"):
            self.assertIn(needle, rd)


if __name__ == "__main__":
    unittest.main()
