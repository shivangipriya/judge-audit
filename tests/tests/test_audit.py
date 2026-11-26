import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import judge_audit as ja
from judge_audit import A, B, TIE


def H(*votes):  # votes: (judge, verdict) all on one comparison
    return {(1, ("a", "b"), 1): list(votes)}


class Canon(unittest.TestCase):
    def test_sorted_order_kept(self):
        self.assertEqual(ja.canon("a", "b", "model_a"), (("a", "b"), A))

    def test_swapped_order_flips_winner(self):
        self.assertEqual(ja.canon("b", "a", "model_a"), (("a", "b"), B))
        self.assertEqual(ja.canon("b", "a", "model_b"), (("a", "b"), A))

    def test_ties_either_order(self):
        self.assertEqual(ja.canon("b", "a", "tie")[1], TIE)

    def test_inconsistent_is_tie(self):
        self.assertEqual(ja.canon("a", "b", "tie (inconsistent)")[1], TIE)


class Load(unittest.TestCase):
    def test_only_expert_judges_kept(self):
        rows = [(1, "a", "b", 1, "model_a", "expert_1"), (1, "a", "b", 1, "model_a", "author_2")]
        human, _ = ja.load(rows, [])
        self.assertEqual(human[(1, ("a", "b"), 1)], [("expert_1", A)])


class Counts(unittest.TestCase):
    def test_human_human_pooled_pairs(self):
        h = H(("e1", A), ("e2", A), ("e3", B))     # AA agree; AB, AB do not
        bq = ja.per_question(h, {}, "human_human", "S1")
        self.assertEqual(dict(bq), {1: [1, 3]})

    def test_same_judge_pair_excluded_by_default(self):
        h = H(("e1", A), ("e1", A), ("e2", B))
        self.assertEqual(dict(ja.per_question(h, {}, "human_human", "S1")), {1: [0, 2]})
        self.assertEqual(dict(ja.per_question(h, {}, "human_human", "S1", same_judge_ok=True)), {1: [1, 3]})

    def test_s2_drops_ties(self):
        h = H(("e1", A), ("e2", TIE), ("e3", A))
        self.assertEqual(dict(ja.per_question(h, {}, "human_human", "S1")), {1: [1, 3]})
        self.assertEqual(dict(ja.per_question(h, {}, "human_human", "S2")), {1: [1, 1]})

    def test_gpt_human(self):
        h = H(("e1", A), ("e2", B), ("e3", A), ("e4", TIE))
        g = {(1, ("a", "b"), 1): A}
        self.assertEqual(dict(ja.per_question(h, g, "gpt_human", "S1")), {1: [2, 4]})
        self.assertEqual(dict(ja.per_question(h, g, "gpt_human", "S2")), {1: [2, 3]})

    def test_comparison_without_gpt_verdict_skipped(self):
        self.assertEqual(dict(ja.per_question(H(("e1", A)), {}, "gpt_human", "S1")), {})

    def test_pooled_not_mean_of_means(self):
        bq = {1: [2, 2], 2: [3, 12]}            # pooled 5/14, not (1+0.25)/2
        self.assertAlmostEqual(ja.pooled(bq)[0], 5 / 14)

    def test_turn_filter(self):
        h = {(1, ("a", "b"), 1): [("e1", A), ("e2", A)], (1, ("a", "b"), 2): [("e1", A), ("e2", B)]}
        self.assertEqual(dict(ja.per_question(h, {}, "human_human", "S1", turns=(2,))), {1: [0, 1]})

    def test_inconsistency(self):
        rows = [(1, "a", "b", 1, "tie (inconsistent)", "g"), (1, "a", "b", 2, "model_a", "g")]
        self.assertEqual(ja.inconsistency(rows), {"all": (1, 2), "turn 1": (1, 1), "turn 2": (0, 1)})


class Bootstrap(unittest.TestCase):
    def test_seeded(self):
        bq = {i: [i % 3, 3] for i in range(20)}
        self.assertEqual(ja.cluster_bootstrap(bq, 200, 1), ja.cluster_bootstrap(bq, 200, 1))

    def test_resamples_questions_not_votes(self):
        # one question that always agrees, one that never does: every resample is a mix of whole questions
        lo, hi = ja.cluster_bootstrap({1: [10, 10], 2: [0, 10]}, 500, 0)
        self.assertEqual((lo, hi), (0.0, 1.0))


@unittest.skipUnless(os.path.exists(ja.HUMAN), "data not downloaded")
class DataChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.res = ja.run()

    def test_row_counts(self):
        r = self.res["rows"]
        self.assertEqual((r["human_votes_all"], r["human_votes_expert"], r["human_votes_author"], r["gpt4_verdicts"]),
                         (3355, 2668, 687, 2400))

    def test_no_repeated_expert_judge_on_a_comparison(self):
        self.assertEqual(self.res["rows"]["comparisons_with_repeat_judge"], 0)

    def test_vote_counts_match_paper_table(self):
        # 1343 (turn 1, S1) is quoted in the paper; 859 (turn 1, S2) too, in its Table 5 text; 864 and 474 (turn 2, S2) per a secondary summary
        self.assertEqual(self.res["S1"]["gpt_human_turn1"]["n_vote_pairs"], 1343)
        self.assertEqual(self.res["S2"]["gpt_human_turn1"]["n_vote_pairs"], 859)
        self.assertEqual(self.res["S2"]["gpt_human_turn2"]["n_vote_pairs"], 864)
        self.assertEqual(self.res["S2"]["human_human_turn2"]["n_vote_pairs"], 474)

    def test_80_questions(self):
        self.assertEqual(self.res["rows"]["questions"], 80)


if __name__ == "__main__":
    unittest.main()
