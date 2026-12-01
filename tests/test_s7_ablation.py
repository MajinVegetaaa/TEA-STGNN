"""Checks for the S7 post-test ablation driver (no model is trained)."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src/s7"), str(ROOT / "src/s6"), str(ROOT / "src/train"), str(ROOT / "src/models")]
import ablation_run as A  # noqa: E402
import run_step4_rolling as rolling  # noqa: E402


class AblationPlanTests(unittest.TestCase):
    def test_plan_covers_every_version_setup_and_origin_once(self):
        runs = A.plan(["r2", "planA"])
        self.assertEqual(len(runs), len(set(runs)))
        everything = set(runs) | set(A.REUSED)
        for setup in ("r2", "planA"):
            for model in A.STGNN:
                for origin in A.ORIGINS:
                    self.assertIn((setup, model, origin), everything)
        self.assertFalse(any(m == "mtgnn" and s == "planA" for s, m, _ in everything))
        self.assertEqual(len(runs), 32)             # 26 + V2_shared4 / V3_shared4 at three origins

    def test_level_setup_runs_the_published_baselines_only(self):
        runs = A.plan(["level"])
        self.assertEqual(set(runs), {("level", m, o) for m in A.LIBRARY + ["mtgnn"] for o in A.ORIGINS})
        self.assertEqual(A.SETUPS["level"], {"target_mode": "level", "use_anchor": False})
        with self.assertRaises(SystemExit):
            A.one("level", "v3", 2023, "cpu")
        with self.assertRaises(SystemExit):
            A.one("planA", "gcn_lstm", 2023, "cpu")
        with self.assertRaises(ValueError):          # the level label is refused for our STGNN versions
            rolling.run("v1", "cpu", [2022], "level", out_root=Path("/nonexistent"), use_anchor=False)
        with self.assertRaises(ValueError):          # and an anchor is refused for the baselines
            rolling.run("gconvgru", "cpu", [2022], "level", out_root=Path("/nonexistent"), use_anchor=True)

    def test_graph_building_baselines_follow_their_paper(self):
        self.assertIs(A._model_args("mtgnn", "level")["given_graph"], False)     # learned graph only
        self.assertNotIn("given_graph", A._model_args("mtgnn", "r2"))            # S6 / r2 MTGNN unchanged
        import run_s5_round2 as runner
        gwn = runner._build_model("graphwavenet", 8, 4, 1, 0.0, 5, 1)
        self.assertTrue(hasattr(gwn, "adaptive"))                                # self-adaptive adjacency
        self.assertNotIn("graphwavenet", rolling.NO_DROPOUT)

    def test_reused_runs_and_planA_mtgnn_are_refused(self):
        with self.assertRaises(SystemExit):
            A.one("planA", "v0", 2023, "cpu")
        with self.assertRaises(SystemExit):
            A.one("planA", "mtgnn", 2023, "cpu")

    def test_versions_map_to_the_round2_variants(self):
        self.assertEqual(rolling.MODELS["v1s4"], ("v3_single_shared", "shared_four"))
        self.assertEqual(rolling.MODELS["v2"], ("v2_original", "target_specific"))
        self.assertEqual(rolling.MODELS["v3"], ("v3_planned", "union_targets"))
        self.assertEqual(rolling.MULTI_TASK, {"v3", "v3s4"})
        self.assertEqual(rolling.MODELS["v2s4"], ("v2_original", "shared_four"))
        self.assertEqual(rolling.MODELS["v3s4"], ("v3_planned", "shared_four"))
        self.assertEqual({r for r in A.plan(["planA"]) if not A.done(*r)} - {r for r in A.plan(["planA"])
                         if r[1] in A.SHARED4}, set())   # in planA only the two post-hoc versions are new


if __name__ == "__main__":
    unittest.main()
