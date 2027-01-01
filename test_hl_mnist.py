"""Unit & regression tests for the minimal MNIST Heuristic Learning pipeline."""

from __future__ import annotations

import ast
import importlib.util
import json
import unittest
import warnings
from pathlib import Path

import numpy as np

from bench import build_jitter_suite, diagnose_and_gate, load_mnist
from golf_hl import CRANMER_154B, ELCRONOS_127B
from hl_mnist import assert_pure_numpy_ast
from weng_pure_hl import (
    AUDIT_JSON_PATH,
    COMPACT_SNIPPET_PATH,
    FINAL_SNIPPET_PATH,
    FULL_FOGFIXED_SNIPPET_PATH,
    ROUNDS_DIR,
    TRACE_PATH,
    ULTRACOMPACT_SNIPPET_PATH,
    assert_zero_gradient_training_ast,
    measure_snippet_storage,
)

ROOT = Path(__file__).resolve().parent


class TestHLMnist(unittest.TestCase):
    def test_regression_gate_rejects_degraded_patch(self) -> None:
        prev = {"clean": 0.90, "shift": 0.88, "deform": 0.85, "impulse": 0.84, "combo": 0.83}
        regressed = {"clean": 0.93, "shift": 0.86, "deform": 0.88, "impulse": 0.87, "combo": 0.86}
        y = np.array([0, 1, 2, 3, 4], dtype=np.int64)
        passed, _, _ = diagnose_and_gate(regressed, prev, y, y)
        self.assertFalse(passed)

    def test_evolved_policy_is_pure_numpy_and_robust(self) -> None:
        policy_file = ROOT / "evolved_policy.py"
        weights_file = ROOT / "evolved_weights.npz"
        self.assertTrue(policy_file.exists(), "Run hl_mnist.py before unit tests")
        source = policy_file.read_text(encoding="utf-8")
        self.assertLess(len(source.splitlines()), 100)
        assert_pure_numpy_ast(source)
        self.assertIsNotNone(ast.parse(source))

        spec = importlib.util.spec_from_file_location("evolved_policy", policy_file)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        _, _, _, (x_te, y_te) = load_mnist()
        suite = build_jitter_suite(x_te, seed=202)
        params = dict(np.load(weights_file))
        accs = {k: float((mod.predict(v, params) == y_te).mean()) for k, v in suite.items()}

        self.assertGreaterEqual(accs["clean"], 0.97)
        self.assertGreaterEqual(accs["shift"], 0.965)
        self.assertGreaterEqual(accs["impulse"], 0.955)
        self.assertGreaterEqual(accs["combo"], 0.95)

    def test_cranmer_154b_and_robust_inline_golf(self) -> None:
        self.assertEqual(len(CRANMER_154B.encode("ascii")), 154)
        golf_file = ROOT / "robust_golf_snippet.py"
        self.assertTrue(golf_file.exists(), "Run golf_hl.py before unit tests")
        raw = golf_file.read_bytes()
        self.assertLess(len(raw), 784)
        self.assertTrue(all(32 <= b <= 126 or b == 10 for b in raw))
        snippet = raw.decode("ascii")
        assert_pure_numpy_ast(snippet)

        code_obj = compile(snippet, str(golf_file), "exec")
        _, _, _, (x_te, y_te) = load_mnist()
        suite = build_jitter_suite(x_te[:1000], seed=202)
        y1k = y_te[:1000]
        accs: dict[str, float] = {}
        for k in ("clean", "shift", "impulse", "combo"):
            preds = []
            for img in suite[k]:
                ns: dict[str, object] = {"X": img}
                exec(code_obj, ns)  # noqa: S102
                preds.append(int(ns["p"]))
            accs[k] = float((np.array(preds) == y1k).mean())

        self.assertGreaterEqual(accs["clean"], 0.945)
        self.assertGreaterEqual(accs["shift"], 0.945)
        self.assertGreaterEqual(accs["impulse"], 0.93)
        self.assertGreaterEqual(accs["combo"], 0.925)

    def test_pure_hl_under_154b_zero_fft_and_robust(self) -> None:
        pure_file = ROOT / "pure_hl_snippet.py"
        self.assertTrue(pure_file.exists(), "Run golf_hl.py before unit tests")
        raw = pure_file.read_bytes()
        self.assertLess(len(raw), 154)
        self.assertEqual(len(raw), 150)
        self.assertTrue(all(32 <= b <= 126 or b == 10 for b in raw))
        snippet = raw.decode("ascii")

        with warnings.catch_warnings():
            warnings.simplefilter("error", SyntaxWarning)
            tree = ast.parse(snippet)
            pure_code = compile(snippet, str(pure_file), "exec")
        assert_pure_numpy_ast(snippet)

        byte_lits = [
            node.value
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant) and isinstance(node.value, bytes)
        ]
        self.assertTrue(byte_lits, "Expected inline printable-ASCII weight bytes literal")
        self.assertLess(sum(len(b) for b in byte_lits), 57)

        forbidden = {"fft", "fftn", "irfftn", "rfft", "rfftn", "rfft2", "irfft2", "gradient"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                self.assertNotIn(node.id, forbidden)
            elif isinstance(node, ast.Attribute):
                self.assertNotIn(node.attr, forbidden)

        cran_code = compile(CRANMER_154B, "cranmer_154b.py", "exec")
        elc_code = compile(ELCRONOS_127B, "elcronos_127b.py", "exec")
        _, _, _, (x_te, y_te) = load_mnist()
        suite = build_jitter_suite(x_te[:1000], seed=202)
        y1k = y_te[:1000]

        def eval_exec(code_obj: object) -> dict[str, float]:
            out: dict[str, float] = {}
            for reg in ("clean", "shift", "impulse", "combo"):
                preds = []
                for img in suite[reg]:
                    ns: dict[str, object] = {"X": img}
                    exec(code_obj, ns)  # noqa: S102
                    preds.append(int(ns["p"]))
                out[reg] = float((np.array(preds) == y1k).mean())
            return out

        pure_accs = eval_exec(pure_code)
        cran_accs = eval_exec(cran_code)
        elc_accs = eval_exec(elc_code)

        self.assertLessEqual(abs(pure_accs["clean"] - pure_accs["shift"]), 0.03)
        self.assertGreater(pure_accs["shift"], elc_accs["shift"])
        self.assertGreater(pure_accs["impulse"], elc_accs["impulse"] + 0.10)
        self.assertGreater(pure_accs["combo"], elc_accs["combo"] + 0.15)
        self.assertGreater(pure_accs["combo"], cran_accs["combo"] + 0.03)

    def test_pure_hl_st56_under_570_params_zero_fft_beats_cranmer_all_regimes(self) -> None:
        st56_file = ROOT / "pure_hl_st56_snippet.py"
        self.assertTrue(st56_file.exists(), "Run golf_hl.py before unit tests")
        raw = st56_file.read_bytes()
        self.assertEqual(len(raw), 580)
        self.assertLess(len(raw), 776)
        self.assertTrue(all(32 <= b <= 126 or b == 10 for b in raw))
        snippet = raw.decode("ascii")

        with warnings.catch_warnings():
            warnings.simplefilter("error", SyntaxWarning)
            tree = ast.parse(snippet)
            st56_code = compile(snippet, str(st56_file), "exec")
        assert_pure_numpy_ast(snippet)

        byte_lits = [
            node.value
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant) and isinstance(node.value, bytes)
        ]
        self.assertEqual(len(byte_lits), 1)
        self.assertEqual(len(byte_lits[0]), 280)
        self.assertLess(len(byte_lits[0]) * 2, 570)

        forbidden = {"fft", "fftn", "irfftn", "rfft", "rfftn", "rfft2", "irfft2", "gradient"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                self.assertNotIn(node.id, forbidden)
            elif isinstance(node, ast.Attribute):
                self.assertNotIn(node.attr, forbidden)

        cran_code = compile(CRANMER_154B, "cranmer_154b.py", "exec")
        _, _, _, (x_te, y_te) = load_mnist()
        suite = build_jitter_suite(x_te[:1000], seed=202)
        y1k = y_te[:1000]

        def eval_exec(code_obj: object, strict_warn: bool = False) -> dict[str, float]:
            out: dict[str, float] = {}
            with warnings.catch_warnings():
                if strict_warn:
                    warnings.simplefilter("error", RuntimeWarning)
                for reg in ("clean", "shift", "deform", "impulse", "combo"):
                    preds = []
                    for img in suite[reg]:
                        ns: dict[str, object] = {"X": img}
                        exec(code_obj, ns)  # noqa: S102
                        preds.append(int(ns["p"]))
                    out[reg] = float((np.array(preds) == y1k).mean())
            return out

        st56_accs = eval_exec(st56_code, strict_warn=True)
        cran_accs = eval_exec(cran_code, strict_warn=False)

        self.assertGreater(st56_accs["clean"], cran_accs["clean"])
        self.assertGreaterEqual(st56_accs["clean"], 0.945)
        self.assertGreater(st56_accs["shift"], cran_accs["shift"] + 0.15)
        self.assertGreater(st56_accs["deform"], cran_accs["deform"] + 0.02)
        self.assertGreater(st56_accs["impulse"], cran_accs["impulse"] + 0.20)
        self.assertGreater(st56_accs["combo"], cran_accs["combo"] + 0.25)

    def test_weng_pure_hl_zero_gradient_ast_and_evolution_trace(self) -> None:
        weng_mod = ROOT / "weng_pure_hl.py"
        self.assertTrue(weng_mod.exists(), "weng_pure_hl.py missing")
        assert_zero_gradient_training_ast(weng_mod)

        round_files = sorted(ROUNDS_DIR.glob("r*.py"))
        self.assertGreaterEqual(len(round_files), 5)
        for rf in round_files:
            assert_zero_gradient_training_ast(rf)

        self.assertTrue(TRACE_PATH.exists(), "hl_evolution_trace.jsonl missing")
        records = [
            json.loads(line)
            for line in TRACE_PATH.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.assertGreaterEqual(len(records), 5)
        accepted = [r for r in records if r["gate_status"] == "ACCEPTED"]
        rejected = [r for r in records if r["gate_status"] == "REJECTED_ROLLBACK"]
        self.assertGreaterEqual(len(accepted), 3)
        self.assertGreaterEqual(len(rejected), 1)
        # Accepted validation means must strictly increase per tier (allowing r5 fog fix) and never carry test metrics
        by_tier: dict[str, list[dict[str, object]]] = {}
        for r in accepted:
            by_tier.setdefault(str(r.get("tier", "full")), []).append(r)
        for tier_recs in by_tier.values():
            for prev, curr in zip(tier_recs, tier_recs[1:]):
                pm = prev["val_metrics"]
                cm = curr["val_metrics"]
                fog_upgrade = (
                    "fog" not in pm
                    and float(cm.get("fog", 0.0)) >= 0.95
                    and float(cm["mean"]) >= float(pm["mean"]) - 0.002
                )
                self.assertTrue(float(cm["mean"]) > float(pm["mean"]) or fog_upgrade)
        for rec in records:
            self.assertNotIn("test_metrics", rec)
            self.assertEqual(rec["code_bytes"] + rec["weight_bytes"], rec["total_bytes"])

    def test_weng_pure_hl_snippet_standalone_clean96_combo94(self) -> None:
        self.assertTrue(FINAL_SNIPPET_PATH.exists(), "Run finalize-and-audit before tests")
        raw = FINAL_SNIPPET_PATH.read_bytes()
        self.assertTrue(all(32 <= b <= 126 or b == 10 for b in raw))
        snippet = raw.decode("ascii")
        code_b, weight_b, total_b = measure_snippet_storage(snippet)
        self.assertEqual(code_b, 509)
        self.assertEqual(weight_b, 480)
        self.assertEqual(total_b, 989)

        with warnings.catch_warnings():
            warnings.simplefilter("error", SyntaxWarning)
            code_obj = compile(snippet, str(FINAL_SNIPPET_PATH), "exec")

        _, _, _, (x_te, y_te) = load_mnist()
        suite = build_jitter_suite(x_te[:1000], seed=202)
        y1k = y_te[:1000]
        accs: dict[str, float] = {}
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            for reg in ("clean", "shift", "deform", "impulse", "combo"):
                preds = []
                for img in suite[reg]:
                    ns: dict[str, object] = {"X": img}
                    exec(code_obj, ns)  # noqa: S102
                    preds.append(int(ns["p"]))
                accs[reg] = float((np.array(preds) == y1k).mean())

        self.assertGreaterEqual(accs["clean"], 0.955)
        self.assertGreaterEqual(accs["shift"], 0.955)
        self.assertGreaterEqual(accs["combo"], 0.935)

        self.assertTrue(AUDIT_JSON_PATH.exists(), "weng_audit_results.json missing")
        audit = json.loads(AUDIT_JSON_PATH.read_text(encoding="utf-8"))
        by_name = {row["name"]: row["metrics"] for row in audit["canonical_seed202"]}
        for model_name in ("WengPureHL_1ShotRidge", "WengPureHL_Final"):
            self.assertGreaterEqual(by_name[model_name]["clean"], 0.960)
            self.assertGreaterEqual(by_name[model_name]["combo"], 0.940)
        for sd in ("202", "303", "404"):
            ms = audit["multi_seed_raw"]["WengPureHL_Final"][sd]
            self.assertGreaterEqual(ms["clean"], 0.960)
            self.assertGreaterEqual(ms["combo"], 0.940)

    def test_weng_three_tier_compact_580b_ultracompact_300b_and_holdout(self) -> None:
        for path, max_tot, max_wt, max_par in (
            (FULL_FOGFIXED_SNIPPET_PATH, 1000, 480, 960),
            (COMPACT_SNIPPET_PATH, 580, 216, 560),
            (ULTRACOMPACT_SNIPPET_PATH, 300, 120, 300),
        ):
            self.assertTrue(path.exists(), f"{path.name} missing; run finalize-and-audit")
            raw = path.read_bytes()
            self.assertTrue(all(32 <= b <= 126 or b == 10 for b in raw))
            snippet = raw.decode("ascii")
            _, weight_b, total_b = measure_snippet_storage(snippet)
            self.assertLessEqual(total_b, max_tot)
            self.assertLessEqual(weight_b, max_wt)
            if path != FULL_FOGFIXED_SNIPPET_PATH:
                self.assertEqual(weight_b % 4, 0)
                self.assertLessEqual((weight_b // 4) * 10, max_par)

        _, _, _, (x_te, y_te) = load_mnist()
        suite = build_jitter_suite(x_te[:1000], seed=202)
        fog1k = np.clip(0.45 * x_te[:1000] + 0.25, 0.0, 1.0).astype(np.float32)
        y1k = y_te[:1000]

        def eval_standalone(snippet_text: str, name: str, regs: tuple[str, ...]) -> dict[str, float]:
            with warnings.catch_warnings():
                warnings.simplefilter("error", SyntaxWarning)
                warnings.simplefilter("error", RuntimeWarning)
                code_obj = compile(snippet_text, name, "exec")
                out: dict[str, float] = {}
                for reg in regs:
                    imgs = fog1k if reg == "fog" else suite[reg]
                    preds = []
                    for img in imgs:
                        img_in = img.copy()
                        ns: dict[str, object] = {"X": img_in}
                        exec(code_obj, ns)  # noqa: S102
                        self.assertTrue(np.array_equal(img_in, img))
                        preds.append(int(ns["p"]))
                    out[reg] = float((np.array(preds) == y1k).mean())
                return out

        cmp_accs = eval_standalone(
            COMPACT_SNIPPET_PATH.read_text(encoding="ascii"),
            COMPACT_SNIPPET_PATH.name,
            ("clean", "combo", "fog"),
        )
        ult_accs = eval_standalone(
            ULTRACOMPACT_SNIPPET_PATH.read_text(encoding="ascii"),
            ULTRACOMPACT_SNIPPET_PATH.name,
            ("clean", "combo", "fog"),
        )
        ff_accs = eval_standalone(
            FULL_FOGFIXED_SNIPPET_PATH.read_text(encoding="ascii"),
            FULL_FOGFIXED_SNIPPET_PATH.name,
            ("fog",),
        )
        cran_code = compile(CRANMER_154B, "cranmer_154b.py", "exec")
        cran_combo_preds = []
        for img in suite["combo"]:
            ns_c: dict[str, object] = {"X": img.copy()}
            exec(cran_code, ns_c)  # noqa: S102
            cran_combo_preds.append(int(ns_c["p"]))
        cran_combo = float((np.array(cran_combo_preds) == y1k).mean())

        self.assertGreaterEqual(cmp_accs["clean"], 0.950)
        self.assertGreaterEqual(cmp_accs["combo"], 0.930)
        self.assertGreaterEqual(cmp_accs["fog"], 0.950)
        self.assertGreaterEqual(ult_accs["clean"], 0.885)
        self.assertGreater(ult_accs["combo"], cran_combo + 0.18)
        self.assertGreaterEqual(ult_accs["fog"], 0.885)
        self.assertGreaterEqual(ff_accs["fog"], 0.960)

        audit = json.loads(AUDIT_JSON_PATH.read_text(encoding="utf-8"))
        self.assertIn("independent_holdout_4k", audit)
        ho = audit["independent_holdout_4k"]
        self.assertEqual(ho["n_samples"], 4000)
        ho_by_name = {row["name"]: row for row in ho["rows"]}
        self.assertGreaterEqual(ho_by_name["WengCompact_580B"]["jitter_seed505"]["clean"], 0.960)
        self.assertGreaterEqual(ho_by_name["WengCompact_580B"]["jitter_seed505"]["combo"], 0.940)
        self.assertGreaterEqual(ho_by_name["WengCompact_580B"]["ood_seed606"]["fog_contrast"], 0.960)

        by_name = {row["name"]: row for row in audit["canonical_seed202"]}
        self.assertLessEqual(by_name["WengCompact_580B"]["total_bytes"], 580)
        self.assertLessEqual(by_name["WengCompact_580B"]["expanded_params"], 560)
        self.assertGreaterEqual(by_name["WengCompact_580B"]["metrics"]["clean"], 0.960)
        self.assertGreaterEqual(by_name["WengCompact_580B"]["metrics"]["combo"], 0.940)
        self.assertGreaterEqual(audit["ood_mnistc_seed909"]["WengCompact_580B"]["fog_contrast"], 0.955)
        for sd in ("202", "303", "404"):
            ms = audit["multi_seed_raw"]["WengCompact_580B"][sd]
            self.assertGreaterEqual(ms["clean"], 0.960)
            self.assertGreaterEqual(ms["combo"], 0.940)

        self.assertGreaterEqual(by_name["WengFull_FogFixed_999B"]["metrics"]["clean"], 0.970)
        self.assertGreaterEqual(by_name["WengFull_FogFixed_999B"]["metrics"]["combo"], 0.950)
        self.assertGreaterEqual(audit["ood_mnistc_seed909"]["WengFull_FogFixed_999B"]["fog_contrast"], 0.965)

        self.assertLessEqual(by_name["WengUltraCompact_300B"]["total_bytes"], 300)
        self.assertLessEqual(by_name["WengUltraCompact_300B"]["expanded_params"], 300)
        self.assertGreaterEqual(by_name["WengUltraCompact_300B"]["metrics"]["clean"], 0.895)
        self.assertGreaterEqual(by_name["WengUltraCompact_300B"]["metrics"]["combo"], 0.800)
        self.assertGreaterEqual(audit["ood_mnistc_seed909"]["WengUltraCompact_300B"]["fog_contrast"], 0.890)


if __name__ == "__main__":
    unittest.main()
