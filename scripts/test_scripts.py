#!/usr/bin/env python3
"""
Unit tests for QCA Spacetime Lab Python infrastructure, verification helpers,
video subtitle/timing pipelines, and dependency/configuration parity.

Runs with stdlib `unittest` (zero extra deps beyond requirements-ci.txt) and
must pass under `python -O scripts/test_scripts.py`.
"""

from __future__ import annotations

import json
import math
import pathlib
import re
import sys
import tempfile
import tomllib
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "videos_divulgacion") not in sys.path:
    sys.path.insert(0, str(ROOT / "videos_divulgacion"))

from scripts import _common as common
from scripts import verify_via_a_mlodinow_brun as via_a
from scripts import verify_via_b_causal_pt as via_b
from scripts import verify_via_c_schwinger_exact as via_c

try:
    import video_pipeline_common as vpc
except ImportError:
    vpc = None


class TestCommonUtilities(unittest.TestCase):
    def test_check_enforced_under_optimize(self) -> None:
        common.check(True, "should pass")
        with self.assertRaises(AssertionError):
            common.check(False, "expected failure even under -O")

    def test_require_finite_and_parse_int_reject_booleans_and_non_finite(self) -> None:
        self.assertAlmostEqual(common.require_finite("3.25", "x"), 3.25)
        self.assertEqual(common.parse_int("16.0", "n"), 16)
        self.assertEqual(common.parse_int(12, "n"), 12)

        for bad in (True, False, float("nan"), float("inf"), float("-inf"), "nan", "inf", "abc"):
            with self.assertRaises(ValueError, msg=f"require_finite accepted {bad!r}"):
                common.require_finite(bad, "bad")  # type: ignore[arg-type]
        for bad_int in (True, False, 1.5, "2.25", float("nan")):
            with self.assertRaises(ValueError, msg=f"parse_int accepted {bad_int!r}"):
                common.parse_int(bad_int, "bad_int")  # type: ignore[arg-type]

    def test_max_propagating_nan_and_lin_fit(self) -> None:
        self.assertEqual(common.max_propagating_nan(1.0, 2.5), 2.5)
        self.assertTrue(math.isnan(common.max_propagating_nan(float("nan"), 2.0)))
        self.assertTrue(math.isnan(common.max_propagating_nan(2.0, float("nan"))))

        intercept, slope, r2 = common.lin_fit_r2([0.0, 1.0, 2.0, 3.0], [1.0, 3.5, 6.0, 8.5])
        self.assertAlmostEqual(intercept, 1.0, places=12)
        self.assertAlmostEqual(slope, 2.5, places=12)
        self.assertAlmostEqual(r2, 1.0, places=12)

        bad_fit = common.lin_fit_r2([1.0, 1.0], [2.0, 3.0])
        self.assertTrue(all(math.isnan(v) for v in bad_fit))
        nan_fit = common.lin_fit_r2([0.0, float("nan")], [1.0, 2.0])
        self.assertTrue(all(math.isnan(v) for v in nan_fit))

    def test_latex_escaping_and_scientific_formatting(self) -> None:
        escaped = common.escape_latex(r"a\b{c}%&#$_~^")
        self.assertIn(r"\textbackslash{}", escaped)
        self.assertIn(r"\{c\}", escaped)
        self.assertIn(r"\%\&\#\$\_", escaped)
        self.assertEqual(common.fmt_latex_sci(0.0, prec=2), "0.00")
        self.assertEqual(common.fmt_latex_sci(0.0, prec=2, signed=True), "+0.00")
        self.assertEqual(common.fmt_latex_sci(3.0e-15, prec=2), r"3.00 \times 10^{-15}")
        with self.assertRaises(ValueError):
            common.fmt_latex_sci(float("nan"))

    def test_atomic_write_and_loaders(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            txt = root / "sample.csv"
            common.atomic_write_text(txt, "a,b\n1,2.5\n")
            rows = common.load_csv(txt)
            self.assertEqual(rows, [{"a": "1", "b": "2.5"}])

            jpath = root / "obj.json"
            common.atomic_write_text(jpath, '{"ok": true}\n')
            self.assertEqual(common.load_json(jpath), {"ok": True})

            arr_path = root / "arr.json"
            common.atomic_write_text(arr_path, "[1, 2, 3]\n")
            with self.assertRaises(ValueError):
                common.load_json(arr_path)

            with self.assertRaises(FileNotFoundError):
                common.load_json(root / "missing.json")


@unittest.skipIf(vpc is None, "videos_divulgacion/ is not present in this checkout")
class TestVideoPipelineCommon(unittest.TestCase):
    def test_seg_id_and_safe_resolve_block_traversal(self) -> None:
        mod = vpc
        if mod is None:
            raise unittest.SkipTest("videos_divulgacion/ is not present in this checkout")
        with tempfile.TemporaryDirectory() as td:
            base = pathlib.Path(td)
            self.assertEqual(mod.validate_seg_id("01_intro-a", base), "01_intro-a")
            for bad in ("", "../escape", "a/b", r"a\b", "seg.mp4", "seg with space"):
                with self.assertRaises(ValueError, msg=f"validate_seg_id accepted {bad!r}"):
                    mod.validate_seg_id(bad, base)
            ok_path = mod.safe_resolve_under(base, "sub", "clip.mp4")
            self.assertTrue(ok_path.is_relative_to(base.resolve()))
            with self.assertRaises(ValueError):
                mod.safe_resolve_under(base, "..", "outside.txt")

    def test_hora_rollover_and_text_sanitization(self) -> None:
        mod = vpc
        if mod is None:
            raise unittest.SkipTest("videos_divulgacion/ is not present in this checkout")
        self.assertEqual(mod.hora(59.9999, ","), "00:01:00,000")
        self.assertEqual(mod.hora(59.999, "."), "0:01:00.00")
        self.assertEqual(mod.hora(-1.5, ","), "00:00:00,000")
        with self.assertRaises(ValueError):
            mod.hora(float("nan"), ",")
        self.assertEqual(mod.escape_ass_text("hi\n{\\b1}there"), r"hi \{\\b1\}there")
        self.assertEqual(mod.sanitize_srt_text("line1\r\n\nline2"), "line1 line2")

    def test_resolve_subtitle_overlaps_and_loudnorm(self) -> None:
        mod = vpc
        if mod is None:
            raise unittest.SkipTest("videos_divulgacion/ is not present in this checkout")
        claves = [
            {"inicio": 1.0, "fin": 2.5, "texto": "A"},
            {"inicio": 2.0, "fin": 3.5, "texto": "B"},
            {"inicio": 3.4, "fin": 12.0, "texto": "C"},
        ]
        res = mod.resolve_subtitle_overlaps(claves, total=5.0)
        self.assertEqual(len(res), 3)
        for c in res:
            self.assertGreater(c["fin"], c["inicio"])
            self.assertLessEqual(c["fin"], 5.0)
        for a, b in zip(res, res[1:]):
            self.assertLessEqual(a["fin"], b["inicio"])

        filt = mod.build_loudnorm_filter({
            "input_i": "-18.2",
            "input_tp": "-2.1",
            "input_lra": "6.4",
            "input_thresh": "-28.5",
            "target_offset": "0.3",
        })
        self.assertIn("measured_I=-18.2", filt)
        with self.assertRaises(ValueError):
            mod.build_loudnorm_filter({"input_i": "nan"})

    def test_partir_recurses_without_punctuation_and_preserves_word_cursor(self) -> None:
        mod = vpc
        if mod is None:
            raise unittest.SkipTest("videos_divulgacion/ is not present in this checkout")
        long_text = " ".join(f"palabra{i}" for i in range(30))
        parts = mod.partir(long_text, long_text, max_subtitulo=60)
        self.assertGreaterEqual(len(parts), 4, f"Expected recursive split, got {len(parts)} parts")
        self.assertTrue(all(len(pt) <= 60 for pt, _ in parts), f"Overlong chunk in {parts}")
        self.assertEqual(" ".join(pt for pt, _ in parts), long_text)

        # Verify empty spoken voice in a split subpart does NOT drift word cursor `k` into the next phrase.
        limites = [
            {"inicio": float(i), "fin": float(i) + 0.8}
            for i in range(4)
        ]
        # Phrase 0 has 1 spoken word ("uno") split across 2 caption parts (second part has pv == "");
        # Phrase 1 has 3 spoken words ("dos tres cuatro") starting at word index k == 1.
        frases, subs = mod.calcular_tiempos_frases(
            [
                [("primera mitad larga", "uno"), ("segunda mitad larga", "")],
                [("dos tres cuatro", "dos tres cuatro")],
            ],
            entrada=0.5,
            limites=limites,
            esperadas=4,
            d_audio=4.0,
        )
        self.assertEqual(len(frases), 2)
        self.assertEqual(len(subs), 3)
        self.assertAlmostEqual(frases[0]["inicio"], 0.5, places=3)
        self.assertAlmostEqual(frases[0]["fin"], 1.3, places=3)
        # Phrase 1 MUST start at entrada + limites[1]["inicio"] = 1.5, NOT drifted to 2.5!
        self.assertAlmostEqual(frases[1]["inicio"], 1.5, places=3)
        self.assertAlmostEqual(frases[1]["fin"], 4.3, places=3)
        self.assertLess(subs[0]["fin"], subs[1]["fin"])


class TestPhysicsVerifiersAndDeps(unittest.TestCase):
    def test_via_a_birefringence_and_yee4_non_tachyonic(self) -> None:
        k_vec = 0.25 * np.array([2.0, 1.0, 1.0]) / math.sqrt(6.0)
        _, om_p, om_m = via_a.mlodinow_brun_matrix_and_omega(k_vec)
        _, om_p_neg, om_m_neg = via_a.mlodinow_brun_matrix_and_omega(-k_vec)
        self.assertGreater(abs(om_p - om_m), 1e-3)
        self.assertAlmostEqual(om_p, om_m_neg, places=12)
        self.assertAlmostEqual(om_m, om_p_neg, places=12)

        _, ev = via_a.yee4_dynamical_matrix(k_vec)
        self.assertLess(abs(float(ev[0])), 1e-12)
        self.assertGreater(float(ev[1]), 0.0)
        self.assertGreater(float(ev[2]), 0.0)

        gen_path = ROOT / "scripts" / "generate_comment_figure.py"
        if gen_path.exists():
            gen_src = gen_path.read_text(encoding="utf-8")
            self.assertIn("Tachyonic eigenvalue detected", gen_src)

    def test_via_b_helpers_and_empty_fits_rejection(self) -> None:
        self.assertAlmostEqual(via_b.myrheim_meyer_dim(0.5), 2.0, places=9)
        chain = via_b.causal_matrix_from_perm((0, 1, 2, 3, 4))
        antichain = via_b.causal_matrix_from_perm((4, 3, 2, 1, 0))
        self.assertEqual(via_b.eval_bd_exact(chain)[0], 5)
        self.assertEqual(via_b.eval_bd_exact(antichain)[0], 5)
        s_dense, s_rec = via_b.eval_sj_dense_and_recursive(chain, 0.8)
        self.assertLess(abs(s_dense - s_rec), 1e-12)

        with tempfile.TemporaryDirectory() as td:
            tmp_dir = pathlib.Path(td)
            (tmp_dir / "via_b_fss_fits.json").write_text(json.dumps({"fits": []}), encoding="utf-8")
            with self.assertRaises(AssertionError):
                via_b.verify_fss_datasets(tmp_dir)

    def test_via_c_peschel_and_hermitian_sparse_hamiltonian(self) -> None:
        ent6 = via_c.exact_peschel_free_entropy(6)
        self.assertTrue(math.isfinite(ent6) and ent6 > 0.5)
        with self.assertRaises(ValueError):
            via_c.build_sector_states(5)
        h_mat, _, _ = via_c.build_schwinger_sparse(4, 1.0, 0.5, 0.5)
        diff = h_mat - h_mat.T
        self.assertEqual(diff.nnz, 0)

    def test_pyproject_and_requirements_ci_versions_in_sync(self) -> None:
        with (ROOT / "pyproject.toml").open("rb") as f:
            pyproj = tomllib.load(f)
        ci_deps = pyproj["project"]["optional-dependencies"]["ci"]
        self.assertGreaterEqual(len(ci_deps), 3)

        req_text = (ROOT / "requirements-ci.txt").read_text(encoding="utf-8")
        req_pins: dict[str, str] = {}
        for line in req_text.splitlines():
            m = re.match(r"^([A-Za-z0-9_.-]+)==([^\s\\]+)", line.strip())
            if m:
                req_pins[m.group(1).lower()] = m.group(2)

        for spec in ci_deps:
            m = re.fullmatch(r"([A-Za-z0-9_.-]+)==([^\s]+)", spec.strip())
            self.assertIsNotNone(m, f"Unpinned CI dependency in pyproject.toml: {spec!r}")
            assert m is not None
            pkg, ver = m.group(1).lower(), m.group(2)
            self.assertIn(pkg, req_pins, f"{pkg} missing from requirements-ci.txt")
            self.assertEqual(
                req_pins[pkg],
                ver,
                f"Version drift for {pkg}: pyproject.toml={ver} vs requirements-ci.txt={req_pins[pkg]}",
            )

        montar_path = ROOT / "videos_divulgacion" / "video1_qca_spacetime_lab" / "montar.py"
        if montar_path.exists():
            montar_src = montar_path.read_text(encoding="utf-8")
            self.assertNotIn("140 experimentos", montar_src)
            self.assertIn("143 experimentos", montar_src)


class TestOla3PythonFixes(unittest.TestCase):
    def test_lin_fit_r2_scale_invariant(self) -> None:
        # Escala diminuta (1e-18): antes caía bajo el corte sxx <= 1e-30 y devolvía R^2 = 0
        xs_tiny = [1e-18 * i for i in range(1, 6)]
        ys_tiny = [2.5 * x + 1e-18 for x in xs_tiny]
        a, b, r2 = common.lin_fit_r2(xs_tiny, ys_tiny)
        self.assertAlmostEqual(b, 2.5, places=10)
        self.assertAlmostEqual(a, 1e-18, places=26)
        self.assertAlmostEqual(r2, 1.0, places=12)

        # Escala enorme (1e180): antes desbordaba sxx * syy a inf -> NaN
        xs_huge = [1e180 * i for i in range(1, 6)]
        ys_huge = [0.5 * x for x in xs_huge]
        a2, b2, r2_2 = common.lin_fit_r2(xs_huge, ys_huge)
        self.assertTrue(math.isfinite(a2) and math.isfinite(b2) and math.isfinite(r2_2))
        self.assertAlmostEqual(b2, 0.5, places=10)
        self.assertAlmostEqual(r2_2, 1.0, places=12)

    def test_load_csv_rejects_ragged_rows(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p_short = pathlib.Path(td) / "short.csv"
            p_short.write_text("a,b,c\n1,2\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                common.load_csv(p_short)

            p_extra = pathlib.Path(td) / "extra.csv"
            p_extra.write_text("a,b\n1,2,3\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                common.load_csv(p_extra)

    def test_myrheim_meyer_dim_nan_and_small_r(self) -> None:
        self.assertTrue(math.isnan(via_b.myrheim_meyer_dim(float("nan"))))
        d_small = via_b.myrheim_meyer_dim(1e-8)
        self.assertTrue(d_small > 20.0)
        self.assertAlmostEqual(via_b.myrheim_meyer_r(d_small), 1e-8, delta=1e-12)

    def test_verify_real_field_rotation_wraps_phase(self) -> None:
        _, _, err = via_a.verify_real_field_rotation(np.array([0.4, 0.3, 0.2]), steps=500)
        self.assertLess(err, 1e-12)

    def test_require_nonneg_floor_rejects_negative(self) -> None:
        import scripts.generate_publication_assets as gpa

        self.assertEqual(gpa.require_nonneg_floor(0.0, "err", 1e-16), 1e-16)
        self.assertEqual(gpa.require_nonneg_floor(1e-5, "err", 1e-16), 1e-5)
        with self.assertRaises(ValueError):
            gpa.require_nonneg_floor(-1e-3, "err", 1e-16)


class TestOla4ProvenanceAndDocs(unittest.TestCase):
    def test_published_jsons_carry_v11_provenance(self) -> None:
        json_files = sorted(common.DATA_DIR.glob("*.json"))
        self.assertGreaterEqual(len(json_files), 6)
        for jf in json_files:
            payload = common.load_json(jf)
            self.assertEqual(payload.get("schema_version"), "1.1", f"{jf.name} missing schema_version=1.1")
            self.assertEqual(payload.get("crate_version"), "1.1.2", f"{jf.name} missing crate_version=1.1.2")

    def test_docs_and_citation_in_sync(self) -> None:
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        contrib = (ROOT / "CONTRIBUTING.md").read_text(encoding="utf-8")
        citation = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
        self.assertIn("143 interactive experiments", readme)
        self.assertNotIn("src/via_c_schwinger2f.rs", readme)
        self.assertIn("src/via_c_schwinger2f/", readme)
        self.assertIn("--require-hashes --no-deps -r requirements-ci.txt", contrib)
        self.assertIn("node scripts/build_wasm.mjs --require-wasm-opt", contrib)
        self.assertIn('date-released: "2026-12-16"', citation)


if __name__ == "__main__":
    unittest.main(verbosity=2)
