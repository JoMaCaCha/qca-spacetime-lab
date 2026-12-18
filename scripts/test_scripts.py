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
from typing import Any, cast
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
        self.assertEqual(mod.escape_ass_text("hi\n{\\b1}there"), "hi \\{\\\u2060b1\\}there")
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
            # Provide a valid 12-column CSV so verify_fss_datasets actually reaches and rejects the empty fits list (A-14)
            csv_header = "N,matter_mode,swap_acc,min_pair_swap,beta_c_main,chi_peak_main,binder_min_main,dmm_b0,dmm_b0_err,tau_b0,s_bhi,s_bneg\n"
            csv_rows = "".join(f"{n},Puro,0.5,0.1,0.06,5.0,-0.1,2.0,0.006,0.55,15.0,-8.0\n" for n in (20, 28, 36, 48, 64))
            (tmp_dir / "via_b_fss_20rep_summary.csv").write_text(csv_header + csv_rows, encoding="utf-8")
            (tmp_dir / "via_b_fss_fits.json").write_text(
                json.dumps({"via": "B-FSS", "sizes": [20, 28, 36, 48, 64], "fits": []}),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(AssertionError, r"Missing or incomplete fits list"):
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
        self.assertTrue(math.isnan(via_b.myrheim_meyer_dim(float("inf"))))
        self.assertTrue(math.isnan(via_b.myrheim_meyer_dim(float("-inf"))))
        self.assertAlmostEqual(via_b.myrheim_meyer_dim(np.float32(0.5)), 2.0, delta=1e-6)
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
        with (ROOT / "Cargo.toml").open("rb") as f:
            cargo_ver = tomllib.load(f)["package"]["version"]
        with (ROOT / "pyproject.toml").open("rb") as f:
            pyproj_ver = tomllib.load(f)["project"]["version"]
        citation = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
        self.assertEqual(pyproj_ver, cargo_ver, f"pyproject.toml ({pyproj_ver}) != Cargo.toml ({cargo_ver})")
        self.assertIn(f'version: "{cargo_ver}"', citation)

        json_files = sorted(common.DATA_DIR.glob("*.json"))
        self.assertGreaterEqual(len(json_files), 6)
        for jf in json_files:
            payload = common.load_json(jf)
            self.assertEqual(payload.get("schema_version"), "1.1", f"{jf.name} missing schema_version=1.1")
            self.assertEqual(payload.get("crate_version"), cargo_ver, f"{jf.name} missing crate_version={cargo_ver}")
            git_sha = payload.get("git_sha")
            self.assertTrue(isinstance(git_sha, str) and len(git_sha) >= 7, f"{jf.name} missing git_sha")
            rustc_ver = payload.get("rustc_version")
            self.assertTrue(
                isinstance(rustc_ver, str) and rustc_ver.strip() and rustc_ver.strip().lower() != "unknown",
                f"{jf.name} missing valid rustc_version: {rustc_ver!r}",
            )

    def test_docs_and_citation_in_sync(self) -> None:
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        contrib = (ROOT / "CONTRIBUTING.md").read_text(encoding="utf-8")
        citation = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
        self.assertIn("143 interactive experiments", readme)
        self.assertNotIn("src/via_c_schwinger2f.rs", readme)
        self.assertIn("src/via_c_schwinger2f/", readme)
        self.assertIn("--require-hashes --no-deps -r requirements-ci.txt", contrib)
        self.assertIn("node scripts/build_wasm.mjs --require-wasm-opt", contrib)
        self.assertIn('date-released: "2026-12-17"', citation)


class TestOla3AuditWave3(unittest.TestCase):
    def test_video_pipeline_m4_and_m16_hardening(self) -> None:
        mod = vpc
        if mod is None:
            raise unittest.SkipTest("videos_divulgacion/ is not present in this checkout")
        # M-16: /favicon.svg allowed in local lab server
        self.assertIn("/favicon.svg", mod.ALLOWED_LAB_EXACT)

        # M-4: leading dash and Windows reserved names rejected by validate_seg_id
        for bad in ("-flag", "--evil", "CON", "nul", "Com1", "lpt9"):
            with self.assertRaises(ValueError, msg=f"validate_seg_id accepted {bad!r}"):
                mod.validate_seg_id(bad)

        # M-4: 2-level FFmpeg filter path escaping includes '='
        esc = mod.escape_ffmpeg_filter_path("sub/a=b:c'd[0],e;f.ass")
        self.assertIn(r"\\=", esc)
        self.assertIn(r"\\:", esc)
        self.assertIn(r"\[", esc)

        # M-4: fail-closed numeric / bool / NaN / Inf validation
        for bad_num in (True, False, float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(ValueError):
                mod.hora(bad_num, ",")
            with self.assertRaises(ValueError):
                mod.cuadros(bad_num, 30)
            with self.assertRaises(ValueError):
                mod.resolve_subtitle_overlaps([{"inicio": 0.0, "fin": 1.0, "texto": "ok"}], bad_num)
        with self.assertRaises(ValueError):
            mod.build_loudnorm_filter({
                "input_i": True, "input_tp": -1.0, "input_lra": 5.0, "input_thresh": -20.0, "target_offset": 0.0
            })
        with self.assertRaises(ValueError):
            mod.build_audio_mix_graph(
                [{"id": "s1"}], {"s1": {"entrada": 0.0}}, [0.0], 5.0, con_musica=True, music_volume=float("nan")
            )

        # M-16: partir() splits long text when punctuation only appears inside min_parte of the edges
        edge_punct = "Hola, " + " ".join(f"termino{i}" for i in range(18))
        parts = mod.partir(edge_punct, edge_punct, max_subtitulo=60, min_parte=28)
        self.assertGreaterEqual(len(parts), 2, f"Expected fallback word split when punctuation is near edge: {parts}")
        self.assertTrue(all(len(pt) <= 60 for pt, _ in parts), f"Overlong chunk after edge-punct split: {parts}")

    def test_deterministic_svg_output_and_ci_filters(self) -> None:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        common.set_pub_style(plt)
        self.assertEqual(plt.rcParams.get("svg.hashsalt"), "qca-spacetime-lab")
        with tempfile.TemporaryDirectory() as td:
            p1 = pathlib.Path(td) / "a.svg"
            p2 = pathlib.Path(td) / "b.svg"
            for out_p in (p1, p2):
                fig, ax = plt.subplots(figsize=(3, 2))
                try:
                    ax.plot([0, 1, 2], [0, 1, 4], label="x^2")
                    ax.legend()
                    common.atomic_save_fig(fig, out_p)
                finally:
                    plt.close(fig)
            b1 = p1.read_bytes()
            b2 = p2.read_bytes()
            self.assertEqual(b1, b2, "SVG output with svg.hashsalt + Date=None must be byte-for-byte deterministic")
            self.assertNotIn(b"<dc:date>", b1)

        # A-14: ci.yml PYTHON filter covers docs/Cargo.toml/videos_divulgacion and smoke check runs under -O without bare assert
        ci_text = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        for pat in ("README\\.md$", "CONTRIBUTING\\.md$", "CITATION\\.cff$", "Cargo\\.toml$", "videos_divulgacion\\/"):
            self.assertIn(pat, ci_text, f"ci.yml PYTHON filter missing {pat}")
        self.assertIn("python3 -O -", ci_text)
        self.assertIn("invalid or missing provenance field", ci_text)


class TestOla4AuditWave4(unittest.TestCase):
    """Regression tests for Audit Wave 4 (P3): B-8 (_common.py), B-9 (Via B/C verifiers), B-11 (video boot probe)."""

    def test_b8_common_duplicate_csv_nan_json_and_file_mode(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = pathlib.Path(td)
            dup_csv = td_p / "dup.csv"
            dup_csv.write_text("a,b,a\n1,2,3\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                common.load_csv(dup_csv)

            nan_json = td_p / "nan.json"
            nan_json.write_text('{"x": NaN}\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Non-standard JSON"):
                common.load_json(nan_json)

            inf_json = td_p / "inf.json"
            inf_json.write_text('{"x": Infinity}\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Non-standard JSON"):
                common.load_json(inf_json)

        mode = common._default_file_mode()
        self.assertTrue(0 <= mode <= 0o666, f"unexpected file mode: {oct(mode)}")

    def test_b9_via_c_peschel_validation_and_via_b_dup_fits(self) -> None:
        from scripts import verify_via_b_causal_pt as vvb
        from scripts import verify_via_c_schwinger_exact as vvc

        for bad_n in (0, 1, 3, -2, True, False):
            with self.assertRaises(ValueError):
                vvc.exact_peschel_free_entropy(bad_n)
        s4 = vvc.exact_peschel_free_entropy(4)
        self.assertTrue(math.isfinite(s4) and s4 > 0.0)

        # Duplicate mode in via_b_fss_fits.json must be rejected cleanly
        with tempfile.TemporaryDirectory() as td:
            td_p = pathlib.Path(td)
            rows_csv = [
                "N,matter_mode,swap_acc,min_pair_swap,beta_c_main,chi_peak_main,binder_min_main,dmm_b0,dmm_b0_err,tau_b0,s_bhi,s_bneg"
            ]
            for n_val in (20, 28, 36, 48, 64):
                rows_csv.append(f"{n_val},Puro(Nf=0),0.5,0.2,0.12,{n_val:.1f},-0.3,2.01,0.01,0.6,10.0,-8.0")
            (td_p / "via_b_fss_20rep_summary.csv").write_text("\n".join(rows_csv) + "\n", encoding="utf-8")
            dup_entry = {
                "mode": "Puro(Nf=0)", "gamma_chi": 1.0, "r2_chi": 1.0,
                "dmm_inf": 2.01, "dmm_slope": 0.0, "beta_c_inf": 0.12,
                "min_swap": 0.5, "binder_min_64": -0.3,
            }
            (td_p / "via_b_fss_fits.json").write_text(
                json.dumps({"via": "B-FSS", "sizes": [20, 28, 36, 48, 64], "fits": [dup_entry, dup_entry, dup_entry, dup_entry]}),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(AssertionError, "Duplicate mode"):
                vvb.verify_fss_datasets(td_p)

    @unittest.skipIf(vpc is None, "videos_divulgacion/ is not present in this checkout")
    def test_b11_video_wait_wasm_ready_detects_fatal_banner(self) -> None:
        mod = vpc
        if mod is None:
            raise unittest.SkipTest("videos_divulgacion/ is not present in this checkout")

        class FakePage:
            def __init__(self, fatal_msg: str) -> None:
                self._fatal = fatal_msg
                self.waited = False

            def wait_for_function(self, _js: str, timeout: int = 15000) -> None:
                self.waited = True

            def evaluate(self, _js: str) -> str:
                return self._fatal

        ok_page = FakePage("")
        mod.wait_wasm_ready(ok_page)
        self.assertTrue(ok_page.waited)

        bad_page = FakePage("WASM init crashed")
        with self.assertRaisesRegex(RuntimeError, "fatal-banner"):
            mod.wait_wasm_ready(bad_page)

    def test_wave1_crit01_no_unguarded_video_imports(self) -> None:
        """CRIT-01: test_scripts.py must never import untracked videos_divulgacion unconditionally."""
        import ast

        src = pathlib.Path(__file__).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=__file__)
        guarded_nodes: set[int] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Try):
                catches_import = any(
                    (
                        h.type is None
                        or (isinstance(h.type, ast.Name) and h.type.id in {"ImportError", "ModuleNotFoundError"})
                        or (
                            isinstance(h.type, ast.Tuple)
                            and any(
                                isinstance(el, ast.Name) and el.id in {"ImportError", "ModuleNotFoundError"}
                                for el in h.type.elts
                            )
                        )
                    )
                    for h in node.handlers
                )
                if catches_import:
                    for sub in node.body:
                        for inner in ast.walk(sub):
                            guarded_nodes.add(id(inner))

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "video_pipeline_common" or alias.name.startswith("videos_divulgacion"):
                        self.assertIn(
                            id(node),
                            guarded_nodes,
                            f"Unguarded import of {alias.name!r} at line {node.lineno} breaks CI checkouts",
                        )
            elif isinstance(node, ast.ImportFrom):
                mod_name = node.module or ""
                if mod_name == "video_pipeline_common" or mod_name.startswith("videos_divulgacion"):
                    self.assertIn(
                        id(node),
                        guarded_nodes,
                        f"Unguarded from-import of {mod_name!r} at line {node.lineno} breaks CI checkouts",
                    )

        # Also verify test_b11_video_wait_wasm_ready_detects_fatal_banner skips cleanly when vpc is None
        orig_vpc = globals()["vpc"]
        try:
            globals()["vpc"] = None
            with self.assertRaises(unittest.SkipTest):
                self.test_b11_video_wait_wasm_ready_detects_fatal_banner()
        finally:
            globals()["vpc"] = orig_vpc

    def test_wave2_high14_via_c_primary_and_cft_duplicates(self) -> None:
        """HIGH-14a: verify_via_c_schwinger_exact must validate via_c_schwinger2f.csv, via_c_resumen.json, and reject duplicate N_r."""
        # 1. Committed repository artifacts must pass both helpers cleanly
        data_dir = ROOT / "datos_investigacion"
        n_rows, max_err = via_c.verify_cft_scaling_csv(data_dir / "via_c_cft_scaling.csv")
        self.assertGreaterEqual(n_rows, 4)
        self.assertLess(max_err, 1e-5)
        via_c.verify_via_c_primary_artifacts(data_dir)

        # 2. Duplicate N_r in via_c_cft_scaling.csv must be rejected
        with tempfile.TemporaryDirectory() as td:
            td_p = pathlib.Path(td)
            cft_lines = (data_dir / "via_c_cft_scaling.csv").read_text(encoding="utf-8").strip().splitlines()
            dup_csv = td_p / "via_c_cft_scaling.csv"
            dup_csv.write_text("\n".join(cft_lines + [cft_lines[1]]) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(AssertionError, "Duplicate N_r"):
                via_c.verify_cft_scaling_csv(dup_csv)

        # 3. Missing via_c_schwinger2f.csv or via_c_resumen.json must be rejected
        with tempfile.TemporaryDirectory() as td:
            td_p = pathlib.Path(td)
            with self.assertRaisesRegex(AssertionError, "via_c_schwinger2f.csv"):
                via_c.verify_via_c_primary_artifacts(td_p)

            (td_p / "via_c_schwinger2f.csv").write_text(
                (data_dir / "via_c_schwinger2f.csv").read_text(encoding="utf-8"),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(AssertionError, "via_c_resumen.json"):
                via_c.verify_via_c_primary_artifacts(td_p)

    @unittest.skipIf(vpc is None, "videos_divulgacion/ is not present in this checkout")
    def test_wave2_high14_favicon_exact_route(self) -> None:
        """HIGH-14b: /favicon.svg must resolve to favicon.svg, not index.html."""
        mod = vpc
        if mod is None:
            raise unittest.SkipTest("videos_divulgacion/ is not present in this checkout")
        with tempfile.TemporaryDirectory() as td:
            td_p = pathlib.Path(td)
            (td_p / "index.html").write_text("<html></html>", encoding="utf-8")
            (td_p / "favicon.svg").write_text("<svg></svg>", encoding="utf-8")
            handler = object.__new__(mod._AllowlistedLabHandler)
            handler.directory = str(td_p)
            fav_path = handler._resolve_allowed_fs_path("/favicon.svg")
            idx_path = handler._resolve_allowed_fs_path("/")
            self.assertIsNotNone(fav_path)
            self.assertIsNotNone(idx_path)
            if fav_path is None or idx_path is None:
                self.fail("Expected non-None resolved paths for /favicon.svg and /")
            self.assertEqual(fav_path.name, "favicon.svg")
            self.assertEqual(idx_path.name, "index.html")

    def test_wave3_med01_rejects_directory_and_junction_targets(self) -> None:
        """MED-01: _reject_symlink_target_and_parent must reject directories and NTFS junctions."""
        import unittest.mock as mock

        with tempfile.TemporaryDirectory() as td:
            td_p = pathlib.Path(td)
            sub_dir = td_p / "existing_dir"
            sub_dir.mkdir()
            with self.assertRaisesRegex(ValueError, "directory"):
                common._reject_symlink_target_and_parent(sub_dir)

            f_path = td_p / "ok.txt"
            f_path.write_text("ok", encoding="utf-8")
            # Simulate a junction via _is_symlink_or_junction returning True on parent
            orig_fn = common._is_symlink_or_junction
            with mock.patch.object(
                common,
                "_is_symlink_or_junction",
                side_effect=lambda p: p == td_p or orig_fn(p),
            ):
                with self.assertRaisesRegex(ValueError, "symlink or junction"):
                    common._reject_symlink_target_and_parent(f_path)

    def test_wave3_med19_via_b_mandatory_companions_and_numeric_dedup(self) -> None:
        """MED-19: verify_wl_and_large_nf must require companion CSVs and deduplicate numeric beta keys."""
        data_dir = ROOT / "datos_investigacion"
        # Full committed repository must pass cleanly
        via_b.verify_wl_and_large_nf(data_dir)

        with tempfile.TemporaryDirectory() as td:
            td_p = pathlib.Path(td)
            # Copy all required files except one mandatory companion CSV
            required = [
                "via_b_wl_multiseed.csv",
                "via_b_large_nf_fss.csv",
                "via_b_wl_multicanonical.csv",
                "via_b_matter_mass_nf.csv",
                "via_b_fss_20rep_full.csv",
                "via_b_causal_pt_scaling.csv",
                "via_b_causal_pt_full.csv",
            ]
            for name in required[:-1]:
                (td_p / name).write_text((data_dir / name).read_text(encoding="utf-8"), encoding="utf-8")
            with self.assertRaisesRegex(AssertionError, "Missing mandatory Pathway B companion dataset"):
                via_b.verify_wl_and_large_nf(td_p)

            # Now copy the last companion CSV with a numerically duplicate beta ("0.0" vs "0.00000")
            lines = (data_dir / required[-1]).read_text(encoding="utf-8").strip().splitlines()
            hdr = lines[0].split(",")
            beta_idx = hdr.index("beta")
            dup_cols = lines[1].split(",")
            dup_cols[beta_idx] = f"{float(dup_cols[beta_idx]):.6f}"
            (td_p / required[-1]).write_text("\n".join(lines + [",".join(dup_cols)]) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(AssertionError, "Duplicate key"):
                via_b.verify_wl_and_large_nf(td_p)

    @unittest.skipIf(vpc is None, "videos_divulgacion/ is not present in this checkout")
    def test_wave3_med05_video_pipeline_guards_and_mime_map(self) -> None:
        """MED-05: video_pipeline_common enforces strict timeline/graph/ffmpeg guards and JS/WASM MIME types."""
        mod = vpc
        if mod is None:
            raise unittest.SkipTest("videos_divulgacion/ is not present in this checkout")

        # 1. Explicit MIME map covers JS/MJS/WASM/SVG on Windows registries
        self.assertIn("javascript", mod._AllowlistedLabHandler.extensions_map[".js"])
        self.assertIn("javascript", mod._AllowlistedLabHandler.extensions_map[".mjs"])
        self.assertEqual(mod._AllowlistedLabHandler.extensions_map[".wasm"], "application/wasm")
        self.assertEqual(mod._AllowlistedLabHandler.extensions_map[".svg"], "image/svg+xml")

        # 2. compute_timeline rejects overlapping interior xfade (2*transicion >= dur[1]) and NaN on 1 seg
        segs3 = [{"id": "s1"}, {"id": "s2"}, {"id": "s3"}]
        tiempos3 = {"s1": {"duracion": 3.0}, "s2": {"duracion": 1.0}, "s3": {"duracion": 3.0}}
        with self.assertRaisesRegex(ValueError, "interior|solapa"):
            mod.compute_timeline(segs3, tiempos3, transicion=0.5)
        with self.assertRaises(ValueError):
            mod.compute_timeline([{"id": "s1"}], {"s1": {"duracion": 2.0}}, transicion=float("nan"))

        # 3. build_xfade_graph and build_audio_mix_graph reject empty lists and bad segment IDs
        with self.assertRaises(ValueError):
            mod.build_xfade_graph([], [], 0.5, 5.0)
        with self.assertRaises(ValueError):
            mod.build_xfade_graph([{"id": "../evil"}], [0.0], 0.5, 5.0)
        with self.assertRaises(ValueError):
            mod.build_audio_mix_graph([], {}, [], 5.0, con_musica=False)
        with self.assertRaises(ValueError):
            mod.build_audio_mix_graph(
                [{"id": "../evil"}], {"../evil": {"entrada": 0.0}}, [0.0], 5.0, con_musica=False,
            )

        # 4. ffmpeg_mjpeg_pipe validates fps/crf/preset before launching ffmpeg
        with tempfile.TemporaryDirectory() as td:
            out_mp4 = pathlib.Path(td) / "out.mp4"
            with self.assertRaises(ValueError):
                with mod.ffmpeg_mjpeg_pipe(out_mp4, fps=0):
                    pass
            with self.assertRaises(ValueError):
                with mod.ffmpeg_mjpeg_pipe(out_mp4, fps=30, preset="evil;rm"):
                    pass
            with self.assertRaises(ValueError):
                with mod.ffmpeg_mjpeg_pipe(out_mp4, fps=30, crf=99):
                    pass

    def test_wave4_low04_csv_empty_header_and_lin_fit_extreme_bool(self) -> None:
        """LOW-04: load_csv rejects empty/whitespace headers; lin_fit_r2 rejects bools and scales 1e308 safely."""
        with tempfile.TemporaryDirectory() as td:
            td_p = pathlib.Path(td)
            p_empty = td_p / "empty_hdr.csv"
            p_empty.write_text("a,,b\n1,2,3\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Duplicate or empty CSV header"):
                common.load_csv(p_empty)

            p_ws = td_p / "ws_hdr.csv"
            p_ws.write_text("a,   ,b\n1,2,3\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Duplicate or empty CSV header"):
                common.load_csv(p_ws)

        a_b, b_b, r2_b = common.lin_fit_r2([True, False], [1.0, 2.0])
        self.assertTrue(math.isnan(a_b) and math.isnan(b_b) and math.isnan(r2_b))

        # Extreme 1e308 values (sum = 2.5e308 > DBL_MAX) must not overflow mean computation
        a_hi, b_hi, r2_hi = common.lin_fit_r2([1.0e308, 1.5e308], [0.5e308, 0.75e308])
        self.assertTrue(math.isfinite(a_hi) and math.isfinite(b_hi) and math.isfinite(r2_hi))
        self.assertAlmostEqual(b_hi, 0.5, places=9)
        self.assertAlmostEqual(r2_hi, 1.0, places=9)

    @unittest.skipIf(vpc is None, "videos_divulgacion/ is not present in this checkout")
    def test_wave4_low06_dividir_subtitulo_no_sentinel_and_strict_len(self) -> None:
        """LOW-06: dividir_subtitulo_seguro has no in-band sentinel collision and enforces max_len."""
        mod = vpc
        if mod is None:
            raise unittest.SkipTest("videos_divulgacion/ is not present in this checkout")
        tricky = " ".join(["\x00DONE\x00texto"] * 12)
        lines = mod.dividir_subtitulo_seguro(tricky, max_len=40)
        self.assertGreaterEqual(len(lines), 3)
        self.assertEqual(" ".join(lines), tricky)
        self.assertTrue(all(len(ln) <= 40 for ln in lines), f"Line exceeded max_len=40: {lines}")

    @unittest.skipIf(vpc is None, "videos_divulgacion/ is not present in this checkout")
    def test_ola2_m04_video_pipeline_hardening(self) -> None:
        """Ola 2 (M-04): contact sheet guards, atomic_write_text dir guard, MAX_MUSIC_DURATION_S, and pipe cleanup."""
        from unittest import mock

        mod = vpc
        if mod is None:
            raise unittest.SkipTest("videos_divulgacion/ is not present in this checkout")

        with tempfile.TemporaryDirectory() as td:
            td_p = pathlib.Path(td)
            tmp_dir = td_p / "tmp"
            tmp_dir.mkdir()
            dummy_mp4 = td_p / "in.mp4"
            dummy_mp4.write_bytes(b"")

            # 1. render_contact_sheet rejects traversal seg id, non-finite inputs, and directory destination
            out_jpg = td_p / "sheet.jpg"
            with self.assertRaises(ValueError):
                mod.render_contact_sheet(td_p, tmp_dir, [{"id": "../evil"}], [0.0], [2.0], 2.0, dummy_mp4, out_jpg)
            with self.assertRaises(ValueError):
                mod.render_contact_sheet(td_p, tmp_dir, [{"id": "s1"}], [float("nan")], [2.0], 2.0, dummy_mp4, out_jpg)
            with self.assertRaises(ValueError):
                mod.render_contact_sheet(
                    td_p, tmp_dir, [{"id": "s1"}], [0.0], [2.0], 2.0, dummy_mp4, out_jpg, sample_frac=1.5,
                )
            existing_dir = td_p / "dir_target"
            existing_dir.mkdir()
            with self.assertRaisesRegex(ValueError, "directory"):
                mod.render_contact_sheet(td_p, tmp_dir, [{"id": "s1"}], [0.0], [2.0], 2.0, dummy_mp4, existing_dir)

            # 2. atomic_write_text refuses directory destinations and writes UTF-8 LF cleanly
            with self.assertRaisesRegex(ValueError, "directory"):
                mod.atomic_write_text(existing_dir, "nope")
            ok_txt = td_p / "ok.srt"
            mod.atomic_write_text(ok_txt, "1\n00:00:00,000 --> 00:00:01,000\nHola\n")
            self.assertEqual(ok_txt.read_text(encoding="utf-8"), "1\n00:00:00,000 --> 00:00:01,000\nHola\n")

            # 3. render_master_audio enforces MAX_MUSIC_DURATION_S before invoking musica.py
            with self.assertRaisesRegex(ValueError, "out of range"):
                mod.render_master_audio(
                    td_p, tmp_dir, [{"id": "s1"}], {"s1": {"entrada": 0.0}}, [0.0],
                    mod.MAX_MUSIC_DURATION_S + 10.0, con_musica=True,
                )

            # 4. ffmpeg_mjpeg_pipe cleans up .tmp.mp4 if subprocess.Popen fails to launch
            pipe_out = td_p / "pipe.mp4"
            with mock.patch.object(mod.subprocess, "Popen", side_effect=FileNotFoundError("no ffmpeg")):
                with self.assertRaises(FileNotFoundError):
                    with mod.ffmpeg_mjpeg_pipe(pipe_out, fps=30):
                        pass
            leftover = list(td_p.glob("*.tmp.mp4"))
            self.assertEqual(leftover, [], f"ffmpeg_mjpeg_pipe leaked temp file on Popen failure: {leftover}")

        # 5. Video scripts use attach_fatal_pageerror, atomic_write_text for .srt, and duration cap in musica.py
        v2_ren = ROOT / "videos_divulgacion" / "video2_tres_vias_investigacion" / "renderizar.py"
        if v2_ren.exists():
            self.assertIn("attach_fatal_pageerror", v2_ren.read_text(encoding="utf-8"))
        for montar_rel in (
            "videos_divulgacion/video1_qca_spacetime_lab/montar.py",
            "videos_divulgacion/video2_tres_vias_investigacion/montar.py",
            "videos_estudio/defensa_oral_via_a/montar.py",
        ):
            mp = ROOT / montar_rel
            if mp.exists():
                self.assertIn("vpc.atomic_write_text(srt_out", mp.read_text(encoding="utf-8"))
        def_mus = ROOT / "videos_estudio" / "defensa_oral_via_a" / "musica.py"
        if def_mus.exists():
            self.assertIn("MAX_DURACION_S", def_mus.read_text(encoding="utf-8"))
        def_ren = ROOT / "videos_estudio" / "defensa_oral_via_a" / "renderizar.py"
        if def_ren.exists():
            self.assertIn("attach_fatal_pageerror", def_ren.read_text(encoding="utf-8"))
        def_nar = ROOT / "videos_estudio" / "defensa_oral_via_a" / "narrar.py"
        if def_nar.exists():
            src_nar = def_nar.read_text(encoding="utf-8")
            self.assertIn("atomic_write_json", src_nar)
            self.assertIn("TemporaryDirectory", src_nar)

    def test_ola4_p3_common_junction_and_video_bool_bilingual_guards(self) -> None:
        """Ola 4 (4.1.8d): _common uses _is_symlink_or_junction; video pipeline checks EN/ES HUD and rejects JSON bools."""
        common_src = (ROOT / "scripts" / "_common.py").read_text(encoding="utf-8")
        self.assertNotIn("path.parent.is_symlink()", common_src)
        self.assertNotIn("target.parent.is_symlink()", common_src)
        self.assertIn("_is_symlink_or_junction(path.parent)", common_src)
        self.assertIn("_is_symlink_or_junction(target.parent)", common_src)

        if vpc is not None:
            vpc_src = (ROOT / "videos_divulgacion" / "video_pipeline_common.py").read_text(encoding="utf-8")
            self.assertIn("Cargando", vpc_src)
            self.assertIn("Loading", vpc_src)
            with self.assertRaises(ValueError):
                vpc.compute_timeline([{"id": "s1"}], {"s1": {"duracion": True}}, transicion=0.0)
            with self.assertRaises(ValueError):
                vpc.collect_subtitles(
                    [{"id": "s1"}],
                    {"s1": {"subtitulos": [{"inicio": False, "fin": 1.0, "texto": "hi"}]}},
                    [0.0],
                    2.0,
                )

    def test_ola1_sec03_common_dotdot_and_temp_symlink_guards(self) -> None:
        """SEC-03: _reject_symlink_target_and_parent must reject '..' traversal and intermediate symlinks outside ROOT, and unlink errors must not mask original write failures."""
        import os
        import unittest.mock as mock

        # 1. '..' component inside ROOT must be rejected before abspath() collapses it
        dotdot_path = ROOT / "figuras_publicacion" / "symdir" / ".." / "out.tex"
        with self.assertRaisesRegex(ValueError, r"\.\."):
            common._reject_symlink_target_and_parent(dotdot_path)

        # 2. Intermediate symlink/junction under tempdir (outside ROOT) must be rejected
        with tempfile.TemporaryDirectory() as td:
            td_p = pathlib.Path(td)
            sym_dir = td_p / "symdir"
            nested = sym_dir / "sub" / "file.txt"
            orig_check = common._is_symlink_or_junction

            def fake_symlink(p: pathlib.Path) -> bool:
                return pathlib.Path(os.path.abspath(str(p))) == pathlib.Path(os.path.abspath(str(sym_dir))) or orig_check(p)

            with mock.patch.object(common, "_is_symlink_or_junction", side_effect=fake_symlink):
                with self.assertRaisesRegex(ValueError, "symlink or junction"):
                    common._reject_symlink_target_and_parent(nested)

            # 3. atomic_write_text must preserve original exception if cleanup unlink raises PermissionError
            target = td_p / "fail.txt"
            with mock.patch.object(common, "_replace_with_retry", side_effect=RuntimeError("original replace failure")):
                with mock.patch.object(pathlib.Path, "unlink", side_effect=PermissionError("locked tmp")):
                    with self.assertRaisesRegex(RuntimeError, "original replace failure"):
                        common.atomic_write_text(target, "hello\n")

    def test_ola2_common_int_bool_dup_json_guards(self) -> None:
        """Ola 2 (BUG-12): require_finite rejects np.bool_, parse_int preserves >2^53 ints & rejects 16.0000005, load_json rejects duplicate keys."""
        with self.assertRaises(ValueError):
            common.require_finite(cast(Any, np.bool_(True)), "flag")
        with self.assertRaises(ValueError):
            common.parse_int(cast(Any, np.bool_(False)), "flag_i")

        big_int = (1 << 53) + 1
        self.assertEqual(common.parse_int(str(big_int), "big"), big_int)
        self.assertEqual(common.parse_int(big_int, "big_raw"), big_int)
        self.assertEqual(common.parse_int("16.0", "exact_float_str"), 16)
        with self.assertRaises(ValueError):
            common.parse_int("16.0000005", "near_int")
        with self.assertRaises(ValueError):
            common.parse_int(16.0000005, "near_int_f")

        with tempfile.TemporaryDirectory() as td:
            p_dup = pathlib.Path(td) / "dup.json"
            p_dup.write_text('{"a": 1, "a": 2}\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Duplicate JSON key"):
                common.load_json(p_dup)

            p_nested = pathlib.Path(td) / "nested_dup.json"
            p_nested.write_text('{"outer": {"k": 1, "k": 2}}\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Duplicate JSON key"):
                common.load_json(p_nested)

    def test_wave3_p2_common_security_via_a_and_video_lockfile(self) -> None:
        """Wave 3 (P2-7, P2-8, P2-11): lin_fit_r2 scaling, parse_int DoS guard, bounded reads, s4_pass_n4 & requirements-video.txt."""
        import re
        import time
        import tomllib

        # 1. P2-7: lin_fit_r2 handles extreme 1e308 coordinates without overflow to NaN
        intercept, slope, r2 = common.lin_fit_r2([1.5e308, -1.5e308, 1.5e308], [3.0, -3.0, 3.0])
        self.assertTrue(math.isfinite(slope) and math.isfinite(intercept) and math.isfinite(r2))
        self.assertAlmostEqual(r2, 1.0, places=12)
        self.assertAlmostEqual(intercept, 0.0, places=12)
        self.assertAlmostEqual(slope, 2.0e-308, delta=1e-318)

        # 2. P2-7: parse_int rejects huge exponent strings fast without Decimal->int DoS
        t0 = time.monotonic()
        with self.assertRaises(ValueError):
            common.parse_int("1e9999999", "dos_int")
        self.assertLess(time.monotonic() - t0, 0.5)
        self.assertEqual(common.parse_int("0e9999999", "zero_exp"), 0)

        # 3. P2-7: load_csv / load_json enforce max_bytes cap and regular-file check
        with tempfile.TemporaryDirectory() as td:
            td_p = pathlib.Path(td)
            big_csv = td_p / "big.csv"
            big_csv.write_text("a,b\n" + "1,2\n" * 100, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "oversized dataset"):
                common.load_csv(big_csv, max_bytes=32)

            big_json = td_p / "big.json"
            big_json.write_text('{"x": "' + "a" * 128 + '"}\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "oversized dataset"):
                common.load_json(big_json, max_bytes=32)

            with self.assertRaisesRegex(ValueError, "non-regular file"):
                common.load_json(td_p)

        # 4. P2-8: via_a_resumen.json includes s4_pass_n4 == 1
        via_a_json = common.load_json(ROOT / "datos_investigacion" / "via_a_resumen.json")
        self.assertIn("s4_pass_n4", via_a_json)
        s4_pass = via_a_json["s4_pass_n4"]
        if not isinstance(s4_pass, (int, float, str)):
            self.fail(f"Expected int/float/str for s4_pass_n4, got {s4_pass!r}")
        self.assertEqual(common.parse_int(s4_pass, "s4_pass_n4"), 1)

        # 5. P2-11: requirements-video.txt exists, every entry is hash-pinned, and matches pyproject.toml [video]
        pyproj = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        video_reqs = pyproj["project"]["optional-dependencies"]["video"]
        req_vid = (ROOT / "requirements-video.txt").read_text(encoding="utf-8")
        pins: dict[str, str] = {}
        cur_pkg: str | None = None
        hash_counts: dict[str, int] = {}
        for line in req_vid.splitlines():
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            m = re.match(r"^([A-Za-z0-9_.-]+)==([^\\\s]+)", s)
            if m:
                cur_pkg = m.group(1).lower().replace("_", "-")
                pins[cur_pkg] = m.group(2)
                hash_counts[cur_pkg] = 0
            elif s.startswith("--hash=sha256:") and cur_pkg is not None:
                hash_counts[cur_pkg] += 1
        self.assertGreaterEqual(len(pins), 10)
        for pkg, cnt in hash_counts.items():
            self.assertGreater(cnt, 0, f"{pkg} in requirements-video.txt must have sha256 hashes")
        for spec in video_reqs:
            m = re.match(r"^([A-Za-z0-9_.-]+)==(.+)$", spec.strip())
            self.assertIsNotNone(m, f"pyproject.toml video dep must be pinned with ==: {spec!r}")
            assert m is not None
            pkg = m.group(1).lower().replace("_", "-")
            self.assertIn(pkg, pins, f"{pkg} missing from requirements-video.txt")
            self.assertEqual(pins[pkg], m.group(2), f"Version drift for {pkg} in requirements-video.txt")

    def test_wave4_p3_verifiers_assets_and_video_pipelines(self) -> None:
        """Wave 4 (P3-3, P1-10, P2-12): exact 1-loop RG factor, TDVP & FSS full-vs-summary checks, duplicate-mode guard, and video pipelines."""
        import importlib.util
        import wave

        from scripts import generate_publication_assets as gpa

        # 1. P3-3 (Via C): exact 1-loop QED RG factor matches published summary and TDVP check rejects tampering
        rg_exact = via_c.exact_qed_1loop_photon_rg_factor()
        scaling_json = common.load_json(ROOT / "datos_investigacion" / "via_c_scaling_resumen.json")
        self.assertLess(abs(rg_exact - common.require_finite(scaling_json["rg_factor_3d_phot"], "rg")), 1e-4)

        tdvp_path = ROOT / "datos_investigacion" / "via_c_tdvp_resumen.json"
        via_c.verify_via_c_tdvp_summary(tdvp_path)
        tdvp_bad = dict(common.load_json(tdvp_path))
        tdvp_bad["mismatch_LC_J0"] = float(tdvp_bad["mismatch_LC_J0"]) + 0.05
        with tempfile.TemporaryDirectory() as td_tdvp:
            bad_tdvp_path = pathlib.Path(td_tdvp) / "via_c_tdvp_resumen.json"
            common.atomic_write_text(bad_tdvp_path, json.dumps(tdvp_bad) + "\n")
            with self.assertRaisesRegex(AssertionError, "mismatch_LC_J0"):
                via_c.verify_via_c_tdvp_summary(bad_tdvp_path)

        # 2. P3-3 (Via B): FSS full-vs-summary parity passes on repo data and rejects tampered summary
        data_dir = ROOT / "datos_investigacion"
        summary_rows = common.load_csv(data_dir / "via_b_fss_20rep_summary.csv")
        by_mode: dict[str, list[dict[str, float]]] = {}
        for row in summary_rows:
            num_row = {k: common.require_finite(v, f"summary.{k}") for k, v in row.items() if k != "matter_mode"}
            by_mode.setdefault(row["matter_mode"], []).append(num_row)
        self.assertEqual(via_b.verify_fss_full_vs_summary(data_dir, by_mode), 20)

        bad_by_mode = {m: [dict(r) for r in rows] for m, rows in by_mode.items()}
        first_mode = next(iter(bad_by_mode))
        bad_by_mode[first_mode][0]["swap_acc"] = 0.9999
        with self.assertRaisesRegex(AssertionError, "swap mismatch"):
            via_b.verify_fss_full_vs_summary(data_dir, bad_by_mode)

        # 3. P3-3 (generate_publication_assets): duplicate mode keys rejected
        ok_idx = gpa.index_unique_fits_by_mode([{"mode": "Puro", "a": 1}, {"mode": "Ising", "a": 2}])
        self.assertEqual(set(ok_idx.keys()), {"Puro", "Ising"})
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            gpa.index_unique_fits_by_mode([{"mode": "Puro"}, {"mode": "Puro"}])

        # 4. P1-10 / P2-12 / P3-3 (local video pipelines, guarded when videos_divulgacion/ is absent)
        if vpc is not None:
            esc = vpc.escape_ass_text(r"a \N b \n c \h d \\N")
            for seq in (r"\N", r"\n", r"\h"):
                self.assertNotIn(seq, esc, f"ASS escape sequence {seq!r} leaked in {esc!r}")
            self.assertIn("\\\u2060N", esc)
            self.assertIn("\\\u2060n", esc)
            self.assertIn("\\\u2060h", esc)

            packed = [
                {"inicio": 4.94 + i * 0.01, "fin": 4.95 + i * 0.01, "texto": f"cue {i}"}
                for i in range(5)
            ]
            resolved = vpc.resolve_subtitle_overlaps(packed, total=5.0)
            self.assertEqual(len(resolved), 5, "resolve_subtitle_overlaps must not drop jammed cues")
            prev_fin = 0.0
            for c in resolved:
                self.assertGreaterEqual(c["inicio"], prev_fin - 1e-9)
                self.assertGreater(c["fin"], c["inicio"])
                self.assertLessEqual(c["fin"], 5.0 + 1e-9)
                prev_fin = c["fin"]

            with tempfile.TemporaryDirectory() as td:
                td_p = pathlib.Path(td)
                dir_dst = td_p / "dir_dst"
                dir_dst.mkdir()
                out_bin = td_p / "blob.bin"
                vpc.atomic_write_bytes(out_bin, b"\x00\x01ok")
                self.assertEqual(out_bin.read_bytes(), b"\x00\x01ok")
                with self.assertRaisesRegex(ValueError, "directory"):
                    vpc.atomic_write_bytes(dir_dst, b"nope")

                out_wav = td_p / "tone.wav"
                with vpc.atomic_write_wav_stream(out_wav, sample_rate=48000, nchannels=2, sampwidth=2) as wf:
                    wf.writeframes(b"\x00\x00\x00\x00" * 16)
                with wave.open(str(out_wav), "rb") as wr:
                    self.assertEqual((wr.getnchannels(), wr.getsampwidth(), wr.getframerate(), wr.getnframes()), (2, 2, 48000, 16))
                with self.assertRaisesRegex(ValueError, "directory"):
                    with vpc.atomic_write_wav_stream(dir_dst, sample_rate=48000):
                        pass

                v1_dir = ROOT / "videos_divulgacion" / "video1_qca_spacetime_lab"
                if v1_dir.exists():
                    ren_src = (v1_dir / "renderizar.py").read_text(encoding="utf-8")
                    self.assertIn(".then((ok) => Boolean(ok))", ren_src)
                    self.assertNotIn(".then(() => true)", ren_src)
                    tarjetas_src = (v1_dir / "tarjetas.html").read_text(encoding="utf-8")
                    self.assertNotIn("139 experimentos", tarjetas_src)
                    self.assertIn("143 experimentos", tarjetas_src)
                    guion_src = (v1_dir / "guion.json").read_text(encoding="utf-8")
                    self.assertNotIn("139 experimentos", guion_src)
                    self.assertIn("143 experimentos", guion_src)

                    spec = importlib.util.spec_from_file_location("v1_musica_test", v1_dir / "musica.py")
                    self.assertIsNotNone(spec)
                    assert spec is not None and spec.loader is not None
                    mod_m = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(mod_m)
                    short_wav = td_p / "short.wav"
                    mod_m.sintetizar(2.0, short_wav)
                    with wave.open(str(short_wav), "rb") as wr:
                        self.assertEqual(wr.getnframes(), 96000)

    def test_cross_platform_svg_diamond_marker_has_no_signed_zero(self) -> None:
        """Cross-platform parity: publication SVGs use rotation-free DIAMOND_MARKER without '-0' drift."""
        from scripts import generate_publication_assets as gpa

        gpa_src = (ROOT / "scripts" / "generate_publication_assets.py").read_text(encoding="utf-8")
        self.assertIn("DIAMOND_MARKER", gpa_src)
        self.assertNotIn('"D:"', gpa_src)
        self.assertNotIn('"D",', gpa_src)
        verts = np.asarray(gpa.DIAMOND_MARKER.vertices, dtype=np.float64)
        self.assertEqual(verts.shape, (5, 2))
        coords: list[float] = verts.ravel().tolist()
        for coord in coords:
            if coord == 0.0:
                self.assertGreater(math.copysign(1.0, coord), 0.0, "DIAMOND_MARKER vertex must use +0.0")
        fig_b = (ROOT / "figuras_publicacion" / "fig_via_b.svg").read_text(encoding="utf-8")
        fig_c = (ROOT / "figuras_publicacion" / "fig_via_c.svg").read_text(encoding="utf-8")
        self.assertIn("M 0 2.75", fig_b)
        self.assertIn("M 0 2.6", fig_c)


if __name__ == "__main__":
    unittest.main(verbosity=2)
