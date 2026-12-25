from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import pytest

from fakes import FakeProvider
from imaging._synth import to_bgr
from pipeline.test_engine import FULL, responder
from scriptmark import cli
from scriptmark.imaging.sheets import generate_layouts, render_sheet
from scriptmark.key import load_key
from scriptmark.llm.base import ProviderError
from scriptmark.llm.caching import CachingProvider
from scriptmark.pipeline import GradingEngine

DEMO_KEY = Path(__file__).resolve().parents[1] / "demo" / "keys" / "science_quiz.json"
KEY = load_key(DEMO_KEY)


def fake() -> FakeProvider:
    return FakeProvider(responder(KEY))


@pytest.fixture
def use_fake(monkeypatch: pytest.MonkeyPatch) -> FakeProvider:
    fp = fake()
    monkeypatch.setattr(cli, "build_provider", lambda settings: fp)
    return fp


@pytest.fixture
def sheet_png(tmp_path: Path) -> Path:
    p = tmp_path / "page1.png"
    cv2.imwrite(str(p), to_bgr(render_sheet(KEY, generate_layouts(KEY)[0])))
    return p


def test_text_prints_total(use_fake: FakeProvider, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    f = tmp_path / "a.txt"
    f.write_text("# comment\n" + "\n".join(f"{k}: {v}" for k, v in FULL.items() if "\n" not in v))
    assert cli.main(["text", "--key", str(DEMO_KEY), "--answers", str(f)]) == 0
    out = capsys.readouterr().out
    assert "Total:" in out and "Q1" in out


def test_text_json_answers_formats(use_fake: FakeProvider, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    f = tmp_path / "a.json"
    f.write_text(json.dumps([{"id": "Q1", "answer": "N"}, {"id": "q2", "answer": "B"}]))
    assert cli.main(["text", "--key", str(DEMO_KEY), "--answers", str(f), "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["key_title"] == KEY.title
    f.write_text(json.dumps({"Q1": "N"}))
    assert cli.main(["text", "--key", str(DEMO_KEY), "--answers", str(f)]) == 0


def test_text_via_replay_dir(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rec = tmp_path / "rec"
    answers = {"Q1": "N", "Q8": FULL["Q8"]}
    GradingEngine(CachingProvider(fake(), rec, mode="readwrite")).grade_text(KEY, answers)
    f = tmp_path / "a.json"
    f.write_text(json.dumps(answers))
    assert cli.main(["text", "--key", str(DEMO_KEY), "--answers", str(f), "--replay", str(rec)]) == 0
    assert "Total:" in capsys.readouterr().out


def test_bad_answers_line(use_fake: FakeProvider, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    f = tmp_path / "a.txt"
    f.write_text("nonsense without colon")
    assert cli.main(["text", "--key", str(DEMO_KEY), "--answers", str(f)]) == 1
    assert "expected" in capsys.readouterr().err


def test_grade_sheet_json(
    use_fake: FakeProvider, sheet_png: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store = tmp_path / "db" / "s.sqlite"
    code = cli.main(
        ["grade", "--key", str(DEMO_KEY), str(sheet_png), "--json", "--student", "Asha", "--store", str(store)]
    )
    assert code == 0
    cap = capsys.readouterr()
    data = json.loads(cap.out)
    assert data["mode"] == "template" and data["student_ref"] == "Asha"
    assert store.exists()


def test_grade_table_and_annotate(
    use_fake: FakeProvider, sheet_png: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "ann"
    assert cli.main(["grade", "--key", str(DEMO_KEY), str(sheet_png), "--annotate", str(out)]) == 0
    assert "Total:" in capsys.readouterr().out
    assert list(out.glob("*.png"))


def test_batch(use_fake: FakeProvider, sheet_png: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    scans = tmp_path / "scans"
    (scans / "Ben").mkdir(parents=True)
    (scans / "Ben" / "p1.png").write_bytes(sheet_png.read_bytes())
    (scans / "Cara.png").write_bytes(sheet_png.read_bytes())
    out = tmp_path / "out"
    assert cli.main(["batch", "--key", str(DEMO_KEY), "--scans", str(scans), "--out", str(out)]) == 0
    cap = capsys.readouterr()
    assert "2 script(s)" in cap.out and str(out) in cap.out
    assert "[1/2]" in cap.err
    assert (out / "summary.json").exists()


def test_sheet_writes_pdf(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    pdf = tmp_path / "sheets.pdf"
    assert cli.main(["sheet", "--key", str(DEMO_KEY), "--out", str(pdf)]) == 0
    assert pdf.read_bytes().startswith(b"%PDF")


def test_eval_golden(
    use_fake: FakeProvider, sheet_png: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    g = tmp_path / "golden"
    g.mkdir()
    (g / "p1.png").write_bytes(sheet_png.read_bytes())
    golden: list[dict[str, Any]] = [
        {"script": "s1", "pages": ["p1.png"], "transcriptions": {"Q1": "N"}, "teacher_marks": {"Q1": 2.0}}
    ]
    (g / "golden.json").write_text(json.dumps(golden))
    report = tmp_path / "r.md"
    assert cli.main(["eval", "--key", str(DEMO_KEY), "--golden", str(g), "--out", str(report)]) == 0
    assert report.read_text().strip()
    capsys.readouterr()
    assert cli.main(["eval", "--key", str(DEMO_KEY), "--golden", str(g), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["n_scripts"] == 1


def test_bad_key_path(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    assert cli.main(["sheet", "--key", str(tmp_path / "nope.json")]) == 1
    err = capsys.readouterr().err
    assert err.startswith("error:") and "Traceback" not in err


def test_provider_error_exit_3(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    def boom(settings: object) -> None:
        raise ProviderError("No API key for provider 'nvidia'")

    monkeypatch.setattr(cli, "build_provider", boom)
    f = tmp_path / "a.txt"
    f.write_text("Q1: N\nQ8: The moon reflects sunlight.")
    assert cli.main(["text", "--key", str(DEMO_KEY), "--answers", str(f)]) == 3
    assert "No API key" in capsys.readouterr().err


def test_text_rules_only_needs_no_api_key(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    for var in ("NVIDIA_API_KEY", "OPENAI_API_KEY", "SCRIPTMARK_API_KEY", "VISION_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    f = tmp_path / "a.txt"
    f.write_text("Q1: Newton\nQ2: B\nQ3: x = 3")
    assert cli.main(["text", "--key", str(DEMO_KEY), "--answers", str(f)]) == 0
    assert "Total: 7/24" in capsys.readouterr().out


def test_cli_provider_flag_uses_target_vendor_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NVIDIA_API_KEY", "nv-secret")
    monkeypatch.setenv("OPENAI_API_KEY", "oai-secret")
    monkeypatch.delenv("SCRIPTMARK_PROVIDER", raising=False)
    monkeypatch.delenv("SCRIPTMARK_API_KEY", raising=False)
    args = cli.build_parser().parse_args(["grade", "--key", str(DEMO_KEY), "--provider", "openai", "p.jpg"])
    s = cli._settings(args)
    assert s.provider == "openai"
    assert s.api_key is not None and s.api_key.get_secret_value() == "oai-secret"


def test_cli_bad_assessment_and_env_errors_exit_1(
    use_fake: FakeProvider,
    sheet_png: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    db = tmp_path / "s.sqlite"
    assert cli.main(["grade", "--key", str(DEMO_KEY), str(sheet_png), "--store", str(db), "--assessment", "NOPE"]) == 1
    assert "not found" in capsys.readouterr().err
    monkeypatch.setenv("SCRIPTMARK_TIMEOUT", "not-a-number")
    assert cli.main(["grade", "--key", str(DEMO_KEY), str(sheet_png)]) == 1
    assert "Invalid settings" in capsys.readouterr().err


def test_offline_without_recordings(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    f = tmp_path / "a.txt"
    f.write_text("Q1: N")
    assert cli.main(["text", "--key", str(DEMO_KEY), "--answers", str(f), "--offline"]) == 1
    assert "No demo recordings found" in capsys.readouterr().err


def test_argparse_error_exit_2() -> None:
    assert cli.main(["grade"]) == 2
