"""Generate synthetic handwritten exam scripts for the offline demo and the evaluation baseline.

Writes, for the demo key ``demo/keys/science_quiz.json``:

* ``demo/scans/<student>/page_<n>.jpg`` — template answer sheets filled in with an OFL handwriting font,
  then "photographed" (perspective, background, uneven light, blur, noise, JPEG);
* ``demo/scans/ishaan/page_1.jpg`` — one script on plain lined paper (whole-page mode);
* ``demo/golden/golden.json`` — true transcriptions and the teacher's marks for every answer;
* ``demo/sheets/science_quiz_sheets.pdf`` — the blank printable answer sheets.

The data is synthetic. It exists so the pipeline can be demonstrated and regression-tested without real
student data; real scripts marked by a teacher replace it for the pilot evaluation.

Usage: ``python scripts/make_demo_data.py`` (deterministic: fixed random seed).
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from scriptmark.imaging.sheets import BOX_HEADER, LINE_HEIGHT, generate_layouts, render_sheet, render_sheets_pdf
from scriptmark.key import load_key

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "demo"
FONTS = DEMO / "fonts"
KEY_PATH = DEMO / "keys" / "science_quiz.json"


@dataclass
class Student:
    slug: str
    name: str
    font: str
    ink: tuple[int, int, int]
    answers: dict[str, str]
    teacher_marks: dict[str, float]
    crossed: dict[str, str] = field(default_factory=dict)  # qid -> crossed-out text written before the answer


STUDENTS = [
    Student(
        "aarav",
        "Aarav Sharma  Roll 07",
        "Kalam-Regular.ttf",
        (25, 45, 140),
        {
            "Q1": "Newton",
            "Q2": "B) Mitochondria",
            "Q3": "2x = 11 - 5\n2x = 6\nx = 3",
            "Q4": "Plants take in carbon dioxide and water.\nUsing energy from sunlight they make glucose\n"
            "and release oxygen.",
            "Q5": "2",
            "Q6": "speed = distance / time\n= 150 / 3\n= 50 km/h",
            "Q7": "H2O",
            "Q8": "The moon does not make its own light, it reflects\n"
            "sunlight. Half of the moon is always lit by the sun.\n"
            "As the moon orbits the earth we see different\namounts of the lit half, so the phases change.",
        },
        {"Q1": 2, "Q2": 2, "Q3": 3, "Q4": 5, "Q5": 2, "Q6": 3, "Q7": 3, "Q8": 4},
    ),
    Student(
        "meera",
        "Meera Kulkarni  Roll 15",
        "PatrickHand-Regular.ttf",
        (20, 20, 20),
        {
            "Q1": "N",
            "Q2": "C",
            "Q3": "x = 3",
            "Q4": "Plants use sunlight and water\nto make glucose.",
            "Q5": "1",
            "Q6": "50 km/h",
            "Q7": "H20",
            "Q8": "The moon reflects light from the sun.\nWe see different shapes on different nights.",
        },
        {"Q1": 2, "Q2": 0, "Q3": 3, "Q4": 3, "Q5": 0, "Q6": 3, "Q7": 0, "Q8": 1},
    ),
    Student(
        "rohan",
        "Rohan Patil  Roll 21",
        "IndieFlower-Regular.ttf",
        (30, 30, 110),
        {
            "Q1": "Joule",
            "Q2": "B",
            "Q3": "x = 8",
            "Q4": "Plants make food from sunlight",
            "Q5": "",
            "Q6": "45 km/h",
            "Q7": "HO2",
            "Q8": "Because the shadow of the earth\nfalls on the moon.",
        },
        {"Q1": 0, "Q2": 2, "Q3": 0, "Q4": 1, "Q5": 0, "Q6": 0, "Q7": 0, "Q8": 0},
    ),
    Student(
        "sana",
        "Sana Rizvi  Roll 26",
        "Kalam-Regular.ttf",
        (15, 15, 15),
        {
            "Q1": "newton",
            "Q2": "B or C",
            "Q3": "2x + 5 = 11\n2x = 6\nx = 3\ncheck: 2(3) + 5 = 11",
            "Q4": "Green plants take in carbon dioxide and water and\nuse energy from sunlight to make glucose.\n"
            "Oxygen is released.",
            "Q5": "two",
            "Q6": "150 ÷ 3 = 50 km/h",
            "Q7": "H2O",
            "Q8": "The moon does not make its own light, it reflects\n"
            "sunlight. Half of it is always lit. As it orbits the\n"
            "earth we see different parts of the lit half.",
        },
        {"Q1": 2, "Q2": 0, "Q3": 3, "Q4": 5, "Q5": 2, "Q6": 3, "Q7": 3, "Q8": 4},
    ),
    Student(
        "kabir",
        "Kabir Das  Roll 11",
        "PatrickHand-Regular.ttf",
        (35, 55, 150),
        {
            "Q1": "Newton",
            "Q2": "Mitochondria",
            "Q3": "x = 3",
            "Q4": "Sunlight, CO2 and water make sugar and oxygen.",
            "Q5": "2",
            "Q6": "speed = 150/3\n= 50 km/h",
            "Q7": "H2O",
            "Q8": "Moon phases happen because the moon moves\naround the earth so the angle we see it from changes.",
        },
        {"Q1": 2, "Q2": 2, "Q3": 3, "Q4": 5, "Q5": 2, "Q6": 3, "Q7": 3, "Q8": 2},
        crossed={"Q1": "Joule"},
    ),
]

WHOLE_PAGE = Student(
    "ishaan",
    "Ishaan Verma  Roll 30",
    "IndieFlower-Regular.ttf",
    (20, 35, 120),
    {
        "Q1": "Newton",
        "Q2": "B",
        "Q3": "x = 3",
        "Q4": "Plants use light, CO2 and water to produce glucose.",
        "Q5": "2",
        "Q6": "50 km/h",
        "Q7": "H2O",
        "Q8": "It reflects the sun's light and we see more or less of\nthe bright side as it goes round the earth.",
    },
    {"Q1": 2, "Q2": 2, "Q3": 3, "Q4": 4, "Q5": 2, "Q6": 3, "Q7": 3, "Q8": 3},
)


def _font(name: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONTS / name), size)


def _write_line(
    page: Image.Image,
    xy: tuple[int, int],
    text: str,
    font: ImageFont.FreeTypeFont,
    ink: tuple[int, int, int],
    rng: random.Random,
    strike: bool = False,
) -> int:
    """Draw one handwritten line with a slight slant and wobble; return its width."""
    w = int(font.getlength(text)) + 20
    h = int(font.size * 1.6)
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    x = 6
    for word in text.split(" "):
        dy = rng.randint(-2, 2)
        d.text((x, 4 + dy), word, font=font, fill=(*ink, 235))
        x += int(font.getlength(word + " ")) + rng.randint(-1, 2)
    if strike:
        y = int(h * 0.5)
        d.line((2, y + rng.randint(-2, 2), x, y + rng.randint(-2, 2)), fill=(*ink, 240), width=3)
    layer = layer.rotate(rng.uniform(-1.2, 1.2), resample=Image.Resampling.BICUBIC, expand=True)
    page.alpha_composite(layer, (xy[0], xy[1] - int(font.size * 0.95)))
    return x


def fill_sheet(page_rgb: Image.Image, layout, student: Student, rng: random.Random) -> Image.Image:
    page = page_rgb.convert("RGBA")
    font_size = {"Kalam-Regular.ttf": 29, "PatrickHand-Regular.ttf": 31, "IndieFlower-Regular.ttf": 31}[student.font]
    font = _font(student.font, font_size)
    n = layout.name_box
    _write_line(page, (n.x + 30, n.y + n.h - 22), student.name, _font(student.font, 36), student.ink, rng)
    for qid, r in layout.question_boxes.items():
        text = student.answers.get(qid, "")
        x0 = r.x + 24 + rng.randint(0, 12)
        lines = text.split("\n") if text else []
        if qid in student.crossed:
            width = _write_line(
                page,
                (x0, r.y + BOX_HEADER + LINE_HEIGHT - 8),
                student.crossed[qid],
                font,
                student.ink,
                rng,
                strike=True,
            )
            if lines:
                _write_line(
                    page, (x0 + width + 30, r.y + BOX_HEADER + LINE_HEIGHT - 8), lines[0], font, student.ink, rng
                )
                lines = lines[1:]
            start = 2
        else:
            start = 1
        for i, line in enumerate(lines):
            baseline = r.y + BOX_HEADER + LINE_HEIGHT * (start + i) - 12
            if baseline > r.y + r.h - 6:
                raise ValueError(f"{student.slug} {qid}: answer does not fit its box")
            _write_line(page, (x0, baseline), line, font, student.ink, rng)
    return page.convert("RGB")


def lined_paper(student: Student, rng: random.Random) -> Image.Image:
    """A plain ruled page with answers labelled Q1., Q2. ... (no template markers)."""
    w, h = 1240, 1754
    page = Image.new("RGBA", (w, h), (252, 251, 246, 255))
    d = ImageDraw.Draw(page)
    for y in range(150, h - 60, 46):
        d.line((60, y, w - 60, y), fill=(170, 195, 225, 255), width=1)
    d.line((120, 0, 120, h), fill=(225, 150, 150, 255), width=2)
    font = _font(student.font, 30)
    _write_line(page, (140, 105), f"Name: {student.name}", _font(student.font, 34), student.ink, rng)
    _write_line(page, (140, 238), "Science unit test", font, student.ink, rng)
    y = 330
    for qid, text in student.answers.items():
        lines = text.split("\n") if text else [""]
        _write_line(page, (140, y), f"{qid}. {lines[0]}", font, student.ink, rng)
        for extra in lines[1:]:
            y += 46
            _write_line(page, (200, y), extra, font, student.ink, rng)
        y += 92
    return page.convert("RGB")


def photograph(page: Image.Image, rng: random.Random) -> np.ndarray:
    """Simulate a phone photo of the page on a desk."""
    src = cv2.cvtColor(np.asarray(page), cv2.COLOR_RGB2BGR)
    ph, pw = src.shape[:2]
    out_w, out_h = 2000, 2700
    nprng = np.random.default_rng(rng.randint(0, 2**31))
    desk = np.zeros((out_h, out_w, 3), np.float32)
    base = np.array([60, 95, 135], np.float32) + rng.uniform(-15, 15)
    grain = cv2.GaussianBlur(nprng.normal(0, 18, (out_h, out_w)).astype(np.float32), (0, 0), sigmaX=25, sigmaY=3)
    desk[:] = base
    desk += grain[..., None]
    scale = 1.42
    cx, cy = out_w / 2 + rng.uniform(-60, 60), out_h / 2 + rng.uniform(-50, 50)
    hw, hh = pw * scale / 2, ph * scale / 2
    jitter = lambda: rng.uniform(-0.045, 0.045) * pw * scale  # noqa: E731
    dst = np.float32(
        [
            [cx - hw + jitter(), cy - hh + jitter()],
            [cx + hw + jitter(), cy - hh + jitter()],
            [cx + hw + jitter(), cy + hh + jitter()],
            [cx - hw + jitter(), cy + hh + jitter()],
        ]
    )
    m = cv2.getPerspectiveTransform(np.float32([[0, 0], [pw, 0], [pw, ph], [0, ph]]), dst)
    warped = cv2.warpPerspective(src, m, (out_w, out_h), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
    mask = cv2.warpPerspective(np.full((ph, pw), 255, np.uint8), m, (out_w, out_h)) > 0
    img = desk.copy()
    img[mask] = warped[mask].astype(np.float32)
    yy, xx = np.mgrid[0:out_h, 0:out_w].astype(np.float32)
    lx, ly = rng.uniform(0.2, 0.8) * out_w, rng.uniform(0.1, 0.5) * out_h
    light = 1.05 - 0.35 * np.hypot((xx - lx) / out_w, (yy - ly) / out_h)
    img *= light[..., None] * rng.uniform(0.88, 1.0)
    img = cv2.GaussianBlur(img, (0, 0), 0.9)
    img += nprng.normal(0, 4.0, img.shape).astype(np.float32)
    return np.clip(img, 0, 255).astype(np.uint8)


def main() -> None:
    rng = random.Random(20261225)
    key = load_key(KEY_PATH)
    layouts = generate_layouts(key)
    (DEMO / "sheets").mkdir(parents=True, exist_ok=True)
    render_sheets_pdf(key, DEMO / "sheets" / "science_quiz_sheets.pdf")

    golden = []
    scans = DEMO / "scans"
    for student in [*STUDENTS, WHOLE_PAGE]:
        out = scans / student.slug
        out.mkdir(parents=True, exist_ok=True)
        if student is WHOLE_PAGE:
            pages = [lined_paper(student, rng)]
        else:
            pages = [fill_sheet(render_sheet(key, layout), layout, student, rng) for layout in layouts]
        rels = []
        for n, page in enumerate(pages, start=1):
            path = out / f"page_{n}.jpg"
            cv2.imwrite(str(path), photograph(page, rng), [cv2.IMWRITE_JPEG_QUALITY, 88])
            rels.append(f"../scans/{student.slug}/{path.name}")
        golden.append(
            {
                "script": student.slug,
                "pages": rels,
                "transcriptions": {q.id: student.answers.get(q.id, "") for q in key.questions},
                "teacher_marks": {qid: float(v) for qid, v in student.teacher_marks.items()},
            }
        )
        assert set(student.teacher_marks) == set(key.question_ids), student.slug
        print(f"{student.slug}: {len(pages)} page(s), teacher total {sum(student.teacher_marks.values()):g}/24")

    (DEMO / "golden").mkdir(exist_ok=True)
    (DEMO / "golden" / "golden.json").write_text(
        json.dumps(golden, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
