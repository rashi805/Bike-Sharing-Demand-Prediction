"""Complete a copy of the supplied seven-slide VOIS PowerPoint template."""

from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path

import pandas as pd
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "presentation" / "DIY Project ppt template - Copy.pptx"
OUTPUT = ROOT / "presentation" / "Bike_Sharing_Demand_Prediction.pptx"
NAVY = RGBColor(23, 50, 77)
BLUE = RGBColor(36, 123, 160)
PALE = RGBColor(243, 247, 250)
WHITE = RGBColor(255, 255, 255)


def _find_shape(slide, predicate):
    return next((shape for shape in slide.shapes if predicate(shape)), None)


def _body_box(slide, x, y, width, height, text, font_size=16):
    shape = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(width), Inches(height))
    shape.text_frame.clear()
    shape.text_frame.word_wrap = True
    shape.text_frame.margin_left = Inches(0.08)
    shape.text_frame.margin_right = Inches(0.08)
    shape.text_frame.margin_top = Inches(0.05)
    shape.text_frame.margin_bottom = Inches(0.04)
    shape.text_frame.vertical_anchor = MSO_ANCHOR.TOP
    for index, line in enumerate(text.splitlines()):
        paragraph = shape.text_frame.paragraphs[0] if index == 0 else shape.text_frame.add_paragraph()
        paragraph.text = line
        paragraph.font.name = "Aptos"
        paragraph.font.size = Pt(font_size)
        paragraph.font.color.rgb = NAVY
        paragraph.space_after = Pt(6)
    return shape


def _title(slide, text):
    heading = _find_shape(
        slide,
        lambda shape: bool(getattr(shape, "has_text_frame", False))
        and any(word in shape.text.lower() for word in ("project description", "problem", "end users", "technology", "results")),
    )
    if heading:
        heading.text = text
        for paragraph in heading.text_frame.paragraphs:
            for run in paragraph.runs:
                run.font.name = "Aptos Display"
                run.font.bold = True
                run.font.color.rgb = NAVY
        return heading
    return None


def _add_flow(slide):
    labels = ["Hourly CSV", "Validate +\nengineer", "Compare\nregressors", "Streamlit\nestimate"]
    start_x, y, width, gap = 0.55, 5.85, 2.45, 0.4
    for index, label in enumerate(labels):
        x = start_x + index * (width + gap)
        shape = slide.shapes.add_shape(
            MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(width), Inches(0.65)
        )
        shape.fill.solid()
        shape.fill.fore_color.rgb = PALE if index % 2 == 0 else RGBColor(224, 239, 245)
        shape.line.color.rgb = BLUE
        shape.text = label
        shape.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
        for paragraph in shape.text_frame.paragraphs:
            paragraph.alignment = PP_ALIGN.CENTER
            for run in paragraph.runs:
                run.font.name = "Aptos"
                run.font.size = Pt(11)
                run.font.bold = True
                run.font.color.rgb = NAVY
        if index < len(labels) - 1:
            connector = slide.shapes.add_connector(
                MSO_CONNECTOR.STRAIGHT,
                Inches(x + width),
                Inches(y + 0.33),
                Inches(x + width + gap),
                Inches(y + 0.33),
            )
            connector.line.color.rgb = BLUE
            connector.line.width = Pt(1.5)


def _add_picture(slide, path: Path, x: float, y: float, width: float, height: float):
    if path.is_file():
        target_ratio = width / height
        image = Image.open(path).convert("RGB")
        image_width, image_height = image.size
        image_ratio = image_width / image_height
        if image_ratio < target_ratio:
            crop_height = int(image_width / target_ratio)
            image = image.crop((0, 0, image_width, min(crop_height, image_height)))
        else:
            crop_width = int(image_height * target_ratio)
            left = (image_width - crop_width) // 2
            image = image.crop((left, 0, left + crop_width, image_height))
        screenshot = BytesIO()
        image.save(screenshot, format="PNG")
        screenshot.seek(0)
        return slide.shapes.add_picture(
            screenshot, Inches(x), Inches(y), width=Inches(width), height=Inches(height)
        )
    return None


def _write_slide1(prs):
    slide = prs.slides[0]
    title = _find_shape(slide, lambda shape: getattr(shape, "has_text_frame", False) and "Project Title" in shape.text)
    if title:
        title.text = "Bike Sharing Demand Prediction"
        for paragraph in title.text_frame.paragraphs:
            for run in paragraph.runs:
                run.font.name = "Aptos Display"
                run.font.size = Pt(24)
                run.font.bold = True
                run.font.color.rgb = NAVY
    student = _find_shape(slide, lambda shape: getattr(shape, "has_text_frame", False) and "Student Name" in shape.text)
    if student:
        student.text = "Rashi Mishra\nGH Raisoni College of Engineering and Management, Nagpur\nVOIS Internship Project"
        for paragraph in student.text_frame.paragraphs:
            for run in paragraph.runs:
                run.font.name = "Aptos"
                run.font.size = Pt(12)
                run.font.color.rgb = NAVY


def _write_slide2(prs):
    slide = prs.slides[1]
    body = _find_shape(slide, lambda shape: getattr(shape, "has_text_frame", False) and not shape.text.strip())
    if body:
        body.text = (
            "• Hourly bike demand changes with time and weather.\n"
            "• Too few bicycles can leave riders without a ride; excess bicycles can sit unused.\n"
            "• Temperature, humidity, rain, snow, and daylight can coincide with demand changes.\n"
            "• Historical machine learning can estimate hourly rentals and inform resource planning.\n\n"
            "The estimate supports planning; it is not a guarantee or a substitute for live operational data."
        )
        body.text_frame.word_wrap = True
        body.text_frame.margin_left = Inches(0.08)
        body.text_frame.margin_right = Inches(0.08)
        for paragraph in body.text_frame.paragraphs:
            paragraph.space_after = Pt(10)
            for run in paragraph.runs:
                run.font.name = "Aptos"
                run.font.size = Pt(15)
                run.font.color.rgb = NAVY
    _title(slide, "PROBLEM STATEMENT")


def _write_slide3(prs):
    slide = prs.slides[2]
    _title(slide, "PROJECT DESCRIPTION")
    existing = _find_shape(
        slide,
        lambda shape: getattr(shape, "has_text_frame", False)
        and ("Project Description" in shape.text or "write detail" in shape.text),
    )
    if existing:
        existing.text = "PROJECT DESCRIPTION"
    _body_box(
        slide,
        0.72,
        1.62,
        11.9,
        3.75,
        "The supplied dataset contains 8,760 hourly records and 14 fields. "
        "Preprocessing checks dates, types, categories, duplicates, and missing values. "
        "Feature engineering adds calendar and cyclical time features while keeping the observed weather and operating inputs. "
        "Six regression estimators are compared with expanding-window time-series validation. "
        "The selected pipeline is evaluated on a later chronological holdout, saved, and used by a Streamlit prediction dashboard.",
        font_size=17,
    )
    _add_flow(slide)


def _write_slide4(prs):
    slide = prs.slides[3]
    _title(slide, "WHO ARE THE END USERS?")
    body = _find_shape(slide, lambda shape: getattr(shape, "has_text_frame", False) and not shape.text.strip())
    text = (
        "Bike-sharing operators  •  Anticipate busy hours and plan bicycle redistribution.\n\n"
        "Fleet managers  •  Use demand patterns to inform staffing and fleet readiness.\n\n"
        "Urban mobility planners  •  Compare time and seasonal patterns when planning services.\n\n"
        "Transportation analysts  •  Explore how historical weather and calendar context relate to rentals.\n\n"
        "City administrators  •  Consider evidence about shared-mobility demand in urban planning."
    )
    if body:
        body.text = text
        body.text_frame.word_wrap = True
        for paragraph in body.text_frame.paragraphs:
            paragraph.space_after = Pt(9)
            for run in paragraph.runs:
                run.font.name = "Aptos"
                run.font.size = Pt(15)
                run.font.color.rgb = NAVY


def _write_slide5(prs):
    slide = prs.slides[4]
    _title(slide, "TECHNOLOGY USED")
    body = _find_shape(slide, lambda shape: getattr(shape, "has_text_frame", False) and not shape.text.strip())
    if body:
        body.text = (
            "Python — project implementation\n"
            "Pandas and NumPy — data preparation and numerical features\n"
            "Scikit-learn — regression pipelines and time-series validation\n"
            "Matplotlib and Seaborn — exploratory and evaluation figures\n"
            "Plotly and Streamlit — interactive analytics dashboard\n"
            "Jupyter Notebook — reproducible exploratory analysis\n"
            "Git — local version control"
        )
        body.text_frame.word_wrap = True
        for paragraph in body.text_frame.paragraphs:
            paragraph.space_after = Pt(9)
            for run in paragraph.runs:
                run.font.name = "Aptos"
                run.font.size = Pt(18)
                run.font.color.rgb = NAVY


def _write_slide6(prs):
    slide = prs.slides[5]
    _title(slide, "RESULTS & DEMO")
    metrics_path = ROOT / "reports" / "model_evaluation.json"
    metadata_path = ROOT / "artifacts" / "model_metadata.json"
    if not metrics_path.is_file() or not metadata_path.is_file():
        raise FileNotFoundError("Run `python -m src.model_training` before building the presentation.")
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    comparison = pd.read_csv(ROOT / "reports" / "model_comparison.csv")
    top_models = comparison.nsmallest(3, "cv_mae")
    comparison_summary = " | ".join(
        f"{row.model.removesuffix(' Regressor')} {row.cv_mae:.1f}"
        for row in top_models.itertuples()
    )
    values = metrics["untouched_chronological_test_metrics"]
    summary = (
        f"Selected by training CV MAE: {metadata['model_name']}\n"
        f"Untouched chronological test: {metadata['test_period']['records']:,} hours "
        f"({metadata['test_period']['start'][:10]}–{metadata['test_period']['end'][:10]})\n"
        f"MAE {values['mae']:.1f} rentals  |  RMSE {values['rmse']:.1f} rentals  |  R² {values['r2']:.3f}\n"
        f"Lowest training CV MAE (rentals): {comparison_summary}\n"
        "R² is not accuracy. App screenshots are from the locally running application."
    )
    _body_box(slide, 0.48, 1.2, 12.25, 1.2, summary, font_size=11)

    screenshot_dir = ROOT / "screenshots"
    dashboard = screenshot_dir / "01_home_dashboard.png"
    performance = screenshot_dir / "05_model_performance.png"
    plot_dir = ROOT / "reports" / "figures"
    _add_picture(slide, dashboard if dashboard.is_file() else plot_dir / "actual_vs_predicted.png", 0.52, 2.55, 5.85, 3.05)
    _add_picture(slide, performance if performance.is_file() else plot_dir / "model_comparison.png", 6.95, 2.55, 5.85, 3.05)
    caption_left = "Live app · home dashboard" if dashboard.is_file() else "Chronological holdout · actual vs predicted"
    caption_right = "Live app · model performance" if performance.is_file() else "Time-series cross-validation · model comparison"
    _body_box(slide, 0.6, 5.62, 5.7, 0.45, caption_left, font_size=10)
    _body_box(slide, 7.0, 5.62, 5.75, 0.45, caption_right, font_size=10)

    demo = _find_shape(slide, lambda shape: getattr(shape, "has_text_frame", False) and "Demo Link" in shape.text)
    if demo:
        demo.text = "Local demo: streamlit run app/streamlit_app.py  ·  http://localhost:8501"
        for paragraph in demo.text_frame.paragraphs:
            for run in paragraph.runs:
                run.font.size = Pt(11)
    for shape in list(slide.shapes):
        if getattr(shape, "has_text_frame", False) and "Add screen shots" in shape.text:
            shape.text = ""


def _write_slide7(prs):
    slide = prs.slides[6]
    for shape in slide.shapes:
        if getattr(shape, "has_text_frame", False):
            if shape.text.strip() in {".", "•", ""}:
                shape.text = ""
            elif "Thank you" in shape.text:
                shape.text = "Thank You"
                for paragraph in shape.text_frame.paragraphs:
                    for run in paragraph.runs:
                        run.font.bold = True


def main():
    if not TEMPLATE.is_file():
        raise FileNotFoundError(f"Original template copy missing: {TEMPLATE}")
    prs = Presentation(TEMPLATE)
    if len(prs.slides) != 7:
        raise ValueError(f"Expected seven original template slides, found {len(prs.slides)}.")
    _write_slide1(prs)
    _write_slide2(prs)
    _write_slide3(prs)
    _write_slide4(prs)
    _write_slide5(prs)
    _write_slide6(prs)
    _write_slide7(prs)
    prs.core_properties.title = "Bike Sharing Demand Prediction"
    prs.core_properties.subject = "VOIS Internship Project"
    prs.core_properties.author = "Rashi Mishra"
    prs.core_properties.keywords = "bike sharing, demand prediction, regression, VOIS"
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    prs.save(OUTPUT)
    print(f"Completed seven-slide template: {OUTPUT}")


if __name__ == "__main__":
    main()
