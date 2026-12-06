"""Web interface for the breast-ultrasound SVM (research prototype)."""
import json
from pathlib import Path

import gradio as gr
import joblib
import numpy as np
from PIL import Image
from scipy import ndimage

from common import load_gray
from features import extract

HERE = Path(__file__).resolve().parent
BUNDLE = joblib.load(HERE / "svm_demo.joblib")
MODEL, COLS, THRESHOLD = BUNDLE["model"], BUNDLE["features"], BUNDLE["threshold"]

MAX_FILE_MB, MAX_SIDE, MIN_MASK_PX = 10, 4000, 100

NOTICE = (
    "**Research prototype. Not a medical device and not for clinical use.** "
    "It was built for a university course project and trained on 201 lesions from one public "
    "dataset (BrEaST-Lesions-USG). Its output must not be used for any diagnosis or "
    "treatment decision. Do not upload images that could identify a patient."
)
HOW = (
    "Upload a breast ultrasound image **and** a black-and-white mask of the same size where the "
    "lesion outline is white. The model measures the lesion's shape, brightness and texture "
    "(17 features) and a support vector machine turns them into a probability of malignancy."
)


class InputProblem(Exception):
    pass


def _check_file(path, what):
    if not path:
        raise InputProblem(f"Please upload the {what}.")
    if Path(path).stat().st_size > MAX_FILE_MB * 1024 * 1024:
        raise InputProblem(f"The {what} is larger than {MAX_FILE_MB} MB.")


def _prepare(image_path, mask_path):
    _check_file(image_path, "ultrasound image")
    _check_file(mask_path, "lesion mask")
    try:
        img = load_gray(Path(image_path))
        mask = np.asarray(Image.open(mask_path).convert("L")) > 127
    except Exception:
        raise InputProblem("One of the files could not be read as an image. Use PNG or JPG files.")
    if max(img.shape) > MAX_SIDE:
        raise InputProblem(f"The image is larger than {MAX_SIDE} pixels on one side.")
    if mask.shape != img.shape:
        raise InputProblem(
            f"The mask is {mask.shape[1]}x{mask.shape[0]} pixels but the image is "
            f"{img.shape[1]}x{img.shape[0]}. They must be exactly the same size.")
    if mask.sum() < MIN_MASK_PX:
        raise InputProblem("The mask is empty or tiny. The lesion should be drawn in white on black.")
    if mask.mean() > 0.6:
        raise InputProblem("The mask covers most of the image. Only the lesion should be white.")
    return img, mask


def _overlay(img, mask):
    rgb = np.stack([img] * 3, axis=-1).copy()
    edge = mask & ~ndimage.binary_erosion(mask, iterations=2)
    rgb[edge] = (255, 40, 40)
    return rgb


def predict(image_path, mask_path, pixel_cm):
    try:
        img, mask = _prepare(image_path, mask_path)
        px = float(pixel_cm) if pixel_cm not in (None, "") and float(pixel_cm) > 0 else None
        feats = extract(img, mask, px)
        x = np.array([[feats.get(c, np.nan) for c in COLS]], dtype=float)
        if np.isinf(x).any():
            raise InputProblem("The lesion could not be measured. Check the mask.")
        import pandas as pd
        p = float(MODEL.predict_proba(pd.DataFrame(x, columns=COLS))[0, 1])
    except InputProblem as e:
        return f"**Cannot run:** {e}", None
    except Exception:
        return ("**Cannot run:** the lesion features could not be computed from these files. "
                "Check that the mask is a clean white lesion on black."), None

    flagged = p >= THRESHOLD
    outside = [c for i, c in enumerate(COLS)
               if not np.isnan(x[0, i]) and not (BUNDLE["range_lo"][c] <= x[0, i] <= BUNDLE["range_hi"][c])]
    lines = [
        f"### Estimated probability of malignancy: {p:.0%}",
        f"Decision threshold fixed during development: {THRESHOLD:.2f}. "
        + ("**Above the threshold**: the model would flag this lesion as suspicious."
           if flagged else "**Below the threshold**: the model would not flag this lesion."),
        "",
        "The threshold was chosen during development to catch about 90% of cancers, at the cost "
        "of also flagging some benign lesions. This is a probability from a small model, not a diagnosis.",
    ]
    if px is None:
        lines.append("\nNo pixel size was given, so the lesion's physical size (cm²) was replaced "
                     "by the typical training value, which can change the result.")
    if len(outside) >= 4:
        lines.append(f"\n**Warning:** {len(outside)} measurements fall outside the range of the "
                     "training images (different scanner, crop or mask style?). Treat the result "
                     "as unreliable.")
    return "\n".join(lines), _overlay(img, mask)


def _examples():
    f = HERE / "examples" / "examples.json"
    if not f.exists():
        return []
    out = []
    for e in json.loads(f.read_text()):
        c = e["case"]
        out.append([str(HERE / "examples" / f"{c}.png"), str(HERE / "examples" / f"{c}_mask.png"),
                    e.get("pixel_cm")])
    return out


with gr.Blocks(title="Breast ultrasound lesion classifier (research prototype)") as demo:
    gr.Markdown("# Breast ultrasound lesion classifier\n" + NOTICE)
    gr.Markdown(HOW)
    with gr.Row():
        with gr.Column():
            image = gr.Image(label="Ultrasound image", type="filepath", sources=["upload"])
            mask = gr.Image(label="Lesion mask (white lesion on black)", type="filepath",
                            sources=["upload"])
            pixel = gr.Number(label="Pixel size in cm per pixel (optional)", value=None)
            go = gr.Button("Run", variant="primary")
        with gr.Column():
            result = gr.Markdown()
            shown = gr.Image(label="Image with the outline the model used", interactive=False)
    go.click(predict, [image, mask, pixel], [result, shown])
    ex = _examples()
    if ex:
        gr.Markdown("**Examples** from the public BrEaST-Lesions-USG dataset (click a row to load it).")
        gr.Examples(examples=ex, inputs=[image, mask, pixel], cache_examples=False)

if __name__ == "__main__":
    demo.launch()
