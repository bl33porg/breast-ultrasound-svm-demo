"""Web interface for the breast-ultrasound SVM (course research prototype)."""
import io
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from scipy import ndimage

from common import load_gray
from features import extract

HERE = Path(__file__).resolve().parent
MAX_FILE_MB, MAX_SIDE, MIN_MASK_PX = 10, 4000, 100

NOTICE = (
    "**Course prototype for research and educational purposes. Not a medical device. "
    "Not for clinical use.** It must not be used for any diagnosis or treatment decision. "
    "Do not upload images that could identify a patient."
)

# What each bundled example is in the dataset (shown so the demo is not cherry-picked).
NOTES = {
    "235": "Dataset label: benign. The model classified it correctly.",
    "149": "Dataset label: malignant. The model classified it correctly.",
    "87": "Dataset label: malignant. This is a cancer the model MISSED.",
}

st.set_page_config(page_title="Breast ultrasound lesion classifier (prototype)", layout="wide")


class InputProblem(Exception):
    pass


@st.cache_resource
def load_bundle():
    return joblib.load(HERE / "svm_demo.joblib")


@st.cache_data
def load_importance():
    f = HERE / "svm_feature_importance.csv"
    return pd.read_csv(f) if f.exists() else None


def examples():
    f = HERE / "examples" / "examples.json"
    return json.loads(f.read_text()) if f.exists() else []


def prepare(image_src, mask_src, sizes_mb):
    if image_src is None:
        raise InputProblem("Please upload the ultrasound image.")
    if mask_src is None:
        raise InputProblem("Please upload the lesion mask.")
    if max(sizes_mb) > MAX_FILE_MB:
        raise InputProblem(f"A file is larger than {MAX_FILE_MB} MB.")
    try:
        img = load_gray(image_src)
        mask = np.asarray(Image.open(mask_src).convert("L")) > 127
    except Exception:
        raise InputProblem("One of the files could not be read as an image. Use PNG or JPG files.")
    if max(img.shape) > MAX_SIDE:
        raise InputProblem(f"The image is larger than {MAX_SIDE} pixels on one side.")
    if mask.shape != img.shape:
        raise InputProblem(
            f"The mask is {mask.shape[1]}x{mask.shape[0]} pixels but the image is "
            f"{img.shape[1]}x{img.shape[0]}. They must be exactly the same size.")
    if mask.sum() < MIN_MASK_PX:
        raise InputProblem("The mask is empty or tiny. Draw the lesion in white on black.")
    if mask.mean() > 0.6:
        raise InputProblem("The mask covers most of the image. Only the lesion should be white.")
    return img, mask


def overlay(img, mask):
    rgb = np.stack([img] * 3, axis=-1).copy()
    rgb[mask & ~ndimage.binary_erosion(mask, iterations=2)] = (255, 40, 40)
    return rgb


def run(image_src, mask_src, sizes_mb, pixel_cm):
    bundle = load_bundle()
    cols, thr = bundle["features"], bundle["threshold"]
    try:
        img, mask = prepare(image_src, mask_src, sizes_mb)
        feats = extract(img, mask, pixel_cm if pixel_cm and pixel_cm > 0 else None)
        x = pd.DataFrame([[feats.get(c, np.nan) for c in cols]], columns=cols).astype(float)
        if np.isinf(x.values).any():
            raise InputProblem("The lesion could not be measured. Check the mask.")
        p = float(bundle["model"].predict_proba(x)[0, 1])
    except InputProblem as e:
        st.error(f"Cannot run: {e}")
        return
    except Exception:
        st.error("Cannot run: the lesion features could not be computed from these files. "
                 "Check that the mask is a clean white lesion on black.")
        return

    left, right = st.columns(2)
    with left:
        st.metric("Estimated probability of malignancy", f"{p:.0%}")
        if p >= thr:
            st.warning(f"Above the decision threshold ({thr:.2f}): the model would flag this lesion as suspicious.")
        else:
            st.info(f"Below the decision threshold ({thr:.2f}): the model would not flag this lesion.")
        st.caption(
            "The threshold was fixed during development to catch about 90% of cancers, at the cost "
            "of also flagging some benign lesions. This is a probability from a small model "
            "trained on 201 lesions, not a diagnosis.")
        if not pixel_cm:
            st.caption("No pixel size was given, so the lesion's physical size (cm²) was replaced by "
                       "the typical training value, which can change the result.")
    with right:
        st.image(overlay(img, mask), caption="Image with the outline the model used", width="stretch")

    table = pd.DataFrame({
        "measurement": cols,
        "this lesion": [x.iloc[0][c] for c in cols],
        "training 1st percentile": [bundle["range_lo"][c] for c in cols],
        "training 99th percentile": [bundle["range_hi"][c] for c in cols],
    })
    table["outside training range"] = [
        (not np.isnan(v)) and not (lo <= v <= hi)
        for v, lo, hi in zip(table["this lesion"], table["training 1st percentile"], table["training 99th percentile"])]
    if table["outside training range"].sum() >= 4:
        st.error(f"Warning: {int(table['outside training range'].sum())} measurements fall outside the "
                 "range of the training images (different scanner, crop or mask style?). "
                 "Treat the result as unreliable.")
    with st.expander("What the model measured on this lesion", expanded=True):
        st.dataframe(table.round(3), hide_index=True, width="stretch")
    imp = load_importance()
    if imp is not None:
        with st.expander("Which measurements the model relies on overall"):
            st.caption("Drop in cross-validated AUROC when a measurement is shuffled "
                       "(development data, all lesions, not just this one).")
            imp = imp.sort_values("auroc_drop")
            st.bar_chart(imp.set_index("feature")["auroc_drop"], horizontal=True)


def main():
    st.title("Breast ultrasound lesion classifier")
    st.error(NOTICE)
    st.write(
        "Upload a breast ultrasound image **and** a black-and-white mask of the same size where the "
        "lesion outline is white, or load one of the examples. The model measures the lesion's shape, "
        "brightness and texture (17 measurements) and a support vector machine turns them into a "
        "probability of malignancy. Built on the public BrEaST-Lesions-USG dataset (TCIA).")

    ex = examples()
    choice = st.selectbox("Load an example from the dataset (optional)",
                          ["None"] + [e["case"] for e in ex],
                          format_func=lambda c: c if c == "None" else f"Example {c}")
    image_src = mask_src = None
    sizes, pixel_cm = [0], None
    if choice != "None":
        e = next(e for e in ex if e["case"] == choice)
        ip, mp = HERE / "examples" / f"{choice}.png", HERE / "examples" / f"{choice}_mask.png"
        image_src, mask_src = ip, mp
        pixel_cm = e.get("pixel_cm")
        st.caption(NOTES.get(choice, ""))
    else:
        c1, c2 = st.columns(2)
        up_i = c1.file_uploader("Ultrasound image (PNG/JPG)", type=["png", "jpg", "jpeg"])
        up_m = c2.file_uploader("Lesion mask (white lesion on black, same size)", type=["png", "jpg", "jpeg"])
        if up_i is not None:
            image_src, sizes = io.BytesIO(up_i.getvalue()), [up_i.size / 1e6]
        if up_m is not None:
            mask_src, sizes = io.BytesIO(up_m.getvalue()), sizes + [up_m.size / 1e6]
        pixel_cm = st.number_input("Pixel size in cm per pixel (optional, leave 0 if unknown)",
                                   min_value=0.0, value=0.0, format="%.5f") or None

    if st.button("Run", type="primary"):
        run(image_src, mask_src, sizes, pixel_cm)

    st.divider()
    st.caption(NOTICE)
    st.caption("Built on the public BrEaST-Lesions-USG dataset (Pawłowska et al., 2024, TCIA, CC BY 4.0, "
               "https://doi.org/10.7937/9WKK-Q141). Example images are from this dataset, unmodified.")


main()
