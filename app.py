import io

import numpy as np
import streamlit as st
from PIL import Image


def load_image(data):
    """Open any uploaded image and return it as a normal colour (RGB) image."""
    img = Image.open(io.BytesIO(data))

    # 1: transparency -> put the image on a white background,
    #    so see-through parts don't turn black.
    if img.mode == "P":                      # GIF/palette images may hide transparency
        img = img.convert("RGBA")
    if img.mode in ("RGBA", "LA"):
        rgba = img.convert("RGBA")
        white = Image.new("RGBA", img.size, "white")
        img = Image.alpha_composite(white, rgba)

    # 2: 16-bit greyscale (scientific TIFFs) -> stretch values to 0-255.
    if img.mode.startswith("I;16") or img.mode in ("I", "F"):
        arr = np.array(img, dtype=float)
        lo, hi = arr.min(), arr.max()
        if hi > lo:
            arr = (arr - lo) / (hi - lo) * 255
        img = Image.fromarray(arr.astype("uint8"))

    # 3: everything else (greyscale "L", "CMYK", ...) -> RGB.
    return img.convert("RGB")


st.title("Plot Digitizer")

up = st.file_uploader("Upload a plot", type=["png", "jpg", "jpeg", "gif", "tif", "tiff"])
if up is None:
    st.info("Upload an image to start.")
    st.stop()

img = load_image(up.getvalue())
st.write(img.mode, img.size)
st.image(img)
