import hashlib
import io

import numpy as np
import streamlit as st
from PIL import Image, ImageDraw
from streamlit_image_coordinates import streamlit_image_coordinates

DISPLAY_WIDTH = 800   # the plot is shown at this width (in screen pixels)
DOT_RADIUS = 5        # size of the dots drawn on the plot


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


def draw_points(img, points, scale):
    """Return a resized copy of the image with a dot at every point.

    Points are stored in ORIGINAL image pixels; `scale` converts them
    to the pixels of the resized copy that's shown on screen.
    """
    w, h = img.size
    shown = img.resize((round(w * scale), round(h * scale)))
    d = ImageDraw.Draw(shown)
    for x, y in points:
        sx, sy = x * scale, y * scale
        d.ellipse([sx - DOT_RADIUS, sy - DOT_RADIUS, sx + DOT_RADIUS, sy + DOT_RADIUS],
                  fill="red", outline="white", width=2)
    return shown


# ---------------------------------------------------------------------------
# Memory that survives reruns (Streamlit reruns this whole file on every click)
# ---------------------------------------------------------------------------
if "points" not in st.session_state:
    st.session_state.points = []        # clicked points, in original image pixels
if "last_click" not in st.session_state:
    st.session_state.last_click = None  # so the same click isn't added twice
if "image_id" not in st.session_state:
    st.session_state.image_id = None    # which image the points belong to


def undo_point():
    if st.session_state.points:
        st.session_state.points.pop()


def clear_points():
    st.session_state.points = []


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
st.title("Plot Digitizer")

up = st.file_uploader("Upload a plot", type=["png", "jpg", "jpeg", "gif", "tif", "tiff"])
if up is None:
    st.info("Upload an image to start.")
    st.stop()

data = up.getvalue()
img = load_image(data)

# A different image was uploaded -> forget the old points.
image_id = hashlib.md5(data).hexdigest()
if st.session_state.image_id != image_id:
    st.session_state.image_id = image_id
    st.session_state.points = []

# Buttons
c1, c2, c3 = st.columns([1, 1, 4])
c1.button("↩️ Undo", on_click=undo_point, disabled=not st.session_state.points)
c2.button("🧹 Clear", on_click=clear_points, disabled=not st.session_state.points)
c3.write(f"**{len(st.session_state.points)}** points · click on the plot to add one")

# Show the image (with dots) and wait for a click.
scale = DISPLAY_WIDTH / img.width
shown = draw_points(img, st.session_state.points, scale)
click = streamlit_image_coordinates(shown, key="plot")

# A new click: convert screen pixels back to original image pixels and store it.
if click is not None:
    this_click = (click["x"], click["y"], click.get("unix_time"))
    if this_click != st.session_state.last_click:
        st.session_state.last_click = this_click
        shown_width = click.get("width") or shown.width   # width it was drawn at on screen
        k = img.width / shown_width
        st.session_state.points.append((click["x"] * k, click["y"] * k))
        st.rerun()   # redraw right away so the new dot shows

# Table of clicked points (still in pixels; real values come in Step 4)
if st.session_state.points:
    st.dataframe(
        [{"x (px)": round(x, 1), "y (px)": round(y, 1)} for x, y in st.session_state.points],
        hide_index=False,
    )
