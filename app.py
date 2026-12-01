import hashlib
import io
import math

import numpy as np
import streamlit as st
from PIL import Image, ImageDraw
from streamlit_image_coordinates import streamlit_image_coordinates

DISPLAY_WIDTH = 800   # the plot is shown at this width (in screen pixels)
DOT_RADIUS = 5        # size of the data dots

CAL_NAMES = ["X1", "X2", "Y1", "Y2"]
CAL_HELP = {
    "X1": "a labelled tick on the x-axis, near the LEFT",
    "X2": "another labelled tick on the x-axis, near the RIGHT",
    "Y1": "a labelled tick on the y-axis, near the BOTTOM",
    "Y2": "another labelled tick on the y-axis, near the TOP",
}
MODE_CAL = "📐 Calibrate axes"
MODE_ADD = "➕ Add points"


st.set_page_config(page_title="Plot Digitizer", page_icon="📈", layout="wide")


# ---------------------------------------------------------------------------
# Image loading (Step 2)
# ---------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
# Calibration maths (Step 4)
# ---------------------------------------------------------------------------
def make_calibration(cal, values, xlog, ylog):
    """Check the 4 calibration points + values. Returns (calibration, error)."""
    missing = [k for k in CAL_NAMES if cal[k] is None]
    if missing:
        return None, "Still to place: " + ", ".join(missing)
    if values["X1"] == values["X2"]:
        return None, "X1 and X2 need different values."
    if values["Y1"] == values["Y2"]:
        return None, "Y1 and Y2 need different values."
    if xlog and (values["X1"] <= 0 or values["X2"] <= 0):
        return None, "A log x-axis needs X1 and X2 values above 0."
    if ylog and (values["Y1"] <= 0 or values["Y2"] <= 0):
        return None, "A log y-axis needs Y1 and Y2 values above 0."

    X1, X2, Y1, Y2 = (np.array(cal[k], dtype=float) for k in CAL_NAMES)
    u = X2 - X1        # arrow along the x-axis (in pixels)
    v = Y2 - Y1        # arrow along the y-axis (in pixels)
    if np.linalg.norm(u) < 3 or np.linalg.norm(v) < 3:
        return None, "Two calibration points on the same axis are on top of each other."
    # If u and v point the same way, the equations below have no solution.
    cross = u[0] * v[1] - u[1] * v[0]
    if abs(cross) < 0.1 * np.linalg.norm(u) * np.linalg.norm(v):
        return None, "X1→X2 and Y1→Y2 are almost parallel. Check you clicked the right axes."

    return {"X1": X1, "Y1": Y1, "u": u, "v": v, "values": values,
            "xlog": xlog, "ylog": ylog}, None


def fraction_to_value(f, v1, v2, log):
    """f = how far from v1 (f=0) to v2 (f=1). Linear or log axis."""
    if log:
        return 10 ** (math.log10(v1) + f * (math.log10(v2) - math.log10(v1)))
    return v1 + f * (v2 - v1)


def pixel_to_data(cal, point):
    """Turn an image pixel into real (x, y) values.

    Works for tilted scans: we measure along the plot's own axes.
      point - X1 = s*u + t*v   ->  s = fraction of the way from X1 to X2
      point - Y1 = r*v + q*u   ->  r = fraction of the way from Y1 to Y2
    """
    p = np.array(point, dtype=float)
    u, v = cal["u"], cal["v"]
    s, _ = np.linalg.solve(np.column_stack([u, v]), p - cal["X1"])
    r, _ = np.linalg.solve(np.column_stack([v, u]), p - cal["Y1"])
    vals = cal["values"]
    x = fraction_to_value(s, vals["X1"], vals["X2"], cal["xlog"])
    y = fraction_to_value(r, vals["Y1"], vals["Y2"], cal["ylog"])
    return x, y


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------
def draw_plot(img, points, cal, scale):
    """Resized copy of the image with calibration marks and data dots drawn on."""
    w, h = img.size
    shown = img.resize((round(w * scale), round(h * scale)))
    d = ImageDraw.Draw(shown)

    def sc(p):
        return p[0] * scale, p[1] * scale

    # Calibration: thin lines along each axis, then a labelled cross per point.
    for a, b in (("X1", "X2"), ("Y1", "Y2")):
        if cal[a] is not None and cal[b] is not None:
            d.line([sc(cal[a]), sc(cal[b])], fill="#1f63b4", width=1)
    for name in CAL_NAMES:
        if cal[name] is None:
            continue
        x, y = sc(cal[name])
        d.line([(x - 10, y), (x + 10, y)], fill="#1f63b4", width=2)
        d.line([(x, y - 10), (x, y + 10)], fill="#1f63b4", width=2)
        d.text((x + 6, y - 18), name, fill="#1f63b4")

    # Data points
    for p in points:
        x, y = sc(p)
        d.ellipse([x - DOT_RADIUS, y - DOT_RADIUS, x + DOT_RADIUS, y + DOT_RADIUS],
                  fill="red", outline="white", width=2)
    return shown


# ---------------------------------------------------------------------------
# Memory that survives reruns (Streamlit reruns this whole file on every click)
# ---------------------------------------------------------------------------
ss = st.session_state
ss.setdefault("points", [])                              # data points, image pixels
ss.setdefault("cal", {k: None for k in CAL_NAMES})       # calibration points, image pixels
ss.setdefault("cal_target", "X1")                        # which calibration point is next
ss.setdefault("mode", MODE_CAL)
ss.setdefault("last_click", None)                        # so a click isn't added twice
ss.setdefault("image_id", None)                          # which image all this belongs to


def undo_point():
    if ss.points:
        ss.points.pop()


def clear_points():
    ss.points = []


def reset_calibration():
    ss.cal = {k: None for k in CAL_NAMES}
    ss.cal_target = "X1"
    ss.mode = MODE_CAL


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
st.title("📈 Plot Digitizer")

up = st.file_uploader("Upload a plot", type=["png", "jpg", "jpeg", "gif", "tif", "tiff"])
if up is None:
    st.info("Upload an image of a graph to start.")
    st.stop()

data = up.getvalue()
img = load_image(data)

# A different image was uploaded -> start over.
image_id = hashlib.md5(data).hexdigest()
if ss.image_id != image_id:
    ss.image_id = image_id
    ss.points = []
    reset_calibration()

left, right = st.columns([3, 1.3], gap="large")

# ---------------- Right column: mode + calibration ----------------
with right:
    # Radios without a `key`, so the code below may change ss.mode / ss.cal_target freely.
    ss.mode = st.radio("What do clicks do?", [MODE_CAL, MODE_ADD],
                       index=[MODE_CAL, MODE_ADD].index(ss.mode))

    st.subheader("Axis calibration")
    if ss.mode == MODE_CAL:
        ss.cal_target = st.radio("Next click places:", CAL_NAMES, horizontal=True,
                                 index=CAL_NAMES.index(ss.cal_target))

    values = {}
    c1, c2 = st.columns(2)
    for col, name, default in ((c1, "X1", 0.0), (c2, "X2", 1.0),
                               (c1, "Y1", 0.0), (c2, "Y2", 1.0)):
        tick = "✅" if ss.cal[name] is not None else "⬜"
        values[name] = col.number_input(f"{tick} {name} value", value=default,
                                        format="%g", key=f"val_{name}")
    xlog = c1.checkbox("Log x-axis", key="xlog")
    ylog = c2.checkbox("Log y-axis", key="ylog")
    st.button("Reset calibration", on_click=reset_calibration)

    cal, cal_error = make_calibration(ss.cal, values, xlog, ylog)
    if cal is not None:
        st.success("Calibrated ✓")
    elif all(ss.cal[k] is not None for k in CAL_NAMES):
        st.error(cal_error)

# ---------------- Left column: instructions, buttons, plot ----------------
with left:
    if ss.mode == MODE_CAL:
        st.info(f"**Calibrate:** click **{ss.cal_target}**: {CAL_HELP[ss.cal_target]}. "
                "Then type its value on the right.")
    elif cal is None:
        st.warning("Finish calibrating first (see the right-hand side).")
    else:
        st.info("**Add points:** click on the curve.")

    b1, b2, b3 = st.columns([1, 1, 4])
    b1.button("↩️ Undo", on_click=undo_point, disabled=not ss.points)
    b2.button("🧹 Clear", on_click=clear_points, disabled=not ss.points)
    b3.write(f"**{len(ss.points)}** points")

    scale = DISPLAY_WIDTH / img.width
    shown = draw_plot(img, ss.points, ss.cal, scale)
    click = streamlit_image_coordinates(shown, key="plot")

# ---------------- Handle a new click ----------------
if click is not None:
    this_click = (click["x"], click["y"], click.get("unix_time"))
    if this_click != ss.last_click:
        ss.last_click = this_click
        shown_width = click.get("width") or shown.width
        k = img.width / shown_width                    # screen px -> image px
        p = (click["x"] * k, click["y"] * k)

        if ss.mode == MODE_CAL:
            ss.cal[ss.cal_target] = p
            still_missing = [n for n in CAL_NAMES if ss.cal[n] is None]
            if still_missing:
                ss.cal_target = still_missing[0]       # move on to the next one
            else:
                ss.mode = MODE_ADD                     # all 4 placed: start digitizing
        elif cal is not None:
            ss.points.append(p)
        st.rerun()                                     # redraw right away

# ---------------- Table of values ----------------
with right:
    st.subheader("Points")
    if not ss.points:
        st.caption("No points yet.")
    elif cal is None:
        st.caption("Values appear once the axes are calibrated.")
    else:
        rows = [pixel_to_data(cal, p) for p in ss.points]
        st.dataframe([{"x": float(f"{x:.6g}"), "y": float(f"{y:.6g}")} for x, y in rows])
