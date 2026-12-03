import csv
import hashlib
import io
import math

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageFont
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
MODE_ERASE = "🧽 Erase points"
MODES = [MODE_CAL, MODE_ADD, MODE_ERASE]
ERASE_RADIUS = 20     # click within this many screen pixels of a dot to erase it

# One colour per dataset, chosen to be easy to tell apart.
PALETTE = ["#d63384", "#3cb44b", "#4363d8", "#f58231", "#911eb4",
           "#00a3b4", "#f032e6", "#9A6324", "#469990", "#808000"]


st.set_page_config(page_title="Plot Digitizer", page_icon="🌸", layout="wide",
                   initial_sidebar_state="expanded")

# ---------------------------------------------------------------------------
# Look and feel: a Y2K / MySpace-style theme. This is ONLY styling (CSS) plus
# three tiny helpers below; none of it changes how the digitizer works.
# Colours are in .streamlit/config.toml; the two background images are in static/
# (served at app/static/<name> because enableStaticServing is on in config.toml).
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Great+Vibes&family=Pixelify+Sans:wght@400;600&display=swap');
    /* ONE palette for the whole app: change a colour here and it changes everywhere */
    :root {
        --rose:      #d63384;   /* main accent: title, title bars, buttons */
        --rose-deep: #a8235f;   /* darker accent: marquee, stripes, small text */
        --pink:      #f19cc4;   /* borders and outlines */
        --blush:     #fbdcea;   /* soft fills */
        --cream:     #fff7fa;   /* the white-ish page */
        --ink:       #3d1f33;   /* body text */
    }

    /* Page: white polka dots over the pink sigilism image */
    [data-testid="stAppViewContainer"] {
        background-color: var(--blush);
        background-image:
            radial-gradient(rgba(255,255,255,0.9) 2.2px, transparent 2.6px),
            linear-gradient(rgba(251, 220, 234, 0.6), rgba(251, 220, 234, 0.6)),
            url("app/static/pink_sigilism.jpg");
        background-size: 26px 26px, cover, cover;
        background-attachment: fixed;
    }
    [data-testid="stHeader"] { background: transparent; }

    /* Sidebar: coquette lace, with a dashed pink edge */
    section[data-testid="stSidebar"] {
        background:
            linear-gradient(rgba(255, 250, 252, 0.5), rgba(255, 250, 252, 0.5)),
            url("app/static/coquette_lace.jpg") center / cover;
        border-right: 3px dashed var(--pink);
    }

    /* Main area: one big white "page" with a double pink border and a
       chunky retro offset shadow */
    .block-container, [data-testid="stMainBlockContainer"] {
        background: var(--cream);
        border: 3px solid var(--pink);
        outline: 2px dashed var(--pink);
        outline-offset: -12px;
        border-radius: 14px;
        box-shadow: 8px 8px 0 var(--pink);
        padding: 1.6rem 2.4rem 2.4rem !important;
        margin: 2.2rem 1.75rem;
        max-width: calc(100% - 3.5rem);
    }

    /* Calligraphy title */
    h1 {
        font-family: 'Great Vibes', cursive !important;
        font-weight: 400 !important;
        font-size: 3.4rem !important;
        color: var(--rose) !important;
        padding: 0 !important;
    }
    section[data-testid="stSidebar"] h1 { font-size: 2.4rem !important; }

    /* Header banner: gingham with the title on a white label */
    .y2k-banner {
        background-color: #fff;
        background-image:
            linear-gradient(90deg, rgba(241,156,196,0.45) 50%, transparent 50%),
            linear-gradient(rgba(241,156,196,0.45) 50%, transparent 50%);
        background-size: 22px 22px;
        border: 2px solid var(--pink);
        border-radius: 12px;
        padding: 0.9rem;
        text-align: center;
    }
    .y2k-banner .label {
        display: inline-block;
        background: var(--cream);
        border: 2px dashed var(--pink);
        border-radius: 999px;
        padding: 0.1rem 2.2rem 0.4rem;
    }
    .y2k-banner .tagline, .y2k-marquee, .y2k-bar, .y2k-badge {
        font-family: 'Pixelify Sans', monospace;
    }
    .y2k-banner .tagline { color: var(--rose-deep); font-size: 0.95rem; margin-top: -0.4rem; }

    /* Scrolling MySpace marquee */
    .y2k-marquee {
        background: var(--rose-deep);
        color: #fff;
        border-radius: 8px;
        padding: 0.25rem 0;
        margin: 0.7rem 0 1.1rem;
        font-size: 0.95rem;
        letter-spacing: 1px;
    }

    /* Striped title bar used on each box ("♡ datasets ♡" etc.) */
    .y2k-bar {
        background: repeating-linear-gradient(45deg, var(--rose) 0 8px, var(--rose-deep) 8px 16px);
        color: #fff;
        text-shadow: 1px 1px 0 rgba(0,0,0,0.25);
        border: 2px solid #fff;
        outline: 2px solid var(--pink);
        border-radius: 8px;
        padding: 0.2rem 0.6rem;
        margin: 0.6rem 0 0.7rem;
        text-align: center;
        font-size: 1.05rem;
        letter-spacing: 1.5px;
    }


    /* Footer badges, like 88x31 website buttons */
    .y2k-footer { text-align: center; margin-top: 1.6rem; }
    .y2k-badge {
        display: inline-block;
        width: 88px; height: 31px; line-height: 27px;
        margin: 2px; border: 2px outset var(--pink); border-radius: 3px;
        font-size: 0.75rem; color: #fff; text-shadow: 1px 1px 0 #00000055;
    }
    .y2k-footer .small { font-size: 0.8rem; color: var(--rose-deep); margin-top: 0.4rem; }

    /* Rounded pill buttons in the pixel font */
    .stButton > button, .stDownloadButton > button {
        border-radius: 999px !important;
        border: 2px solid var(--pink) !important;
        font-family: 'Pixelify Sans', monospace !important;
    }
    [data-testid="stExpander"] {
        border: 2px dashed var(--pink) !important;
        border-radius: 12px !important;
    }
    [data-testid="stAlertContainer"]:has([data-testid="stAlertContentInfo"]) {
        background: var(--blush) !important;
        border: 2px dashed var(--pink);
        color: var(--ink) !important;
    }
    [data-testid="stAlertContentInfo"], [data-testid="stAlertContentInfo"] * { color: var(--ink) !important; }
    iframe[title*="streamlit_image_coordinates"] {
        border: 3px solid var(--pink);
        border-radius: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def box_title(text):
    """A striped pink title bar, e.g. box_title("datasets") -> ♡ datasets ♡"""
    st.markdown(f'<div class="y2k-bar">♡ {text} ♡</div>', unsafe_allow_html=True)


def page_header():
    """Gingham banner with the title, plus the scrolling marquee underneath."""
    st.markdown(
        '<div class="y2k-banner"><div class="label"><h1>Plot Digitizer</h1>'
        '<div class="tagline">✧ turn a picture of a graph back into numbers ✧</div></div></div>'
        '<div class="y2k-marquee"><marquee scrollamount="4">'
        '✧･ﾟ: *✧･ﾟ:* &nbsp; welcome to the plot digitizer ♡ upload a graph ♡ calibrate the axes '
        '♡ click the points ♡ download your data &nbsp; *:･ﾟ✧*:･ﾟ✧'
        '</marquee></div>',
        unsafe_allow_html=True,
    )


def page_footer():
    """Little 88x31-style badges at the bottom of the page."""
    badges = [("♡ NE111", "var(--rose)"), ("python", "var(--rose-deep)"),
              ("streamlit", "var(--rose)"), ("y2k 4ever", "var(--rose-deep)")]
    html = "".join(f'<span class="y2k-badge" style="background:{c}">{t}</span>' for t, c in badges)
    st.markdown(f'<div class="y2k-footer">{html}'
                '<div class="small">made with ♡ · best viewed on any browser</div></div>',
                unsafe_allow_html=True)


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
        return None, "Still to place on the plot: " + ", ".join(missing)
    empty = [k for k in CAL_NAMES if values[k] is None]
    if empty:
        return None, "Type the axis value for: " + ", ".join(empty)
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


def value_to_fraction(value, v1, v2, log):
    """Inverse of fraction_to_value. Returns None if impossible (log of <= 0)."""
    if log:
        if value <= 0:
            return None
        return (math.log10(value) - math.log10(v1)) / (math.log10(v2) - math.log10(v1))
    return (value - v1) / (v2 - v1)


def data_to_pixel(cal, x, y):
    """Inverse of pixel_to_data: real (x, y) -> image pixel (used by the editable table)."""
    vals = cal["values"]
    s = value_to_fraction(x, vals["X1"], vals["X2"], cal["xlog"])
    r = value_to_fraction(y, vals["Y1"], vals["Y2"], cal["ylog"])
    if s is None or r is None:
        return None
    u, v = cal["u"], cal["v"]
    # Y1 - X1 = a*u + b*v  (how the two axis lines are offset from each other)
    _, b = np.linalg.solve(np.column_stack([u, v]), cal["Y1"] - cal["X1"])
    p = cal["X1"] + s * u + (r + b) * v
    return float(p[0]), float(p[1])


@st.cache_data(show_spinner=False)
def make_sample(kind):
    """Draw a demo plot so anyone can try the app without their own image."""
    W, H = 900, 640
    L, R, T, B = 120, 860, 40, 550
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    try:
        f, fbig = ImageFont.load_default(size=18), ImageFont.load_default(size=22)
    except TypeError:
        f = fbig = ImageFont.load_default()
    logy = kind == "semilog"

    def X(x):
        return L + x / 10 * (R - L)

    def Y(y):
        return B - (math.log10(y) / 3 if logy else y / 100) * (B - T)

    for x in range(0, 11, 2):
        d.line([(X(x), T), (X(x), B)], fill="#dddddd")
        d.line([(X(x), B), (X(x), B + 8)], fill="black", width=2)
        d.text((X(x), B + 14), str(x), fill="black", font=f, anchor="mt")
    for y in ([1, 10, 100, 1000] if logy else range(0, 101, 20)):
        d.line([(L, Y(y)), (R, Y(y))], fill="#dddddd")
        d.line([(L - 8, Y(y)), (L, Y(y))], fill="black", width=2)
        d.text((L - 14, Y(y)), str(y), fill="black", font=f, anchor="rm")
    d.line([(L, B), (R, B)], fill="black", width=2)
    d.line([(L, T), (L, B)], fill="black", width=2)
    d.text(((L + R) / 2, B + 50), "Time (s)", fill="black", font=fbig, anchor="mt")
    d.text((22, (T + B) / 2), "Signal", fill="black", font=fbig, anchor="lm")
    xs = np.linspace(0, 10, 41)
    if logy:
        curves = [(2 * 1.8 ** xs, "#1f77b4"), (10 ** (0.25 * xs), "#d62728")]
    else:
        curves = [(xs ** 2, "#1f77b4"), (20 + 6 * xs, "#d62728")]
    for ys, col in curves:
        d.line([(X(x), Y(y)) for x, y in zip(xs, ys)], fill=col, width=3)
        for x, y in zip(xs[::4], ys[::4]):
            d.ellipse([X(x) - 5, Y(y) - 5, X(x) + 5, Y(y) + 5], fill=col)
    if logy:   # pretend it's a slightly crooked scan
        img = img.rotate(-3, expand=True, fillcolor="white", resample=Image.BICUBIC)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


# ---------------------------------------------------------------------------
# CSV export (Step 6)
# ---------------------------------------------------------------------------
def fmt(v):
    """6 significant figures: 3.2000000004 -> 3.2"""
    return f"{v:.6g}"


def build_csv(cal, datasets, x_label, y_label, sort_by_x=False):
    """CSV in the handout's format:
         row 1: dataset names (each above its x column, blank above y)
         row 2: axis labels
         then : x, y pairs side by side; shorter datasets get blank cells
    """
    columns = []
    for ds in datasets:
        if not ds["points"]:
            continue                                   # skip empty datasets
        rows = [pixel_to_data(cal, p) for p in ds["points"]]
        if sort_by_x:
            rows.sort(key=lambda r: r[0])
        columns.append((ds["name"], rows))

    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")          # csv adds quotes if a name has a comma
    w.writerow([cell for name, _ in columns for cell in (name, "")])
    w.writerow([cell for _ in columns for cell in (x_label, y_label)])
    longest = max((len(rows) for _, rows in columns), default=0)
    for i in range(longest):
        line = []
        for _, rows in columns:
            line += [fmt(rows[i][0]), fmt(rows[i][1])] if i < len(rows) else ["", ""]
        w.writerow(line)
    return out.getvalue()


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------
def get_view(img, zoom, pan_x, pan_y):
    """Which part of the image to show: (left, top, width, height, scale).

    zoom 1 = whole image. pan_x / pan_y (0-100 %) choose the centre when zoomed.
    scale converts image pixels -> screen pixels.
    """
    W, H = img.size
    vw, vh = W / zoom, H / zoom
    left = min(max(pan_x / 100 * W - vw / 2, 0), W - vw)
    top = min(max(pan_y / 100 * H - vh / 2, 0), H - vh)
    return left, top, vw, vh, DISPLAY_WIDTH / vw


def draw_plot(img, datasets, active, cal, view):
    """The visible part of the image, enlarged, with calibration marks and dots drawn on."""
    left, top, vw, vh, scale = view
    resample = Image.LANCZOS if scale < 1 else Image.BICUBIC
    shown = img.resize((DISPLAY_WIDTH, max(1, round(vh * scale))), resample,
                       box=(left, top, left + vw, top + vh))
    d = ImageDraw.Draw(shown)
    try:
        font = ImageFont.load_default(size=16)
    except TypeError:                     # older Pillow
        font = ImageFont.load_default()

    def sc(p):                       # image pixel -> screen pixel
        return (p[0] - left) * scale, (p[1] - top) * scale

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
        d.text((x + 6, y - 22), name, fill="#1f63b4", font=font,
               stroke_width=3, stroke_fill="white")

    # Data points: each dataset in its own colour; the active one drawn bigger.
    # A white halo + black ring makes them stand out even on a line of the same colour.
    for i, ds in enumerate(datasets):
        r = DOT_RADIUS + 1 if i == active else DOT_RADIUS - 1
        for p in ds["points"]:
            x, y = sc(p)
            d.ellipse([x - r - 3, y - r - 3, x + r + 3, y + r + 3], fill="white")
            d.ellipse([x - r - 1.5, y - r - 1.5, x + r + 1.5, y + r + 1.5], fill="black")
            d.ellipse([x - r, y - r, x + r, y + r], fill=ds["color"])
    return shown


# ---------------------------------------------------------------------------
# Memory that survives reruns (Streamlit reruns this whole file on every click)
# ---------------------------------------------------------------------------
ss = st.session_state
ss.setdefault("next_id", 1)                              # for naming new datasets
ss.setdefault("cal", {k: None for k in CAL_NAMES})       # calibration points, image pixels
ss.setdefault("cal_target", "X1")                        # which calibration point is next
ss.setdefault("mode", MODE_CAL)
ss.setdefault("last_click", None)                        # so a click isn't added twice
ss.setdefault("image_id", None)                          # which image all this belongs to
ss.setdefault("sample", None)                            # which demo plot is loaded, if any
ss.setdefault("flash", None)                             # one-off message for the next run
ss.setdefault("zoom", 1.0)
ss.setdefault("pan_x", 50)
ss.setdefault("pan_y", 50)


def new_dataset():
    """A new empty dataset with the next unused colour."""
    used = {d["color"] for d in ss.get("datasets", [])}
    color = next((c for c in PALETTE if c not in used), PALETTE[ss.next_id % len(PALETTE)])
    ds = {"id": ss.next_id, "name": f"Dataset {ss.next_id}", "color": color, "points": []}
    ss.next_id += 1
    return ds


if "datasets" not in ss:
    ss.datasets = [new_dataset()]   # each: {"id", "name", "color", "points": [(px, py), ...]}
ss.setdefault("active", 0)          # index of the dataset new clicks go into


# Button callbacks run BEFORE the rerun, so they're allowed to change session state.
def undo_point():
    pts = ss.datasets[ss.active]["points"]
    if pts:
        pts.pop()


def clear_points():
    ss.datasets[ss.active]["points"] = []


def add_dataset():
    ss.datasets.append(new_dataset())
    ss.active = len(ss.datasets) - 1
    ss.mode = MODE_ADD


def delete_dataset():
    if len(ss.datasets) == 1:          # always keep one dataset; just empty it
        ss.datasets[0]["points"] = []
    else:
        ss.datasets.pop(ss.active)
        ss.active = max(0, ss.active - 1)


def reset_calibration():
    ss.cal = {k: None for k in CAL_NAMES}
    ss.cal_target = "X1"
    ss.mode = MODE_CAL


def load_sample(kind):
    ss.sample = kind


def reset_zoom():
    ss.zoom, ss.pan_x, ss.pan_y = 1.0, 50, 50


# ---------------------------------------------------------------------------
# Sidebar: how-to, upload, axis labels
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("Plot Digitizer")
    st.markdown(
        "**How to use it**\n"
        "1. **Upload** an image of a plot\n"
        "2. **Calibrate:** click 2 known ticks on each axis and type their values\n"
        "3. **Add points:** click on the curve (one dataset per line)\n"
        "4. **Download** the CSV below the plot"
    )
    st.divider()
    up = st.file_uploader("1 · Upload a plot", type=["png", "jpg", "jpeg", "gif", "tif", "tiff"],
                          help="PNG, JPG, GIF or TIFF, colour or greyscale.")
    if up is None:
        st.caption("No image handy? Try a sample:")
        s1, s2 = st.columns(2)
        s1.button("Linear", on_click=load_sample, args=("linear",), width="stretch")
        s2.button("Log, tilted", on_click=load_sample, args=("semilog",), width="stretch")
    st.divider()
    st.markdown("**Axis labels** (used in the table and CSV)")
    x_label = st.text_input("x-axis label", value="x", key="x_label").strip() or "x"
    y_label = st.text_input("y-axis label", value="y", key="y_label").strip() or "y"

# Which image are we using?
if up is not None:
    data, source = up.getvalue(), up.name
elif ss.sample:
    data, source = make_sample(ss.sample), f"sample ({ss.sample})"
else:
    page_header()
    st.info("⬅️ **Upload an image of a graph** in the sidebar to get started, "
            "or load one of the sample plots.")
    st.markdown(
        "- **Calibrate** with two known values on each axis. Linear, log and semi-log axes "
        "work, and so do slightly tilted scans.\n"
        "- **Digitize** by clicking on the curve. Each dataset gets its own colour.\n"
        "- **Fix mistakes** with Undo, click-to-erase, or by editing the table.\n"
        "- **Download** a CSV with dataset names, axis labels and the x-y values."
    )
    st.stop()

try:
    img = load_image(data)
except Exception:
    st.error("Sorry, that file couldn't be opened as an image. Try a PNG, JPG, GIF or TIFF.")
    st.stop()

# A different image was loaded -> start over.
image_id = hashlib.md5(data).hexdigest()
if ss.image_id != image_id:
    ss.image_id = image_id
    for d_ in ss.datasets:
        d_["points"] = []
    reset_calibration()
    reset_zoom()

page_header()
left, right = st.columns([3, 1.3], gap="large")

# ---------------- Right column: calibration ----------------
with right:
    n_placed = sum(ss.cal[k] is not None for k in CAL_NAMES)
    # values are read inside the expander, the check comes after
    with st.expander("📐 Axis calibration" + (" ✓" if ss.get("calibrated") else f" ({n_placed}/4 placed)"),
                     expanded=ss.mode == MODE_CAL or not ss.get("calibrated")):
        if ss.mode == MODE_CAL:
            ss.cal_target = st.radio("Next click places:", CAL_NAMES, horizontal=True,
                                     index=CAL_NAMES.index(ss.cal_target))
        values = {}
        c1, c2 = st.columns(2)
        for col, name in ((c1, "X1"), (c2, "X2"), (c1, "Y1"), (c2, "Y2")):
            tick = "✅" if ss.cal[name] is not None else "⬜"
            # Starts empty, so nobody gets "calibrated" by accident with made-up values.
            values[name] = col.number_input(f"{tick} {name} value", value=None, format="%g",
                                            placeholder="type value", key=f"val_{name}")
        xlog = c1.checkbox("Log x-axis", key="xlog")
        ylog = c2.checkbox("Log y-axis", key="ylog")
        st.button("Reset calibration", on_click=reset_calibration)

    cal, cal_error = make_calibration(ss.cal, values, xlog, ylog)
    ss.calibrated = cal is not None
    if cal is not None:
        st.success("Axes calibrated ✓")
    elif n_placed == 4:
        st.warning(cal_error)

# ---------------- Right column: datasets ----------------
with right:
    box_title("datasets")
    ss.active = min(ss.active, len(ss.datasets) - 1)
    ss.active = st.selectbox(
        "Active dataset (new clicks go here)",
        range(len(ss.datasets)),
        index=ss.active,
        format_func=lambda i: f"{ss.datasets[i]['name']}  ·  {len(ss.datasets[i]['points'])} pts",
    )
    ds = ss.datasets[ss.active]
    n1, n2 = st.columns([3, 1])
    ds["name"] = n1.text_input("Name", value=ds["name"], key=f"name_{ds['id']}").strip() or ds["name"]
    ds["color"] = n2.color_picker("Colour", value=ds["color"], key=f"color_{ds['id']}")
    d1, d2 = st.columns(2)
    d1.button("➕ New dataset", on_click=add_dataset, width="stretch")
    d2.button("🗑️ Delete", on_click=delete_dataset, width="stretch",
              help="Delete the active dataset")

# ---------------- Left column: mode, instructions, zoom, plot ----------------
with left:
    box_title("the plot")
    ss.mode = st.radio("What do clicks on the plot do?", MODES, horizontal=True,
                       index=MODES.index(ss.mode))

    if ss.flash:
        st.toast(ss.flash)
        ss.flash = None
    if ss.mode == MODE_CAL:
        st.info(f"**Step 2 · Calibrate:** click **{ss.cal_target}**, {CAL_HELP[ss.cal_target]}. "
                "Then type its value on the right.", icon="📐")
    elif ss.mode == MODE_ERASE:
        st.info("**Erase:** click on a dot to delete it.", icon="🧽")
    elif cal is None:
        st.warning(f"**Finish calibrating first:** {cal_error}. (Calibration panel, top right.)",
                   icon="📐")
    else:
        st.info(f"**Step 3 · Adding points to “{ds['name']}”:** click on the curve. "
                "Start a **New dataset** for each line.", icon="➕")

    z1, z2, z3, z4 = st.columns([1.3, 1.2, 1.2, 0.8])
    z1.select_slider("🔍 Zoom", options=[1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0], key="zoom",
                     format_func=lambda z: f"{z:g}×")
    zoomed = ss.zoom > 1
    z2.slider("↔ Pan", 0, 100, key="pan_x", disabled=not zoomed)
    z3.slider("↕ Pan", 0, 100, key="pan_y", disabled=not zoomed)
    z4.button("Reset zoom", on_click=reset_zoom, disabled=not zoomed)

    view = get_view(img, ss.zoom, ss.pan_x, ss.pan_y)
    shown = draw_plot(img, ss.datasets, ss.active, ss.cal, view)
    # use_column_width: shrink the picture to fit the column on smaller screens.
    # Clicks are scaled back using the width the browser actually drew it at.
    click = streamlit_image_coordinates(shown, key="plot", use_column_width="always",
                                        cursor="crosshair")

    b1, b2, b3 = st.columns([1, 1, 3])
    b1.button("↩️ Undo point", on_click=undo_point, disabled=not ds["points"], width="stretch")
    b2.button("🧹 Clear all", on_click=clear_points, disabled=not ds["points"], width="stretch")
    b3.caption(f"{source} · {img.width}×{img.height} px")

# ---------------- Handle a new click ----------------
if click is not None:
    this_click = (click["x"], click["y"], click.get("unix_time"))
    if this_click != ss.last_click:
        ss.last_click = this_click
        v_left, v_top, vw, vh, scale = view
        shown_width = click.get("width") or shown.width
        k = vw / shown_width                           # screen px -> image px
        p = (v_left + click["x"] * k, v_top + click["y"] * k)

        if ss.mode == MODE_CAL:
            ss.cal[ss.cal_target] = p
            still_missing = [n for n in CAL_NAMES if ss.cal[n] is None]
            if still_missing:
                ss.cal_target = still_missing[0]       # move on to the next one
            else:
                ss.mode = MODE_ADD                     # all 4 placed: start digitizing
                ss.flash = "All 4 points placed. Now type their values in the calibration panel."
        elif ss.mode == MODE_ADD:
            if cal is None:
                ss.flash = "Finish calibrating the axes before adding points."
            else:
                ds["points"].append(p)
        else:
            # Erase: closest dot (in any dataset) within ERASE_RADIUS on screen.
            best = None
            for di, other in enumerate(ss.datasets):
                for pi, q in enumerate(other["points"]):
                    dist = math.hypot(q[0] - p[0], q[1] - p[1]) * (shown_width / vw)
                    if dist <= ERASE_RADIUS and (best is None or dist < best[0]):
                        best = (dist, di, pi)
            if best:
                ss.datasets[best[1]]["points"].pop(best[2])
            else:
                ss.flash = "No dot there. Click right on a dot to erase it."
        st.rerun()                                     # redraw right away

# ---------------- Editable table of the active dataset ----------------
with right:
    box_title(f"points in {ds['name']}")
    if cal is None:
        st.caption("Values appear here once the axes are calibrated.")
    else:
        cur = pd.DataFrame([pixel_to_data(cal, p) for p in ds["points"]],
                           columns=["x", "y"], dtype=float)
        # The key changes whenever the points or calibration change, so the
        # editor always starts from the current values.
        version = hash((ds["id"], tuple(ds["points"]), tuple(values.values()), xlog, ylog,
                        tuple(ss.cal[k] for k in CAL_NAMES)))
        edited = st.data_editor(
            cur, key=f"editor_{version}", num_rows="dynamic", width="stretch",
            column_config={
                "x": st.column_config.NumberColumn(x_label, format="%.6g"),
                "y": st.column_config.NumberColumn(y_label, format="%.6g"),
            },
        )
        st.caption("Type in the table to fix a value, add or delete rows: the dots move to match.")
        edited = edited.dropna(how="all")
        if edited.isna().any().any():
            st.caption("⏳ Fill in both x and y to apply the new row.")
        elif edited.shape != cur.shape or not np.allclose(edited.to_numpy(float),
                                                          cur.to_numpy(float), rtol=1e-9):
            new_points = [data_to_pixel(cal, x, y) for x, y in edited.to_numpy(float)]
            if any(p is None for p in new_points):
                st.error("A log axis can't take values of 0 or below.")
            else:
                ds["points"] = new_points
                st.rerun()

# ---------------- Export ----------------
with left:
    box_title("download your data")
    total = sum(len(d_["points"]) for d_ in ss.datasets)
    if cal is None:
        st.caption("Calibrate the axes and add points to enable the download.")
    elif total == 0:
        st.caption("Add some points to enable the download.")
    else:
        e1, e2 = st.columns([2, 1])
        file_name = e1.text_input("File name", value="digitized_data.csv").strip() or "digitized_data.csv"
        if not file_name.lower().endswith(".csv"):
            file_name += ".csv"
        sort_by_x = e2.checkbox("Sort each dataset by x", key="sort_x")
        csv_text = build_csv(cal, ss.datasets, x_label, y_label, sort_by_x)
        st.download_button("⬇️ Download CSV", csv_text, file_name=file_name,
                           mime="text/csv", type="primary")
        n_sets = sum(1 for d_ in ss.datasets if d_["points"])
        st.caption(f"{total} points in {n_sets} dataset(s).")
        with st.expander("Preview the CSV"):
            st.code(csv_text, language="text")

page_footer()
