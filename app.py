import csv
import hashlib
import io
import math

import numpy as np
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
ERASE_RADIUS = 12     # click within this many screen pixels of a dot to erase it

# One colour per dataset, chosen to be easy to tell apart.
PALETTE = ["#e6194B", "#3cb44b", "#4363d8", "#f58231", "#911eb4",
           "#00a3b4", "#f032e6", "#9A6324", "#469990", "#808000"]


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
def draw_plot(img, datasets, active, cal, scale):
    """Resized copy of the image with calibration marks and data dots drawn on."""
    w, h = img.size
    shown = img.resize((round(w * scale), round(h * scale)))
    d = ImageDraw.Draw(shown)
    try:
        font = ImageFont.load_default(size=16)
    except TypeError:                     # older Pillow
        font = ImageFont.load_default()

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
        d.text((x + 6, y - 22), name, fill="#1f63b4", font=font,
               stroke_width=3, stroke_fill="white")

    # Data points: each dataset in its own colour; the active one drawn bigger.
    for i, ds in enumerate(datasets):
        r = DOT_RADIUS + 1 if i == active else DOT_RADIUS - 1
        for p in ds["points"]:
            x, y = sc(p)
            d.ellipse([x - r, y - r, x + r, y + r], fill=ds["color"],
                      outline="white", width=2 if i == active else 1)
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
    for ds in ss.datasets:
        ds["points"] = []
    reset_calibration()

left, right = st.columns([3, 1.3], gap="large")

# ---------------- Right column: mode + calibration ----------------
with right:
    # Radios without a `key`, so the code below may change ss.mode / ss.cal_target freely.
    ss.mode = st.radio("What do clicks do?", MODES, index=MODES.index(ss.mode))

    st.subheader("Axis calibration")
    if ss.mode == MODE_CAL:
        ss.cal_target = st.radio("Next click places:", CAL_NAMES, horizontal=True,
                                 index=CAL_NAMES.index(ss.cal_target))

    a1, a2 = st.columns(2)
    x_label = a1.text_input("x-axis label", value="x", key="x_label").strip() or "x"
    y_label = a2.text_input("y-axis label", value="y", key="y_label").strip() or "y"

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

# ---------------- Right column: datasets ----------------
with right:
    st.subheader("Datasets")
    ss.active = min(ss.active, len(ss.datasets) - 1)
    ss.active = st.selectbox(
        "Active dataset (new clicks go here)",
        range(len(ss.datasets)),
        index=ss.active,
        format_func=lambda i: f"{ss.datasets[i]['name']}  ·  {len(ss.datasets[i]['points'])} pts",
    )
    ds = ss.datasets[ss.active]
    n1, n2 = st.columns([3, 1])
    ds["name"] = n1.text_input("Name", value=ds["name"], key=f"name_{ds['id']}")
    ds["color"] = n2.color_picker("Colour", value=ds["color"], key=f"color_{ds['id']}")
    d1, d2 = st.columns(2)
    d1.button("➕ New dataset", on_click=add_dataset, width="stretch")
    d2.button("🗑️ Delete dataset", on_click=delete_dataset, width="stretch")

# ---------------- Left column: instructions, buttons, plot ----------------
with left:
    if ss.mode == MODE_CAL:
        st.info(f"**Calibrate:** click **{ss.cal_target}**: {CAL_HELP[ss.cal_target]}. "
                "Then type its value on the right.")
    elif ss.mode == MODE_ERASE:
        st.info("**Erase:** click on a dot to delete it.")
    elif cal is None:
        st.warning("Finish calibrating first (see the right-hand side).")
    else:
        st.info(f"**Adding points to “{ds['name']}”:** click on the curve.")

    b1, b2, b3 = st.columns([1, 1, 4])
    b1.button("↩️ Undo", on_click=undo_point, disabled=not ds["points"])
    b2.button("🧹 Clear", on_click=clear_points, disabled=not ds["points"])
    b3.write(f"**{len(ds['points'])}** points in “{ds['name']}”")

    scale = DISPLAY_WIDTH / img.width
    shown = draw_plot(img, ss.datasets, ss.active, ss.cal, scale)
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
        elif ss.mode == MODE_ADD and cal is not None:
            ds["points"].append(p)
        elif ss.mode == MODE_ERASE:
            # Find the closest dot (in any dataset) within ERASE_RADIUS on screen.
            best = None
            for di, other in enumerate(ss.datasets):
                for pi, q in enumerate(other["points"]):
                    dist = math.hypot(q[0] - p[0], q[1] - p[1]) * scale
                    if dist <= ERASE_RADIUS and (best is None or dist < best[0]):
                        best = (dist, di, pi)
            if best:
                ss.datasets[best[1]]["points"].pop(best[2])
        st.rerun()                                     # redraw right away

# ---------------- Table of values ----------------
with right:
    st.subheader(f"Points in “{ds['name']}”")
    if not ds["points"]:
        st.caption("No points yet.")
    elif cal is None:
        st.caption("Values appear once the axes are calibrated.")
    else:
        rows = [pixel_to_data(cal, p) for p in ds["points"]]
        st.dataframe({x_label: [float(fmt(x)) for x, _ in rows],
                      y_label if y_label != x_label else y_label + " ": [float(fmt(y)) for _, y in rows]})

# ---------------- Export ----------------
with left:
    st.subheader("Download data")
    total = sum(len(d["points"]) for d in ss.datasets)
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
        n_sets = sum(1 for d in ss.datasets if d["points"])
        st.caption(f"{total} points in {n_sets} dataset(s).")
        with st.expander("Preview the CSV"):
            st.code(csv_text, language="text")
