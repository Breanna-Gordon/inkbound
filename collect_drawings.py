import csv
import random
import time
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image, ImageOps
from streamlit_drawable_canvas import st_canvas

# A drawing session: the page names an object, the person draws it on the game's own canvas, and each drawing
# is saved with its label, who drew it and how long it took (data/collected/). Run with:
# streamlit run collect_drawings.py

# Objects from Quick, Draw! that fit a fantasy adventure, so the trained CNN already knows every one.
WORDS = ["sword", "axe", "crown", "key", "castle", "dragon", "candle", "door", "bridge", "tree",
         "mountain", "moon", "campfire", "skull", "snake", "bird", "horse", "hat", "lantern", "map"]

FOLDER = Path("data/collected")
LOG = FOLDER / "drawings.csv"
FIELDS = ["file", "label", "person", "seconds", "mode"]

# The same canvas as the play screen in app.py, so these drawings look like real in-game ones.
W, H = 576, 384
PAPER = (248, 239, 217)
PEN = "#8e2a1f"


def read_log():
    if not LOG.exists():
        return []
    with open(LOG, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def next_word(skipped):
    """The object with the fewest drawings so far (ties picked at random), so every object gets about as many."""
    counts = {w: 0 for w in WORDS}
    for row in read_log():
        if row["label"] in counts:
            counts[row["label"]] += 1
    options = [w for w in WORDS if w not in skipped] or WORDS
    fewest = min(counts[w] for w in options)
    return random.choice([w for w in options if counts[w] == fewest])


def strokes_only(image_data):
    """Keep just the lines, as black on white: the same picture the game gives the Oracle."""
    alpha = Image.fromarray(image_data.astype("uint8"), "RGBA").getchannel("A")
    return ImageOps.invert(alpha).convert("RGB")


def save_drawing(image, label, person, seconds, mode):
    """Save the picture as data/collected/<label>/<person>_<number>.png and add a line to the log."""
    out = FOLDER / label
    out.mkdir(parents=True, exist_ok=True)
    number = len(list(out.glob(f"{person}_*.png"))) + 1
    path = out / f"{person}_{number:04d}.png"
    image.save(path)
    new = not LOG.exists()
    with open(LOG, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            writer.writeheader()
        writer.writerow({"file": path.as_posix(), "label": label, "person": person,
                         "seconds": f"{seconds:.1f}", "mode": mode})


st.set_page_config(page_title="Inkbound: drawing session", layout="centered")
st.title("Drawing session")
st.write("Draw each object however you like, there's no time limit. Press Skip if you'd rather not draw one. "
         "Drawings stay on this computer.")

s = st.session_state
person = st.text_input("Your initials", max_chars=6).strip().lower()
if not person.isalnum():
    st.info("Type your initials (letters or numbers only) to start.")
    st.stop()

s.setdefault("skipped", set())
s.setdefault("done", 0)
s.setdefault("drawing_no", 0)
if "word" not in s:
    s.word = next_word(s.skipped)
    s.started = time.time()

st.markdown(f"### Draw: **{s.word}**")
canvas = st_canvas(stroke_width=5, stroke_color=PEN, background_color="rgba(0,0,0,0)",
                   background_image=Image.new("RGB", (W, H), PAPER), height=H, width=W,
                   key=f"collect-{s.drawing_no}", return_image_data=True)
st.caption(f"{s.done} drawn this session")

save, skip = st.columns(2)
if save.button("Save and next", type="primary", width="stretch"):
    if canvas.image_data is None or canvas.image_data[:, :, 3].max() == 0:
        st.warning("Draw something first!")
    else:
        save_drawing(strokes_only(canvas.image_data), s.word, person, time.time() - s.started, "given")
        s.done += 1
        s.drawing_no += 1
        del s.word
        st.rerun()
if skip.button("Skip", width="stretch"):
    s.skipped.add(s.word)
    s.drawing_no += 1
    del s.word
    st.rerun()
