"""Streamlit front-end for the dark-mode PDF converter.

One page, one flow: upload, choose a detail level, convert, download. There are
no tabs, no second page and no pop-ups - Streamlit serves download_button files
in place.

The conversion itself lives in ``converter.py``; this file only handles layout,
caching and progress reporting.
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from converter import (
    DEFAULT_DPI,
    MAX_DPI,
    MIN_DPI,
    ConversionError,
    convert_pdf,
    page_count,
    render_page_png,
)

PREVIEW_DPI = 90  # small and quick; only used for the side-by-side preview


# --------------------------------------------------------------------------- #
# Cached helpers. Streamlit re-runs this script on every interaction, so anything
# that touches the PDF is cached against the file's bytes.
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False, max_entries=8)
def read_page_count(pdf: bytes) -> int:
    """Number of pages in the uploaded PDF."""
    return page_count(pdf)


@st.cache_data(show_spinner=False, max_entries=16)
def preview_image(pdf: bytes, index: int = 0) -> bytes:
    """PNG of one page, for display only."""
    return render_page_png(pdf, index=index, dpi=PREVIEW_DPI)


def conversion_key(name: str, size: int, dpi: int, keep_images: bool) -> tuple:
    """Identity of a conversion result, so a stale result can be recognised."""
    return (name, size, dpi, keep_images)


def run_conversion(pdf: bytes, dpi: int, keep_images: bool, pages: int) -> bytes | None:
    """Convert with a progress bar; return None and show the reason on failure."""
    progress = st.progress(0.0, text="Starting…")

    def report(fraction: float) -> None:
        done = max(1, round(fraction * pages))
        progress.progress(
            min(fraction, 1.0), text=f"Converting page {done} of {pages}…"
        )

    try:
        return convert_pdf(pdf, dpi=dpi, keep_images=keep_images, progress=report)
    except ConversionError as exc:
        st.error(f"Conversion failed: {exc}")
    except Exception as exc:  # noqa: BLE001 - never leave the user with a blank page
        st.error(f"Something unexpected went wrong: {exc}")
    finally:
        progress.empty()
    return None


# --------------------------------------------------------------------------- #
# Page
# --------------------------------------------------------------------------- #
st.set_page_config(page_title="PDF Dark Mode", page_icon="🌙", layout="centered")

st.title("🌙 PDF Dark Mode")
st.write(
    "Upload a PDF and get the same document with black pages and light text. "
    "Coloured text keeps its colour, and photos stay as they are."
)

uploaded = st.file_uploader("Choose a PDF", type=["pdf"], accept_multiple_files=False)

if uploaded is None:
    st.caption("Nothing is uploaded anywhere - the conversion runs on this machine.")
    st.stop()

pdf_bytes = uploaded.getvalue()

try:
    pages = read_page_count(pdf_bytes)
    original_preview = preview_image(pdf_bytes)
except ConversionError as exc:
    st.error(str(exc))
    st.stop()

st.caption(f"**{uploaded.name}** · {len(pdf_bytes) / 1024:.0f} KB · {pages} page(s)")

detail = st.slider(
    "Detail",
    min_value=MIN_DPI,
    max_value=MAX_DPI,
    value=DEFAULT_DPI,
    step=4,
    help=(
        "How sharply each page is redrawn. Higher looks better and takes longer; "
        f"{DEFAULT_DPI} is a good default for reading on screen."
    ),
)
keep_images = st.checkbox(
    "Keep photos as they are",
    value=True,
    help="Photographs are not inverted, so they keep looking like photographs.",
)

# A result only matches the file and settings it was made with; drop it as soon
# as either changes, so the download button never serves the wrong document.
current_key = conversion_key(uploaded.name, len(pdf_bytes), detail, keep_images)
if st.session_state.get("result_key") != current_key:
    st.session_state.pop("result", None)
    st.session_state.pop("result_key", None)

left, right = st.columns(2)
left.image(original_preview, caption="Original", use_container_width=True)
dark_slot = right.empty()  # filled after conversion, keeps the two panels aligned

if st.button("Convert to dark mode", type="primary", use_container_width=True):
    result = run_conversion(pdf_bytes, detail, keep_images, pages)
    if result is not None:
        st.session_state["result"] = result
        st.session_state["result_key"] = current_key

result = st.session_state.get("result")
if result:
    dark_slot.image(
        preview_image(result), caption="Dark mode", use_container_width=True
    )
    st.download_button(
        "Download dark PDF",
        data=result,
        file_name=f"{Path(uploaded.name).stem}-dark.pdf",
        mime="application/pdf",
        use_container_width=True,
    )
    st.caption(
        f"Ready · {len(result) / 1024:.0f} KB. Scanned PDFs (photos of paper) are "
        "inverted as a whole page, so they can look grainier."
    )
