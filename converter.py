"""Convert a white-background PDF into a dark-mode PDF.

Why the page is re-drawn instead of recoloured in place
-------------------------------------------------------
A PDF is a small program that places ink on a page: glyphs, vector shapes and
images, each with its own colour operators, often nested inside form XObjects.
Editing those colour operators in place means parsing content streams correctly
for every producer of PDFs; get one case wrong and the file renders badly or not
at all. This module takes the predictable route instead: render each page once
at a chosen resolution and remap its pixels. It therefore works on any PDF that
can be displayed, at the cost of the output text no longer being selectable or
searchable.

The pixel rule
--------------
* paper (near white) becomes black, because lightness is inverted;
* ink (near black) becomes white, for the same reason, and anti-aliased glyph
  edges stay smooth instead of turning into hard stair steps;
* colour keeps its hue and saturation and only has its brightness moved into a
  band that is readable on black, so a red heading stays red;
* photographs are copied through untouched, because inverting them produces a
  photographic negative. If the images cover (almost) the whole page the page is
  a scan, and that whole page is inverted like one picture instead.
"""

from __future__ import annotations

import io
from collections.abc import Callable
from typing import Final

import numpy as np
from PIL import Image

try:  # PyMuPDF renamed its import to `pymupdf` in 1.24; support both names.
    import pymupdf
except ImportError:  # pragma: no cover - only for PyMuPDF < 1.24
    import fitz as pymupdf

__all__ = [
    "DEFAULT_DPI",
    "MAX_DPI",
    "MIN_DPI",
    "ConversionError",
    "convert_pdf",
    "darken_pixels",
    "page_count",
    "render_page_png",
]

#: Default rendering resolution. 200 DPI is sharp enough to read on screen and
#: keeps a typical page around 100-300 kB, where 300 DPI roughly doubles both.
DEFAULT_DPI: Final = 200
MIN_DPI: Final = 72
MAX_DPI: Final = 400

# Images covering at least this share of a page make the page a scan, so the
# whole page is inverted rather than protecting the image region.
_FULL_PAGE_IMAGE_SHARE: Final = 0.75

# A pixel counts as "coloured" once its chroma (max channel minus min channel)
# passes _COLOUR_GATE_START, and is treated as fully coloured at
# _COLOUR_GATE_FULL. Blending between the two keeps anti-aliased colour edges
# from developing a halo.
_COLOUR_GATE_START: Final = 0.10
_COLOUR_GATE_FULL: Final = 0.30

# Brightness band for coloured pixels after the inversion: low enough not to
# glare on black, high enough to stay legible.
_COLOUR_VALUE_MIN: Final = 0.74
_COLOUR_VALUE_MAX: Final = 1.0

# Very dark, saturated pixels are the fringes of coloured ink rather than ink
# itself, so they are kept grey.
_FRINGE_VALUE: Final = 0.15

# Rows processed per pass. This bounds peak memory: a 300 DPI A4 page is about
# 26 million pixels, and float32 working arrays for a whole page need gigabytes,
# while a 256-row strip needs a few megabytes.
_BAND_HEIGHT: Final = 256


class ConversionError(ValueError):
    """The input cannot be converted: unreadable, encrypted or empty."""


# --------------------------------------------------------------------------- #
# Pure colour maths - no PDF, no I/O, so it is easy to read and easy to test.
# --------------------------------------------------------------------------- #
def _rgb_to_hsv(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert an (H, W, 3) float32 RGB array in [0, 1] to hue, saturation, value.

    Hue is 0-1 (wrapping), saturation 0-1, value 0-1. Written out rather than
    imported because every colour library converts a single colour at a time,
    and a page has millions of pixels.
    """
    red, green, blue = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    highest = rgb.max(axis=-1)
    lowest = rgb.min(axis=-1)
    chroma = highest - lowest

    # Guarded denominators: np.where evaluates both branches.
    safe_chroma = np.where(chroma > 1e-6, chroma, 1.0)
    is_red_highest = (chroma > 1e-6) & (highest == red)
    is_green_highest = (chroma > 1e-6) & (highest == green) & ~is_red_highest
    is_blue_highest = (chroma > 1e-6) & ~is_red_highest & ~is_green_highest

    hue = np.zeros_like(highest)
    hue = np.where(is_red_highest, ((green - blue) / safe_chroma) % 6.0, hue)
    hue = np.where(is_green_highest, ((blue - red) / safe_chroma) + 2.0, hue)
    hue = np.where(is_blue_highest, ((red - green) / safe_chroma) + 4.0, hue)
    hue = (hue / 6.0) % 1.0

    safe_value = np.where(highest > 1e-6, highest, 1.0)
    saturation = np.where(highest > 1e-6, chroma / safe_value, 0.0)
    return hue, saturation, highest


def _hsv_to_rgb(
    hue: np.ndarray, saturation: np.ndarray, value: np.ndarray
) -> np.ndarray:
    """Convert hue/saturation/value arrays in [0, 1] back to an (H, W, 3) RGB array."""
    sector = np.floor(hue * 6.0)
    fraction = hue * 6.0 - sector
    index = sector.astype(np.int32) % 6

    # The six faces of the colour hexagon.
    high = value
    rising = value * (1.0 - saturation * (1.0 - fraction))
    falling = value * (1.0 - saturation * fraction)
    low = value * (1.0 - saturation)

    faces = [index == 0, index == 1, index == 2, index == 3, index == 4]
    red = np.select(faces, [high, falling, low, low, rising], default=high)
    green = np.select(faces, [rising, high, high, falling, low], default=low)
    blue = np.select(faces, [low, low, rising, high, high], default=falling)
    return np.stack([red, green, blue], axis=-1)


def darken_pixels(rgb: np.ndarray) -> np.ndarray:
    """Return the dark-mode version of an (H, W, 3) uint8 RGB image.

    This is the whole visual rule in one place, with no PDF involved:

    1. Invert perceived lightness, which turns white paper black and black ink
       white while keeping glyph edges soft.
    2. Rebuild coloured pixels from their hue and saturation with a brightness
       from the same inversion, clamped into a readable band.
    3. Cross-fade between the two using how coloured the pixel is, so the
       borders of coloured glyphs blend instead of forming a halo.
    """
    unit = rgb.astype(np.float32) / 255.0
    red, green, blue = unit[..., 0], unit[..., 1], unit[..., 2]

    # Rec. 601 weights approximate how bright a colour looks to the eye.
    lightness = 0.299 * red + 0.587 * green + 0.114 * blue
    grey = np.clip(1.0 - lightness, 0.0, 1.0)[..., None]

    hue, saturation, value = _rgb_to_hsv(unit)
    ink_value = np.clip(1.0 - value, _COLOUR_VALUE_MIN, _COLOUR_VALUE_MAX)
    coloured = _hsv_to_rgb(hue, saturation, ink_value)

    chroma = unit.max(axis=-1) - unit.min(axis=-1)
    colour_weight = np.clip(
        (chroma - _COLOUR_GATE_START) / (_COLOUR_GATE_FULL - _COLOUR_GATE_START),
        0.0,
        1.0,
    )
    colour_weight *= np.clip(value / _FRINGE_VALUE, 0.0, 1.0)
    colour_weight = colour_weight[..., None]

    result = grey * (1.0 - colour_weight) + coloured * colour_weight
    return (np.clip(result, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


# --------------------------------------------------------------------------- #
# Pages
# --------------------------------------------------------------------------- #
def _image_regions(
    page: pymupdf.Page, width: int, height: int
) -> tuple[list[tuple[int, int, int, int]], float]:
    """Return image rectangles in pixel coordinates, and their share of the page."""
    page_rect = page.rect
    page_area = abs(page_rect)
    if page_area <= 0:
        return [], 0.0

    scale_x = width / page_rect.width
    scale_y = height / page_rect.height

    regions: list[tuple[int, int, int, int]] = []
    covered = 0.0
    for info in page.get_image_info():
        bbox = info.get("bbox")
        if not bbox:
            continue
        visible = pymupdf.Rect(bbox) & page_rect
        if visible.is_empty or abs(visible) <= 0:
            continue
        covered += abs(visible) / page_area
        regions.append(
            (
                max(0, int(visible.x0 * scale_x)),
                max(0, int(visible.y0 * scale_y)),
                min(width, int(np.ceil(visible.x1 * scale_x))),
                min(height, int(np.ceil(visible.y1 * scale_y))),
            )
        )
    return regions, covered


def _render_dark_page(page: pymupdf.Page, dpi: int, keep_images: bool) -> bytes:
    """Render one page, darken it, and return it as PNG bytes."""
    pixmap = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csRGB, alpha=False)

    # get_pixmap covers rotation for us: the pixmap is the page as it is shown,
    # and page.rect already accounts for /Rotate.
    source = np.frombuffer(pixmap.samples, dtype=np.uint8).reshape(
        pixmap.height, pixmap.width, 3
    )
    output = np.empty_like(source)

    # Strip by strip, so memory stays flat no matter how high the DPI goes.
    for top in range(0, source.shape[0], _BAND_HEIGHT):
        bottom = min(top + _BAND_HEIGHT, source.shape[0])
        output[top:bottom] = darken_pixels(source[top:bottom])

    if keep_images:
        regions, covered = _image_regions(page, pixmap.width, pixmap.height)
        if covered <= _FULL_PAGE_IMAGE_SHARE:
            # Copy the original pixels back over each photo. Text drawn on top
            # of an image is rare, and would keep its original colour here.
            for left, top, right, bottom in regions:
                output[top:bottom, left:right] = source[top:bottom, left:right]

    buffer = io.BytesIO()
    # PNG keeps text edges crisp; the mostly-black pages compress well.
    Image.fromarray(output, mode="RGB").save(buffer, format="PNG", compress_level=6)
    return buffer.getvalue()


def _open_pdf(pdf_bytes: bytes) -> pymupdf.Document:
    """Open PDF bytes, turning PyMuPDF's errors into one friendly exception."""
    if not pdf_bytes:
        raise ConversionError("The file is empty.")
    try:
        document = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    except (RuntimeError, ValueError) as exc:
        raise ConversionError("The file could not be read as a PDF.") from exc
    if document.needs_pass:
        document.close()
        raise ConversionError("This PDF is password protected.")
    return document


def page_count(pdf_bytes: bytes) -> int:
    """Return the number of pages, raising ConversionError if unreadable."""
    document = _open_pdf(pdf_bytes)
    try:
        return document.page_count
    finally:
        document.close()


def render_page_png(pdf_bytes: bytes, index: int = 0, dpi: int = 90) -> bytes:
    """Return a small PNG of one page, for on-screen previews."""
    document = _open_pdf(pdf_bytes)
    try:
        page = document[max(0, min(index, document.page_count - 1))]
        pixmap = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csRGB, alpha=False)
        return pixmap.tobytes("png")
    finally:
        document.close()


def convert_pdf(
    pdf_bytes: bytes,
    *,
    dpi: int = DEFAULT_DPI,
    keep_images: bool = True,
    progress: Callable[[float], None] | None = None,
) -> bytes:
    """Return dark-mode PDF bytes for ``pdf_bytes``.

    Args:
        pdf_bytes: The original PDF.
        dpi: Resolution each page is rendered at; higher is sharper and heavier.
        keep_images: Copy photographs through unchanged instead of inverting them.
        progress: Optional callback, called with a 0-1 fraction after each page.

    Raises:
        ConversionError: if the input is empty, unreadable or encrypted.
    """
    if not MIN_DPI <= dpi <= MAX_DPI:
        raise ConversionError(f"DPI must be between {MIN_DPI} and {MAX_DPI}.")

    source = _open_pdf(pdf_bytes)
    total = source.page_count
    if total == 0:
        source.close()
        raise ConversionError("This PDF has no pages.")

    output = pymupdf.open()
    try:
        for index, page in enumerate(source):
            png = _render_dark_page(page, dpi=dpi, keep_images=keep_images)
            rect = page.rect  # already includes /Rotate, so the page shape is kept
            if rect.is_empty:
                rect = pymupdf.Rect(0, 0, 595, 842)  # A4 fallback for odd files
            new_page = output.new_page(width=rect.width, height=rect.height)
            new_page.insert_image(new_page.rect, stream=png)
            if progress is not None:
                progress((index + 1) / total)

        output.set_metadata(
            {
                "title": "Dark mode",
                "producer": "PDF Dark Mode",
                "creator": "PDF Dark Mode (Streamlit)",
            }
        )
        buffer = io.BytesIO()
        output.save(buffer, garbage=3, deflate=True)
        return buffer.getvalue()
    finally:
        source.close()
        output.close()
