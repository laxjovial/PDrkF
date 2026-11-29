"""Tests for the dark-mode conversion.

Run it either way:

    python test_converter.py
    pytest test_converter.py

Each test states one promise the converter makes to the user.
"""

from __future__ import annotations

import io

import numpy as np
import pymupdf
from PIL import Image

from converter import ConversionError, convert_pdf, darken_pixels, page_count

DPI = 150


def sample_pdf() -> bytes:
    """A page with white paper, black text, red text, blue text and a green photo."""
    document = pymupdf.open()
    page = document.new_page(width=595, height=842)  # A4 in points

    page.insert_text((60, 120), "BLACK TEXT LINE", fontsize=40, color=(0, 0, 0))
    page.insert_text((60, 220), "RED TEXT", fontsize=40, color=(0.85, 0, 0))
    page.insert_text((60, 320), "BLUE TEXT", fontsize=40, color=(0, 0, 0.85))

    photo = Image.new("RGB", (200, 200), (20, 200, 40))
    buffer = io.BytesIO()
    photo.save(buffer, format="PNG")
    page.insert_image(pymupdf.Rect(300, 600, 500, 800), stream=buffer.getvalue())

    data = document.tobytes()
    document.close()
    return data


def render(pdf: bytes, dpi: int = DPI) -> np.ndarray:
    """Render page 1 to a uint8 (H, W, 3) array."""
    document = pymupdf.open(stream=pdf, filetype="pdf")
    pixmap = document[0].get_pixmap(dpi=dpi, colorspace=pymupdf.csRGB, alpha=False)
    array = np.frombuffer(pixmap.samples, np.uint8).reshape(
        pixmap.height, pixmap.width, 3
    )
    document.close()
    return array.copy()


def luminance(image: np.ndarray) -> np.ndarray:
    """Rec. 601 perceived lightness of a uint8 RGB array."""
    return 0.299 * image[..., 0] + 0.587 * image[..., 1] + 0.114 * image[..., 2]


def strong_colour(image: np.ndarray, channel: int, threshold: int = 110) -> int:
    """How many pixels are strongly dominated by one channel (0=R, 1=G, 2=B)."""
    others = [index for index in range(3) if index != channel]
    mask = (
        (image[..., channel] > threshold)
        & (image[..., others[0]] < 90)
        & (image[..., others[1]] < 90)
    )
    return int(mask.sum())


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #
def test_page_count_reads_the_pdf() -> None:
    assert page_count(sample_pdf()) == 1


def test_rejects_a_file_that_is_not_a_pdf() -> None:
    try:
        page_count(b"this is not a pdf")
    except ConversionError:
        return
    raise AssertionError("a non-PDF should raise ConversionError")


def test_output_is_a_pdf_with_the_same_page_size() -> None:
    result = convert_pdf(sample_pdf(), dpi=DPI)
    assert result[:4] == b"%PDF"

    document = pymupdf.open(stream=result, filetype="pdf")
    assert document.page_count == 1
    rect = document[0].rect
    document.close()
    assert (round(rect.width), round(rect.height)) == (595, 842)


def test_paper_becomes_black() -> None:
    dark = render(convert_pdf(sample_pdf(), dpi=DPI))
    assert dark[3, 3].max() < 30, "the paper is not black"
    assert luminance(dark).mean() < 80, "the page is not dark overall"


def test_black_text_becomes_white() -> None:
    dark = render(convert_pdf(sample_pdf(), dpi=DPI))
    top, bottom = int(70 * DPI / 72), int(125 * DPI / 72)
    left, right = int(55 * DPI / 72), int(300 * DPI / 72)
    bright = (luminance(dark[top:bottom, left:right]) > 200).sum()
    assert bright > 200, "black text did not turn white"


def test_coloured_text_keeps_its_colour() -> None:
    dark = render(convert_pdf(sample_pdf(), dpi=DPI))
    red_band = dark[
        int(180 * DPI / 72) : int(235 * DPI / 72),
        int(55 * DPI / 72) : int(300 * DPI / 72),
    ]
    blue_band = dark[
        int(280 * DPI / 72) : int(335 * DPI / 72),
        int(55 * DPI / 72) : int(300 * DPI / 72),
    ]
    assert strong_colour(red_band, 0) > 100, "red text lost its colour"
    assert strong_colour(blue_band, 2) > 100, "blue text lost its colour"


def test_photo_is_left_untouched() -> None:
    original = render(sample_pdf())
    dark = render(convert_pdf(sample_pdf(), dpi=DPI))
    centre_y, centre_x = int(700 * DPI / 72), int(400 * DPI / 72)
    assert (
        abs(int(dark[centre_y, centre_x, 1]) - int(original[centre_y, centre_x, 1]))
        < 25
    )
    assert dark[centre_y, centre_x, 1] > 150, "the green photo was altered"


def test_darken_pixels_is_pure_and_shape_preserving() -> None:
    block = np.array([[[255, 255, 255], [0, 0, 0], [200, 30, 30]]], dtype=np.uint8)
    result = darken_pixels(block)
    assert result.shape == block.shape and result.dtype == np.uint8
    assert result[0, 0].max() < 30, "white should become black"
    assert result[0, 1].min() > 220, "black should become white"
    assert result[0, 2, 0] > result[0, 2, 1] + 100, "red should stay red"


def test_dpi_outside_the_supported_range_is_rejected() -> None:
    try:
        convert_pdf(sample_pdf(), dpi=10)
    except ConversionError:
        return
    raise AssertionError("an unsupported DPI should raise ConversionError")


if __name__ == "__main__":
    failures = 0
    for name, test in sorted(globals().items()):
        if not name.startswith("test_") or not callable(test):
            continue
        try:
            test()
        except AssertionError as exc:
            failures += 1
            print(f"FAIL {name}: {exc}")
        else:
            print(f"ok   {name}")
    print("all tests passed" if not failures else f"{failures} test(s) failed")
    raise SystemExit(1 if failures else 0)
