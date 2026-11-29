# PDF Dark Mode

A single-page Streamlit app: upload a PDF, get it back with black pages and light
text, original colours kept, and a download button. Everything runs in the Python
process that serves the page - nothing is uploaded to a third-party service.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

Open the address Streamlit prints (usually http://localhost:8501).

## How it works

| Step | What happens |
| --- | --- |
| 1 | Each page is rendered to pixels at the detail level you choose (72-400 DPI, default 200). |
| 2 | Every pixel's lightness is inverted: white paper becomes black, dark ink becomes white, and anti-aliased glyph edges stay smooth. |
| 3 | Pixels that have real colour keep their hue and saturation; only their brightness is moved into a band that is readable on black. So a red heading stays red. |
| 4 | Photographs are copied back over the result unchanged. If an image covers most of the page (a scan), the whole page is inverted as one picture instead. |
| 5 | The pages are written into a new PDF with the original page sizes, and offered as a download. |

## Why the pages are images

A PDF is a program that places glyphs, shapes and images, often nested inside
form XObjects with their own colour operators. Editing those operators in place
demands a correct content-stream parser for every PDF producer, and a mistake
produces a broken file. Rendering and remapping pixels works for any PDF that can
be displayed at all, which is why this tool does it that way.

The trade-off, stated plainly: in the output, text can no longer be selected or
searched, and the file is usually larger than the original. If you need
searchable output, the conversion has to be done with text recolouring instead,
which is both slower and far less reliable.

## Files

| File | Purpose |
| --- | --- |
| `app.py` | The Streamlit page: layout, caching, progress, download. |
| `converter.py` | The conversion itself (PyMuPDF + numpy + Pillow), no UI code. |
| `test_converter.py` | Tests for each promise the converter makes; `python test_converter.py` or `pytest`. |
| `before-after.png` | A sample page before and after. |

## Tuning

The visual rule lives in `converter.py` as named constants:

- `_COLOUR_VALUE_MIN` / `_COLOUR_VALUE_MAX` - how bright coloured text is pushed.
  Raise the minimum if colours look dim on black.
- `_COLOUR_GATE_START` / `_COLOUR_GATE_FULL` - how much colour a pixel needs to
  count as coloured rather than grey.
- `_FRINGE_VALUE` - suppresses halos around coloured text.
- `_FULL_PAGE_IMAGE_SHARE` - when a page counts as a scan.
- `_BAND_HEIGHT` - rows processed per pass; keeps memory flat at high DPI.

## Known limits

- Scanned PDFs contain no real text colours, so they are inverted as a picture
  and can look grainier.
- Very high detail (300-400 DPI) is slower and produces larger files.
- Text drawn on top of a photograph keeps its original colour there, because that
  region is preserved as a photo.
