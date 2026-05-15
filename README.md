# BottleCut 🍷✂️

BottleCut is a local Python service for cutting clean wine-bottle product shots out of messy photos.

It keeps the main bottle, removes backgrounds and props, and returns a transparent PNG. If the bottle is boxed, held, heavily obstructed, or otherwise impossible to cleanly extract, BottleCut rejects the image instead of returning a bad cutout.

## What It Does ✨

- 🍾 Keeps the main wine bottle
- 🧼 Removes backgrounds, tables, hands, props, boxes, and nearby clutter
- 🪟 Preserves transparent PNG output
- 🚫 Rejects non-extractable shots like boxed or obstructed bottles
- 🧪 Includes tests and an evaluator for the supplied bottle examples

## How It Works 🧠

BottleCut uses U2Net through ONNX Runtime to create a foreground mask, then applies bottle-specific shape checks:

- Finds connected foreground components
- Scores bottle-shaped candidates
- Requires neck/body taper for tall bottle masks
- Rejects large nearby mask contamination
- Grows only connected soft bottle edges

No cloud API is used.

## Setup ⚙️

```sh
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements-dev.txt
chmod +x scripts/download-model.sh scripts/evaluate-test-images.py
scripts/download-model.sh
```

## Run 🚀

```sh
uvicorn app:app --host 127.0.0.1 --port 3000
```

Override the model path if needed:

```sh
SEGMENTATION_MODEL_PATH=/path/to/u2net.onnx \
  uvicorn app:app --host 127.0.0.1 --port 3000
```

## API 🧾

### `POST /remove-background`

Send a multipart upload with one field named `image`.

Supported formats:

- PNG
- JPEG
- WebP

Example:

```sh
curl -sS \
  -F "image=@sample.jpg" \
  http://127.0.0.1:3000/remove-background \
  -o output.png
```

Responses:

- ✅ `200 OK` with `image/png`
- ❌ `400 Bad Request` for invalid images, unsupported formats, no clean bottle mask, or non-extractable shots
- 📦 `413 Payload Too Large` for oversized uploads or decoded images
- 🔥 `500 Internal Server Error` for model/runtime failures

## Test 🧪

```sh
pytest -q
scripts/evaluate-test-images.py
```

Expected evaluation behavior for `images/test_images`:

- ❌ Reject: `02`, `04`, `06`, `12`, `14`
- ✅ Accept: all other supplied examples

## Project Layout 🗂️

```text
app.py                         FastAPI HTTP service
background.py                  U2Net inference and bottle extraction
scripts/download-model.sh      Downloads the local U2Net model
scripts/evaluate-test-images.py Runs the supplied image set
tests/test_background.py       Shape/rejection regression tests
images/test_images/            Evaluation images
```

## Next Steps 🔬

The biggest quality jump would come from a wine-bottle-specific segmentation model, likely trained from SAM/MobileSAM-assisted masks and exported to ONNX. More hand-tuned color rules are unlikely to scale.
