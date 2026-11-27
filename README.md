# AgroAI

Live: https://agroai.gowthamalasakani.me/

A crop-health workspace for tomato, potato and bell pepper leaf photos. The real trained CNN has 15 labels. Includes photo/camera selection, ranked scores, light/dark appearance, browser-local scan summaries, JSON report downloads and a crop library.

Scores are not a confirmed diagnosis or validated field accuracy. Unsupported plants and non-leaf images may still receive confident scores. Confirm treatment decisions with a crop specialist.

## Namecheap deployment

Use cPanel **Setup Python App**, Python **3.11**, root `agroai_app` outside the public document root, startup `passenger_wsgi.py`, entry point `application`. Install `requirements-namecheap.txt`, include the generated `model/best_model.tflite` plus `model/class_indices.json`, run `tools/host_check.py`, then restart the app. Configure the subdomain DNS, install its certificate and enable HTTPS redirect.

The standalone Google LiteRT 1.4 runtime supports the host's glibc 2.28; the older tflite-runtime 2.14 wheel required an unavailable glibc version. NumPy 1.26.4 is pinned for native compatibility. Full TensorFlow is not installed on the shared host. The optional classical pipeline remains disabled until matching classifier, selector, embedding weights and dependencies are configured; no placeholder inference is substituted.

Shared hosting has CPU/process/memory limits even with unlimited websites. The actual host preflight produced a valid result with approximately 254 MB peak RSS and 0.21 seconds inference on a synthetic input. These are observed single-request plumbing checks, not accuracy or load-capacity guarantees. Public HTTPS prediction was also verified. Start with modest traffic; additional worker instances require more memory.

## Prepare the real model

Retrieve the original `model/best_model.keras` through Git LFS, not just its pointer file. Expected SHA-256: `e456cff892a95df555478537ca1b21bf4cb332b1984b154db1892299150c3ae5`.

In a development environment with TensorFlow 2.19, run `python tools/prepare_model.py`. It checks the source digest, converts without quantization/retraining to an approximately 85 MB float32 TFLite artifact, and compares predictions with the original on two inputs. Generated models are deployment artifacts, not ordinary large Git blobs.

## Development and tests

Install `requirements.txt`; on macOS replace `tensorflow-cpu==2.19.0` with `tensorflow==2.19.0`. Run `python wsgi_app.py` for the local preview on port 8878, or `uvicorn app:app --port 8000` for the retained ASGI/Docker entry point. For tests install pytest and httpx, then run `python -m pytest -q`.

## Privacy and safeguards

Application uploads stay in memory, including multipart files larger than Werkzeug's usual spool threshold, and are discarded after processing. Images do not receive public upload URLs. Browser history stores result summaries, not photos. Standard hosting access logs and short-lived hashed-IP request counters remain.

Validation covers byte/pixel limits, JPEG/PNG/WebP decoding, pipeline and result-count choices, finite normalized probability output, cross-origin browser requests, request throttling and model access concurrency per worker. Missing models produce an unavailable error. Uploaded filenames never form server paths. Model artifacts are trusted developer inputs and are never accepted from visitors. CSP, anti-framing, no-sniff, private API caching and HTTPS headers are included.
