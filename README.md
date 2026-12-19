# Lens AI: an OS for AI Try-On (Lenskart hackathon)

Lens AI puts photo-real eyewear on the shopper's own selfie. The standard photo renderer uses MediaPipe, OpenCV and NumPy on CPU. My Picks also offers optional AWS Bedrock studio portraits. The local benchmarks below exclude cloud inference.

| Bar | Target | Measured (`scripts/benchmark.py`, 320 pairs, laptop CPU) |
|---|---|---|
| Cost / image | ≤ 15 paise | **0.044 p mean, 0.065 p max** (CPU-seconds × ₹3.6/vCPU-hour) |
| Time / image | ≤ 15 s on 38/40 | **p50 0.38 s, max 0.69 s, 320/320 under 15 s** (analysis included in every image) |
| 10 frames | same budget | 10 renders run in parallel, all 10 in about 1 s |

## Live AR studio (`web/js/ar/`)
The live studio works like lenskart.com/compare-looks. It runs **entirely in the browser** (MediaPipe Tasks WASM plus Three.js, both vendored under `web/vendor/`), so a live frame costs the server **0 paise**.
- **Tracking.** Per frame: face landmarks, then a Horn closed-form similarity fit to the canonical face (`pose.js`, the same maths as the server), then One-Euro-style smoothing.
- **True size.** The iris-calibrated mm scale is held in a running median, and the live fit chip shows the verdict (for example *"Perfect fit · 127 mm frame on 126 mm face"*).
- **Glasses.** 3D glasses use the same placement rule as the photo-real renderer:
  - curved, tilted front
  - temples reaching to the ears
  - an invisible face-mesh depth occluder
  - contact shadow and PBR materials with environment reflections
- **Frames tab.** The real catalogue is filtered by type / shape / structure (rim) / material / colour, and sorted best fit first from the live face width.
- **Customise tab.** Instant frame customisation: shape (11) × structure (full / half / rimless) × material (acetate, TR90, metal, titanium, each with its own finish) × 15 colours × lens width × 7 lens types. Only textures and materials are rebuilt, so the camera and tracking never restart.
- **Scene & Light tab.**
  - Time of day: as is, morning, afternoon, evening, night. Each preset sets a colour grade, a directional key light on the face and matching 3D lights on the frame, and fades over about 0.4 s.
  - Backgrounds: original, blur, studio, office, café, beach, city, or an uploaded image. The person is cut out with the selfie segmenter, which only runs while an effect needs it.
- **Capture & compare.** You can keep up to 4 looks side by side. Each look has three actions:
  - **Wear**: re-applies the look instantly.
  - **Photo-real**: sends the raw camera frame to the server renderer (`/api/custom-tryon/{sid}` for custom designs).
  - **Buy**: adds the look to the cart.
- **Selfies.** Choose Take a selfie on the home page to review or retake a photo before sending it for recommendations. In live mode, Take a selfie submits the raw camera image without virtual glasses. Camera access requires HTTPS or localhost.
- **Still studio.** Upload a photo or pick a sample model, then choose Try more on this photo to browse frames on the same image.
- **Catalogue review.** The product IDs in `app/core/catalog_review.py` are excluded during ingestion and loading because their front views were visibly broken. Source assets are retained for reprocessing.
- **Commerce.** The cart lasts for the page session. Prices are sample values assigned during ingestion. Checkout and inventory are not connected.

## AI studio views in My Picks

With AWS enabled, select **Generate AI views** to send the first selfie to Bedrock. Use one well-lit, front-facing face. The three previews are labelled front, turned right and turned left from the wearer's perspective, following the examples in `data/AI_Tryon_Synthetic_Data/AR-TryOn-Output.pdf`.

1. Amazon Nova 2 Lite checks the studio crop for existing eyewear. Stability AI Search and Replace removes detected glasses, and Nova checks the result before fitting.
2. Stable Diffusion 3.5 Large receives the same cleaned front portrait and a direction-specific prompt for each turn. MediaPipe checks the resulting angles. Nova checks the appearance against the front and looks for eyewear. These checks can miss changes. If either turn fails these checks, only the front is shown. **Try guided turns** optionally requests 3D mesh projection, Stability AI Inpaint and diffusion refinement using the cached front. Manual angles remain available.
3. The session caches verified bare portraits. Frame swaps use the existing catalogue renderer locally. The AI views have separate cache keys and do not consume manual photo slots.

The server uses AWS SDK credentials. For accounts with mandatory MFA, use an MFA-authenticated CLI profile. No AWS credentials belong in browser code. Enable the feature with `LENSAI_BEDROCK=1` before starting Uvicorn. Region defaults to `us-east-1` via `LENSAI_BEDROCK_REGION`. Image generation needs direct access to `stability.sd3-5-large-v1:0` in `us-west-2` (override with `LENSAI_GENERATOR_REGION`). Bedrock lists this model as legacy. Verify access before deployment. The other steps use the following US inference profiles and their underlying models.

- `us.amazon.nova-2-lite-v1:0`
- `us.stability.stable-image-search-replace-v1:0`
- `us.stability.stable-image-inpaint-v1:0`

For local development, use AWS CLI v2 browser login and the same named profile for the API. If the CLI is installed in the project virtual environment, use `.venv/bin/aws` instead of `aws`. Repeat login when AWS requests reauthentication. No bearer token is required for this path.

```bash
aws login --profile lens-ai --region us-east-1
AWS_PROFILE=lens-ai LENSAI_BEDROCK=1 .venv/bin/python -m uvicorn app.main:app --port 8372
```

AWS calls incur charges. Direct generation uses up to three vision checks and two image generation calls, plus a removal call and one more check if glasses are detected. Guided turns add three vision checks, two inpainting calls and two more generation calls. The default ceiling is 20 generation attempts per worker per rolling hour, configurable via `LENSAI_PORTRAITS_PER_HOUR`. Use authenticated access and budget controls before enabling on a public server. The selfie and edited portraits are sent to AWS for processing. AI views are estimates and may change appearance. Failed checks leave the original and manual views available.

## Social Live & Style Community

Open **Community → Start a live try-on** or select **Go live** in the camera studio. Choose your audience and confirm before sharing. The host can change frames, customise a design, see vote totals, copy a private link and end the session. Leaving the studio or changing camera sources stops sharing.

- **Private link** is the default. The invite uses a random room key in the URL fragment. Anyone with the link can join. These rooms never appear in nearby discovery and require no location permission.
- **Public nearby** uses a resolution-8 H3 cell and a host-selected radius of 0–5 neighbouring rings. Zero covers the host cell alone. One ring normally includes six neighbouring cells. Ring counts measure grid steps, not an exact distance. Discovery and joining both check membership. The app uses browser-reported positions and retains only the host's cell set in server memory. This does not verify physical presence.
- **Live video** carries the mirrored try-on canvas as JPEG frames over a same-origin WebSocket, up to 720 pixels on the long edge at roughly 8 fps. No microphone or recordings. Viewers receive the latest frame when they fall behind. Rooms stop after one hour, host disconnection or 20 seconds without host data. The room cap is 100 viewers.
- **Participation** earns 2 points for joining, 5 for voting and 3 for sending a heart. Each action earns once per viewer and room. Changing a vote moves it to the new frame. Three distinct votes in a day earn 10 bonus points, resetting at midnight India time. Badges unlock at 1, 3 and 10 lifetime votes. Leaderboards use lifetime earnings.
- **Rewards** cost 10 points for ₹50 credit, 25 for a ₹150 coupon or 40 for 10% off. Redeeming deducts points and stores a coupon. Applying it consumes the coupon for the current in-memory cart. Reloading the page clears the cart and its discount. This is an app-local rewards system with sample prices, without external loyalty, account or checkout integration.

### Hosting the community

Use one Uvicorn worker. Active rooms are process-local. Host the page over HTTPS with same-origin WebSocket upgrade support, preserving the request host and scheme. Localhost works for testing. To test sharing locally use two separate browser profiles, one for the host and one for the viewer. A localhost link only works on the same machine.

SQLite stores pseudonymous profiles, activity and rewards in `data/community.sqlite3`. Set `LENSAI_COMMUNITY_DB` to an alternate writable persistent path. An HTTP-only browser cookie identifies a profile. Clearing cookies loses access. A public rollout with real-value rewards would need account identity, abuse prevention, moderation, checkout validation and a shared live transport before scaling beyond one worker.

## Flow
1. **Selfie** (upload, camera, or a sample). The face is analysed once:
   - 478 landmarks
   - robust 3D head pose (Umeyama fit to the canonical face)
   - **metric scale from the iris** (11.7 mm), checked against IPD
   - face width, face shape, skin tone, light direction and colour, sharpness and noise
   - hair mask
   - quality warnings
2. **10 picks**. Frames are scored on size fit (frame width vs. face width, on Lenskart's 5 size bands), face-shape styling rules and diversity.
3. **Try-on** (`app/core/render.py`):
   - The real product photo is cut out, and the see-through lens area is cleared.
   - It is mapped onto a **curved, tilted 3D frame front** at true mm size, anchored to the pupils and nose bridge.
   - It is projected strip by strip with the head pose, so on turned heads the frame foreshortens and wraps instead of acting like a flat sticker.
   - 3D temple arms are occluded by the face and hair.
   - Scene relighting, a contact shadow and AO, lens tint/edge/reflection, and matched blur and noise are applied.
4. **Angles**: add up to 2 more photos (turned head or different light). Every frame re-renders on each one.
5. **Fit meter**: frame width vs. ideal width, with verdict and band → add to cart.

## Run
A fresh clone runs with 66 generated frames. The raw dataset and generated catalogue are excluded by `.gitignore`. To use the reviewed photo frames, put the product directories under `data/AI_Tryon_Synthetic_Data/PID/` and run ingestion before starting the server. Rebuild older catalogues to replace reflected rims and correct lens anchors, then restart the API.

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m scripts.ingest_catalog      # optional, 448 product folders yield 334 reviewed frames
.venv/bin/uvicorn app.main:app --port 8000       # open http://localhost:8000
.venv/bin/python -m scripts.benchmark --n 40     # time/cost bar + contact sheet in out/
```
Models live in `models/` (`face_landmarker.task`, `selfie_multiclass.tflite`, `canonical_face_model.obj`).

## Verification
Run these commands from the project root with a test server running. The community tests create local test profiles and rewards, so use a separate test database. The browser suite uses installed Google Chrome, Node 20+ and a simulated camera driven by a bundled model. To use another local server set `BASE_URL`.

```bash
.venv/bin/python -m pip install -r tests/requirements.txt
.venv/bin/python -m unittest discover -s tests
npm ci --prefix tests/browser
npm test --prefix tests/browser
```

The separate live test uses real, billable Bedrock inference on a bundled sample wearing glasses. With the AI server running on port 8372, run `node tests/browser/portraits.cjs` to exercise all three views, switch frames and add a manual photo. Set `PREVIEW_PATH` to a local screenshot path to inspect the result. This test is excluded from the default suite.

The gallery selector filters the bundled portraits using the groups in `app/main.py`. It does not classify uploaded photos. The fit meter gives the central ±3.5 mm half the track so small changes remain visible. The outer bands mark differences up to ±7 mm and beyond, with the marker capped at ±14 mm. The numeric label preserves the actual difference.

Background effects load the multiclass segmenter on demand, with the single-channel model as a fallback. The shader refines uncertain mask edges using camera colours. Live masks smooth small changes between frames.

## API
| Method | Path | Purpose |
|---|---|---|
| POST | `/api/session` (`file`, `?gender=`) | analyse selfie → session, face facts, 10 picks |
| POST | `/api/session/{sid}/portraits` | create or reuse AWS portraits, optionally request guided turns with `?guided=true` |
| GET | `/api/session/{sid}/portraits/{view}` | bare studio portrait for comparison |
| GET | `/api/tryon/{sid}/{frame_id}?view=right` | fit any frame on a generated front, right or left view |
| POST | `/api/session/{sid}/photo` | add another angle/light |
| GET | `/api/tryon/{sid}/{frame_id}?photo=i` | JPEG try-on; headers `X-Render-Ms`, `X-Cost-Paise`, `X-Fit` |
| GET | `/api/frames?kind=&shape=&rim=&material=&color=&fit_mm=` | filtered catalog (best fit first with `fit_mm`) |
| GET | `/api/frames/facets` | filter values and counts |
| GET | `/api/frames/{id}/thumb`, `/texture`, `/lens` | product image, RGBA cut-out and lens mask for live AR |
| GET | `/api/custom-tryon/{sid}?shape=&rim=&material=&color=&lens=&lens_w=` | photo-real render of a customised design |
| GET | `/api/canonical` | canonical face mesh for the browser pose fit / occluder |
| GET | `/api/health`, `/api/samples` | ops / demo |

## Layout
`app/core/face.py` analysis · `geometry.py` 3D pose · `frames.py` frame model + catalog · `render.py` compositor · `recommend.py` picks · `app/main.py` API · `web/` Lenskart-styled UI · `scripts/` ingest + benchmark.

## Known limits
- Product photos have no absolute scale. Frame width comes from the frame's width-to-lens-height proportion, with a 40 mm lens-height prior. Real catalogue mm dimensions would replace this directly in `catalog.json`.
- Original photos and the live camera retain existing eyewear. Removal applies only to AI studio views.
- Temples are synthesised in the frame colour, not texture-mapped from the side photo.
