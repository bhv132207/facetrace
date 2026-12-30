# FaceTrace - Disaster Victim Identification Support

Frontend + FastAPI backend for forensic facial reconstruction support and DNA testing prioritization.

> **Important:** Similarity is not identification. Confirm with DNA, fingerprint or dental records.

## Current Status: Phase 2 Complete

- **SQLite database** (`data/facetrace.db`) storing people, AdaFace embeddings, and case history
- **Local image storage** (`data/images/`) with upload validation (JPG/PNG only, under 5 MB)
- **AdaFace IR-50** (`minchul/cvlface_adaface_ir50_ms1mv2`) with YuNet 5-point `112×112` alignment and low-confidence alignment warnings
- **Stable Diffusion 1.5 Inpainting** (`runwayml/stable-diffusion-inpainting`) — 3 guesses, `strength: 0.65`, `guidance_scale: 6.5`, `num_inference_steps: 25`, mirror initialization, aspect-preserving padding, and CIE LAB color matching
- **CodeFormer** (`sczhou/CodeFormer`) — fidelity `w: 0.7`, strictly preserving unmasked original pixels
- **Default ranking (`POST /match`)**: `combined_score = 0.5 * original + 0.5 * reconstructed` (shared `combine_scores()` helper used by both `main.py` and `scripts/eval_phase2_compare.py`)
- **Top 5 candidates** always shown with `combined`, `original`, and `reconstructed` scores; scores below `0.30` (`30%`) are labelled `"Low confidence - needs DNA confirmation"`
- **Demo mode (`demo_mode: true`)**: clearly reports that no reconstruction is running and ranks candidates by the **original score only**

## Benchmark Results (100 People + 500 Distractors = 600-Person DB)

Evaluated on `half_covered_50` (50% of the face vertically covered) using `scripts/eval_phase2_compare.py`:

| Method | Top-1 | Top-5 |
|---|---:|---:|
| **Original** (damaged photo) | `76` | `81` |
| **Mirrored** (visible half baseline) | `76` | `90` |
| **Reconstructed** (SD 1.5 + CodeFormer) | `76` | `92` |
| **Combined** (`0.5 * orig + 0.5 * recon`) | **`90`** | **`97`** |

### Limitations
- **Artificial damage**: Evaluation used synthetic blur, noise, and flat rectangular occlusion patches rather than real disaster trauma, burns, or debris.
- **Perfect mask**: The exact damaged bounding box was supplied as the mask; hand-painted masks in field conditions may be imprecise.
- **Public photos**: Tested on public LFW images (mostly frontal, moderate lighting), which are cleaner than typical disaster victim recovery photos.

## Run Locally

```bash
pip install -r requirements.txt
python scripts/download_models.py --phase 1
uvicorn main:app --host 127.0.0.1 --port 8000 --reload
```

Open `http://127.0.0.1:8000` in your browser.

On GPU / Google Colab, also download Phase 2 weights (automatically applies CodeFormer `basicsr/version.py` and `functional_tensor` compatibility patches):

```bash
python scripts/download_models.py --phase 2
```

Set `demo_mode: false` and `device: cuda` in `config.yaml` when running on GPU.

## API Endpoints

- `GET /health` — server, device, `DEMO_MODE`, threshold (`0.30`), and model status
- `POST /people` — add person with photo validation & AdaFace embedding extraction
- `GET /people?q=` — list/search people
- `DELETE /people/{id}` — delete person and stored photo
- `POST /reconstruct` — upload damaged image + optional mask; starts background job
- `GET /reconstruct/{case_id}` — poll real job progress and outputs
- `POST /match` — returns top 5 candidates using `combined_score = 0.5 * original + 0.5 * reconstructed` (or original only in demo mode)
- `GET /history` — retrieve case history from SQLite
