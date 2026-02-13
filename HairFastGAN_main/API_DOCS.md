# HairFastGAN API Documentation (Detailed)

## Overview
HairFastGAN is a high‑resolution (1024x1024) hairstyle transfer system. It takes a source face image and optionally separate images for hairstyle shape and hair color, then synthesizes a new image that preserves the source identity while transferring the target hairstyle characteristics. This repository wraps the HairFastGAN model into a FastAPI service with a Gradio UI for interactive usage.

Key ideas:
- **Disentangle shape and color**: Hairstyle shape can be borrowed from one image while hair color is borrowed from another.
- **Encoder‑based speed**: Instead of slow optimization, HairFastGAN uses learned encoders and alignment modules to achieve near real‑time results on GPU (CPU is supported here but slower).
- **StyleGAN2 latent space**: The method operates in a high‑capacity latent space, enabling realistic detail and consistency.

## High‑Level Theory (How HairFastGAN Works)
HairFastGAN combines several modules to produce realistic hair transfer:

1. **Embedding**
   - Encodes input images into StyleGAN‑compatible latent representations.
   - This is the bridge from pixels to the generator’s latent space.

2. **Alignment (Pose + Shape)**
   - Aligns the source face, target hair shape, and target hair color so they are in a compatible canonical pose.
   - This mitigates failures when source and target have different head poses or face locations.

3. **Shape Module**
   - Ensures hairstyle geometry is transferred from the shape reference.
   - Produces a pose‑aligned shape representation that is consistent with the source face.

4. **Color Module**
   - Transfers the hair color while keeping the new hair shape intact.

5. **Blending + Refinement**
   - Combines shape and color aligned outputs and refines boundaries.
   - Preserves fine details (hair strands, boundaries) and smooth transitions.

6. **StyleGAN2 Backbone**
   - Final image synthesis is performed by a StyleGAN2 generator trained on FFHQ.

This pipeline enables realistic results with much faster inference than optimization‑based methods.

## API Service Architecture
The service is composed of:
- **FastAPI**: REST API for inference.
- **Gradio**: UI mounted on the FastAPI app at `/`.
- **MongoDB** (optional): Stores inference results and metadata.

At startup, the service loads all required pretrained weights and initializes a global `HairFast` model instance.

## Startup
Run the service from `HairFastGAN_main`:

```bash
uvicorn app:app --host 0.0.0.0 --port 8000
```

The app initializes:
- CPU patch (disables CUDA calls)
- HairFast model + all pretrained weights
- MongoDB (if configured)

## Base URL
- Local: `http://127.0.0.1:8000`
- Network: `http://0.0.0.0:8000`

## Endpoints

### `POST /generate`
Generate a hairstyle transfer result for a given face and optional shape/color reference images.

**Content-Type**: `multipart/form-data`

**Fields**
- `source` (required): source face image.
- `target` (optional): shape reference image.
- `hair_color` (optional): color reference image.

**Processing**
- Each image is aligned and resized to 1024x1024.
- If `target` is missing, uses `source` as shape.
- If `hair_color` is missing, uses `target` as color.

**Success response**
```json
{
  "success": true,
  "message": "Hairstyle generated successfully",
  "output_url": "/static/output/<uuid>.png",
  "id": "<mongo_id>" // optional if DB is connected
}
```

**Error response**
- HTTP 500
```json
{
  "success": false,
  "message": "Error: <exception>",
  "output_url": null,
  "id": "<mongo_id>" // optional if DB is connected
}
```

### `GET /static/*`
Serve generated images.

**Example**: `GET /static/output/<uuid>.png`

### `GET /`
Gradio UI for manual testing and demo usage.

## MongoDB Storage
If configured, each `/generate` request saves a document to MongoDB.

Environment variables:
- `MONGODB_URI`
- `MONGODB_DB`

Stored fields:
- `success`, `message`, `output_url`, `filename`, `timestamp`, `_id`

Collection:
- `generation_results`

## Environment Variables
- `MONGODB_URI`: MongoDB connection string.
- `MONGODB_DB`: Database name (required unless URI includes a default DB).

## Models Used

### Core pipeline (from `hair_swap.py`)
- `Net` (core model wrapper)
- `Embedding` module
- `Alignment` module
- `Blending` module

### Pretrained weights (from `pretrained_models/`)
- StyleGAN2:
  - `pretrained_models/StyleGAN/ffhq.pt`
  - `pretrained_models/StyleGAN/ffhq.pkl`
  - `pretrained_models/StyleGAN/ffhq_PCA.npz`
- Encoder4Editing (e4e):
  - `pretrained_models/encoder4editing/e4e_ffhq_encode.pt`
- FeatureStyleEncoder / pSp:
  - `pretrained_models/FeatureStyleEncoder/psp_ffhq_encode.pt`
  - `pretrained_models/FeatureStyleEncoder/143_enc.pth`
  - `pretrained_models/FeatureStyleEncoder/79999_iter.pth`
  - `pretrained_models/FeatureStyleEncoder/backbone.pth`
- Blending / Color:
  - `pretrained_models/Blending/checkpoint.pth`
- PostProcess:
  - `pretrained_models/PostProcess/pp_model.pth`
  - `pretrained_models/PostProcess/latent_avg.pt`
- Rotate:
  - `pretrained_models/Rotate/rotate_best.pth`
- Shape Adaptor:
  - `pretrained_models/ShapeAdaptor/mask_generator.pth`
  - `pretrained_models/ShapeAdaptor/shape_predictor_68_face_landmarks.dat`
- BiSeNet (face parsing):
  - `pretrained_models/BiSeNet/face_parsing_79999_iter.pth`
  - `pretrained_models/BiSeNet/seg.pth`
- ArcFace (identity):
  - `pretrained_models/ArcFace/ir_se50.pth`
  - `pretrained_models/ArcFace/backbone_ir50.pth`
  - `pretrained_models/ArcFace/backbone_r100.pth`
- STAR:
  - `pretrained_models/STAR/WFLW_STARLoss_NME_4_02_FR_2_32_AUC_0_605.pkl`
- SEAN (generator):
  - `pretrained_models/sean_checkpoints/CelebA-HQ_pretrained/latest_net_G.pth`
  - `pretrained_models/sean_checkpoints/CelebA-HQ_pretrained/latest_net_D.pth`

## Alignment and Preprocessing
- Face alignment uses `utils.shape_predictor.align_face`.
- Images are aligned and/or center‑cropped to 1024x1024.
- Alignment results are cached in‑memory (`LRUCache`).

## Example API Call (cURL)
```bash
curl -X POST "http://127.0.0.1:8000/generate" \
  -F "source=@input/0.png" \
  -F "target=@input/1.png" \
  -F "hair_color=@input/2.png"
```

## Example API Call (Python)
```python
import requests

files = {
    "source": open("input/0.png", "rb"),
    "target": open("input/1.png", "rb"),
    "hair_color": open("input/2.png", "rb"),
}
resp = requests.post("http://127.0.0.1:8000/generate", files=files)
print(resp.status_code, resp.json())
```

## Testing
- `test_api.py` attempts to start a server and call `/generate`.
- Note: It runs `uvicorn api:app` but your app is defined in `app.py` as `app:app`.

## Limitations
- CPU inference is slow (30–60+ seconds per image). GPU is strongly recommended for production use.
- Input images with extreme poses or occlusions may reduce quality.
- Resolution is fixed at 1024x1024.
