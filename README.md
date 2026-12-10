# Pet Portrait v2 — ComfyUI nodes and workflow

Photo → pastel painted pet portrait. One node pack with two parts:

* `pet_portrait_layout/` — layout, pastel palette, multi-animal split/group, face mask, coat colours,
  flat background (pure PyTorch);
* `pet_feature_inpaint/` (experimental) — restores features of the real animal that the generated
  portrait lost: heads from Qwen3-VL eye/nose points, photo aligned to the painting
  (homography/RANSAC + TPS), DINOv2 semantic × Lab appearance difference → mask, safety gates that skip
  the paste when the pose differs too much or when the photo is blurrier than the painting there (a
  small head on the photo, magnified to the portrait: `detail_ratio` < 0.7 in the report). Nothing is
  pasted near the head crop's border, and only the change goes back into the portrait;
* `pet_feature_inpaint/grounded.py` — **Pet Grounded Layout**, the layout used by the workflow: every
  animal (alone or in a group, each placed on its own) starts at the bottom edge and never floats.
  Its solid bust, not a shadow, a stray tuft or a painted fade-out, runs 4 % past the edge. The brushy
  fade ends below the edge. Without a usable head box, the whole animal is fitted from `top_space`
  down to the edge. Whiskers and stray hairs sticking out sideways do not widen the bust, and where the
  lower bust is closed across gaps (holes the background remover left in the chest) only painted fur is
  filled, never the painting's own background, so no band or block of it is pasted beside the shoulders
  or between the body and a tail;
* `pet_feature_inpaint/colors.py` — **Pet Match Colors (robust)**: the coat colours of the photo, like Pet
  Match Colors, but with medians, a spread that changes by at most 1.25× and photo pixels far from the
  coat's typical colour (accessories, tongue) left out, so a pink harness or a party hat no longer paints
  red eye rims or a turquoise nose;
* `pet_feature_inpaint/spots.py` — **Pet Transfer Spots (safe group pairing)**: nose freckles from the
  photo, like Pet Transfer Spots, but a group portrait is only changed when Qwen3-VL found exactly one
  nose per animal (a missed or doubled nose would otherwise give an animal its neighbour's freckles).

Install: `git clone` this repo into `ComfyUI/custom_nodes/`, `pip install -r requirements.txt`,
restart ComfyUI. DINOv2-small and CLIP ViT-B/16 are downloaded from Hugging Face on first use.
Needs a recent ComfyUI (core `TextGenerate`, `RemoveBackground`, FLUX.2 nodes).

Development: start ComfyUI with `PET_FEAT_DEV=1` to reload `featcore.py` on every run, so an edit takes
effect on the next queue without a restart. It is off by default, which keeps the DINOv2 model loaded
between runs.

## Workflow

`workflows/pet_photo_portrait_feat2_workflow.json` (API format: `*_api.json`):
background colour (one per photo) → Qwen3-VL description → FLUX.2 klein → coat colours → grounded
layout → nose freckles → lost features pasted from the photo → flat background → SDXL painterly pass
→ crisp outline → background lock → save.

SDXL smears the soft fringe of the animals and leaves a grey halo around them. The crisp outline puts the
layout's own fringe back over the SDXL decode in a 12 px ring inside the animal mask (core GrowMask,
MaskComposite and ImageCompositeMasked nodes); the ring stays within the fringe, so SDXL's brushwork on
the animal is kept. The background lock, a second Pet Flatten Background, then resets every pixel more
than 2 px outside the animal mask to the exact canvas colour, so the background stays flat even when
ComfyUI runs out of memory and falls back to tiled VAE decoding, which draws bands.

Models:

| file | folder |
|---|---|
| `flux-2-klein-4b-fp8.safetensors` | `diffusion_models` |
| `qwen_3_4b.safetensors` | `text_encoders` |
| `qwen3vl_4b_fp8_scaled.safetensors` | `text_encoders` |
| `flux2-vae.safetensors` | `vae` |
| `sd_xl_base_1.0.safetensors` | `checkpoints` |
| `birefnet.safetensors` | `background_removal` |
