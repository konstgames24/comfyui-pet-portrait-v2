"""Pet Match Colors (robust): PetMatchColors (t6, unchanged) with statistics that the photo's
accessories cannot hijack.

PetMatchColors maps the painting's colour statistics (mean and spread of Y, Cb, Cr inside the animal)
onto the photo's animal: matched = (p - mean_p) / std_p * std_q + mean_q. The photo mask holds everything
the background remover kept: bunny ears, a party hat, a pink harness, an open mouth with the tongue. For a
grey poodle the painting's chroma spread is tiny and the photo's is large, so the tiny warm tints of the
painted eyes and lips are multiplied by 2.7-4.6 and turn into red rims (r07 on RunComfy, 30 Nov 2026);
a golden retriever under a party hat got a turquoise nose and orange-turquoise fur (r15, ratio 3.2).

Here
* statistics are robust: median and MAD-based spread, and photo pixels far from the coat's typical colour
  (the outer 20 % by chroma distance: accessories, tongue, collar) are left out;
* the spread can change by at most a factor of MAX_RATIO (and shrink to 1 / MAX_RATIO) per channel;
* the mean chroma moves at most MAX_SHIFT (YCbCr units, 1 = full scale).
Same inputs and widgets as PetMatchColors, so the UI JSON only changes the node type."""
import torch

try:
    from ..pet_portrait_layout import PetMatchColors, _TO_YCBCR, _fit_mask
except ImportError:  # installed as its own custom node next to pet_portrait_layout (dev layout), as spots.py
    import importlib.util
    import os
    import sys

    _mod = sys.modules.get("pet_portrait_layout")
    if _mod is None or not hasattr(_mod, "PetMatchColors"):
        _path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                             "pet_portrait_layout", "__init__.py")
        _spec = importlib.util.spec_from_file_location("_pet_portrait_layout_for_colors", _path)
        _mod = importlib.util.module_from_spec(_spec)
        _spec.loader.exec_module(_mod)
    PetMatchColors, _TO_YCBCR, _fit_mask = _mod.PetMatchColors, _mod._TO_YCBCR, _mod._fit_mask

MAX_RATIO = 1.25  # a grey coat stays grey; a ginger tint is pulled back, not inverted
MAX_SHIFT = 0.05  # ~13 of 255 levels of Cb / Cr
COAT_SHARE = 0.8  # photo pixels nearest to the median chroma that count as coat


def robust_stats(x):
    """Median and MAD-based standard deviation per channel of (N, 3) values."""
    med = x.median(0).values
    mad = (x - med).abs().median(0).values * 1.4826
    return med, mad.clamp(min=1e-3)


def coat_pixels(x, share=COAT_SHARE):
    """The share of pixels whose chroma (Cb, Cr) is closest to the median chroma: the coat, not the
    accessories, tongue or collar that the background remover also kept."""
    c = x[:, 1:]
    d = (c - c.median(0).values).norm(dim=1)
    if len(d) < 50:
        return x
    t = torch.quantile(d[torch.randperm(len(d), generator=torch.Generator().manual_seed(0))[:200000]], share)
    return x[d <= t]


class PetMatchColorsSafe(PetMatchColors):
    def match(self, painting, painting_mask, photo, photo_mask, strength, brightness):
        m = _TO_YCBCR.to(painting)
        p = painting[0] @ m.T
        q = photo[0].to(painting) @ m.T
        pm = _fit_mask(painting_mask, p.shape[:2]).to(p) > 0.5
        qm = _fit_mask(photo_mask, q.shape[:2]).to(p) > 0.5
        if pm.sum() < 16 or qm.sum() < 16:
            return (painting,)
        med_p, sd_p = robust_stats(p[pm])
        med_q, sd_q = robust_stats(coat_pixels(q[qm]))
        ratio = (sd_q / sd_p).clamp(1 / MAX_RATIO, MAX_RATIO)
        shift = med_q - med_p
        shift[1:] = shift[1:].clamp(-MAX_SHIFT, MAX_SHIFT)
        matched = (p - med_p) * ratio + med_p + shift
        k = torch.tensor([brightness, 1.0, 1.0]).to(p) * strength
        out = p + (matched - p) * k
        a = pm.float()[..., None]
        out = out * a + p * (1 - a)
        return ((out @ torch.linalg.inv(m).T).clamp(0, 1)[None],)
