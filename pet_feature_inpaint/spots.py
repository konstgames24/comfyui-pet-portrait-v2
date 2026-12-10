"""Pet Transfer Spots (safe group pairing): PetTransferSpots from the t6 pack (not changed), with a
safer group branch. Used by the feat2 workflow (node 70).

In a group portrait the t6 node sorts the portrait noses left to right and pairs them with the photo
crops by index. When Qwen3-VL misses a nose or lists one twice, every pair to the right of it shifts,
and an animal gets its neighbour's freckles. Here duplicate noses (IoU > 0.5) are dropped first; if
the count still differs from the number of animals, the group portrait is left unchanged and the
reason is logged. Single portraits and separate portraits behave exactly as in the t6 node."""
try:
    from ..pet_portrait_layout import PetTransferSpots, _boxes
except ImportError:  # installed as its own custom node next to pet_portrait_layout (dev layout)
    import importlib.util
    import os
    import sys

    _mod = sys.modules.get("pet_portrait_layout")
    if _mod is None or not hasattr(_mod, "PetTransferSpots"):
        _path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                             "pet_portrait_layout", "__init__.py")
        _spec = importlib.util.spec_from_file_location("_pet_portrait_layout_for_spots", _path)
        _mod = importlib.util.module_from_spec(_spec)
        _spec.loader.exec_module(_mod)
    PetTransferSpots, _boxes = _mod.PetTransferSpots, _mod._boxes


def _area(b):
    return (b[2] - b[0]) * (b[3] - b[1])


def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / max(1e-6, _area(a) + _area(b) - inter)


def dedupe(boxes, thr=0.5):
    """Largest first; a box overlapping a kept one by more than thr IoU is the same nose listed twice."""
    out = []
    for b in sorted(boxes, key=_area, reverse=True):
        if all(_iou(b, o) <= thr for o in out):
            out.append(b)
    return out


class PetTransferSpotsSafe(PetTransferSpots):
    """PetTransferSpots, but a group portrait is only changed when there is exactly one nose per animal."""

    CATEGORY = "pet_portrait/experimental"

    def transfer(self, painting, painting_noses, photo, photo_nose, strength, darkness, max_spot, pad):
        if len(painting) == len(photo):  # one portrait per photo crop: the t6 pairing is already safe
            return super().transfer(painting, painting_noses, photo, photo_nose, strength, darkness, max_spot, pad)
        outs = [p.clone() for p in painting]
        if len(painting) != 1:  # several portraits, but not one per crop: which is which is unknown
            print("[PetTransferSpotsSafe] %d portraits for %d photo crops: freckles skipped"
                  % (len(painting), len(photo)))
            return (outs,)
        h, w = painting[0].shape[1:3]
        noses = dedupe(_boxes(painting_noses[0], w, h))
        if len(noses) != len(photo):
            print("[PetTransferSpotsSafe] %d noses found on the group portrait for %d animals: freckles skipped"
                  % (len(noses), len(photo)))
            return (outs,)
        strength, darkness, max_spot, pad = strength[0], darkness[0], max_spot[0], pad[0]
        # animals are laid out left to right in photo order, so the noses sorted by x match the crops
        for j, pbox in enumerate(sorted(noses, key=lambda b: b[0] + b[2])):
            q = photo[j][0]
            qb = _boxes(photo_nose[min(j, len(photo_nose) - 1)], q.shape[1], q.shape[0])
            if qb:
                outs[0][0] = self._one(outs[0][0], pbox, q, max(qb, key=_area), strength, darkness, max_spot, pad)
        return (outs,)
