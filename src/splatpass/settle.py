"""Lay the moving splats back near the still scene around them. No depth model, no ground model.

What moves (dust, water, someone passing) is trained as lumps at any distance. In a frame that
sees such a splat, the depth of the still splats around the moving area is carried across it, and
the splat slides along its view ray just in front of that depth. The moved splats alone are then
trained again, without leaving that range of depths.

The limits: moving things are laid close to the scenery behind them, so the passes do not give
their real distance. The depth carried across them is smooth, so scenery that is never seen
behind them loses its shape there, also when the training had found it (moving water). Beside a
jump of depth the farther side is carried, so what moves in front of the near side lands behind
it, hidden by it where the near side is still seen.
"""

import logging
from collections.abc import Iterable
from dataclasses import dataclass, fields

import numpy as np
import torch
from torch import Tensor
from torch.nn.functional import avg_pool2d, interpolate, max_pool2d, normalize, pad

from splatpass.popsift import cache_folder
from splatpass.render import draw, facing_axes
from splatpass.scene import Cameras, Splats
from splatpass.toolchain import compile_gsplat
from splatpass.train import SURFACE_WEIGHT, _limit_needles, _rays, _ssim, _surface_loss

log = logging.getLogger(__name__)

STEPS = 2000
BAND = 0.03
"""A settled splat stays in front of the carried depth by at most this share of the depth."""
MIN_STILL = 0.05
"""A frame with less still picture than this share is not used to carry depth."""
JUMP = 0.15
"""Two still pixels a few apart whose depths differ by more than this belong to two surfaces."""


def settle(
    frames: Iterable[np.ndarray],
    cameras: Cameras,
    splats: Splats,
    moving: Tensor,
    beside: Tensor | None = None,
    steps: int = STEPS,
) -> Splats:
    """Put the moving splats near the still scene around them.

    Splats that touch them and float in front of the scene behind are settled with them.

    Args:
        frames: Height x width x 3 arrays of 16 bit RGB, one per camera, in order.
        cameras: From the solve, on the device of the splats.
        splats: From the training.
        moving: One boolean per splat, from the motion step.
        beside: One boolean per splat: the slow ones of the motion step, taken where they float.
        steps: Training steps of the moved splats.

    Returns:
        New splats: the still ones unchanged, followed by the moved ones.
    """
    if not moving.any():
        return splats
    compile_gsplat(cache_folder())
    with torch.no_grad():
        if beside is not None:
            moving = moving | (beside & _floating(cameras, splats, moving | beside, 9))
        reach = max(9, cameras.width // 60) | 1
        moving = moving | (~moving & _floating(cameras, splats, moving, reach))
        log.info("settle: %d splats are settled", int(moving.sum()))
    still, loose = _take(splats, ~moving), _take(splats, moving)
    images = torch.from_numpy(np.stack([(frame >> 8).astype(np.uint8) for frame in frames]))
    with torch.no_grad():
        anchor = _place(cameras, splats, still, loose, moving)
    if not anchor.placed.any():
        log.warning("settle: no still scene around what moves; the moving splats are left as is")
        return splats
    return _refine(images, cameras, still, loose, anchor, steps)


def _floating(cameras: Cameras, splats: Splats, moving: Tensor, reach: int) -> Tensor:
    """Splats in or near the moving areas that float in front of the scene behind.

    Slow dust leaves such lumps. A splat floats when it does so in most of the frames that see it
    within `reach` pixels of a moving area, the moving splats themselves not counting as scene.
    """
    still = _take(splats, ~moving)
    flags = moving.to(splats.means)[:, None]
    near = torch.zeros(len(splats), device=moving.device)
    floating = torch.zeros_like(near)
    for frame in range(0, len(cameras), max(1, len(cameras) // 32)):
        _, known, carried = _carried(cameras, splats, still, flags, frame, reach)
        if carried is None:
            continue
        pixel, depth = cameras.project(frame, splats.means.to(cameras.center))
        column, row = pixel.floor().long().unbind(1)
        seen = (depth > 0) & (column >= 0) & (column < cameras.width)
        seen &= (row >= 0) & (row < cameras.height)
        row, column = row.clamp(0, cameras.height - 1), column.clamp(0, cameras.width - 1)
        seen &= ~known[row, column]
        near += seen
        floating += seen & (depth < carried[row, column] * (1 - 2 * BAND))
    return floating > near / 2


def _carried(
    cameras: Cameras,
    splats: Splats,
    still: Splats,
    flags: Tensor,
    frame: int,
    margin: int,
) -> tuple[Tensor, Tensor, Tensor | None]:
    """The depth of the still scene carried across the moving areas of one frame.

    Returns the share of moving splats in each pixel, the still pixels that were used, which keep
    a margin around the moving ones, and the carried depth: None when too little is still.
    """
    share = draw(splats, cameras, frame, flags)[0][..., 0]
    _, around, alpha, _ = draw(still, cameras, frame)
    known = ~(_dilate((share > 0.1).to(share), margin) > 0) & (alpha > 0.9)
    if known.float().mean() < MIN_STILL:
        return share, known, None
    # One over the depth is linear across the picture for a flat surface. What stands in front of
    # the scene behind, like a near ridge, is not carried across what is behind it.
    nearness = torch.where(known, 1 / around, 0.0)
    return share, known, 1 / _fill(nearness, known & ~_in_front(nearness, known))


@dataclass
class _Anchor:
    """Where every moving splat was placed."""

    placed: Tensor
    """False where no frame could tell: the splat is left where it is."""
    center: Tensor
    """N x 3, camera whose view ray the splat slid along."""
    forward: Tensor
    """N x 3, axis of that camera."""
    depth: Tensor
    """N, depth of the still scene carried to the splat, along that axis."""
    band: Tensor
    """N, how far in front of it the splat may stay; nothing at the rim of a moving area."""


def _place(
    cameras: Cameras, splats: Splats, still: Splats, loose: Splats, moving: Tensor
) -> _Anchor:
    """Slide the moving splats, in `loose`, to the depth carried across the moving areas."""
    count = len(loose)
    anchor = _Anchor(
        torch.zeros(count, dtype=torch.bool, device=moving.device),
        torch.zeros(count, 3).to(loose.means),
        torch.zeros(count, 3).to(loose.means),
        torch.zeros(count).to(loose.means),
        torch.zeros(count).to(loose.means),
    )
    flags = moving.to(loose.means)[:, None]
    least_still = 1.0
    middle = len(cameras) // 2
    for frame in sorted(range(len(cameras)), key=lambda f: abs(f - middle)):
        pixel, depth = cameras.project(frame, loose.means.to(cameras.center))
        column, row = pixel.floor().long().unbind(1)
        seen = ~anchor.placed & (depth > 0) & (column >= 0) & (column < cameras.width)
        seen &= (row >= 0) & (row < cameras.height)
        if not seen.any():
            continue
        # The rim of a moving area is as unsure as the area: keep away from it.
        share, known, carried = _carried(cameras, splats, still, flags, frame, 9)
        least_still = min(least_still, float(known.float().mean()))
        if carried is None:
            continue
        # Measured on the moving area without the margin above, so that its rim splats are at 0.
        inside = _inside(share <= 0.1)
        anchor.placed |= seen
        anchor.center[seen] = cameras.center[frame].to(loose.means)
        anchor.forward[seen] = cameras.rotation[frame, 2].to(loose.means)
        anchor.depth[seen] = carried[row[seen], column[seen]]
        anchor.band[seen] = BAND * inside[row[seen], column[seen]]
        if anchor.placed.all():
            break
    if least_still < 0.5:
        log.warning(
            "settle: in some frames only %.0f %% of the picture is still; the depth of what "
            "moves there is a guess",
            100 * least_still,
        )
    ratio = _ratio(loose.means, anchor, anchor.depth * (1 - anchor.band / 2))
    loose.means = anchor.center + (loose.means - anchor.center) * ratio
    loose.means = torch.where(anchor.placed[:, None], loose.means, splats.means[moving])
    loose.scales = torch.where(anchor.placed[:, None], loose.scales * ratio, loose.scales)
    return anchor


def _ratio(means: Tensor, anchor: _Anchor, target: Tensor) -> Tensor:
    """N x 1, by how much to scale the ray of each splat to give it the target depth."""
    depth = ((means - anchor.center) * anchor.forward).sum(-1)
    return torch.where(anchor.placed, target / depth.clamp_min(1e-6), 1.0)[:, None]


def _fill(values: Tensor, known: Tensor) -> Tensor:
    """Carry the known values across the rest, as a stretched membrane would.

    Args:
        values: Height x width, read only where `known`.
        known: Height x width booleans, at least one true.

    Returns:
        Height x width values, equal to the given ones where known.
    """
    levels = [torch.stack([values * known, known.to(values)])]
    while min(levels[-1].shape[1:]) > 2:
        levels.append(avg_pool2d(levels[-1][None], 2, ceil_mode=True)[0])
    total, weight = levels[-1]
    filled = (total.sum() / weight.sum()).expand_as(total)
    for total, weight in reversed(levels):
        size = total.shape
        filled = interpolate(filled[None, None], size=size, mode="bilinear", align_corners=False)
        filled = filled[0, 0]
        fixed = weight > 0.5
        given = total / weight.clamp_min(1e-6)
        for _ in range(100):
            filled = torch.where(fixed, given, filled)
            around = pad(filled[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
            filled = around[:-2, 1:-1] + around[2:, 1:-1] + around[1:-1, :-2] + around[1:-1, 2:]
            filled = filled / 4
        filled = torch.where(fixed, given, filled)
    return filled


def _in_front(nearness: Tensor, known: Tensor) -> Tensor:
    """Still surfaces that stand in front of the one behind, beside a moving area.

    Found where the depth jumps between known pixels at the rim of a moving area, then followed as
    long as the surface stays continuous and clearly nearer than what is behind the jump. A surface
    without a jump, however slanted, is never one.

    Args:
        nearness: Height x width, one over the depth, read only where `known`.
        known: Height x width booleans.

    Returns:
        Height x width booleans.
    """
    reach = max(3, nearness.shape[1] // 200) | 1
    farthest = -_dilate(torch.where(known, -nearness, -torch.inf), reach)
    rim = _dilate((~known).to(nearness), 4 * reach + 1) > 0
    front = known & rim & (nearness > (1 + JUMP) * farthest)
    # For every front pixel, the nearness of what is behind it.
    behind = torch.where(front, farthest, torch.inf)
    for step in range(sum(nearness.shape)):
        value = _dilate(torch.where(front, nearness, 0.0), 3)
        beyond = -_dilate(-behind, 3)
        new = known & ~front & ((value - nearness).abs() < 0.02 * nearness)
        new &= nearness > (1 + JUMP) * beyond
        front |= new
        behind = torch.where(new, beyond, behind)
        # Asking the GPU whether anything is left costs more than a few idle steps.
        if step % 16 == 0 and not new.any():
            break
    return front


def _inside(known: Tensor) -> Tensor:
    """0 at the rim of the unknown areas and on small ones, 1 well inside large ones."""
    size = max(3, known.shape[1] // 30) | 1
    unknown = (~known).float()[None, None]
    padded = pad(unknown, (size // 2,) * 4, mode="replicate")
    share = avg_pool2d(padded, size, stride=1)[0, 0]
    return (2 * share - 1).clamp(0, 1)


def _dilate(image: Tensor, size: int) -> Tensor:
    """Largest value of each size x size neighbourhood."""
    return max_pool2d(image[None], size, stride=1, padding=size // 2)[0]


def _take(splats: Splats, rows: Tensor) -> Splats:
    return Splats(*(getattr(splats, field.name)[rows] for field in fields(Splats)))


def _join(first: Splats, second: Splats) -> Splats:
    pairs = ((getattr(first, f.name), getattr(second, f.name)) for f in fields(Splats))
    return Splats(*(torch.cat(pair) for pair in pairs))


def _refine(
    images: Tensor, cameras: Cameras, still: Splats, loose: Splats, anchor: _Anchor, steps: int
) -> Splats:
    """Train the moved splats again, the still ones held."""
    params = torch.nn.ParameterDict(
        dict(
            means=loose.means.clone(),
            quats=loose.quats.clone(),
            scales=loose.scales.log(),
            opacities=torch.logit(loose.opacities.clamp(1e-4, 1 - 1e-4)),
            colors=torch.logit(loose.colors.clamp(1e-4, 1 - 1e-4)),
        )
    )
    # The same rates as in the training; positions move by a share of the carried depth.
    step_size = 1e-4 * float(anchor.depth[anchor.placed].median())
    rates = dict(means=step_size, scales=5e-3, quats=1e-3, opacities=3e-2, colors=5e-3)
    optimizer = torch.optim.Adam(
        [dict(params=[params[name]], lr=rate) for name, rate in rates.items()], eps=1e-15
    )

    def current() -> Splats:
        return Splats(
            params["means"],
            normalize(params["quats"], dim=-1),
            params["scales"].exp(),
            params["opacities"].sigmoid(),
            params["colors"].sigmoid(),
        )

    torch.manual_seed(0)
    rays = _rays(cameras).to(params["means"])
    order: list[int] = []
    for _ in range(steps):
        if not order:
            order = torch.randperm(len(cameras)).tolist()
        frame = order.pop()
        splats = _join(still, current())
        axes = facing_axes(splats, cameras.center[frame]) @ cameras.rotation[frame].T.to(rays)
        values = torch.cat([splats.colors, axes], 1)
        image, depth, alpha, _ = draw(splats, cameras, frame, values)
        color = image[..., :3]
        target = images[frame].to(rays.device).float() / 255
        loss = 0.8 * (color - target).abs().mean() + 0.2 * (1 - _ssim(color, target))
        aligned = _surface_loss(image[..., 3:], rays * depth[..., None], alpha)
        flatness = 10 * params["scales"].exp().amin(dim=1).mean()
        loss = loss + SURFACE_WEIGHT * (aligned + flatness) + 0.01 * (1 - alpha).mean()
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        _limit_needles(params["scales"])
        with torch.no_grad():
            depths = ((params["means"] - anchor.center) * anchor.forward).sum(-1)
            kept = depths.clamp(anchor.depth * (1 - anchor.band), anchor.depth)
            ratio = _ratio(params["means"], anchor, kept)
            params["means"].copy_(anchor.center + (params["means"] - anchor.center) * ratio)
    with torch.no_grad():
        return _join(still, current())
