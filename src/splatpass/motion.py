"""Find the splats that move, from what still moves once the scene is held still. No depth model.

Each frame is compared with two neighbours, both seen again from its own camera through the depth
of the splats. What is left of the motion between them is motion of the scene, not of the camera.
It is then shared out to the splats that draw each pixel.
"""

import logging
from collections.abc import Iterable

import cv2
import numpy as np
import torch
from torch import Tensor
from torch.nn.functional import avg_pool2d, conv2d, grid_sample, interpolate, max_pool2d, pad

from splatpass.render import draw
from splatpass.scene import Cameras, Splats

log = logging.getLogger(__name__)

SHORT_SIDE = 540
"""Larger pictures are reduced to this short side: enough for motion, and the memory is bounded."""
GAP = 3
"""Frames between a frame and each neighbour it is compared with."""
MIN_MOTION_PX = 0.5
"""Motion counted, in pixels per frame at 1080p. What is slower is taken for noise, and so is faint
see-through dust. A few still splats pass it, from the small errors of the depth and of the flow:
that costs less than a missed one, since the settle step lays it back about where it already is."""
SLOW_MOTION_PX = 0.2
"""Slower dust, down to this, counts where it touches what is faster than `MIN_MOTION_PX`. This is
close to the noise, so it only counts in an area that is largely fast."""
FAST_SHARE = 0.36
"""Least share of fast pixels in a moving area. On synthetic shots, noise gave areas up to 0.34
and a sliding surface 0.38 and more."""
FAST_PIXELS = 50
"""A slow area counts with more fast pixels than this, in a 1080p picture: fewer are noise."""
EVERY = 6
"""Frames between two frames in which slow areas are looked at."""
WINDOW = 24
"""The motion of a splat is its fastest mean over about this many frames, so that a short passage
is not lost in a long shot."""
LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32) / 65535


def find_moving(frames: Iterable[np.ndarray], cameras: Cameras, splats: Splats) -> Tensor:
    """Tell which splats move: those faster than `MIN_MOTION_PX`, and the slower ones around them.

    Args:
        frames: Height x width x 3 arrays of 16 bit RGB, one per camera, in order.
        cameras: From the solve, on the device of the splats.
        splats: From the training.

    Returns:
        One boolean per splat.

    Raises:
        ValueError: There is not one frame per camera.
    """
    speeds = _speeds(frames, cameras, splats)
    moving = speeds > MIN_MOTION_PX
    moving |= _slow_beside_fast(cameras, splats, speeds)
    log.info("motion: %d of %d splats move", int(moving.sum()), len(splats))
    return moving


def _slow_beside_fast(cameras: Cameras, splats: Splats, speeds: Tensor) -> Tensor:
    """Slow splats that are part of a moving area in most of the frames that see them.

    The edge of a plume of dust, or its slow part, moves too little to be told from noise on its
    own. It counts where it is joined to what clearly moves.
    """
    small = _small(cameras)
    slow = speeds > SLOW_MOTION_PX
    least = FAST_PIXELS * small.width * small.height / (1920 * 1080)
    seen = torch.zeros_like(speeds)
    taken = torch.zeros_like(speeds)
    for frame in range(0, len(cameras), EVERY):
        image = draw(splats, small, frame, speeds[:, None])[0][..., 0]
        area = _joined_to_fast(image > SLOW_MOTION_PX, image > MIN_MOTION_PX, least)
        pixel, depth = small.project(frame, splats.means.to(small.center))
        column, row = pixel.floor().long().unbind(1)
        inside = (depth > 0) & (column >= 0) & (column < small.width)
        inside &= (row >= 0) & (row < small.height)
        row, column = row.clamp(0, small.height - 1), column.clamp(0, small.width - 1)
        seen += inside
        taken += inside & area[row, column]
    return slow & (taken > seen / 2)


def _joined_to_fast(slow: Tensor, fast: Tensor, least: float) -> Tensor:
    """The connected areas of `slow` with more than `least` and `FAST_SHARE` of `fast` pixels."""
    # Every area takes the largest pixel number in it: from neighbour to neighbour, and by jumping
    # to what that pixel holds, which crosses a large area in few steps.
    number = torch.arange(1, slow.numel() + 1, device=slow.device).view_as(slow)
    label = torch.where(slow, number, 0)
    while True:
        grown = max_pool2d(label[None].float(), 3, stride=1, padding=1)[0].long() * slow
        jumped = torch.where(slow, grown.flatten()[(grown - 1).clamp_min(0)], 0)
        if torch.equal(jumped, label):
            break
        label = jumped
    size = torch.bincount(label[slow], minlength=slow.numel() + 1)
    count = torch.bincount(label[fast & slow], minlength=slow.numel() + 1)
    kept = (count > least) & (count >= FAST_SHARE * size)
    kept[0] = False
    return kept[label]


def _small(cameras: Cameras) -> Cameras:
    """The cameras of the reduced pictures."""
    scale = min(1.0, SHORT_SIDE / min(cameras.width, cameras.height))
    width, height = round(cameras.width * scale), round(cameras.height * scale)
    focal = cameras.focal * width / cameras.width
    return Cameras(width, height, focal, cameras.rotation, cameras.center)


def _speeds(frames: Iterable[np.ndarray], cameras: Cameras, splats: Splats) -> Tensor:
    """Speed of every splat, in pixels per frame at 1080p."""
    small = _small(cameras)
    width, height = small.width, small.height
    images = [_reduced(frame, width, height) for frame in frames]
    count = len(cameras)
    if len(images) != count:
        raise ValueError(f"{len(images)} frames for {count} cameras")
    at_1080p = 1080 / min(width, height)
    device = splats.means.device
    windows = max(1, count // WINDOW)
    sums = torch.zeros(len(splats), 2, device=device)
    fastest = torch.zeros(len(splats), device=device)
    for frame in range(count):
        first, last = max(0, frame - GAP), min(count - 1, frame + GAP)
        values = torch.zeros(len(splats), 2, device=device, requires_grad=True)
        image, depth, alpha, _ = draw(splats, small, frame, values)
        with torch.no_grad():
            points = _world(small, frame, depth)
            before, seen_before = _seen_from(images[first].to(device), small, first, points)
            after, seen_after = _seen_from(images[last].to(device), small, last, points)
            speed = _flow(before, after).norm(dim=0) / max(last - first, 1) * at_1080p
            valid = (seen_before & seen_after & (alpha > 0.9)).float()
            smooth = _blur(torch.stack([speed * valid, valid]), 3.0)
            speed = smooth[0] / smooth[1].clamp_min(1e-3)
        # The gradient of the picture gives the exact share of each splat in each pixel.
        total = (image[..., 0] * speed * valid).sum() + (image[..., 1] * valid).sum()
        sums += torch.autograd.grad(total, values)[0]
        if (frame + 1) * windows // count != frame * windows // count:
            mean = sums[:, 0] / sums[:, 1].clamp_min(1e-6)
            fastest = torch.where(sums[:, 1] > 1, torch.maximum(fastest, mean), fastest)
            sums.zero_()
    return fastest


def _reduced(frame: np.ndarray, width: int, height: int) -> Tensor:
    gray = frame.astype(np.float32) @ LUMA
    if gray.shape != (height, width):
        return torch.from_numpy(cv2.resize(gray, (width, height), interpolation=cv2.INTER_AREA))
    return torch.from_numpy(gray)


def _world(cameras: Cameras, frame: int, depth: Tensor) -> Tensor:
    """World point drawn at every pixel centre."""
    y, x = torch.meshgrid(
        torch.arange(cameras.height).to(depth) + 0.5,
        torch.arange(cameras.width).to(depth) + 0.5,
        indexing="ij",
    )
    local = torch.stack([x - cameras.width / 2, y - cameras.height / 2], -1) / cameras.focal
    local = torch.cat([local, torch.ones_like(x)[..., None]], -1) * depth[..., None]
    return local @ cameras.rotation[frame].to(depth) + cameras.center[frame].to(depth)


def _seen_from(
    image: Tensor, cameras: Cameras, frame: int, points: Tensor
) -> tuple[Tensor, Tensor]:
    """The picture of another camera at these points, and where it has them."""
    rotation = cameras.rotation[frame].to(points)
    local = (points - cameras.center[frame].to(points)) @ rotation.T
    half = torch.tensor([cameras.width / 2, cameras.height / 2]).to(points)
    pixel = cameras.focal * local[..., :2] / local[..., 2:].clamp_min(1e-6) + half
    margin = 8
    inside = (local[..., 2] > 0) & ((pixel > margin) & (pixel < 2 * half - margin)).all(-1)
    return _sample(image[None], pixel)[0], inside


def _sample(image: Tensor, pixel: Tensor) -> Tensor:
    """Channels x height x width values at pixel coordinates, centres at 0.5."""
    size = torch.tensor([image.shape[-1], image.shape[-2]]).to(pixel)
    grid = (pixel / size * 2 - 1)[None]
    return grid_sample(image[None], grid, padding_mode="border", align_corners=False)[0]


def _blur(images: Tensor, sigma: float) -> Tensor:
    """Gaussian blur of channels x height x width."""
    radius = int(3 * sigma) + 1
    kernel = torch.exp(-0.5 * (torch.arange(-radius, radius + 1).to(images) / sigma) ** 2)
    kernel = kernel / kernel.sum()
    padded = pad(images[:, None], (radius,) * 4, mode="replicate")
    return conv2d(conv2d(padded, kernel.view(1, 1, 1, -1)), kernel.view(1, 1, -1, 1))[:, 0]


def _flow(first: Tensor, second: Tensor) -> Tensor:
    """Dense Lucas-Kanade flow from one picture to the other, 2 x height x width, in pixels."""
    # Only the fine detail is compared, so that a change of light is not taken for motion.
    pair = torch.stack([first, second])
    pair = _blur(pair, 1.0)
    pair = pair - _blur(pair, 12.0)
    flow = pair.new_zeros(2, 1, 1)
    for level in (4, 2, 1):
        a, b = avg_pool2d(pair[None], level)[0] if level > 1 else pair
        size = a.shape
        flow = interpolate(flow[None], size=size, mode="bilinear", align_corners=False)[0] * 2
        y, x = torch.meshgrid(
            torch.arange(size[0]).to(a) + 0.5, torch.arange(size[1]).to(a) + 0.5, indexing="ij"
        )
        down, across = torch.gradient(a)
        xx, xy, yy = _blur(torch.stack([across * across, across * down, down * down]), 5.0)
        xx, yy = xx + 2e-5, yy + 2e-5
        determinant = xx * yy - xy**2
        for _ in range(4):
            moved = _sample(b[None], torch.stack([x + flow[0], y + flow[1]], -1))[0]
            change = moved - a
            tx, ty = _blur(torch.stack([across * change, down * change]), 5.0)
            step = torch.stack([yy * tx - xy * ty, xx * ty - xy * tx]) / determinant
            flow = (flow - step).clamp(-24, 24)
    return flow
