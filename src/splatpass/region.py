"""The own motion of every frame, what still moves once the camera is removed, and where it is.

The dense flow between two frames is compared with the flow the camera alone would give to the
depth of the splats. What is left is the own motion of the scene: the region where it is clear is
the moving region of the frame. No depth model.
"""

import logging
import os
import threading
from collections import deque
from collections.abc import Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import Tensor

from splatpass.popsift import cache_folder
from splatpass.render import draw
from splatpass.scene import Cameras, Splats
from splatpass.toolchain import compile_gsplat

log = logging.getLogger(__name__)

GAP = 3
"""Frames to the frame compared with to find the region: slow things show over a longer time."""
FLOOR_PX = 0.32
"""Least own motion counted, in pixels per frame at 1080p."""
ABOVE_MEDIAN = 3.0
"""The threshold is also this many times the median of the picture: its noise is not motion."""
WINDOW = 13
"""Frames of which the median own motion decides the region, and nothing else. The median of the
vectors, not the mean of their sizes: the flow has rare large errors, which a mean keeps."""
ROWS = 128
"""Rows of the median computed at a time, to bound its memory."""
SPECK = 0.001
"""Moving areas smaller than this share of the picture are dropped."""
GROWTH = 1 / 300
"""The region is grown by this share of the picture width."""
THREADS = 16
"""Most CPU threads the flows use: half of them compute flows, two threads each."""
COVERED = 0.1
"""Own motion is measured where the splats cover more than this of a pixel: below, no depth."""
LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32) / 65535


def frame_file(folder: Path, frame: int) -> Path:
    """The file of one frame: `region`, `own` and `known`.

    `region` is height x width booleans. `own`, height x width x 2, is the own motion in pixels a
    frame towards the next one. `known`, height x width booleans, is false where it could not be
    measured: `own` is 0 there, which does not mean still.
    """
    return folder / f"frame_{frame:05d}.pt"


def write_regions(
    frames: Iterable[np.ndarray], cameras: Cameras, splats: Splats, folder: Path
) -> None:
    """Write the own motion and the moving region of every frame.

    Args:
        frames: Height x width x 3 arrays of 16 bit RGB, one per camera, in order.
        cameras: From the solve, on the device of the splats.
        splats: From the training.
        folder: Where one file per frame is written, see `frame_file`.

    Raises:
        ValueError: There is not one frame per camera.
    """
    compile_gsplat(cache_folder())
    folder.mkdir(parents=True, exist_ok=True)
    count = len(cameras)
    held: dict[int, tuple[Tensor, ...]] = {}
    half = WINDOW // 2
    done = 0
    covered = 0.0
    threads = cv2.getNumThreads()
    cv2.setNumThreads(2)
    try:
        for frame, measured in enumerate(_own_motion(frames, cameras, splats)):
            held[frame] = measured
            while done < count and frame >= min(done + half, count - 1):
                around = [held[i][0] for i in range(max(0, done - half), frame + 1) if i in held]
                region = _region(_steady_speed(around))
                _, own, known = held[done]
                data = {"region": region.cpu(), "own": own.cpu(), "known": known.cpu()}
                torch.save(data, frame_file(folder, done))
                covered += float(region.float().mean())
                held.pop(done - half, None)
                done += 1
    finally:
        cv2.setNumThreads(threads)
    log.info("region: %.1f %% of the picture moves", 100 * covered / max(done, 1))


def _own_motion(
    frames: Iterable[np.ndarray], cameras: Cameras, splats: Splats
) -> Iterator[tuple[Tensor, ...]]:
    """For every frame: two own motions, where the second is known, and the depth of the splats.

    The own motion over `GAP` frames, then the one to the next frame. The flows are computed ahead
    in threads, so only a few frames are in memory.
    """
    count = len(cameras)
    workers = max(1, min(THREADS, os.cpu_count() or 2) // 2)
    local = threading.local()

    def flow(first: np.ndarray, second: np.ndarray) -> np.ndarray:
        if not hasattr(local, "flow"):
            local.flow = cv2.DISOpticalFlow.create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
            local.flow.setFinestScale(0)
            local.flow.setPatchSize(8)
            local.flow.setPatchStride(3)
        return local.flow.calc(first, second, None)  # type: ignore[no-any-return]

    def own(frame: int, other: int, found: Future, points: Tensor, solid: Tensor) -> tuple:
        pixel, far = cameras.project(other, points)
        known = solid & (far > 0)
        known &= (pixel[..., 0] > 0) & (pixel[..., 0] < cameras.width)
        known &= (pixel[..., 1] > 0) & (pixel[..., 1] < cameras.height)
        camera_flow = pixel - _pixel_grid(cameras, points)
        left = torch.from_numpy(found.result()).to(pixel) - camera_flow
        return torch.where(known[..., None], left / (other - frame), 0.0).half(), known

    def measure(frame: int, near: int, far: int, to_near: Future, to_far: Future) -> tuple:
        _, depth, alpha, _ = draw(splats, cameras, frame)
        depth, solid = depth.detach(), alpha.detach() > COVERED
        points = _world(cameras, frame, depth)
        over_gap = own(frame, far, to_far, points, solid)[0]
        return over_gap, *own(frame, near, to_near, points, solid)

    source = iter(frames)
    grays: dict[int, np.ndarray] = {}
    read = 0
    waiting: deque[tuple] = deque()
    with ThreadPoolExecutor(workers) as pool:
        for frame in range(count):
            while read <= min(frame + GAP, count - 1):
                picture = next(source, None)
                if picture is None:
                    raise ValueError(f"{read} frames for {count} cameras")
                grays[read] = np.rint(picture.astype(np.float32) @ LUMA * 255).astype(np.uint8)
                read += 1
            near = frame + 1 if frame + 1 < count else frame - 1
            far = frame + GAP if frame + GAP < count else max(frame - GAP, 0)
            far = near if far == frame else far
            to_near = pool.submit(flow, grays[frame], grays[near])
            to_far = pool.submit(flow, grays[frame], grays[far])
            waiting.append((frame, near, far, to_near, to_far))
            grays.pop(frame - GAP, None)
            if len(waiting) > workers // 2:
                yield measure(*waiting.popleft())
        while waiting:
            yield measure(*waiting.popleft())
    if next(source, None) is not None:
        raise ValueError(f"more frames than the {count} cameras")


def _steady_speed(motions: list[Tensor]) -> Tensor:
    """Size of the median own motion of some frames, pixel by pixel."""
    rows = zip(*(motion.split(ROWS) for motion in motions), strict=True)
    return torch.cat([torch.stack(band).float().median(dim=0).values.norm(dim=-1) for band in rows])


def _region(speed: Tensor) -> Tensor:
    """The moving region of a frame, from the size of its steady own motion in pixels a frame."""
    height, width = speed.shape
    moved = speed[speed > 0]
    usual = float(moved.median()) if len(moved) else 0.0
    mask = (speed > max(FLOOR_PX * min(width, height) / 1080, ABOVE_MEDIAN * usual)).cpu().numpy()
    _, label, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    kept = np.asarray(stats)[:, cv2.CC_STAT_AREA] >= SPECK * width * height
    kept[0] = False
    radius = max(1, round(width * GROWTH))
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    grown = cv2.dilate(kept[np.asarray(label, np.int32)].astype(np.uint8), disk)
    return torch.from_numpy(grown.astype(bool)).to(speed.device)


def _pixel_grid(cameras: Cameras, like: Tensor) -> Tensor:
    """Height x width x 2 pixel centres."""
    y, x = torch.meshgrid(
        torch.arange(cameras.height).to(like) + 0.5,
        torch.arange(cameras.width).to(like) + 0.5,
        indexing="ij",
    )
    return torch.stack([x, y], -1)


def _world(cameras: Cameras, frame: int, depth: Tensor) -> Tensor:
    """World point drawn at every pixel centre."""
    half = torch.tensor([cameras.width / 2, cameras.height / 2]).to(depth)
    local = (_pixel_grid(cameras, depth) - half) / cameras.focal
    local = torch.cat([local, torch.ones_like(depth)[..., None]], -1) * depth[..., None]
    return local @ cameras.rotation[frame].to(depth) + cameras.center[frame].to(depth)
