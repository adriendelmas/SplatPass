import numpy as np
import pytest
import torch

from splatpass import region
from splatpass.scene import Cameras, Splats
from synthetic import SyntheticShot, make_shot


def _depth(shot: SyntheticShot, frame: int) -> torch.Tensor:
    return ((shot.positions[frame] - shot.center[frame]) @ shot.rotation[frame].T)[..., 2].float()


def _pictures(shot: SyntheticShot) -> list[np.ndarray]:
    return [(image * 65535).round().cpu().numpy().astype(np.uint16) for image in shot.images]


@pytest.fixture(params=[False, True], ids=["slide", "still"])
def measured(request, tmp_path, monkeypatch):
    """The step on the synthetic shot, with the exact depth in place of the one of the splats."""
    shot = make_shot(width=640, height=360, frames=12, still=request.param)
    cameras = Cameras(640, 360, shot.focal, shot.rotation.float(), shot.center.float())
    points = shot.positions[6].reshape(-1, 3)[::97].float()
    splats = Splats(points, None, None, None, None)

    def draw(splats, cameras, frame, values=None):
        depth = _depth(shot, frame)
        return None, depth, torch.ones_like(depth), {}

    monkeypatch.setattr(region, "draw", draw)
    monkeypatch.setattr(region, "compile_gsplat", lambda _: None)
    region.write_regions(_pictures(shot), cameras, splats, tmp_path)
    frames = [torch.load(region.frame_file(tmp_path, i), weights_only=True) for i in range(12)]
    return request.param, shot, frames  # one tuple per case


def test_the_region_and_the_own_motion_of_the_slide(measured) -> None:
    still, shot, frames = measured
    for frame in frames:
        assert frame["known"].float().mean() > 0.9
        assert not frame["own"][~frame["known"]].any()
    if still:
        share = [float(f["region"].float().mean()) for f in frames]
        print(f"region at most {max(share):.4f}")
        assert max(share) < 0.02
        return
    overlap, inside, outside = [], [], []
    for number, frame in enumerate(frames):
        truth, mask, own = shot.moving[number], frame["region"], frame["own"].float()
        overlap.append(float((truth & mask).sum() / (truth | mask).sum()))
        # Away from the border of the picture and from the rim of the slide.
        middle = torch.zeros_like(truth)
        middle[20:-20, 20:-20] = True
        rim = torch.nn.functional.max_pool2d(truth[None].float(), 21, 1, 10)[0] > 0
        core = -torch.nn.functional.max_pool2d(-truth[None].float(), 21, 1, 10)[0] > 0
        error = (own - shot.motion[number].float()).norm(dim=-1)
        inside.append(float(error[core & middle].median()))
        outside.append(float(own.norm(dim=-1)[~rim & middle].median()))
    print(f"overlap {min(overlap):.3f}, inside {max(inside):.3f}, outside {max(outside):.3f}")
    assert min(overlap) > 0.7
    assert max(inside) < 0.2 and max(outside) < 0.1


def test_specks_are_dropped_and_areas_grown() -> None:
    speed = torch.zeros(200, 300)
    speed[:] = 0.01
    speed[50:80, 50:90] = 1.0
    speed[150:153, 200:203] = 1.0
    found = region._region(speed)
    assert found[50:80, 50:90].all() and found[49, 60] and not found[47, 60]
    assert not found[140:170, 190:220].any()
