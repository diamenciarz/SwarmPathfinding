"""The dense-belt test maps: every group starts outside the belt and has to cross it."""

import pytest

from swarmpathfinding.generators.polygon_maps import BELT
from swarmpathfinding.generators.scenarios import make_scenario


@pytest.mark.parametrize("map_kind", ["belt", "belt_lane"])
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_every_group_crosses_the_belt(map_kind, seed):
    sc = make_scenario(world_kind="continuous", map_kind=map_kind, n_agents=40, groups=4, density=0.08, seed=seed, fow=True)
    w = sc.world.width
    lo, hi = ((0.3, 0.7) if map_kind == "belt_lane" else BELT)
    for a in sc.agents:
        assert not lo * w < a.pos.x < hi * w  # starts outside the band
        if map_kind == "belt_lane" and (a.group // 2) % 2 == 1:
            continue  # these groups head into a concave rock inside the band
        assert (a.pos.x < lo * w) != (a.goal.x < lo * w)  # the goal is across it
