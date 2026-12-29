import numpy as np
import pytest

from unseen.camera import inside
from unseen.data import aim, release
from unseen.model import DFL_DEV, DFL_TEST, SC_TEST, features, offside, place
from unseen.trust import KEEPER, keeper, readable
from unseen.vision import kits, link, split_teams, to_pitch

A = lambda *r: np.array(r, float)


def test_matches_never_shared_between_dev_and_test():
    assert not set(DFL_DEV) & set(DFL_TEST) and len(set(DFL_DEV + DFL_TEST)) == 7 and len(set(SC_TEST)) == 6


def test_defender_in_the_lane_narrows_it():
    f = lambda o: features(A([0, 0]), A([[20, 0]]), A([o]))[0, 0]
    assert f([10, 1])[2] < f([10, 6])[2] < 45  # lane angle
    assert f([-5, 0])[2] == 45 and f([30, 0])[2] == 45  # behind the passer or past the receiver


def test_absent_players_do_not_change_anything():
    o = A([[10, 1]])
    n = np.concatenate([o, np.full((1, 3, 2), np.nan)], 1)
    assert np.allclose(features(A([0, 0]), A([[20, 0]]), o), features(A([0, 0]), A([[20, 0]]), n))


def test_nobody_in_view_is_allowed():
    assert np.isfinite(features(A([0, 0]), A([[20, 0]]), np.zeros((1, 0, 2)))).all()


def test_left_right_mirror_gives_same_features():
    r = np.random.default_rng(0)
    s, t, o = r.uniform(-30, 30, (4, 2)), r.uniform(-30, 30, (4, 5, 2)), r.uniform(-30, 30, (4, 11, 2))
    k = [1, -1]
    assert np.allclose(features(s, t, o), features(s * k, t * k, o * k))
    assert np.allclose(place(10, 7), place(10, -7))


@pytest.mark.parametrize("to_x,opp,want", [
    (30, [50, 25, 10], True),  # past the second-last opponent
    (24, [50, 25, 10], False),  # level side
    (-5, [50, -20, -30], False),  # own half can never be offside
    (30, [50, 40, 10], False),
])
def test_offside(to_x, opp, want):
    assert offside(A(0), A([to_x]), A(opp))[0, 0] == want


def test_behind_the_ball_is_never_offside():
    assert not offside(A(40), A([38]), A([50, 20, 10]))[0, 0]


def test_inside_quad_either_winding():
    q = A([[-10, 10], [-5, -10], [5, -10], [10, 10]])
    p = A([[0, 0], [9, -9], [9, 9]])
    assert inside(q, p).tolist() == [[True, False, True]] == inside(q[:, ::-1], p).tolist()


def test_hidden_keeper_is_assumed():
    q = A([-10, -10], [10, -10], [10, 10], [-10, 10])
    assert np.allclose(keeper(q, A([0, 0]))[-1], KEEPER)
    assert len(keeper(q * 6, A([0, 0]))) == 1


def test_release_is_last_touch_before_ball_leaves():
    man, B = np.zeros((200, 2)), np.zeros((200, 4))
    B[104:, 0] = np.arange(96) * 0.6 + 2.5
    assert release(man, B, 100) == 103
    assert release(man, np.full((200, 4), 50.0), 100) is None


def test_failed_pass_target_follows_ball_direction():
    xy = A([0, 0], [20, 1], [0, 20], [20, -1])
    path = np.c_[np.linspace(0, 18, 50), np.zeros(50)]
    assert aim(xy, np.array([True, True, True, False]), 0, path) == 1


def test_tracks_survive_a_missed_frame():
    a = A([0, 0], [10, 0])
    ids = link([a, a[:1] + 0.3, a + 0.5])
    assert ids[0].tolist() == ids[2].tolist() and ids[1][0] == ids[0][0]


def test_two_shirt_colours_and_an_odd_one():
    r = np.random.default_rng(0)
    c = np.r_[r.normal([200, 128, 128] * 2, 4, (9, 6)), r.normal([80, 180, 160] * 2, 4, (9, 6))]
    t = split_teams(np.r_[c, [[120, 60, 220] * 2]], kits(c))
    assert len(set(t[:9])) == 1 and len(set(t[9:18])) == 1 and t[0] != t[9] and t[18] == -1


def test_collapsed_team_split_is_refused():
    p = np.zeros((20, 2))
    assert readable(p[:7], p[:8]) and not readable(p[:16], p[:2]) and not readable(p[:9], p[:1])


def test_pixels_to_metres_round_trip():
    H = A([0.05, 0.01, -40], [0.002, 0.09, -30], [0, 0.0004, 1])
    w = A([3, 4])
    uv = to_pitch(np.linalg.inv(H), w)
    assert np.allclose(to_pitch(H, uv), w)


class Always:
    """A stand-in for the vision mistakes: one labelled picture with one swapped, one missed and one invented player."""

    def __new__(cls):
        from unseen.trust import Mistakes

        truth = A([0, 0], [10, 0], [0, 10], [-10, 0])
        err = A([0, 0], [1, 0], [np.nan, np.nan], [0, 0])
        j = dict(ok=True, truth=truth, ball=A(0, 0), err=err, found=np.array([1, 1, 0, 1], bool), gk=np.zeros(4, bool), team_ok=np.array([1, 1, 0, 0], bool),
                 team=np.array([1, 1, 0, 0], bool), ids=[7, 8, 9, 10], m=dict(passer=7), who=np.array([0, 1, 3, -1]), side=np.array([1, 1, 1, 0]),
                 fused=dict(xy=A([0, 0], [11, 0], [-10, 0], [5, 5])))
        return Mistakes([j])


def test_mistakes_are_replayed_whole():
    m = Always()
    q = A([-60, 40], [-60, -40], [60, -40], [60, 40])
    raw = A([0, 0], [10, 0], [0, -10], [-10, 0])  # camera side is y < 0 here, so the labelled y flips
    xy, side, who = m.corrupt(raw, np.array([1, 1, 0, 0], bool), np.ones(4, bool), 0, q, np.random.default_rng(1))
    assert who.tolist()[0] == 0 and -1 in who and 2 not in who  # passer kept, one invented, one missed
    assert len(xy) == len(side) == len(who)


def test_locked_result_comparison():
    from unseen.final import compare

    assert compare({"a": [1.0, 2]}, {"a": [1.0005, 2]}) and not compare({"a": 1.0}, {"a": 1.1}) and not compare({"a": 1}, {"b": 1})
