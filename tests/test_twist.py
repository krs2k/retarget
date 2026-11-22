"""Kości skrętu: rozpoznane po nazwie, skręt odcinka rozłożony liniowo, bez przeskoków między klatkami."""

import os

import numpy as np
import pygltflib
import pytest
from scipy.spatial.transform import Rotation as R

from retarget.core import _rot, _swing_twist_angle, build_mapping, retarget
from retarget.gltfio import Gltf, fk, rest_world

DOLA = os.path.expanduser("~/Projects/dola/assets/models/utopiec_concept.glb")
UAL2 = "/mnt/cache/dola-src/anim/ual2/Universal Animation Library 2[Standard]/Unreal-Godot/UAL2_Standard.glb"
SEGS = [("upper_arm", "forearm"), ("forearm", "hand"), ("thigh", "shin"), ("shin", "foot")]


def with_twists(src_path, out_path):
    """Kopia postaci z kośćmi skrętu (_twist w 1/3, _twist2 w 2/3) jako dziećmi kości odcinka."""
    g = pygltflib.GLTF2().load(src_path)
    idx = {n.name: i for i, n in enumerate(g.nodes)}
    for seg, end in SEGS:
        for side in "LR":
            a, b = idx[f"{seg}.{side}"], idx[f"{end}.{side}"]
            L = np.linalg.norm(g.nodes[b].translation)
            for k, suf in ((1, "_twist"), (2, "_twist2")):
                g.nodes.append(pygltflib.Node(name=f"{seg}{suf}.{side}", translation=[0, L * k / 3, 0]))
                g.nodes[a].children.append(len(g.nodes) - 1)
                g.skins[0].joints.append(len(g.nodes) - 1)
    g.save(out_path)


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    if not (os.path.exists(DOLA) and os.path.exists(UAL2)):
        pytest.skip("brak plików")
    p = str(tmp_path_factory.mktemp("tw") / "utopiec_tw.glb")
    with_twists(DOLA, p)
    sf, tf, plain = Gltf(UAL2), Gltf(p), Gltf(DOLA)
    src, tgt, tgt0 = sf.skeleton(), tf.skeleton(), plain.skeleton()
    _, T, Q, S = sf.sample(src, "TreeChopping_Loop", 30)
    Gs = fk(src, T, Q, S)
    m = build_mapping(src, tgt)
    Gt = fk(tgt, *retarget(src, Gs, tgt, m))
    m0 = build_mapping(src, tgt0)
    Gt0 = fk(tgt0, *retarget(src, Gs, tgt0, m0))
    return tgt, m, Gt, tgt0, Gt0


def test_found(setup):
    tgt, m, *_ = setup
    found = sorted(tgt.names[j] for j in m.twist_t)
    assert len(found) == 16, found
    for j, (role, u) in m.twist_t.items():
        assert abs(u - (2 / 3 if tgt.names[j].split(".")[0].endswith("2") else 1 / 3)) < 1e-6


def test_main_bones_unchanged(setup):
    tgt, m, Gt, tgt0, Gt0 = setup
    for name in tgt0.names:
        a, b = _rot(Gt[:, tgt.index[name]]), _rot(Gt0[:, tgt0.index[name]])
        err = np.degrees((R.from_matrix(a).inv() * R.from_matrix(b)).magnitude()).max()
        assert err < 1e-4, name


def test_distribution(setup):
    tgt, m, Gt, *_ = setup
    rw = rest_world(tgt)
    for side in "LR":
        for seg, end in SEGS:
            i, e = tgt.index[f"{seg}.{side}"], tgt.index[f"{end}.{side}"]
            j1, j2 = tgt.index[f"{seg}_twist.{side}"], tgt.index[f"{seg}_twist2.{side}"]
            axis = _rot(Gt[:, i]) @ (_rot(rw[i]).T @ (rw[e, :3, 3] - rw[i, :3, 3]))
            axis /= np.linalg.norm(axis, axis=1, keepdims=True)

            def tw(j):  # skręt kości skrętu względem kości odcinka (oba w spoczynku są równoległe)
                D = _rot(Gt[:, j]) @ np.swapaxes(_rot(Gt[:, i]), 1, 2)
                return _swing_twist_angle(D, axis)

            t1, t2 = tw(j1), tw(j2)
            # liniowo: górny odcinek 1/3·τ−τ = −2/3·τ i −1/3·τ, dolny +1/3·τ i +2/3·τ → t2 − t1 = t1 − 0 lub t2 = 2·t1
            if seg in ("upper_arm", "thigh"):
                np.testing.assert_allclose(t1, 2 * t2, atol=1e-6)
            else:
                np.testing.assert_allclose(t2, 2 * t1, atol=1e-6)
            # bez przeskoków między klatkami
            assert np.degrees(np.abs(np.diff(t2))).max() < 30, f"{seg}.{side}"
            # kość skrętu leży wzdłuż odcinka: tylko skręt, bez wychylenia
            d = _rot(Gt[:, j1]) @ (_rot(rw[j1]).T @ (rw[e, :3, 3] - rw[i, :3, 3]))
            d /= np.linalg.norm(d, axis=1, keepdims=True)
            assert np.degrees(np.arccos(np.clip(np.sum(d * axis, axis=1), -1, 1))).max() < 0.01
