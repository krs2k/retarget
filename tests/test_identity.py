"""Przeniesienie animacji z postaci na nią samą musi dać ten sam ruch (obroty kości i pozycja bioder)."""

import os

import numpy as np
import pytest
from scipy.spatial.transform import Rotation as R

from retarget.core import build_mapping, retarget, _rot
from retarget.gltfio import Gltf, fk

DOLA = os.path.expanduser("~/Projects/dola/assets/models/utopiec_concept.glb")
UAL1 = "/mnt/cache/dola-src/anim/ual1/Universal Animation Library[Standard]/Unreal-Godot/UAL1_Standard.glb"
UTH = "/mnt/cache/dola-src/anim/uthana/claw.glb"


@pytest.mark.parametrize("path,anim", [(DOLA, "attack"), (DOLA, "walk"), (UAL1, "Sword_Attack"), (UTH, 0)])
def test_identity(path, anim):
    if not os.path.exists(path):
        pytest.skip(path)
    f = Gltf(path)
    sk = f.skeleton()
    _, T, Q, S = f.sample(sk, anim, 30)
    Gs = fk(sk, T, Q, S)
    m = build_mapping(sk, sk)
    T2, Q2, S2 = retarget(sk, Gs, sk, m)
    G2 = fk(sk, T2, Q2, S2)
    for b in m.bones:
        a = R.from_matrix(_rot(Gs[:, b.tgt]))
        c = R.from_matrix(_rot(G2[:, b.tgt]))
        err = np.degrees((a.inv() * c).magnitude()).max()
        assert err < 0.01, f"{sk.names[b.tgt]}: {err:.4f}°"
    dp = np.linalg.norm(Gs[:, m.hips_s, :3, 3] - G2[:, m.hips_t, :3, 3], axis=1).max()
    assert dp < 1e-4 * m.legs_t
