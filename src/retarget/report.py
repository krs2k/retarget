"""Liczby jakości przeniesionej animacji, porównane ze źródłem."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation as R

from . import profiles
from .core import Mapping, _rot, segment_twist
from .gltfio import Skeleton, rest_world


def _feet(G, r, legs):
    """Na stopę: (ślizg w kontakcie [m na metr nogi], najniższy punkt pod ziemią [m na metr nogi])."""
    out = {}
    for s in "LR":
        p = G[:, r[f"foot.{s}"], :3, 3]
        y = p[:, 1]
        ground = y.min()
        # kontakt: stopa nisko (do 3% nogi nad najniższym położeniem) i wolna
        v = np.r_[0.0, np.linalg.norm(np.diff(p[:, [0, 2]], axis=0), axis=1)]
        contact = y < ground + 0.03 * legs
        slide = v[contact].sum() / legs if contact.any() else 0.0
        out[s] = (slide, contact.mean())
    return out


def _joint_twist(G, G0, p, c, tip):
    """Skręt kości c względem rodzica p w stawie, licząc od pozy spoczynkowej (stopnie, na klatkę)."""
    rel0 = _rot(G0[p]).T @ _rot(G0[c])
    rel = np.einsum("fji,fjk->fik", _rot(G[:, p]), _rot(G[:, c]))
    d = R.from_matrix(np.einsum("ji,fjk->fik", rel0, rel))  # zmiana w stawie, w układzie kości c
    d0 = G0[tip, :3, 3] - G0[c, :3, 3]
    axis = _rot(G0[c]).T @ (d0 / np.linalg.norm(d0))
    q = d.as_quat()
    q[q[:, 3] < 0] *= -1  # krótsza droga: wynik w [-180°, 180°]
    return 2 * np.degrees(np.arctan2(q[:, :3] @ axis, q[:, 3]))


def report(src: Skeleton, Gs, tgt: Skeleton, Gt, m: Mapping, hinge: bool = False) -> list[str]:
    lines = []
    fs = _feet(Gs, m.roles_s, m.legs_s)
    ft = _feet(Gt, m.roles_t, m.legs_t)
    for s in "LR":
        lines.append(f"stopa {s}: ślizg {ft[s][0]:.3f} (źródło {fs[s][0]:.3f}) m/m nogi, kontakt {ft[s][1]:.0%}")
    ground_s = Gs[:, [m.roles_s["foot.L"], m.roles_s["foot.R"]], 1, 3].min(axis=1)
    ground_t = Gt[:, [m.roles_t["foot.L"], m.roles_t["foot.R"]], 1, 3].min(axis=1)
    rs, rt = rest_world(src), rest_world(tgt)
    hs = (ground_s - rs[[m.roles_s["foot.L"], m.roles_s["foot.R"]], 1, 3].min()) / m.legs_s
    ht = (ground_t - rt[[m.roles_t["foot.L"], m.roles_t["foot.R"]], 1, 3].min()) / m.legs_t
    lines.append(f"stopy względem podłogi: najniżej {ht.min():+.3f}, różnica do źródła {np.abs(ht - hs).max():.3f} m/m nogi")
    # skręt w stawie: łokieć (przedramię wobec ramienia) i kolano; nadgarstek, gdy dłoń ma czubek
    for s in "LR":
        for p, c, tip in (("upper_arm", "forearm", "hand"), ("thigh", "shin", "foot")):
            r_t = [m.roles_t[f"{x}.{s}"] for x in (p, c, tip)]
            r_s = [m.roles_s[f"{x}.{s}"] for x in (p, c, tip)]
            tt = _joint_twist(Gt, rt, *r_t)
            ts = _joint_twist(Gs, rs, *r_s)
            diff = np.abs(tt - ts).max()
            flag = "  <-- spoczynek różni się skrętem, rozważ --twist" if diff > 20 else ""
            if c == "forearm":
                if hinge:
                    flag = "  (zawias: skręt oddany ramieniu i przedramieniu)"
                elif np.abs(tt).max() > TWIST_WARN:
                    flag = f"  <-- ponad {TWIST_WARN}° w samym łokciu, rękaw może się wyżymać (--hinge)"
            lines.append(f"skręt w stawie {c}.{s}: do {np.abs(tt).max():5.1f}° (źródło {np.abs(ts).max():5.1f}°, "
                         f"różnica {diff:4.1f}°){flag}")
    # skręt odcinków względem pozy wiązania siatki: bez kości skrętu duży skręt wyżyma rękaw i nogawkę
    has_tw = {role for role, _ in m.twist_t.values()}
    for seg in profiles.SEGMENTS:
        for s in "LR":
            role = f"{seg}.{s}"
            pt, ps = _common_parent(tgt, m.roles_t, src, m.roles_s, seg, s)
            tt = np.degrees(np.abs(segment_twist(tgt, Gt, m.roles_t, role, parent=pt)[0])).max()
            ts = np.degrees(np.abs(segment_twist(src, Gs, m.roles_s, role, parent=ps)[0])).max()
            if role in has_tw:
                note = "  (rozłożony na kości skrętu)"
            elif tt > TWIST_WARN:
                note = f"  <-- ponad {TWIST_WARN}° na jednym stawie, siatka może się wyżymać (dodaj kości skrętu)"
            else:
                note = ""
            lines.append(f"skręt odcinka {role}: do {tt:5.1f}° (źródło {ts:5.1f}°){note}")
    return lines


TWIST_WARN = 60


def _common_parent(tgt, rt, src, rs, seg, side):
    """Kość odniesienia skrętu górnego odcinka, wspólna dla obu szkieletów: bark, gdy oba go mają,
    inaczej klatka (ostatni krąg); dla uda biodra. Dolne odcinki — None (nieużywane)."""
    if seg == "upper_arm":
        k = f"shoulder.{side}"
        if k in rt and k in rs and profiles.is_ancestor(tgt, rt[k], rt[f"upper_arm.{side}"]):
            return rt[k], rs[k]
        return profiles.chains(tgt, rt)["spine"][-1], profiles.chains(src, rs)["spine"][-1]
    if seg == "thigh":
        return rt["hips"], rs["hips"]
    return None, None
