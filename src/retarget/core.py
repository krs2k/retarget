"""Przenoszenie animacji między szkieletami humanoidów.

Dla każdej kości docelowej liczymy obrót w świecie:

    Gt(t) = F · Gs(t) · Gs0⁻¹ · Fᵀ · A · Gt0

Gs(t) to obrót kości źródła w klatce, Gs0 i Gt0 to obroty w spoczynku. F obraca układ postaci źródła
(lewo, góra, przód) na układ postaci docelowej. A wyrównuje spoczynek: obraca kość docelową tak, żeby
wskazywała tam, gdzie kość źródła (kierunek do następnego stawu), z tym samym skrętem względem osi
postaci. Skręt jest więc określony, a nie przypadkowy jak przy samym dopasowaniu kierunku.

Łańcuchy o różnej liczbie kości (kręgosłup, szyja) mapujemy po ułamku długości łańcucha; obrót kości
pośredniej to interpolacja (slerp) obrotów źródła.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.spatial.transform import Rotation as R

from . import profiles
from .gltfio import Skeleton, fk, rest_world

UP = np.array([0.0, 1.0, 0.0])  # glTF: +Y w górę


def _unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _rot(M):
    """Część obrotowa macierzy świata (z równomierną skalą) → [...,3,3]."""
    A = M[..., :3, :3]
    return A / np.linalg.norm(A, axis=-2, keepdims=True)


def char_frame(pos: np.ndarray, r: dict[str, int]) -> np.ndarray:
    """Układ postaci: kolumny lewo, góra, przód (w świecie glTF). pos: [J,3]."""
    left = (pos[r["upper_arm.L"]] + pos[r["thigh.L"]]) - (pos[r["upper_arm.R"]] + pos[r["thigh.R"]])
    left = left - UP * left.dot(UP)
    left = left / np.linalg.norm(left)
    fwd = np.cross(left, UP)
    return np.stack([left, UP, fwd], axis=1)


def _basis(d, a):
    """Baza ortonormalna z kierunku d i pomocniczej osi a: kolumny d, a⊥, d×a⊥."""
    d = d / np.linalg.norm(d)
    a = a - d * a.dot(d)
    a = a / np.linalg.norm(a)
    return np.stack([d, a, np.cross(d, a)], axis=1)


@dataclass
class Bone:
    """Kość docelowa i jej źródło: obrót = slerp(src_a, src_b, w)."""

    tgt: int
    src_a: int
    src_b: int
    w: float
    # kierunek kości w spoczynku (świat) do wyrównania
    tip_t: np.ndarray | None = None  # punkt końca kości w spoczynku (tgt), None = oś Y kości
    tip_s: np.ndarray | None = None
    head_s: np.ndarray | None = None
    role: str = ""


@dataclass
class Mapping:
    bones: list[Bone]
    hips_t: int
    hips_s: int
    legs_t: float
    legs_s: float
    roles_t: dict[str, int] = field(default_factory=dict)
    roles_s: dict[str, int] = field(default_factory=dict)
    twist_t: dict[int, tuple[str, float]] = field(default_factory=dict)  # kości skrętu celu
    helper_t: dict[int, str] = field(default_factory=dict)  # barki pomocnicze celu (obok ramienia) → strona


def _leg_len(pos, r):
    return np.mean([np.linalg.norm(pos[r[f"shin.{s}"]] - pos[r[f"thigh.{s}"]])
                    + np.linalg.norm(pos[r[f"foot.{s}"]] - pos[r[f"shin.{s}"]]) for s in "LR"])


def _arc(pos, idx):
    """Długości łuku stawów łańcucha (początek = 0)."""
    p = pos[idx]
    d = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    return d


def _point_on(pos, idx, end, u):
    """Punkt na łamanej stawów idx + end w ułamku u długości."""
    pts = np.vstack([pos[idx], end[None]])
    d = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    s = u * d[-1]
    k = min(np.searchsorted(d, s, side="right") - 1, len(d) - 2)
    f = (s - d[k]) / max(d[k + 1] - d[k], 1e-9)
    return pts[k] * (1 - f) + pts[k + 1] * f


def build_mapping(src: Skeleton, tgt: Skeleton, map_s=None, map_t=None, twist_frac=None, extra=None) -> Mapping:
    """twist_frac: {kość skrętu (pełna nazwa albo bez strony): ułamek skrętu} — gdy o udziale kości
    decydują wagi siatki, a nie jej położenie. extra: [(kość celu, kość źródła)] — kości spoza ról
    (palce, rekwizyty) przenoszone tym samym wzorem."""
    rs, rt = profiles.roles(src, map_s), profiles.roles(tgt, map_t)
    cs, ct = profiles.chains(src, rs), profiles.chains(tgt, rt)
    Ps, Pt = rest_world(src)[:, :3, 3], rest_world(tgt)[:, :3, 3]
    bones: list[Bone] = []

    def single(role, tip_role=None):
        if role not in rt or role not in rs:
            return
        b = Bone(rt[role], rs[role], rs[role], 0.0, role=role)
        if tip_role and tip_role in rt and tip_role in rs:
            b.tip_t, b.tip_s = Pt[rt[tip_role]], Ps[rs[tip_role]]
        bones.append(b)

    # biodra: kierunek do pierwszego kręgu
    hb = Bone(rt["hips"], rs["hips"], rs["hips"], 0.0, role="hips")
    first_t = ct["spine"][0] if ct["spine"] else rt["neck"]
    first_s = cs["spine"][0] if cs["spine"] else rs["neck"]
    hb.tip_t, hb.tip_s = Pt[first_t], Ps[first_s]
    bones.append(hb)

    # łańcuchy: kręgosłup kończy się na szyi, szyja na głowie
    for name, end_role in (("spine", "neck"), ("neck", "head")):
        tch, sch = ct[name], cs[name]
        if not tch:
            continue
        if not sch:
            raise KeyError(f"źródło nie ma łańcucha {name}")
        end_t, end_s = Pt[rt[end_role]], Ps[rs[end_role]]
        at = _arc(np.vstack([Pt[tch], end_t[None]]), np.arange(len(tch) + 1))
        as_ = _arc(np.vstack([Ps[sch], end_s[None]]), np.arange(len(sch) + 1))
        ut, us = at / at[-1], as_ / as_[-1]
        for k, j in enumerate(tch):
            u0, u1 = ut[k], ut[k + 1]
            # obrót źródła w miejscu stawu na łańcuchu; ostatnia kość łańcucha = ostatnia kość źródła
            um = 1.0 if k == len(tch) - 1 else u0
            i = min(np.searchsorted(us[:-1], um, side="right") - 1, len(sch) - 1)
            if k == len(tch) - 1:
                a_, b_, w = sch[-1], sch[-1], 0.0
            elif i + 1 < len(sch):
                w = (um - us[i]) / max(us[i + 1] - us[i], 1e-9)
                a_, b_, w = sch[i], sch[i + 1], float(np.clip(w, 0, 1))
            else:
                a_, b_, w = sch[i], sch[i], 0.0
            b = Bone(j, a_, b_, w, role=f"{name}[{k}]")
            b.tip_t = Pt[tch[k + 1]] if k + 1 < len(tch) else end_t
            b.head_s = _point_on(Ps, sch, end_s, u0)
            b.tip_s = _point_on(Ps, sch, end_s, u1)
            bones.append(b)
    single("head")
    helper = {}
    for s in "LR":
        sh, ua = rt.get(f"shoulder.{s}"), rt[f"upper_arm.{s}"]
        if sh is not None and not profiles.is_ancestor(tgt, sh, ua):
            helper[sh] = s  # bark obok ramienia (kość pomocnicza skóry), nie obojczyk w łańcuchu
        else:
            single(f"shoulder.{s}", f"upper_arm.{s}")
        single(f"upper_arm.{s}", f"forearm.{s}")
        single(f"forearm.{s}", f"hand.{s}")
        single(f"hand.{s}", f"hand_tip.{s}")
        single(f"thigh.{s}", f"shin.{s}")
        single(f"shin.{s}", f"foot.{s}")
        single(f"foot.{s}", f"toe.{s}")
        single(f"toe.{s}")
    used = {b.tgt for b in bones} | set(helper)
    for tn, sn in extra or []:
        for sk_, n in ((tgt, tn), (src, sn)):
            if n not in sk_.index:
                raise KeyError(f"kość {n!r} nie istnieje; są: {', '.join(sk_.names)}")
        if tgt.index[tn] in used:
            raise KeyError(f"kość {tn!r} ma już źródło z ról")
        b = Bone(tgt.index[tn], src.index[sn], src.index[sn], 0.0, role=f"+{tn}")
        # kierunek: do pierwszego dziecka, gdy obie kości je mają; inaczej oś Y kości
        ct_, cs_ = _child(tgt, b.tgt), _child(src, b.src_a)
        if ct_ is not None and cs_ is not None:
            b.tip_t, b.tip_s = Pt[ct_], Ps[cs_]
        bones.append(b)
    bones.sort(key=lambda b: b.tgt)
    tw = profiles.twist_bones(tgt, rt)
    for name, u in (twist_frac or {}).items():
        hit = [i for i in tw if tgt.names[i] == name or profiles.split(tgt.names[i])[0] == name.lower()]
        if not hit:
            raise KeyError(f"{name!r} nie jest kością skrętu; są: {', '.join(tgt.names[i] for i in tw)}")
        for i in hit:
            tw[i] = (tw[i][0], float(u))
    return Mapping(bones, rt["hips"], rs["hips"], _leg_len(Pt, rt), _leg_len(Ps, rs), rt, rs, tw, helper)


def _child(sk, i):
    ch = [k for k in range(len(sk)) if sk.parents[k] == i]
    return ch[0] if ch else None


@dataclass
class Options:
    face: str = "rest"  # rest: przód źródła z pozy spoczynkowej; first: z pierwszej klatki animacji
    root_motion: str = "keep"  # keep | xz (bez ruchu w poziomie) | none (biodra w miejscu, tylko obroty)
    twist: dict[str, float] = field(default_factory=dict)  # rola → dodatkowy skręt w stopniach
    shoulder_share: float = 0.5  # bark pomocniczy: jaka część wychylenia ramienia
    hinge: bool = False  # łokieć jako zawias: skręt z łokcia idzie na ramię i przedramię


def retarget(src: Skeleton, Gs: np.ndarray, tgt: Skeleton, m: Mapping, opt: Options | None = None):
    """Gs: [F,Js,4,4] macierze świata źródła. Zwraca lokalne (T[F,J,3], Q[F,J,4], S[F,J,3]) celu."""
    opt = opt or Options()
    Fn = Gs.shape[0]
    Gs0, Gt0 = rest_world(src), rest_world(tgt)
    Ps0, Pt0 = Gs0[:, :3, 3], Gt0[:, :3, 3]
    Cs = char_frame(Gs[0, :, :3, 3] if opt.face == "first" else Ps0, m.roles_s)
    Ct = char_frame(Pt0, m.roles_t)
    Fm = Ct @ Cs.T

    Rs = _rot(Gs)  # [F,Js,3,3]
    Rs0, Rt0 = _rot(Gs0), _rot(Gt0)
    want = {}  # kość docelowa → obroty świata [F,3,3]
    for b in m.bones:
        # obrót źródła (z interpolacją dla łańcuchów)
        if b.src_a == b.src_b or b.w == 0.0:
            rs, rs0 = Rs[:, b.src_a], Rs0[b.src_a]
        else:
            ra = R.from_matrix(Rs[:, b.src_a])
            rb = R.from_matrix(Rs[:, b.src_b])
            rs = _slerp(ra, rb, b.w).as_matrix()
            rs0 = _slerp(R.from_matrix(Rs0[b.src_a][None]), R.from_matrix(Rs0[b.src_b][None]), b.w).as_matrix()[0]
        # kierunki kości w spoczynku
        dt = (b.tip_t - Pt0[b.tgt]) if b.tip_t is not None else Rt0[b.tgt][:, 1]
        head_s = b.head_s if b.head_s is not None else Ps0[b.src_a]
        ds = (b.tip_s - head_s) if b.tip_s is not None else rs0[:, 1]
        dt, ds = _unit(dt), _unit(Fm @ ds)
        a = _ref_axis(b.role, dt, Ct)
        A = _basis(ds, a) @ _basis(dt, a).T
        if b.role in opt.twist:
            A = R.from_rotvec(ds * np.radians(opt.twist[b.role])).as_matrix() @ A
        want[b.tgt] = Fm @ rs @ rs0.T @ Fm.T @ A @ Rt0[b.tgt]

    if opt.hinge:
        for side in "LR":
            _hinge_elbow(Rt0, Pt0, Ct, want, m.roles_t, side)

    # biodra w świecie
    k = m.legs_t / m.legs_s
    Ph = Gs[:, m.hips_s, :3, 3]
    disp = (Ph - Ps0[m.hips_s]) @ Fm.T * k
    if opt.root_motion == "xz":
        disp = disp - np.outer(np.ones(Fn), Ct[:, 0]) * (disp @ Ct[:, 0])[:, None]
        disp = disp - np.outer(np.ones(Fn), Ct[:, 2]) * (disp @ Ct[:, 2])[:, None]
    elif opt.root_motion == "none":
        disp = np.zeros_like(disp)
    hips_pos = Pt0[m.hips_t] + disp

    # lokalne TRS w kolejności hierarchii
    J = len(tgt)
    T = np.tile(tgt.rest_t, (Fn, 1, 1))
    Q = np.tile(tgt.rest_r, (Fn, 1, 1))
    S = np.tile(tgt.rest_s, (Fn, 1, 1))
    G = np.empty((Fn, J, 4, 4))
    from .gltfio import compose
    for j in range(J):
        p = tgt.parents[j]
        PG = G[:, p] if p >= 0 else np.broadcast_to(tgt.base[j], (Fn, 4, 4))
        if j in m.twist_t:
            want[j] = _twist_bone(tgt, Rt0, G, want, m, j)
        if j in m.helper_t:
            want[j] = _helper_shoulder(tgt, Rt0, Pt0, _rot(PG), want, m, j, opt.shoulder_share)
        if j in want:
            PR = _rot(PG)
            local = np.einsum("fji,fjk->fik", PR, want[j])  # PRᵀ · W
            Q[:, j] = _continuous(R.from_matrix(local).as_quat())
        if j == m.hips_t:
            inv = np.linalg.inv(PG)
            T[:, j] = (inv[:, :3, :3] @ hips_pos[:, :, None])[:, :, 0] + inv[:, :3, 3]
        G[:, j] = PG @ compose(T[:, j], Q[:, j], S[:, j])
    return T, Q, S


def _swing_twist_angle(D: np.ndarray, axis: np.ndarray) -> np.ndarray:
    """Kąt skrętu obrotów D [F,3,3] wokół osi axis [F,3] (radiany), ciągły między klatkami.

    Sprowadzony do ±180° i rozwinięty w czasie (np.unwrap), więc skręt bliski 180° nie przeskakuje."""
    q = R.from_matrix(D).as_quat()
    q[q[:, 3] < 0] *= -1
    ang = 2 * np.arctan2(np.sum(q[:, :3] * axis, axis=1), q[:, 3])
    return np.unwrap(ang)


def _swing(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Najkrótszy obrót [F,3,3] przenoszący kierunki a [F,3] na b [F,3]."""
    a, b = _unit(a), _unit(b)
    c = np.cross(a, b)
    s = np.linalg.norm(c, axis=1)
    ang = np.arctan2(s, np.sum(a * b, axis=1))
    k = np.where(s[:, None] > 1e-9, c / np.maximum(s, 1e-12)[:, None], 0.0)
    return R.from_rotvec(k * ang[:, None]).as_matrix()


def segment_twist(sk: Skeleton, G: np.ndarray, r: dict[str, int], role: str,
                  W: dict[int, np.ndarray] | None = None, parent: int | None = None):
    """Skręt odcinka kończyny w klatkach (radiany, ciągły) i dane do kości skrętu.

    Górny odcinek (ramię, udo): skręt kości względem rodzica (od pozy spoczynkowej). Dolny
    (przedramię, goleń): skręt kości dystalnej (dłoń, stopa) wokół osi odcinka. W — obroty świata
    już ustalone (nadpisują G). Zwraca (tau, axis[F,3], P[F,3,3]) — P to układ odcinka bez skrętu."""
    W = W or {}
    rot = lambda k: W[k] if k in W else _rot(G[:, k])
    R0 = _rot(rest_world(sk))
    P0w = rest_world(sk)[:, :3, 3]
    seg, side = role.split(".")
    end, kind = profiles.SEGMENTS[seg]
    i, e = r[role], r[f"{end}.{side}"]
    Wi = rot(i)
    axis_l = R0[i].T @ _unit(P0w[e] - P0w[i])
    axis = Wi @ axis_l
    if kind == "upper":
        p = sk.parents[i] if parent is None else parent
        P0 = rot(p) @ (R0[p].T @ R0[i]) if p >= 0 else np.broadcast_to(R0[i], Wi.shape)
        P = _swing(P0 @ axis_l, axis) @ P0
        tau = _swing_twist_angle(Wi @ np.swapaxes(P, 1, 2), axis)
    else:
        as_i = rot(e) @ (R0[e].T @ R0[i])  # dłoń przeliczona na układ przedramienia
        P = Wi
        tau = _swing_twist_angle(_swing(as_i @ axis_l, axis) @ as_i @ np.swapaxes(Wi, 1, 2), axis)
    return tau, axis, P


def _twist_bone(tgt, Rt0, G, want, m, j):
    """Obrót w świecie kości skrętu: skręt odcinka rozłożony liniowo wzdłuż jego długości.

    Górny odcinek: przy barku bez skrętu względem rodzica, przy łokciu pełny skręt kości.
    Dolny: przy łokciu jak kość, przy nadgarstku ze skrętem dłoni."""
    role, u = m.twist_t[j]
    tau, axis, P = segment_twist(tgt, G, m.roles_t, role, want)
    i = m.roles_t[role]
    return R.from_rotvec(axis * (u * tau)[:, None]).as_matrix() @ P @ (Rt0[i].T @ Rt0[j])


HINGE_BEND = (np.radians(5), np.radians(25))  # zgięcie łokcia: od kiedy i od kiedy w pełni działa zawias


def _hinge_elbow(Rt0, Pt0, Ct, want, r, side):
    """Łokieć jako zawias. Nagrania (UAL) trzymają bywa ponad 100° skrętu w samym łokciu; siatka wyżyma
    się tam jak ścierka. Kierunki ramienia i przedramienia oraz obrót dłoni zostają, zmienia się tylko
    skręt obu kości wokół własnych osi: oś zgięcia każdej (w spoczynku: kierunek kości × przód postaci,
    czyli łokieć zgina się do przodu) staje prostopadle do ramienia i przedramienia. Skręt trafia tam,
    gdzie rozkładają go kości skrętu: między klatkę a ramię i między przedramię a dłoń. Przy prawie
    prostej ręce oś zgięcia jest nieokreślona — poprawka wygasa (HINGE_BEND)."""
    ua, fa, ha = r[f"upper_arm.{side}"], r[f"forearm.{side}"], r[f"hand.{side}"]
    fwd, up = Ct[:, 2], Ct[:, 1]
    du, df = _unit(Pt0[fa] - Pt0[ua]), _unit(Pt0[ha] - Pt0[fa])
    ref = up if abs(du.dot(fwd)) > 0.9 else fwd
    k0 = np.cross(du, ref)
    u = want[ua] @ (Rt0[ua].T @ du)
    f = want[fa] @ (Rt0[fa].T @ df)
    c = np.cross(u, f)
    sn = np.linalg.norm(c, axis=1)
    bend = np.arctan2(sn, np.sum(u * f, axis=1))
    w = np.clip((bend - HINGE_BEND[0]) / (HINGE_BEND[1] - HINGE_BEND[0]), 0.0, 1.0)
    w = w * w * (3 - 2 * w)
    h = c / np.maximum(sn, 1e-9)[:, None]
    for j, d0, d in ((ua, du, u), (fa, df, f)):
        kj = want[j] @ (Rt0[j].T @ _unit(k0 - d0 * k0.dot(d0)))
        hp = _unit(h - d * np.sum(h * d, axis=1)[:, None] + 1e-12)
        ang = np.arctan2(np.sum(np.cross(kj, hp) * d, axis=1), np.sum(kj * hp, axis=1))
        want[j] = R.from_rotvec(d * (w * ang)[:, None]).as_matrix() @ want[j]


def _helper_shoulder(tgt, Rt0, Pt0, PR, want, m, j, share):
    """Bark pomocniczy (rodzeństwo ramienia): niesiony przez rodzica i wychylony o część wychylenia
    ramienia z pozy spoczynkowej — sam kierunek, bez skrętu wokół osi ramienia."""
    s = m.helper_t[j]
    ua, fa = m.roles_t[f"upper_arm.{s}"], m.roles_t[f"forearm.{s}"]
    p = tgt.parents[j]
    carried = PR @ Rt0[p].T if p >= 0 else np.broadcast_to(np.eye(3), PR.shape)
    d0 = _unit(Pt0[fa] - Pt0[ua])
    rest_dir = carried @ d0
    arm_dir = want[ua] @ (Rt0[ua].T @ d0)
    sw = R.from_matrix(_swing(rest_dir, arm_dir)).as_rotvec() * share
    return R.from_rotvec(sw).as_matrix() @ carried @ Rt0[j]


def _ref_axis(role: str, d: np.ndarray, C: np.ndarray) -> np.ndarray:
    """Oś postaci wyznaczająca skręt kości. Ta sama dla całej kończyny, inaczej w stawie pojawia się
    sztuczny skręt (ramię według przodu, przedramię według góry). Stopy i palce leżą wzdłuż przodu —
    one biorą górę."""
    left, up, fwd = C[:, 0], C[:, 1], C[:, 2]
    a = up if role.startswith(("foot", "toe")) else fwd
    if abs(d.dot(a)) > 0.9:  # kość prawie wzdłuż osi (np. ręka wyciągnięta przed siebie w spoczynku)
        a = up if a is fwd else fwd
    return a


def _slerp(ra: R, rb: R, w: float) -> R:
    return ra * R.from_rotvec((ra.inv() * rb).as_rotvec() * w)


def _continuous(q):
    q = q.copy()
    for i in range(1, len(q)):
        if np.dot(q[i], q[i - 1]) < 0:
            q[i] = -q[i]
    return q


def world(sk: Skeleton, T, Q, S):
    return fk(sk, T, Q, S)
