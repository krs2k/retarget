"""Odczyt szkieletu i animacji z GLB oraz zapis animacji do GLB (pygltflib + numpy)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pygltflib
from scipy.spatial.transform import Rotation as R

_COMP = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
_NORM = {5120: 127.0, 5121: 255.0, 5122: 32767.0, 5123: 65535.0}


def read_accessor(g: pygltflib.GLTF2, idx: int) -> np.ndarray:
    acc = g.accessors[idx]
    n = _NCOMP[acc.type]
    dtype = np.dtype(_COMP[acc.componentType])
    out = np.zeros((acc.count, n), dtype=np.float64)
    if acc.bufferView is not None:
        bv = g.bufferViews[acc.bufferView]
        blob = g.binary_blob()
        start = (bv.byteOffset or 0) + (acc.byteOffset or 0)
        stride = bv.byteStride or dtype.itemsize * n
        raw = np.frombuffer(blob, dtype=np.uint8, count=stride * (acc.count - 1) + dtype.itemsize * n, offset=start)
        rows = np.lib.stride_tricks.as_strided(raw, shape=(acc.count, dtype.itemsize * n), strides=(stride, 1))
        out = np.frombuffer(rows.copy().tobytes(), dtype=dtype).reshape(acc.count, n).astype(np.float64)
        if acc.normalized and acc.componentType in _NORM:
            out = np.maximum(out / _NORM[acc.componentType], -1.0)
    if acc.sparse is not None:
        raise NotImplementedError("sparse accessor")
    return out


@dataclass
class Skeleton:
    """Szkielet ze skóry glTF. Kości w kolejności topologicznej (rodzic przed dzieckiem)."""

    names: list[str]
    nodes: list[int]  # indeks węzła glTF kości
    parents: np.ndarray  # indeks rodzica w kościach albo -1
    rest_t: np.ndarray  # [J,3] lokalne przesunięcie w spoczynku
    rest_r: np.ndarray  # [J,4] lokalny obrót xyzw
    rest_s: np.ndarray  # [J,3]
    base: np.ndarray  # [J,4,4] macierz świata nad kością-korzeniem (węzły spoza szkieletu), dla dzieci = I
    index: dict[str, int] = field(default_factory=dict)

    def __post_init__(self):
        self.index = {n: i for i, n in enumerate(self.names)}

    def __len__(self):
        return len(self.names)


def _trs(node) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if node.matrix is not None and any(v != m for v, m in zip(node.matrix, np.eye(4).T.flatten())):
        M = np.array(node.matrix, dtype=np.float64).reshape(4, 4).T
        s = np.linalg.norm(M[:3, :3], axis=0)
        return M[:3, 3].copy(), R.from_matrix(M[:3, :3] / s).as_quat(), s
    t = np.array(node.translation or [0, 0, 0], dtype=np.float64)
    r = np.array(node.rotation or [0, 0, 0, 1], dtype=np.float64)
    s = np.array(node.scale or [1, 1, 1], dtype=np.float64)
    return t, r / np.linalg.norm(r), s


def compose(t, r, s) -> np.ndarray:
    """TRS → macierze 4x4; działa na tablicach [...,3]/[...,4]."""
    t, r, s = np.asarray(t), np.asarray(r), np.asarray(s)
    shape = t.shape[:-1]
    M = np.zeros(shape + (4, 4))
    M[..., :3, :3] = R.from_quat(r.reshape(-1, 4)).as_matrix().reshape(shape + (3, 3)) * s[..., None, :]
    M[..., :3, 3] = t
    M[..., 3, 3] = 1.0
    return M


class Gltf:
    def __init__(self, path: str):
        self.path = path
        self.g = pygltflib.GLTF2().load(path)
        self.parent_node: dict[int, int] = {}
        for i, n in enumerate(self.g.nodes):
            for c in n.children or []:
                self.parent_node[c] = i

    def node_world(self, ni: int) -> np.ndarray:
        M = np.eye(4)
        while ni is not None:
            M = compose(*_trs(self.g.nodes[ni])) @ M
            ni = self.parent_node.get(ni)
        return M

    def skeleton(self, skin: int = 0) -> Skeleton:
        g = self.g
        joints = list(g.skins[skin].joints)
        jset = set(joints)
        # kolejność topologiczna: przejście w głąb od kości, których rodzic nie jest kością
        order: list[int] = []
        roots = [j for j in joints if self.parent_node.get(j) not in jset]

        def visit(n):
            order.append(n)
            for c in g.nodes[n].children or []:
                if c in jset:
                    visit(c)

        for r_ in roots:
            visit(r_)
        pos = {n: i for i, n in enumerate(order)}
        J = len(order)
        parents = np.full(J, -1)
        rest_t, rest_r, rest_s = np.zeros((J, 3)), np.zeros((J, 4)), np.ones((J, 3))
        base = np.tile(np.eye(4), (J, 1, 1))
        for i, n in enumerate(order):
            p = self.parent_node.get(n)
            if p in jset:
                parents[i] = pos[p]
            elif p is not None:
                base[i] = self.node_world(p)
            rest_t[i], rest_r[i], rest_s[i] = _trs(g.nodes[n])
        return Skeleton([g.nodes[n].name or f"node{n}" for n in order], order, parents, rest_t, rest_r, rest_s, base)

    def animation_names(self) -> list[str]:
        return [a.name or f"anim{i}" for i, a in enumerate(self.g.animations)]

    def sample(self, sk: Skeleton, anim: str | int, fps: float, t0: float = 0.0, t1: float | None = None):
        """Lokalne TRS kości w klatkach co 1/fps. Zwraca (czasy, t[F,J,3], r[F,J,4], s[F,J,3])."""
        names = self.animation_names()
        a = self.g.animations[names.index(anim) if isinstance(anim, str) else anim]
        chans = []
        end = 0.0
        node2j = {n: i for i, n in enumerate(sk.nodes)}
        for ch in a.channels:
            if ch.target.node not in node2j or ch.target.path not in ("translation", "rotation", "scale"):
                continue
            smp = a.samplers[ch.sampler]
            times = read_accessor(self.g, smp.input)[:, 0]
            vals = read_accessor(self.g, smp.output)
            end = max(end, times[-1])
            chans.append((node2j[ch.target.node], ch.target.path, smp.interpolation or "LINEAR", times, vals))
        t1 = end if t1 is None else t1
        n = max(1, int(round((t1 - t0) * fps)))
        ts = t0 + np.arange(n + 1) / fps
        ts[-1] = min(ts[-1], t1)
        F = len(ts)
        T = np.tile(sk.rest_t, (F, 1, 1))
        Q = np.tile(sk.rest_r, (F, 1, 1))
        S = np.tile(sk.rest_s, (F, 1, 1))
        for j, path, interp, times, vals in chans:
            v = _interp(times, vals, ts, interp, path == "rotation")
            {"translation": T, "rotation": Q, "scale": S}[path][:, j] = v
        return ts, T, Q, S

    # --- zapis ---

    def write_animations(self, anims: list[tuple[str, np.ndarray, Skeleton, np.ndarray, np.ndarray, np.ndarray]],
                         out_path: str, replace: bool = True):
        """anims: (nazwa, czasy[F], szkielet, t[F,J,3], r[F,J,4], s[F,J,3]). Kanały T, R, S dla każdej kości."""
        g = self.g
        blob = bytearray(g.binary_blob() or b"")
        if not g.buffers:
            g.buffers.append(pygltflib.Buffer(byteLength=0))

        def add(arr: np.ndarray, typ: str, minmax: bool = False) -> int:
            nonlocal blob
            arr = np.ascontiguousarray(arr, dtype=np.float32)
            while len(blob) % 4:
                blob.append(0)
            off = len(blob)
            blob += arr.tobytes()
            g.bufferViews.append(pygltflib.BufferView(buffer=0, byteOffset=off, byteLength=arr.nbytes))
            acc = pygltflib.Accessor(bufferView=len(g.bufferViews) - 1, componentType=5126,
                                     count=arr.shape[0], type=typ)
            if minmax:
                acc.min = arr.min(axis=0).tolist() if arr.ndim > 1 else [float(arr.min())]
                acc.max = arr.max(axis=0).tolist() if arr.ndim > 1 else [float(arr.max())]
            g.accessors.append(acc)
            return len(g.accessors) - 1

        for name, ts, sk, T, Q, S in anims:
            if replace:
                g.animations = [a for a in g.animations if a.name != name]
            anim = pygltflib.Animation(name=name, channels=[], samplers=[])
            tin = add(ts.reshape(-1), "SCALAR", minmax=True)
            for j, node in enumerate(sk.nodes):
                for path, data, typ in (("translation", T[:, j], "VEC3"), ("rotation", Q[:, j], "VEC4"),
                                        ("scale", S[:, j], "VEC3")):
                    anim.samplers.append(pygltflib.AnimationSampler(input=tin, output=add(data, typ),
                                                                    interpolation="LINEAR"))
                    anim.channels.append(pygltflib.AnimationChannel(
                        sampler=len(anim.samplers) - 1, target=pygltflib.AnimationChannelTarget(node=node, path=path)))
            g.animations.append(anim)
        while len(blob) % 4:
            blob.append(0)
        g.set_binary_blob(bytes(blob))
        g.buffers[0].byteLength = len(blob)
        g.save(out_path)


def _interp(times, vals, ts, interp, is_rot):
    """Próbkowanie kanału glTF w chwilach ts."""
    if interp == "CUBICSPLINE":
        k = len(times)
        vals = vals.reshape(k, 3, -1)
        a, v, b = vals[:, 0], vals[:, 1], vals[:, 2]
    else:
        v = vals
    if len(times) == 1:
        out = np.repeat(v[:1], len(ts), axis=0)
        return out / np.linalg.norm(out, axis=1, keepdims=True) if is_rot else out
    i = np.clip(np.searchsorted(times, ts, side="right") - 1, 0, len(times) - 2)
    t0, t1 = times[i], times[i + 1]
    dt = np.maximum(t1 - t0, 1e-9)
    u = np.clip((ts - t0) / dt, 0.0, 1.0)[:, None]
    if interp == "STEP":
        out = np.where(ts[:, None] >= t1[:, None], v[i + 1], v[i])
    elif interp == "CUBICSPLINE":
        u2, u3 = u * u, u * u * u
        out = ((2 * u3 - 3 * u2 + 1) * v[i] + (u3 - 2 * u2 + u) * dt[:, None] * b[i]
               + (-2 * u3 + 3 * u2) * v[i + 1] + (u3 - u2) * dt[:, None] * a[i + 1])
    elif is_rot:
        q0, q1 = v[i], v[i + 1].copy()
        q1[np.sum(q0 * q1, axis=1) < 0] *= -1
        dot = np.clip(np.sum(q0 * q1, axis=1, keepdims=True), -1, 1)
        th = np.arccos(dot)
        sn = np.sin(th)
        small = sn[:, 0] < 1e-6
        w0 = np.where(small[:, None], 1 - u, np.sin((1 - u) * th) / np.where(small[:, None], 1, sn))
        w1 = np.where(small[:, None], u, np.sin(u * th) / np.where(small[:, None], 1, sn))
        out = w0 * q0 + w1 * q1
    else:
        out = v[i] * (1 - u) + v[i + 1] * u
    if is_rot:
        out = out / np.linalg.norm(out, axis=1, keepdims=True)
    return out


def fk(sk: Skeleton, T: np.ndarray, Q: np.ndarray, S: np.ndarray) -> np.ndarray:
    """Macierze świata kości [F,J,4,4] z lokalnych TRS [F,J,...]."""
    L = compose(T, Q, S)
    G = np.empty_like(L)
    for j in range(len(sk)):
        p = sk.parents[j]
        G[:, j] = (G[:, p] if p >= 0 else sk.base[j]) @ L[:, j]
    return G


def rest_world(sk: Skeleton) -> np.ndarray:
    return fk(sk, sk.rest_t[None], sk.rest_r[None], sk.rest_s[None])[0]


__all__ = ["Gltf", "Skeleton", "fk", "rest_world", "compose", "read_accessor"]
