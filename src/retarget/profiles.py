"""Rozpoznawanie ról kości humanoida po nazwach (Blender/Rigify-lite, Unreal/UAL/Uthana, Mixamo)."""

from __future__ import annotations

import re

from .gltfio import Skeleton

# rola → nazwy bazowe po normalizacji (małe litery, bez przedrostków i strony)
SINGLE = {
    "hips": ["hips", "pelvis"],
    "neck": ["neck", "neck_01", "neck01"],
    "head": ["head"],
}
SIDED = {
    "shoulder": ["shoulder", "clavicle"],
    "upper_arm": ["upper_arm", "upperarm", "arm"],
    "forearm": ["forearm", "lowerarm"],
    "hand": ["hand"],
    "hand_tip": ["middle_01", "handmiddle1", "f_middle.01", "middle1", "middle.01"],
    "thigh": ["thigh", "upleg", "upperleg"],
    "shin": ["shin", "calf", "leg", "lowerleg"],
    "foot": ["foot"],
    "toe": ["toe", "ball", "toebase", "toes"],
}
_PREFIX = re.compile(r"^(mixamorig\d*[:_]|def[-_]|armature[|:])")
_SIDE_SUFFIX = re.compile(r"[._\- ]([lr])$")
_SIDE_PREFIX = re.compile(r"^(left|right)")


def split(name: str) -> tuple[str, str | None]:
    """Nazwa → (baza, strona 'L'/'R'/None)."""
    n = _PREFIX.sub("", name.lower())
    m = _SIDE_SUFFIX.search(n)
    if m:
        return n[: m.start()], m.group(1).upper()
    m = _SIDE_PREFIX.match(n)
    if m:
        return n[m.end():].lstrip("_.- "), "L" if m.group(1) == "left" else "R"
    return n, None


def roles(sk: Skeleton, overrides: dict[str, str] | None = None) -> dict[str, int]:
    """Rola ('hips', 'upper_arm.L', ...) → indeks kości. Kręgosłup i szyja jako łańcuchy w chains()."""
    found: dict[str, int] = {}
    parsed = [split(n) for n in sk.names]
    for role, bases in SINGLE.items():
        for b in bases:
            hit = [i for i, (base, side) in enumerate(parsed) if base == b and side is None]
            if hit:
                found[role] = hit[0]
                break
    for role, bases in SIDED.items():
        for side in "LR":
            for b in bases:
                hit = [i for i, (base, s) in enumerate(parsed) if base == b and s == side]
                if hit:
                    found[f"{role}.{side}"] = hit[0]
                    break
    for role, name in (overrides or {}).items():
        if name not in sk.index:
            raise KeyError(f"kość {name!r} (rola {role}) nie istnieje; są: {', '.join(sk.names)}")
        found[role] = sk.index[name]
    # „arm”/„leg” są dwuznaczne (Mixamo LeftArm = ramię, LeftLeg = goleń) — pilnuj hierarchii
    for side in "LR":
        _check_child(sk, found, f"forearm.{side}", f"upper_arm.{side}")
        _check_child(sk, found, f"shin.{side}", f"thigh.{side}")
    missing = [r for r in REQUIRED if r not in found]
    if missing:
        raise KeyError(f"brak ról {missing} w szkielecie ({', '.join(sk.names[:40])}...) — podaj --map")
    return found


def _check_child(sk, found, child, parent):
    if child in found and parent in found and not is_ancestor(sk, found[parent], found[child]):
        raise KeyError(f"{sk.names[found[child]]} ({child}) nie leży pod {sk.names[found[parent]]} ({parent})")


REQUIRED = ["hips", "neck", "head"] + [f"{r}.{s}" for r in ("upper_arm", "forearm", "hand", "thigh", "shin", "foot")
                                       for s in "LR"]


def is_ancestor(sk: Skeleton, a: int, b: int) -> bool:
    while b >= 0:
        if b == a:
            return True
        b = sk.parents[b]
    return False


def path_between(sk: Skeleton, top: int, bottom: int) -> list[int]:
    """Kości od top (wyłącznie) do bottom (wyłącznie), od góry hierarchii."""
    out = []
    b = sk.parents[bottom]
    while b >= 0 and b != top:
        out.append(b)
        b = sk.parents[b]
    if b != top:
        raise KeyError(f"{sk.names[bottom]} nie leży pod {sk.names[top]}")
    return out[::-1]


def chains(sk: Skeleton, r: dict[str, int]) -> dict[str, list[int]]:
    """Łańcuchy: kręgosłup (między biodrami a szyją) i szyja (od szyi do głowy, bez głowy)."""
    return {
        "spine": path_between(sk, r["hips"], r["neck"]),
        "neck": [r["neck"]] + path_between(sk, r["neck"], r["head"]),
    }
