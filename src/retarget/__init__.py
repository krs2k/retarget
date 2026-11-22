"""retarget — przenoszenie animacji między szkieletami humanoidów w plikach GLB."""

from __future__ import annotations

import argparse
import json
import sys

from . import profiles
from .core import Options, build_mapping, retarget
from .gltfio import Gltf, fk
from .report import report


def _spec(s: str):
    """'Źródło' | 'Źródło=nowa' | 'Źródło=nowa@0.5:1.8' (zakres czasu źródła w s)."""
    rng = None
    if "@" in s:
        s, r = s.rsplit("@", 1)
        a, b = r.split(":")
        rng = (float(a or 0), float(b) if b else None)
    src, _, new = s.partition("=")
    return src, new or src, rng


def main(argv=None):
    ap = argparse.ArgumentParser(prog="retarget", description=__doc__)
    ap.add_argument("source", help="GLB z animacjami źródła")
    ap.add_argument("target", help="GLB postaci docelowej")
    ap.add_argument("-o", "--out", help="wyjściowy GLB (postać + nowe animacje)")
    ap.add_argument("-a", "--anim", action="append", default=[],
                    help="animacja źródła: Nazwa | Nazwa=nowa | Nazwa=nowa@t0:t1 (powtarzalne; brak = wszystkie)")
    ap.add_argument("--fps", type=float, default=30)
    ap.add_argument("--face", choices=["rest", "first"], default="rest",
                    help="skąd przód źródła: poza spoczynkowa albo pierwsza klatka (nagrania obrócone w scenie)")
    ap.add_argument("--root-motion", choices=["keep", "xz", "none"], default="keep",
                    help="ruch bioder: pełny, tylko pion, żaden")
    ap.add_argument("--map-source", help="JSON {rola: kość} — ręczne role źródła")
    ap.add_argument("--map-target", help="JSON {rola: kość} — ręczne role celu")
    ap.add_argument("--twist", action="append", default=[], help="rola=stopnie, dodatkowy skręt kości (np. hand.L=20)")
    ap.add_argument("--twist-frac", action="append", default=[],
                    help="kość_skrętu=ułamek skrętu odcinka (np. upper_arm_twist=0.333), gdy udział kości "
                         "wynika z wag siatki, a nie z jej położenia")
    ap.add_argument("--bone", action="append", default=[],
                    help="kość_celu=kość_źródła — dodatkowa kość spoza ról (palce: fingers.L=middle_02_l)")
    ap.add_argument("--shoulder-share", type=float, default=0.5,
                    help="bark pomocniczy (obok ramienia, nie nad nim): część wychylenia ramienia")
    ap.add_argument("--hinge", action="store_true",
                    help="łokieć jako zawias: skręt z łokcia przechodzi na ramię i przedramię (kości skrętu)")
    ap.add_argument("--keep", action="store_true", help="nie usuwaj starych animacji celu o innych nazwach")
    ap.add_argument("--list", action="store_true", help="tylko wypisz animacje i rozpoznane role")
    ap.add_argument("-q", "--quiet", action="store_true", help="bez raportu jakości")
    a = ap.parse_args(argv)

    src_f, tgt_f = Gltf(a.source), Gltf(a.target)
    src, tgt = src_f.skeleton(), tgt_f.skeleton()
    ms = json.load(open(a.map_source)) if a.map_source else None
    mt = json.load(open(a.map_target)) if a.map_target else None
    tf = {k: float(v) for k, v in (t.split("=") for t in a.twist_frac)}
    m = build_mapping(src, tgt, ms, mt, tf, [tuple(b.split("=")) for b in a.bone])
    if a.list:
        print("animacje źródła:", ", ".join(src_f.animation_names()))
        for b in m.bones:
            sb = src.names[b.src_a] + (f" ~{b.w:.2f}~ {src.names[b.src_b]}" if b.w else "")
            print(f"  {b.role:14s} {tgt.names[b.tgt]:16s} <- {sb}")
        for j, (role, u) in sorted(m.twist_t.items()):
            print(f"  skręt          {tgt.names[j]:16s} {role}, {u:.2f} skrętu odcinka")
        for j, s in sorted(m.helper_t.items()):
            print(f"  bark pomocniczy {tgt.names[j]:15s} {a.shoulder_share:.2f} wychylenia upper_arm.{s}")
        print(f"nogi: cel {m.legs_t:.3f}, źródło {m.legs_s:.3f}")
        return 0
    if not a.out:
        ap.error("podaj -o")
    twist = {k: float(v) for k, v in (t.split("=") for t in a.twist)}
    opt = Options(face=a.face, root_motion=a.root_motion, twist=twist, shoulder_share=a.shoulder_share, hinge=a.hinge)
    specs = [_spec(s) for s in a.anim] or [(n, n, None) for n in src_f.animation_names()]
    out = []
    for name, new, rng in specs:
        t0, t1 = rng or (0.0, None)
        ts, T, Q, S = src_f.sample(src, name, a.fps, t0, t1)
        Gs = fk(src, T, Q, S)
        Tt, Qt, St = retarget(src, Gs, tgt, m, opt)
        out.append((new, ts - ts[0], tgt, Tt, Qt, St))
        print(f"{new:20s} <- {name:24s} {ts[-1] - ts[0]:.2f} s, {len(ts)} klatek")
        if not a.quiet:
            for line in report(src, Gs, tgt, fk(tgt, Tt, Qt, St), m, hinge=a.hinge):
                print("    " + line)
    if not a.keep:
        names = {o[0] for o in out}
        tgt_f.g.animations = [x for x in tgt_f.g.animations if x.name in names]
    tgt_f.write_animations(out, a.out)
    print("zapisano", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
