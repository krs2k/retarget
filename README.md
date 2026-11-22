# retarget

Przenoszenie animacji między szkieletami humanoidów w plikach GLB, bez Blendera (Python + numpy).

    uv run retarget ŹRÓDŁO.glb POSTAĆ.glb --list                 # rozpoznane kości i animacje
    uv run retarget ŹRÓDŁO.glb POSTAĆ.glb -o WYNIK.glb -a Zombie_Scratch=attack -a Death01=death
    uv run retarget nagranie.glb POSTAĆ.glb -o WYNIK.glb --face first --root-motion xz -a anim0=claw@0.83:2.2

- `-a Nazwa[=nowa][@t0:t1]` — animacja źródła, nowa nazwa, zakres czasu źródła; bez `-a` wszystkie.
- `--keep` — zostaw inne animacje postaci (domyślnie wynik ma tylko przeniesione).
- `--face first` — przód źródła z pierwszej klatki (nagrania obrócone w scenie, np. Uthana).
- `--root-motion keep|xz|none` — ruch bioder pełny / tylko pion / żaden.
- `--map-source`, `--map-target` — JSON `{rola: kość}`, gdy nazwy nie dają się rozpoznać.
- `--twist rola=stopnie` — dodatkowy skręt kości.

Rozpoznaje nazwy w stylu Blendera (`upper_arm.L`), Unreala/UAL/Uthany (`upperarm_l`) i Mixamo (`LeftArm`).

## Jak to działa

Obrót każdej kości w świecie: `Gt(t) = F · Gs(t) · Gs0⁻¹ · Fᵀ · A · Gt0` (opis w `core.py`). Spoczynek
wyrównany pełnym obrotem — kierunkiem kości i skrętem względem tej samej osi postaci dla całej kończyny,
więc poza A i poza T nie przeszkadzają, a w stawach nie powstaje sztuczny skręt. Biodra przesuwane
w skali długości nóg. Łańcuchy o różnej liczbie kości (kręgosłup, szyja) mapowane po długości.

Kości skrętu celu (nazwa z „twist” pod ramieniem, przedramieniem, udem, goleniem, np.
`upper_arm_twist.L`, `forearm_twist2.R`, `upperarm_twist_01_l`) dostają skręt odcinka rozłożony liniowo
wzdłuż długości: ramię i udo od zera przy barku/biodrze do pełnego skrętu kości, przedramię i goleń od
kości do skrętu dłoni/stopy. Skręt liczony rozkładem swing–twist względem pozy spoczynkowej, ciągły
między klatkami (bez przeskoku przy 180°).

Po każdej animacji raport: ślizg stóp i kontakt, stopy względem podłogi, skręt w łokciach i kolanach
porównany ze źródłem (różnica > 20° = spoczynki różnią się skrętem), skręt odcinków kończyn względem
pozy wiązania siatki — ponad 60° na odcinku bez kości skrętu oznacza ryzyko wyżymania rękawa.
Uwaga: ten sam ruch daje inny skręt przy innej pozie spoczynkowej (ręce w dół vs poza T) — liczy się
skręt względem pozy, w której siatka celu była przypięta.

## Testy

    uv run pytest -q

Animacja przeniesiona z postaci na nią samą musi dać ten sam ruch (Dola, UAL, Uthana); kości skrętu
na utopcu z dorobionymi kośćmi (rozpoznanie, rozkład 1/3 i 2/3, ciągłość, główne kości bez zmian).
