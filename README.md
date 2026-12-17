# retarget

Retarget animations between humanoid skeletons in GLB files, without Blender. Pure Python with numpy and scipy.

I wrote it for my own Godot game, where animations come from several sources (Mixamo-style packs, the Universal Animation Library, motion-capture recordings) and each one uses a different skeleton, rest pose and bone naming.

```bash
uv run retarget SOURCE.glb CHARACTER.glb --list                  # detected bones and animations
uv run retarget SOURCE.glb CHARACTER.glb -o OUT.glb -a Zombie_Scratch=attack -a Death01=death
uv run retarget capture.glb CHARACTER.glb -o OUT.glb --face first --root-motion xz -a anim0=claw@0.83:2.2
```

Options:

- `-a Name[=new][@t0:t1]` picks a source animation, optionally renames it and trims it to a time range. Without `-a`, every animation is transferred.
- `--keep` keeps the character's other animations (by default the output has only the transferred ones).
- `--face first` takes the source's facing from the first frame, for recordings rotated in the scene.
- `--root-motion keep|xz|none` keeps full hip motion, vertical only, or none.
- `--map-source`, `--map-target` take a JSON `{role: bone}` map when names can't be recognised.
- `--twist role=degrees` adds extra twist to a bone.

Bone names are recognised in Blender style (`upper_arm.L`), Unreal/UAL style (`upperarm_l`) and Mixamo style (`LeftArm`).

## How it works

Each bone's world rotation is `Gt(t) = F · Gs(t) · Gs0⁻¹ · Fᵀ · A · Gt0` (derivation in `core.py`). Rest poses are aligned with a full rotation, using bone direction and twist about the same body axis for the whole limb, so A-pose and T-pose rigs mix without fake twist at the joints. Hips are moved in proportion to leg length, and chains with a different number of bones (spine, neck) are mapped by length.

Twist bones on the target (`upper_arm_twist.L`, `forearm_twist2.R`, `upperarm_twist_01_l` and similar) get the segment's twist spread linearly along its length, using a swing–twist decomposition relative to the rest pose that stays continuous across frames, with no jump at 180°.

After each animation it prints a report: foot sliding and ground contact, feet against the floor, elbow and knee twist compared with the source, and limb twist relative to the mesh's bind pose. More than 60° on a segment without a twist bone usually means the sleeve will wring.

## Tests

```bash
uv run pytest -q
```

Retargeting a character onto itself must reproduce the same motion, and twist bones must split the twist at 1/3 and 2/3 while the main bones stay unchanged. The tests use model files from my game project, which are not in this repository, so they are skipped when the files are missing.
