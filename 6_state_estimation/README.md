# Step 6: state estimation

![live lamp tracking, 8x](../docs/media/state_estimation_lamp_live.gif)

Live 6-DoF object poses from the 3 booth cameras during teleop, as input for a state-based policy. Left: top camera only (computed afterwards on the same recording). Right: all 3 cameras, live. Shown 8x; no outline = tracker reports the part as lost.

> The tracker code is not in this repo yet, and no policy has been run on these poses.

## Method
1. **Calibrate**: ChArUco board for top camera + hand-eye for both wrist cameras, so their pose follows from the arm joints.
2. **Initialize**: [FoundationPose](https://github.com/NVlabs/FoundationPose) finds each part from its mesh in one top-camera picture. It is not used after that.
3. **Track**: keep several pose guesses per part and score each against outline + depth in all 3 cameras together. The robot is masked out using the arm joints.
4. **Constrain**: untouched parts may only move a little, held parts are expected to move with the gripper, and poses inside the table or (bulb and base) inside the fingers are penalized.

Output: position, rotation, status and confidence per part, saved with the arm joints.

## Result
FurnitureBench lamp (base, bulb, hood), one teleop assembly not used for tuning, RTX 5090: 30 Hz for 162 s, no skipped frames, 72 ms delay.

| | Top only | 3 cameras (live) |
|---|---|---|
| Reported lost, 106 s shown in the video: base / bulb / hood | 23% / 39% / 6% | 0% / 12% / 6% |
| Within 10 mm and 5°: base | 6/20 | 14/20 |
| Within 10 mm and 5°: bulb* | 6/20 | 14/20 |
| Within 10 mm and 5°: hood | 19/20 | 20/20 |

20 random frames against hand-checked poses. *In 8 of the 20 frames only the bulb's position could be checked, not its angle. Once the bulb is in the base, some reference poses assume the parts stand upright, because the cameras cannot show a small lean.

## Limits
- Base and bulb angles are often wrong while the bulb is being plugged in and in the finished lamp (there about 11° and 17°, assuming the lamp stands upright).
- A wrong pose can still be reported as fine: all 12 misses of the 3-camera run were.
- Needs a mesh per part, dark parts on a light table, and parts lying apart at the start.
- Only tested on the lamp so far.
