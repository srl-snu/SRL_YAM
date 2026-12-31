"""Writes the geometry of the YAM arm + gripper (kinematics, joint limits, camera mount, link surfaces) from your i2rt_SRL checkout
to $SE_WORK/calibration/robot.npz. Run it once, with a python that has mujoco and the i2rt package:

  I2RT_DIR=/path/to/i2rt_SRL python export_robot.py
"""

import os
import sys

import numpy as np

if len(sys.argv) > 1 or not os.environ.get('I2RT_DIR') or not os.environ.get('SE_WORK'):
    sys.exit(__doc__ + '\nI2RT_DIR and SE_WORK must be set')
import mujoco

I2RT = os.environ['I2RT_DIR']
sys.path[:0] = [I2RT, I2RT + '/policy_serving']
from i2rt.robots.utils import ArmType, GripperType, combine_arm_and_gripper_xml
from yam_policy.viz.geometry import T_GRIPPER_CAMERA

M = mujoco.MjModel.from_xml_path(combine_arm_and_gripper_xml(ArmType.YAM, GripperType.LINEAR_4310))
J = M.jnt_bodyid[:6]  # the six arm joints
assert not M.jnt_pos[:6].any() and not M.jnt_axis[:6, :2].any(), 'joints must turn about z of their own frame'
V = []
F = []
B = []
o = 0
names = [M.body(M.geom_bodyid[g]).name for g in range(M.ngeom)]
for g in range(M.ngeom):
    m = M.geom_dataid[g]
    a, n = M.mesh_vertadr[m], M.mesh_vertnum[m]
    f0, fn = M.mesh_faceadr[m], M.mesh_facenum[m]
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, M.geom_quat[g])
    v = M.mesh_vert[a : a + n] @ R.reshape(3, 3).T + M.geom_pos[g]
    V.append(v)
    F.append(M.mesh_face[f0 : f0 + fn] + o)
    B += [g] * n
    o += n
bi = [int(M.geom_bodyid[g]) for g in (M.ngeom - 2, M.ngeom - 1)]  # the two fingers
f = os.environ['SE_WORK'].rstrip('/') + '/calibration/robot.npz'
os.makedirs(os.path.dirname(f), exist_ok=True)
np.savez(
    f,
    link_pos=M.body_pos[J],
    link_quat=M.body_quat[J],
    axis_sign=M.jnt_axis[:6, 2],
    limits=M.jnt_range[:6],
    camera_mount=np.array(T_GRIPPER_CAMERA),
    V=np.concatenate(V),
    F=np.concatenate(F),
    B=np.array(B),
    names=names,
    tp=M.body_pos[bi],
    tq=M.body_quat[bi],
    ta=M.jnt_axis[6:8],
)
print('wrote', f, names)
