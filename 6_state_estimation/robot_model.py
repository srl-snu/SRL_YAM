"""Arm geometry read from the i2rt YAM model by calibrate/export_robot.py. Nothing of that model is stored in this repo."""

import os
import sys

import numpy as np
from scipy.spatial.transform import Rotation as Ro

from config import WORK

if not os.path.exists(WORK + 'calibration/robot.npz'):
    sys.exit(f'{WORK}calibration/robot.npz is missing: run calibrate/export_robot.py first (see README)')
Z = np.load(WORK + 'calibration/robot.npz')
P = Z['link_pos']  # joint frame i in link i-1
R0 = Ro.from_quat(Z['link_quat'][:, [1, 2, 3, 0]]).as_matrix()
AX = Z['axis_sign']  # joints turn about +z or -z of their frame
LIMITS = Z['limits']  # (6,2) rad
CAD = Z['camera_mount']  # gripper_T_camera from the drawing
