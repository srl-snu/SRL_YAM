"""Paths and set-up values. What differs between labs comes from paths.env and from $SE_WORK/setup.json."""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__)) + '/'
WORK = os.environ.get('SE_WORK', '').rstrip('/') + '/'  # calibration, recordings, caches
FOUNDATIONPOSE = os.environ.get('FOUNDATIONPOSE_DIR', '')
MESHES = os.environ.get('FURNITURE_MESHES', '')  # folder that the "folder" entries of objects/*.json start from
ROBOT_PC = os.environ.get('ROBOT_PC', '')  # ssh name of the computer with the cameras and the robot server
ROBOT_PC_PY = os.environ.get('ROBOT_PC_PY', 'python3')  # python there, with pyrealsense2 and portal
ROBOT_PORT = os.environ.get('ROBOT_PORT', '11331')  # i2rt_SRL robot server

# Picture regions of our top camera (1280x720). Change them when your top camera sees the table differently.
TOP_VIEW = (80, 230)  # left upper corner of the tracked region (2*CW x 2*CH pixels): the whole table
CW, CH = 560, 236
START_AREA = (250, 300, 1000, 560)  # x0, y0, x1, y1: where the parts lie at the start, free of the arms
WINDOW_VIEW = (80, 200, 1120, 502)  # x, y, w, h shown in the window
CHECK_BOXES = [(0, 150, 300, 300), (980, 150, 300, 300), (330, 0, 620, 200)]  # x, y, w, h: things that never move

SSH = ['ssh', '-o', 'BatchMode=yes']


def check(robot=False):
    """stop with a clear message when paths.env was not loaded"""
    need = ['SE_WORK', 'FOUNDATIONPOSE_DIR', 'FURNITURE_MESHES'] + (['ROBOT_PC'] if robot else [])
    miss = [n for n in need if not os.environ.get(n)]
    if miss:
        sys.exit(f'not set: {", ".join(miss)}. Fill in paths.env and run: source paths.env')


def setup():
    f = WORK + 'setup.json'
    if not os.path.exists(f):
        sys.exit(f'{f} is missing: copy setup.example.json there and fill it in (see README)')
    return json.load(open(f))


def handeye_file():
    return os.path.join(WORK, setup()['handeye'])


def robot_command(file, *args):
    """command that runs robot_pc/FILE on the robot computer through ssh; nothing is written there"""
    code = open(HERE + 'robot_pc/' + file, 'rb').read()
    run = f"import sys;exec(compile(sys.stdin.buffer.read({len(code)}),'{file}','exec'))"
    return dict(
        args=[
            *SSH,
            '-o',
            'ServerAliveInterval=5',
            '-c',
            'aes128-gcm@openssh.com',
            ROBOT_PC,
            f'{ROBOT_PC_PY} -u -c "{run}" ' + ' '.join(map(str, args)),
        ],
        code=code,
    )
