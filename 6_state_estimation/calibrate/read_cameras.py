"""read_cameras.py TOP LEFT RIGHT: reads the lens data of the three RealSense cameras (serial numbers of the top, left wrist and
right wrist camera) and writes them into $SE_WORK/setup.json. A missing setup.json is made from setup.example.json first; an
existing one is kept as setup.json.bak. The cameras must not be in use by another program.
"""

import json
import os
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

if len(sys.argv) != 4 or sys.argv[1].startswith('-'):
    sys.exit(__doc__)
config.check(robot=True)
c = config.robot_command('cameras.py', *sys.argv[1:])
p = subprocess.Popen(c['args'], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
p.stdin.write(c['code'])
p.stdin.flush()
h = p.stdout.read(8192)  # the header comes first, then pictures: not needed here
p.stdin.close()  # ends the program on the robot computer
p.stdout.close()
p.wait(20)
if len(h) < 8192:
    sys.exit('no answer from the cameras (see the message above)')
f = config.WORK + 'setup.json'
if os.path.exists(f):
    shutil.copy(f, f + '.bak')
d = json.load(open(f if os.path.exists(f) else config.HERE + 'setup.example.json'))
d['cameras'] = json.loads(h)
json.dump(d, open(f, 'w'), indent=1)
print('wrote the cameras into', f)
