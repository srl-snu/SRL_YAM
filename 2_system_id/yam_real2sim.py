"""Real2Sim env for the bimanual YAM Ultra (linear_4310 grippers) in the YAM_SNU booth.

Absolute joint-position control. Replays the recorded joint COMMAND (`action`) of a
hitl/finetuning LeRobot episode into the sim arms and compares the sim joints with the
recorded FOLLOWER joints (`observation.state`), across envs that each draw different arm
PD gains. Survivors' gains are written out by `mdp.sim2ruin_named`.
Driven by systemid.py --robot yam --control joint --data_file <episode parquet>.
Registers gym id ``Real2Sim-v1-yam-joint``.
"""
import json
import math
import os

import gymnasium as gym
import torch

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.envs.mdp.actions.actions_cfg import JointPositionActionCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import TiledCameraCfg
from isaaclab.utils import configclass

# vendored copy of SimVLA (kyounginbaik/SimVLA) real2sim mdp: same code on every machine
import real2sim_mdp as mdp
from isaaclab.envs.mdp.actions.joint_actions import JointPositionAction
from isaaclab.utils import configclass as _cc

# Measured on all three tasks (cross-correlation of action vs observation.state): the real
# follower trails its command by ~3 frames (100 ms at 30 Hz). sim2ruin already compares the sim
# after step t with state[t+1]; the action terms add a per-env delay of 0..ACTION_DELAY_MAX extra
# control steps, drawn at every reset like the gains, and the survivors' delay is written to the
# sysid json ("action_delay"). YAM_ACTION_DELAY=<k> instead fixes the delay to k (replays).
ACTION_DELAY_MAX = int(os.environ.get("YAM_ACTION_DELAY_MAX", "4"))
ACTION_DELAY_FIXED = os.environ.get("YAM_ACTION_DELAY")
import isaaclab.simvla as _simvla


class DelayedJointPositionAction(JointPositionAction):
    """JointPositionAction whose target is the command from d_env control steps ago.
    All four YAM action terms share one per-env delay tensor (isaaclab.simvla.yam_delay)."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._max = ACTION_DELAY_MAX if ACTION_DELAY_FIXED is None else int(ACTION_DELAY_FIXED)
        self._owner = bool(cfg.delay_owner)
        if self._owner or getattr(_simvla, "yam_delay", None) is None or _simvla.yam_delay.numel() != self.num_envs:
            init = torch.full((self.num_envs,), self._max, dtype=torch.long, device=self.device)
            _simvla.yam_delay = init if ACTION_DELAY_FIXED is not None else torch.randint(0, self._max + 1, (self.num_envs,), device=self.device)
        self._hist = None
        self._fresh = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        self._ar = torch.arange(self.num_envs, device=self.device)

    def process_actions(self, actions):
        super().process_actions(actions)
        cur = self._processed_actions.clone()
        if self._hist is None:
            self._hist = cur.unsqueeze(1).repeat(1, self._max + 1, 1)
        self._hist = torch.roll(self._hist, shifts=1, dims=1)
        self._hist[:, 0] = cur
        if self._fresh.any():  # after a reset the history belongs to the previous episode
            self._hist[self._fresh] = cur[self._fresh].unsqueeze(1).repeat(1, self._max + 1, 1)
            self._fresh[:] = False
        self._processed_actions[:] = self._hist[self._ar, _simvla.yam_delay.clamp(max=self._max)]

    def reset(self, env_ids=None):
        super().reset(env_ids)
        ids = self._ar if env_ids is None or isinstance(env_ids, slice) else torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        self._fresh[ids] = True
        if self._owner and ACTION_DELAY_FIXED is None:  # one draw per env, shared by all terms
            _simvla.yam_delay[ids] = torch.randint(0, self._max + 1, (len(ids),), device=self.device)


@_cc
class DelayedJointPositionActionCfg(JointPositionActionCfg):
    class_type: type = DelayedJointPositionAction
    delay_owner: bool = False

ROOT = os.environ.get("YAM_SNU_ROOT", os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets", "isaaclab_assets")))   # default: <repo>/assets/isaaclab_assets
# YAM_ROBOT_USD / YAM_STATION_USD switch the scene (e.g. the YAM_SNU_current booth: arms 0.51 m apart)
ROBOT_USD = os.environ.get("YAM_ROBOT_USD", f"{ROOT}/data/Robots/YAM/yam_ultra_bimanual/yam_ultra_bimanual.usd")
STATION_USD = os.environ.get("YAM_STATION_USD", f"{ROOT}/YAM_SNU_station.usd")
# YAM_TOPCAM_JSON: {"pos": [x,y,z], "quat_wxyz_ros": [w,x,y,z]} for the agentview camera in that scene
_TOPCAM = json.load(open(os.environ["YAM_TOPCAM_JSON"])) if os.environ.get("YAM_TOPCAM_JSON") else \
    {"pos": [0.68, -0.1815, 1.7213], "quat_wxyz_ros": [-0.25882, 0.96593, 0.0, 0.0]}

ARM_JOINTS = [f"left_joint{i}" for i in range(1, 7)] + [f"right_joint{i}" for i in range(1, 7)]
# observation.state columns of ARM_JOINTS: left pos 0-5, right pos 21-26
STATE_COLS = list(range(0, 6)) + list(range(21, 27))
# locked-chain inertia about each joint axis at zero configuration (yam_ultra_bimanual/joint_inertia.json)
JOINT_INERTIA = {
    "left_joint1": 0.078516, "left_joint2": 0.09888, "left_joint3": 0.236867, "left_joint4": 0.023204,
    "left_joint5": 0.005681, "left_joint6": 0.00048,
    "right_joint1": 0.078516, "right_joint2": 0.09888, "right_joint3": 0.236867, "right_joint4": 0.023204,
    "right_joint5": 0.005681, "right_joint6": 0.00048,
}
GRIP_STROKE = 0.0475  # m per jaw; dataset gripper value g in [0,1] -> joint7 = joint8 = g * stroke

# D405 at 640x480, vertical FOV 58 deg (ABC sim); replace with calibrated intrinsics when available
_fy = 240.0 / math.tan(math.radians(29.0))
D405_K = [_fy, 0.0, 320.0, 0.0, _fy, 240.0, 0.0, 0.0, 1.0]
_ft = _TOPCAM.get("f_px", _fy)   # agentview focal fitted to the real frame when given
TOP_K = [_ft, 0.0, 320.0, 0.0, _ft, 240.0, 0.0, 0.0, 1.0]

YAM_BIMANUAL_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=ROBOT_USD,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True, max_depenetration_velocity=5.0),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False, solver_position_iteration_count=16, solver_velocity_iteration_count=1,
            fix_root_link=True,
        ),
    ),
    # exact names only: systemid.py writes exact names into this dict, and a ".*" key would double-match them
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, float(os.environ.get("YAM_ROBOT_DY", "0")), float(os.environ.get("YAM_ROBOT_DZ", "0"))), joint_pos={f"{s}_joint{i}": 0.0 for s in ("left", "right") for i in range(1, 9)}),
    actuators={
        # i2rt yam_ultra_v2.yml: kp [80,80,80,40,10,10], kd [5,5,5,3,1.5,1.5]; DM4340 27 Nm / DM4310 7 Nm peak
        "shoulder": ImplicitActuatorCfg(
            joint_names_expr=["(left|right)_joint[1-4]"], effort_limit_sim=27.0, velocity_limit_sim=10.0,
            stiffness={"(left|right)_joint[1-3]": 80.0, "(left|right)_joint4": 40.0},
            damping={"(left|right)_joint[1-3]": 5.0, "(left|right)_joint4": 3.0},
        ),
        "wrist": ImplicitActuatorCfg(
            joint_names_expr=["(left|right)_joint[5-6]"], effort_limit_sim=7.0, velocity_limit_sim=10.0,
            stiffness=10.0, damping=1.5,
        ),
        "gripper": ImplicitActuatorCfg(
            joint_names_expr=["(left|right)_joint[7-8]"], effort_limit_sim=50.0, velocity_limit_sim=0.5,
            stiffness=2000.0, damping=100.0,
        ),
    },
)


@configclass
class Real2SimSceneCfg(InteractiveSceneCfg):
    robot: ArticulationCfg = YAM_BIMANUAL_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    station = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/YAM_SNU", spawn=sim_utils.UsdFileCfg(usd_path=STATION_USD))
    light = AssetBaseCfg(prim_path="/World/light", spawn=sim_utils.DomeLightCfg(color=(1.0, 0.78, 0.88), intensity=60.0))
    # `camera` = top D405 (the dataset's agentview), ABC / i2rt station pose; only built under --record
    camera = TiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/top_cam", update_period=0.0, height=480, width=640, data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg.from_intrinsic_matrix(
            intrinsic_matrix=TOP_K, width=640, height=480, focal_length=1.88, clipping_range=(0.07, 10.0)),
        offset=TiledCameraCfg.OffsetCfg(pos=tuple(_TOPCAM["pos"]), rot=tuple(_TOPCAM["quat_wxyz_ros"]), convention="ros"),
    )
    # third-person view of the booth (front, slightly above)
    scene_cam = TiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/scene_cam", update_period=0.0, height=480, width=640, data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=18.0, clipping_range=(0.05, 100.0)),
        offset=TiledCameraCfg.OffsetCfg(pos=(0.68, -1.9, 1.75), rot=(0.69604, -0.12462, 0.12462, 0.69604), convention="world"),
    )


@configclass
class ActionsCfg:
    """16 dims: left arm(6) left jaws(2) right arm(6) right jaws(2); jaws get the 0..1 gripper value twice."""
    left_arm = DelayedJointPositionActionCfg(delay_owner=True,asset_name="robot", joint_names=ARM_JOINTS[:6], preserve_order=True,
                                      scale=1.0, use_default_offset=False)
    left_grip = DelayedJointPositionActionCfg(asset_name="robot", joint_names=["left_joint7", "left_joint8"], preserve_order=True,
                                       scale=GRIP_STROKE, use_default_offset=False)
    right_arm = DelayedJointPositionActionCfg(asset_name="robot", joint_names=ARM_JOINTS[6:], preserve_order=True,
                                       scale=1.0, use_default_offset=False)
    right_grip = DelayedJointPositionActionCfg(asset_name="robot", joint_names=["right_joint7", "right_joint8"], preserve_order=True,
                                        scale=GRIP_STROKE, use_default_offset=False)


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        joint_pos = ObsTerm(func=mdp.joint_pos_rel)
        joint_vel = ObsTerm(func=mdp.joint_vel_rel)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class EventCfg:
    reset_all = EventTerm(func=mdp.reset_scene_to_default, mode="reset")
    arm_gains = EventTerm(
        func=mdp.randomize_gains_by_damping_ratio,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=ARM_JOINTS),
            "joint_inertia": JOINT_INERTIA,
            "stiffness_range": (0.5, 3000.0),
            "zeta_range": (0.1, 4.0),
        },
    )


@configclass
class RewardsCfg:
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-1e-2)


@configclass
class TerminationsCfg:
    # qpos / termination_t / json_file are filled in by systemid.py
    sim2ruin = DoneTerm(
        func=mdp.sim2ruin_named,
        params={
            "qpos": torch.zeros(1),
            "joint_names": ARM_JOINTS,
            "qpos_cols": STATE_COLS,
            "qpos_thres": 2.5,
            "settle_steps": 30,  # 1 s at 30 Hz
        },
    )


@configclass
class Real2SimEnvCfg(ManagerBasedRLEnvCfg):
    scene: Real2SimSceneCfg = Real2SimSceneCfg(num_envs=1024, env_spacing=3.0)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()

    def __post_init__(self):
        # 120 Hz physics, 30 Hz control = the dataset's fps
        self.decimation = 4
        self.episode_length_s = 600.0
        self.viewer.eye = (0.68, -1.9, 1.75)
        self.viewer.lookat = (0.68, 0.4, 0.9)
        self.sim.dt = 1 / 120
        self.sim.render_interval = self.decimation


gym.register(
    id="Real2Sim-v1-yam-joint",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}:Real2SimEnvCfg"},
)
