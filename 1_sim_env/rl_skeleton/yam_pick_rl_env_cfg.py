"""SKELETON (not trained, not run end-to-end): Isaac Lab manager-based RL env for the YAM booth chair-leg pick.

It reuses exactly the pieces the data generator uses, so an RL policy sees the same scene / robot / gains:
  - robot articulation + actuators: 3_data_generation/yam_real2sim.py (YAM_BIMANUAL_CFG)
  - booth pose / robot mount (YAM_MOUNT_Y=0.32): 3_data_generation/booth.py
  - identified PD gains: 3_data_generation/gains_booth.json (applied like gen_loop.py)
  - object: assets/objects/usd/fb_chair__leg1.usda (lying on its side)
Only APIs that exist in the Isaac Lab of the sandbox (isaaclab 0.39, Isaac Sim 4.5) are used; the reward terms are
illustrative. Run with PYTHONPATH=3_data_generation:2_system_id and YAM_BOOTH=1 (booth.py needs topcam/wb json).

Action (16-D, like yam_real2sim.ActionsCfg): [L j1-6, L jaw7, L jaw8, R j1-6, R jaw7, R jaw8], absolute joint targets;
jaws take the dataset gripper value g in [0,1] (0 = closed, 1 = open) and are scaled by GRIP_STROKE. A 14-D real-robot
action maps to it by repeating g for both jaws. Control 30 Hz (decimation 4 at 120 Hz physics), as in the real rig.
Observation: proprio only (joint pos/vel, object pose). Add TiledCamera terms (mdp.image) for vision.
"""
import json, os, re
import numpy as np
import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.envs import mdp
from isaaclab.envs.mdp.actions.actions_cfg import JointPositionActionCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass

import booth as B
import yam_real2sim as Y

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", ".."))
OBJ_USD = os.path.join(REPO, "assets", "objects", "usd", "fb_chair__leg1.usda")
GAINS = os.path.join(REPO, "3_data_generation", "gains_booth.json")
ARM = os.environ.get("YAM_RL_ARM", "left")

# ---- robot with identified gains (same procedure as gen_loop.py)
robot_cfg = Y.YAM_BIMANUAL_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
robot_cfg = robot_cfg.replace(spawn=robot_cfg.spawn.replace(usd_path=B.ROBOT_USD),
                              init_state=robot_cfg.init_state.replace(pos=tuple(B.ROBOT_POS), rot=B.Q_GEN))
_g = json.load(open(GAINS))
for prop in ("stiffness", "damping"):
    for jn, val in _g[prop].items():
        owner = [x for x in robot_cfg.actuators.values() if any(re.fullmatch(e, jn) for e in x.joint_names_expr)][0]
        cur = getattr(owner, prop); cur = {k: v for k, v in (cur.items() if isinstance(cur, dict) else []) if not any(ch in k for ch in "()[]|.*")}
        cur[jn] = float(val); setattr(owner, prop, cur)

# lying on its side (library_extra.json rest 1): quat xyzw (0.7071, 0, 0, 0.7071) -> wxyz; rest height 0.015 m
OBJ_Q = (0.70711, 0.70711, 0.0, 0.0)
_base = B.BASE[ARM]
OBJ_P = (float(_base[0]), 0.30, B.TABLE_Z + 0.015 + 0.002)


@configclass
class YamPickSceneCfg(InteractiveSceneCfg):
    robot = robot_cfg
    station = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/YAM_SNU", spawn=sim_utils.UsdFileCfg(usd_path=B.STATION_USD),
                           init_state=AssetBaseCfg.InitialStateCfg(pos=tuple(B.T_GEN), rot=B.Q_GEN))
    light = AssetBaseCfg(prim_path="/World/light", spawn=sim_utils.DomeLightCfg(color=(1.0, 1.0, 1.0), intensity=400.0))
    obj = RigidObjectCfg(prim_path="{ENV_REGEX_NS}/Object", spawn=sim_utils.UsdFileCfg(usd_path=OBJ_USD),
                         init_state=RigidObjectCfg.InitialStateCfg(pos=OBJ_P, rot=OBJ_Q))


@configclass
class ActionsCfg:
    left_arm = JointPositionActionCfg(asset_name="robot", joint_names=Y.ARM_JOINTS[:6], preserve_order=True, scale=1.0, use_default_offset=False)
    left_grip = JointPositionActionCfg(asset_name="robot", joint_names=["left_joint7", "left_joint8"], preserve_order=True, scale=Y.GRIP_STROKE, use_default_offset=False)
    right_arm = JointPositionActionCfg(asset_name="robot", joint_names=Y.ARM_JOINTS[6:], preserve_order=True, scale=1.0, use_default_offset=False)
    right_grip = JointPositionActionCfg(asset_name="robot", joint_names=["right_joint7", "right_joint8"], preserve_order=True, scale=Y.GRIP_STROKE, use_default_offset=False)


def obj_pos_env(env, asset_cfg=SceneEntityCfg("obj")):
    o = env.scene[asset_cfg.name]; return o.data.root_pos_w - env.scene.env_origins


def obj_lift(env, asset_cfg=SceneEntityCfg("obj")):   # height above the resting height
    return (obj_pos_env(env, asset_cfg)[:, 2] - OBJ_P[2]).clamp(min=0.0)


def eef_obj_dist(env, arm=ARM):
    r = env.scene["robot"]; b = r.body_names.index(f"{arm}_eef")
    return torch.linalg.norm(r.data.body_pos_w[:, b] - env.scene["obj"].data.root_pos_w, dim=-1)


def reach_reward(env):
    return torch.exp(-10.0 * eef_obj_dist(env))


def lift_success(env):   # gen_loop.py counts an episode as success when the object is lifted > 5 cm
    return (obj_lift(env) > 0.05).float()


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        joint_pos = ObsTerm(func=mdp.joint_pos)
        joint_vel = ObsTerm(func=mdp.joint_vel_rel)
        obj_pos = ObsTerm(func=obj_pos_env)          # privileged; drop it (or distil) for a camera-only student
        last_action = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class EventCfg:
    reset_all = EventTerm(func=mdp.reset_scene_to_default, mode="reset")
    # body-frame delta on the lying pose: "pitch" (body y) is the world-vertical axis here, so it is the yaw on the table
    obj_pose = EventTerm(func=mdp.reset_root_state_uniform, mode="reset",
                         params={"asset_cfg": SceneEntityCfg("obj"), "pose_range": {"x": (-0.08, 0.08), "y": (-0.06, 0.06), "pitch": (-3.14159, 3.14159)},
                                 "velocity_range": {}})
    obj_mass = EventTerm(func=mdp.randomize_rigid_body_mass, mode="reset",   # dr.py DR_BOOTH: 20-100 g
                         params={"asset_cfg": SceneEntityCfg("obj"), "mass_distribution_params": (0.02, 0.10), "operation": "abs"})
    arm_noise = EventTerm(func=mdp.reset_joints_by_offset, mode="reset",    # dr.py DR_BOOTH: U(-0.15, 0.15) rad
                          params={"asset_cfg": SceneEntityCfg("robot", joint_names=Y.ARM_JOINTS), "position_range": (-0.15, 0.15), "velocity_range": (0.0, 0.0)})


@configclass
class RewardsCfg:
    reach = RewTerm(func=reach_reward, weight=1.0)
    lift = RewTerm(func=lift_success, weight=5.0)
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-1e-2)


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)


@configclass
class YamPickRLEnvCfg(ManagerBasedRLEnvCfg):
    scene: YamPickSceneCfg = YamPickSceneCfg(num_envs=256, env_spacing=12.0, replicate_physics=False)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()

    def __post_init__(self):
        self.decimation = 4            # 120 Hz physics, 30 Hz control
        self.episode_length_s = 11.0   # ~330 frames, like eval_pi05.py --max_frames
        self.sim.dt = 1 / 120
        self.sim.render_interval = self.decimation

# gym.register(id="Yam-Booth-Pick-v0", entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True,
#              kwargs={"env_cfg_entry_point": f"{__name__}:YamPickRLEnvCfg"})
