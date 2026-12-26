"""pi0.5 config for the YAM booth chair-leg data. State 14 = 6 joint positions + gripper, per arm (left, right). Actions: arm joints as
deltas, grippers absolute. Gripper: our data uses 1=open, the openpi convention (docs/norm_stats.md) is 1=closed, so inputs and
outputs are flipped with 1-g."""
import dataclasses, pathlib, numpy as np
from openpi import transforms as T
from openpi.models import pi0_config
from openpi.policies.simvla_policy import _parse_image
from openpi.training import config as C, optimizer as O, weight_loaders as W
import os as _os
# ROOT: where assets/ (norm stats) live. YAM_DATA: LeRobot dataset (default: latest y=0.32 data, booth032_1000). PI05_CKPT_DIR: checkpoints.
ROOT=_os.environ.get("YAM_PI05_ROOT",_os.path.dirname(_os.path.realpath(__file__)))
DATA=_os.environ.get("YAM_DATA",_os.path.join(_os.environ.get("LEROBOT_ROOT","lerobot"),"yam_sim_pick_booth032_1000"))
SI=np.r_[0:7,21:28]; MASK=T.make_bool_mask(6,-1,6,-1)

def flip(x):
    x=np.array(x,dtype=np.float32); x[...,[6,13]]=1-x[...,[6,13]]; return x

@dataclasses.dataclass(frozen=True)
class YamInputs(T.DataTransformFn):
    def __call__(self,d):
        s=np.asarray(d["observation/state"]); s=s[SI] if s.shape[-1]==42 else s
        o={"state":flip(s),"image":{"base_0_rgb":_parse_image(d["observation/images/agentview"]),"left_wrist_0_rgb":_parse_image(d["observation/images/wrist_left"]),
           "right_wrist_0_rgb":_parse_image(d["observation/images/wrist_right"])},
           "image_mask":{k:np.True_ for k in("base_0_rgb","left_wrist_0_rgb","right_wrist_0_rgb")}}
        if "actions" in d: o["actions"]=flip(d["actions"])
        if "prompt" in d: o["prompt"]=d["prompt"]
        return o

@dataclasses.dataclass(frozen=True)
class YamOutputs(T.DataTransformFn):
    def __call__(self,d): return {"actions":flip(np.asarray(d["actions"])[:,:14])}

@dataclasses.dataclass(frozen=True)
class YamData(C.DataConfigFactory):
    def create(self,assets_dirs,model_config):
        rp=T.Group(inputs=[T.RepackTransform({"observation/images/agentview":"observation.images.agentview","observation/images/wrist_left":"observation.images.wrist_left",
            "observation/images/wrist_right":"observation.images.wrist_right","observation/state":"observation.state","actions":"action","prompt":"prompt"})])
        dt=T.Group(inputs=[YamInputs(),T.DeltaActions(MASK)],outputs=[T.AbsoluteActions(MASK),YamOutputs()])
        return dataclasses.replace(self.create_base_config(assets_dirs,model_config),repack_transforms=rp,data_transforms=dt,model_transforms=C.ModelTransformFactory()(model_config))

CFG=C.TrainConfig(name="pi05_yam_booth",
    model=pi0_config.Pi0Config(pi05=True,action_horizon=50,max_token_len=200,knowledge_insulation=False,fast_loss_weight=0.0,cotrain_loss_weight=0.0),
    data=YamData(repo_id=DATA,assets=C.AssetsConfig(assets_dir=ROOT+"/assets",asset_id="yam_booth1000"),base_config=C.DataConfig(prompt_from_task=True)),
    batch_size=256,num_workers=4,num_train_steps=10_000,save_interval=1000,keep_period=2000,
    lr_schedule=O.CosineDecaySchedule(warmup_steps=1000,peak_lr=5e-5,decay_steps=10_000,decay_lr=5e-6),
    optimizer=O.AdamW(clip_gradient_norm=1.0),ema_decay=0.999,wandb_enabled=False,
    weight_loader=W.CheckpointWeightLoader(str(pathlib.Path.home()/".cache/openpi/openpi-assets/checkpoints/pi05_base/params")),
    assets_base_dir=ROOT+"/assets",checkpoint_base_dir=_os.environ.get("PI05_CKPT_DIR",ROOT+"/checkpoints"))
C._CONFIGS_DICT[CFG.name]=CFG

# training without the first idle segment (use with OPENPI_KEEP_IDX=assets/keep_trim.npy). Norm stats: yam_booth1000_trim (asset id kept for compatibility; computed from booth032).
CFG_TRIM=dataclasses.replace(CFG,name="pi05_yam_booth_trim",data=dataclasses.replace(CFG.data,assets=C.AssetsConfig(assets_dir=ROOT+"/assets",asset_id="yam_booth1000_trim")))
C._CONFIGS_DICT[CFG_TRIM.name]=CFG_TRIM
