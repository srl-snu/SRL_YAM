# YAM_SNU_current booth (arms 0.51 m apart, white boards, fitted agentview) for sysid / replay (conda Isaac Lab, no container)
source "${SRL_YAM:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}/paths.env" || return 1
export OMNI_KIT_ACCEPT_EULA=YES HF_USER=local YAM_SNU_ROOT=$YAM_ASSETS YAM_ACTION_DELAY=0
export YAM_ROBOT_USD=$YAM_SNU_ROOT/data/Robots/YAM/yam_ultra_bimanual_booth/yam_ultra_bimanual_booth.usd
# gains_booth.json was identified with this station (arm bases at the USD default y=0.34); run_videos.sh re-checks them at y=0.32
export YAM_STATION_USD=$YAM_SNU_ROOT/YAM_SNU_current_booth.usda YAM_TOPCAM_JSON=$SRL_YAM/2_system_id/topcam_booth.json
PY=$ISAACLAB_PY; D=$REAL_DATA
