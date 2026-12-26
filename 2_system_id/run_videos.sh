#!/bin/bash
# real-vs-sim replay videos with the arm mounts moved to y=0.32 (YAM_ROBOT_DY=-0.02), same gains as the final booth sysid (Isaac Sim sandbox)
#   usage: bash run_videos.sh [task ...]      (STATION=YAM_SNU_current_booth_slot.usda to use the slot booth)
source "${SRL_YAM:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}/paths.env" || exit 1
H=$SRL_YAM/2_system_id; A=$YAM_ASSETS; cd $H; mkdir -p logs videos
for t in ${@:-pickandplace_distractor_leftcuprightblock aux_insertion_newproc drawer_opened}; do
  EXTRA_ENV=YAM_SNU_ROOT=$A,YAM_ACTION_DELAY=0,YAM_ROBOT_USD=$A/data/Robots/YAM/yam_ultra_bimanual_booth/yam_ultra_bimanual_booth.usd,YAM_STATION_USD=$A/${STATION:-YAM_SNU_current_booth.usda},YAM_TOPCAM_JSON=$H/topcam_booth.json,YAM_ROBOT_DY=-0.02,PYTHONPATH=$H \
   timeout 1800 bash $SRL_YAM/1_sim_env/isaac_run.sh $H replay_video.py --trial $REAL_DATA/$t/trial1 --gains out/gains_final.json --out videos/${t}_booth_y032${SUF}.mp4 --label ${t}_y032 --err_npy videos/${t}_y032${SUF}_err.npy > logs/video_$t$SUF.log 2>&1
  echo "$t $(grep REPLAY_DONE logs/video_$t$SUF.log | cut -c1-200)"
done
