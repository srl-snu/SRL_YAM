#!/bin/bash
#SBATCH -J build032
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH -t 12:00:00
#SBATCH -o logs/build032_%j.out
# y=0.32 demos (1,280 successes) -> LeRobot dataset of 500 left + 500 right -> frame cache -> idle-trim index + norm stats -> DATA032_READY
# usage: export SRL_YAM=...; cd $SRL_YAM/4_policy_training/pi05; mkdir -p logs; sbatch build032.sbatch   (no GPU needed)
set -e
source $SRL_YAM/paths.env
R=$SRL_YAM/4_policy_training/pi05; P=$SRL_YAM/3_data_generation; D=$LEROBOT_ROOT/yam_sim_pick_booth032_1000; L=$PI05_WORK/logs; mkdir -p $L
echo "START $(date) $(hostname)"
cd $P && $LEROBOT_PY -u make_lerobot.py --ep_root $WORK/pickgen/episodes_booth032 --per_arm 500 --root $D --repo_id local/yam_sim_pick_booth032_1000 --ref_info ref_info.json > $L/build032_lerobot.log 2>&1
echo "LEROBOT_DONE $(date) eps=$(grep -c '^saved episode' $L/build032_lerobot.log)"
cd $R && EX_V=$D/videos EX_O=$PI05_WORK/frame_cache032 EX_NP=14 $OPENPI_PY -u extract.py > $L/build032_extract.log 2>&1
grep -q EXTRACT_DONE $L/build032_extract.log; echo "EXTRACT_DONE $(date)"
cd $R && YAM_DATA=$D PYTHONPATH=$R:$OPENPI_DIR/src $OPENPI_PY -u make_trim.py > $L/build032_trim.log 2>&1
grep -q TRIM_DONE $L/build032_trim.log; touch $R/assets/DATA032_READY; echo "READY $(date)"
