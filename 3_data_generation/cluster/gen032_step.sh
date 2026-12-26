#!/bin/bash
# y=0.32 booth + grooved profiles, chair leg demos. Isaac Sim 4.5 sandbox + self-built cuRobo (sm_86/sm_89).
# Chunk K runs rows [112K, 112K+112) of manifest_booth1344.json (28 envs x 4 rounds). SMOKE=1 runs the 8-episode smoke set only.
#   usage: K=0 bash gen032_step.sh      (K = 0..11)       SMOKE=1 bash gen032_step.sh
source "${SRL_YAM:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}/paths.env" || exit 1
G=$SRL_YAM/3_data_generation; OUT=$WORK/pickgen; mkdir -p $OUT/logs $OUT/claims
bash $SRL_YAM/1_sim_env/setup_node.sh || exit 1
[ -f $G/yam_ultra_linear_cluster.yml ] || bash $G/render_curobo_yml.sh
run() {  # MAN START ENVS ROUNDS OUT
  EXTRA_ENV=YAM_SNU_ROOT=$YAM_ASSETS,YAM_BOOTH=1,DR_BOOTH=1,YAM_MOUNT_Y=$YAM_MOUNT_Y,YAM_STATION_USD=$YAM_STATION_USD,YAM_TOPCAM_JSON=$G/topcam_booth.json,PYTHONPATH=$G:$SRL_YAM/2_system_id:$CUROBO_SRC:$GEN_DEPS,YAM_DEPS_FIRST=$GEN_DEPS,GEN_X264_PRESET=veryfast,GEN_POST_GPU=1,LD_LIBRARY_PATH=$CU12RT_LIB \
    bash $SRL_YAM/1_sim_env/isaac_run.sh $G gen_loop.py --manifest manifests/$1 --gains gains_booth.json --start $2 --num_envs $3 --rounds $4 --out $OUT/$5 \
    > $OUT/logs/gen032_$5_$2.log 2>&1
  echo "$5 $2 rc=$? $(grep -aE BATCH_DONE $OUT/logs/gen032_$5_$2.log | tail -1) tracebacks=$(grep -ac Traceback $OUT/logs/gen032_$5_$2.log)" >> $OUT/logs/gen032_summary.txt
}
k=${K:-0}
[ "${SMOKE:-0}" = 1 ] && { run manifest_booth_smoke8.json 0 8 1 episodes_booth032_smoke; exit 0; }
mkdir $OUT/claims/k$k 2>/dev/null || { echo "k$k already claimed, skip"; exit 0; }
run manifest_booth1344.json $((112 * k)) 28 4 episodes_booth032
