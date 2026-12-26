# shared ACT settings (sourced by act_train / act_resume / act_eval). One conda env with Isaac Lab + lerobot runs both training and sim eval.
source $SRL_YAM/paths.env
export PYTHONUNBUFFERED=1 OMNI_KIT_ACCEPT_EULA=YES HF_USER=local YAM_SNU_ROOT=$YAM_ASSETS
export YAM_BOOTH=1 DR_BOOTH=1 YAM_TOPCAM_JSON=$SRL_YAM/3_data_generation/topcam_booth.json YAM_MOUNT_Y YAM_STATION_USD
PY=$(dirname $ISAACLAB_PY); P=$SRL_YAM/3_data_generation; A=$SRL_YAM/4_policy_training/act; R=$ACT_WORK/run_booth032
NAME=booth032_1000; DS=$LEROBOT_ROOT/yam_sim_pick_$NAME
export ACT_DELTA=$ACT_WORK/delta_stats_$NAME.json PYTHONPATH=$A:$P:$SRL_YAM/2_system_id:$CUROBO_SRC
mkdir -p $ACT_WORK/logs $ACT_WORK/eval
evalck() {   # STEP [manifest:start ...]   16 envs per run (32 at once ran out of GPU memory next to training)
  local s=$1; shift; cd $P
  for man in ${@:-booth_replay16:0 booth_eval32:0 booth_eval32:16}; do
    mf=${man%%:*}; st=${man##*:}; o=${NAME}_${s}_${mf}_s${st}_chunk50; E=$ACT_WORK/eval
    grep -q "^$o EVAL_DONE" $E/${NAME}_summary.txt 2>/dev/null && continue
    timeout 3600 $PY/python -u eval_act.py --manifest manifests/manifest_$mf.json --start $st --num_envs 16 --video_envs 16 --gains gains_booth.json \
      --ckpt $R/checkpoints/$s/pretrained_model --n_action_steps 50 --out $E/$o > $E/log_$o.log 2>&1
    echo "$o $(grep EVAL_DONE $E/log_$o.log) $(grep JERK $E/log_$o.log | cut -c1-120) $(grep -c "out of memory" $E/log_$o.log)oom" >> $E/${NAME}_summary.txt
  done
}
watcher() {  # evaluate every saved checkpoint while training runs; keep training_state only for `last`
  for s in 010000 020000 030000 040000 050000 060000 070000 080000 090000 100000; do
    until [ -f $R/checkpoints/$s/pretrained_model/model.safetensors ] || [ -f $ACT_WORK/logs/${NAME}_trained ]; do sleep 60; done
    [ -f $R/checkpoints/$s/pretrained_model/model.safetensors ] && { sleep 60; evalck $s;
      for d in $R/checkpoints/0*; do [ "$(basename $d)" != "$(readlink $R/checkpoints/last)" ] && [ -d $d/pretrained_model ] && rm -rf $d/training_state; done; }
  done
}
