#!/bin/bash
#SBATCH -J sysid_booth_post
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 01:30:00
#SBATCH -o logs/post_%j.out
# gains from the three sysid runs, then real-vs-sim replay videos with them (also shows any arm/booth contact)
cd $SRL_YAM/2_system_id; source env.sh
$PY analyze.py > logs/analyze.log 2>&1; tail -1 logs/analyze.log | cut -c1-300
mkdir -p videos
for t in aux_insertion_newproc pickandplace_distractor_leftcuprightblock drawer_opened; do
  timeout 1500 $PY -u replay_video.py --trial $D/$t/trial1 --gains out/gains_final.json --out videos/${t}_booth.mp4 --label $t --err_npy videos/${t}_err.npy > logs/video_$t.log 2>&1
  echo "$t $(grep REPLAY_DONE logs/video_$t.log | cut -c1-200)"
done
