#!/bin/bash
# fill this machine's asset path into the cuRobo robot config: yam_ultra_linear_cluster.yml.in -> yam_ultra_linear_cluster.yml
source "${SRL_YAM:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}/paths.env" || exit 1
cd $SRL_YAM/3_data_generation && sed "s#@YAM_ASSETS@#$YAM_ASSETS#g" yam_ultra_linear_cluster.yml.in > yam_ultra_linear_cluster.yml && echo "wrote $PWD/yam_ultra_linear_cluster.yml"
