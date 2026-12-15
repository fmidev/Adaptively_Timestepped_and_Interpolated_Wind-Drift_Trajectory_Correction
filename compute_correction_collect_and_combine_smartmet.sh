#!/bin/bash
source /home/myllykos/mambaforge/bin/activate advec

conda activate advec
cd /home/users/myllykos/mepsi/Adaptively_Timestepped_and_Interpolated_Wind-Drift_Trajectory_Correction/src/correct_radial
current_time=$(date -d "3 hours ago" "+%Y%m%d%H")$(printf "00")
python compute_winddrift_correction.py "$current_time" "/home/users/myllykos/Adaptively_Timestepped_and_Interpolated_Wind-Drift_Trajectory_Correction/config/config.yml"
python correct_radar_volume.py "$current_time" "/home/users/myllykos/Adaptively_Timestepped_and_Interpolated_Wind-Drift_Trajectory_Correction/config/config.yml"

cd /home/users/myllykos/mepsi/Adaptively_Timestepped_and_Interpolated_Wind-Drift_Trajectory_Correction/src/collect_data
python download_current_and_remove_oldest.py
python combine_the_latest_smartmet_files.py
