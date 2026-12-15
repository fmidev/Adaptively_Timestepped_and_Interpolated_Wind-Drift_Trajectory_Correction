# Adaptively_Timestepped_and_Interpolated_Wind-Drift_Trajectory_Correction
Scripts for article Adaptively Timestepped and Interpolated NWP-based Wind-Drift Trajectory Correction of Weather Radar Measured Snowfall from Heikki Myllykoski and Seppo Pulkkinen

config/ contains the config file, which was used for computation at our own computing environment.

plots/ contain the plots created from the dataset used in the paper with functions available in src/plotting/ 

The functions in src/plotting/ also print the values for the paper. This script is partially quite messy but the function structure should help to decode what is happening, and modern tools like LLMs can be used to understand plotting scripts.

In src/correct_radial the methods to compute the correction are provided. First in compute_winddrift_correction.py the mappings are computed and correct_radar_volume.py then collects the correct radar values from earlier volumes.

In src/collect_data there are scripts used to collect and partially preprocess some datasets needed for the work.

environment.yml provides the conda environment and compute_correction_collect_and_combine_smartmet.sh then provides the script that was run through crontab to generate the corrected radar images. 

The datasets needed for these scripts are available at https://doi.org/10.57707/fmi-b2share.f2n57-s8p96




