import numpy as np
import datetime
import wradlib as wrl
import xradar as xd
import argparse
import os
import yaml
from scipy.spatial import cKDTree
from joblib import Parallel, delayed, parallel_backend


def correct_radar_volumes(starttime_str, config):
    field ='DBZH'
    moments = {}
    datet_orig = datetime.datetime.strptime(starttime_str, "%Y%m%d%H%M")
    datet = datet_orig
    first_times = np.load(config['inputs']['compute_correction_output_folder']+"/"+starttime_str+"_time.npz")['arr_0']
    
    for t_i in range(int(first_times[~np.isnan(first_times)].max())+1):
        timestamp = datetime.datetime.strftime(datet,"%Y%m%d%H%M")
        filename = config['inputs']['non_corrected_radar_filepath'].format(year=datet.year,month=datet.month,day=datet.day,hour =datet.hour, minute = datet.minute)
        
        pvol = xd.io.open_odim_datatree(filename)
        if t_i == 0:
            current_to_be_corrected = pvol
    
            vali = pvol["sweep_0"].ds.wrl.georef.georeference(
                crs=wrl.georef.get_default_projection()
            )     
            moments[datet] = vali[field].data
        else:
            moments[datet] = pvol["sweep_0"].ds.wrl.georef.georeference(
                crs=wrl.georef.get_default_projection()
            )[field].data
        datet-=datetime.timedelta(minutes=5)
    first_times = None
    vali = vali.to_dataarray()
    
    cKDTree_radar = cKDTree(np.column_stack((vali.y.values.flatten(), vali.x.values.flatten())))
    
    def get_closest_radar_coordinate(x,y):
        dist, idx = cKDTree_radar.query((y, x))
        return np.unravel_index(idx, (360,500))
    
    end_time = datet_orig + datetime.timedelta(hours=3)
    current_time = datet_orig
    while current_time <= end_time:
        curtime_str = current_time.strftime("%Y%m%d%H%M")
        print("Now correcting:",curtime_str) 

        final_lat = np.load(config['inputs']['compute_correction_output_folder']+"/"+curtime_str+"_lat.npz")['arr_0']
        final_lon = np.load(config['inputs']['compute_correction_output_folder']+"/"+curtime_str+"_lon.npz")['arr_0']
        final_times = np.load(config['inputs']['compute_correction_output_folder']+"/"+curtime_str+"_time.npz")['arr_0']


        last_in_past = int(final_times[~np.isnan(final_times)].max())
        datet = current_time
        mapping_to_timestamp = {}
        for t_i in range(last_in_past+1):
            if not datet in moments.keys():
                timestamp = datetime.datetime.strftime(datet,"%Y%m%d%H%M")
                print(timestamp, flush=True)
                filename = config['inputs']['non_corrected_radar_filepath'].format(year=datet.year,month=datet.month,day=datet.day,hour =datet.hour, minute = datet.minute)
                pvol = xd.io.open_odim_datatree(filename)
                
                moments[datet] = pvol["sweep_0"].ds.wrl.georef.georeference(
                    crs=wrl.georef.get_default_projection()
                )[field].data
            mapping_to_timestamp[t_i] = datet
            datet-=datetime.timedelta(minutes=5)

        def collect_correction(az,r):
            if ~np.isnan(final_times[az,r]):
                az_radar,r_radar = get_closest_radar_coordinate(final_lon[az,r],final_lat[az,r])
                return moments[mapping_to_timestamp[final_times[az,r]]][az_radar,r_radar]
            return np.nan

        with parallel_backend("loky", inner_max_num_threads=2):
            data = Parallel(n_jobs=4,verbose=1)(delayed(collect_correction)(i,j)  for i in range(0,360) for j in range(0,500))
        
        windrift_corrected_dbz = np.zeros((360,500))*np.nan
        for az in range(360):
            for r in range(500):
                windrift_corrected_dbz[az][r] = data[az*500+r]
         
        windrift_corrected_dbz[np.isnan(windrift_corrected_dbz)] = -500
        single_sweep_data = current_to_be_corrected['sweep_0']
        vali = single_sweep_data[field]
        root = current_to_be_corrected.copy()

        single_sweep_data[field].data = windrift_corrected_dbz
        single_sweep_data[field].attrs['_Undetect'] = -500

        list_to_be_removed = ["DBZH","CSP","VRADH","WRADH","ZDR","KDP","RHOHV","DBZHC","VRADDH","TH","SQIH","PHIDP","ZDRC","TV","SNR","PMI","DBZV"]
        list_to_be_removed = [item for item in list_to_be_removed if item != field]
        for var in list_to_be_removed:
            single_sweep_data[var] = None
        
        root._children.clear()
        root._children["sweep_0"]= single_sweep_data

        
        year = current_time.year
        month = current_time.month
        day = current_time.day
        dir_path = os.path.join(config['outputs']['corrected_volume_folder'], str(year), str(month).zfill(2), str(day).zfill(2))
            
        os.makedirs(dir_path, exist_ok=True)
        file_path = os.path.join(dir_path, curtime_str+'.h5')

        xd.io.to_odim(root, file_path, source = "WIGOS:0-246-0-101872,WMO:02870,RAD:FI47,PLC:Utajaervi,NOD:fiuta")        
        current_time += datetime.timedelta(minutes=5)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="Compute ODIM h5 files using the wind-drift trajectory correction mappings created in compute_winddrift_correction.py"
    )
    parser.add_argument("starttime", help="Start time (YYYYmmddHHMM)")
    parser.add_argument("config", help="Path to the configuration profile to use (config.yml)")
    
    args = parser.parse_args()
    starttime = args.starttime


    config_path = args.config
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    
    config = config['correct_volume']
    correct_radar_volumes(starttime, config)

    """
    # Define the path to the directory containing the files
    directory_path = config['inputs']['compute_correction_output_folder']

    # Loop through each file in the directory
    for file in os.listdir(directory_path):
        file_path = os.path.join(directory_path, file)
        
        # Check if it's a file and has a .npy extension
        if os.path.isfile(file_path) and file.endswith('.npy'):
            try:
                # Delete the .npy file
                os.remove(file_path)
                print(f"Deleted: {file_path}")
            except Exception as e:
                print(f"Error deleting file {file_path}: {e}")
    """