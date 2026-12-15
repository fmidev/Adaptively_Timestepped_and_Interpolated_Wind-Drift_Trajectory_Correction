import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats.stats import pearsonr, spearmanr
import os 
from matplotlib.patches import Ellipse,Circle
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.patches as mpatches

radar_location= (64.7749301232398,26.3188800774515)
locations = {
    "101851": (65.8689270,24.1793594),
    "101705": (63.7358894,25.7057304),
    "101743": (63.6673012,28.8292694),
    #"101846": (65.6731796,24.5151901),
    #"101661": (63.9511414,22.8453693),
    "101726": (63.8409004,27.2206097),
    #"101928": (66.4983215,25.7087994),
    #"101528": (63.4456406,24.4442196),
    #"107201": (66.1535187,24.9903107),
    "101773": (64.2975616,30.1706791),
    "101756": (64.1119690,28.3363895),
    #"101695": (64.1426315,25.4233494),
    "101690": (64.0502930,24.7246799),
    #"101794": (65.0063705,25.3932495),
    "101805": (65.4001389,26.9631100),
    "101826": (64.9312515,28.7467194),
    "101885": (65.5748901,28.2176609),
    #"101775": (64.6117783,23.8967400),
    "101603": (63.3780594,28.6616592),
    "101920": (66.5623627,25.8381405),
    "101873": (65.9771729,26.3675709),
    "101800": (64.5014420,26.4238605),
    #"101785": (64.6658936,24.4069500),
    "101776": (65.0196686,24.7275791),
    "101572": (63.1434288,27.3131695),
    #"107081": (65.9981003,29.2252693),
    "107113": (63.9961815,28.0597191),
    #"101784": (65.0397491,24.5611801),
    #"101783": (65.3850784,24.0956802),
    "108040": (64.9968491,25.5223293),
    "101537": (63.0822487,25.8586197),
    "101831": (64.6639175,28.0566998),
    "101787": (64.6842117,25.0891895),
    "126736": (64.2167816,27.7519398)
}

names = {
    "101851": "Tornio_Kaakkuri",
    "101705": "Pyhäjärvi_Ojakylä",
    "101743": "Nurmes_Valtimo",
    "101726": "Vieremä_Kaarakkala",
    "101773": "Kuhmo_Kalliojoki",
    "101756": "Sotkamo_Kuolaniemi",
    "101690": "Ylivieska_lentokenttä",
    "101805": "Pudasjärvi_lentokenttä",
    "101826": "Suomussalmi_Pesiö",
    "101885": "Taivalkoski_kirkonkylä",
    "101603": "Rautavaara_Ylä-Luosta",
    "101920": "Rovaniemi_lentoasema",# Tämä nykyään lakkautettu, mutta löytyy aineistosta
    "101873": "Ranua_lentokenttä",
    "101800": "Vaala_Pelso",
    "101776": "Hailuoto_Keskikylä",
    "101572": "Kuopio_Maaninka",
    "107113": "Sotkamo_Tuhkakylä",
    "108040": "Oulu_Kaukovainio",
    "101537": "Viitasaari_Haapaniemi",
    "101831": "Puolanka_Paljakka",
    "101787": "Siikajoki_Ruukki",
    "126736": "Kajaani_Petäisenniska"
}# 22 sijaintia

def open_and_preprocess_radar_dataset(filepath,filepath_hclass,zs_a = 100,zs_b = 2):
    ds = pd.read_csv(filepath)
    ds_hclass = pd.read_csv(filepath_hclass)
    ds_hclass['Date'] = pd.to_datetime(ds_hclass['Date'])
    ds['Date'] = pd.to_datetime(ds['Date'])
    ds['Value1']=np.power(np.power(10,ds['Value']/10)/zs_a,1/zs_b)
    ds['5minkertymä']=ds['Value1']/12
    ds.set_index('Date', inplace=True)
    ds_hclass.set_index('Date', inplace=True)
    ds_hclass = ds_hclass.rename(columns={'Value': 'HCLASS'})
    combined = ds.join(ds_hclass)

    return combined

def open_and_preprocess_automatic_weather_station_dataset(filepath):
    aws_ds = pd.read_csv(filepath)
    aws_ds['datetime'] = pd.to_datetime(aws_ds['utctime'], format="%Y%m%dT%H%M%S")
    
    aws_ds.set_index('datetime',inplace=True)
    start_date_total = '2024-11-21 00:00:00'
    end_date_total = '2025-03-18 09:00:00'
    aws_ds = aws_ds[start_date_total:end_date_total]

    aws_ds['Lumensyvyys [cm]'] = aws_ds["SND_PT1M_INSTANT"]
    aws_ds['Sademäärä [mm]'] = aws_ds["PRI_PT10M_AVG"]/6
    aws_ds['Sateen intensiteetti'] = aws_ds["PRI_PT10M_AVG"] # On precipitation intensity ja 10m ka joten, jotta saadaan sademäärä jaat 6:lla
    aws_ds['celsius'] = aws_ds["TA_PT1M_AVG"]
    return aws_ds

def divide_aws_timeseries_at_given_location(dataset):
    dataset.index = pd.to_datetime(dataset.index)
    
    # 1. Create a continuous 10-min range and reindex
    # This fills gaps with NaN, ensuring shift(6) is always 60 mins
    full_range = pd.date_range(start=dataset.index.min(), end=dataset.index.max(), freq='10min')
    dataset = dataset.reindex(full_range)

    has_rain = dataset['Sademäärä [mm]'] > 0
    
    # Rain in the previous hour (6 steps)
    rain_past_hour = has_rain.rolling(window=6, min_periods=1).max().shift(1).fillna(0).astype(bool)
    
    # Rain in the FOLLOWING hour (6 steps)
    # We use a negative shift to look "into the future"
    rain_future_hour = has_rain.rolling(window=6, min_periods=1).max().shift(-6).fillna(0).astype(bool)
    
    # An event row is valid if:
    #df[(]
    # (Snow weather) AND (Raining NOW OR Rained in last hour OR will rain in next hour)
    in_event = (has_rain | rain_past_hour | rain_future_hour)

    event_mask = in_event
    
    # 5. Group contiguous blocks of the mask
    dataset['Group'] = (event_mask != event_mask.shift()).cumsum()
    
    # 6. Filter for groups that actually meet your event criteria
    grouped = dataset[event_mask].groupby('Group')
    
    filtered_groups = []
    for name, group in grouped:
        # Final checks: must have at least 1mm total rain
        if len(group) < 1:
            continue
        #if (group['celsius']> 0).any():
        #    continue
        if group['Sademäärä [mm]'].sum() >= 1:
            filtered_groups.append((name, group))
            
    print("Number of continuous events",len(filtered_groups))
    return filtered_groups

def calculate_kge(simulated, observed, epsilon=1e-8):
    """
    Laskee Kling-Gupta Efficiencyn (KGE).
    simulated: Mallin antama jatkuva sarja
    observed: Totuus (pylväät/havainnot)
    """
    # Poistetaan mahdolliset puuttuvat arvot (rivit, joilla on NaN)
    mask = ~np.isnan(simulated) & ~np.isnan(observed)
    s, o = simulated[mask], observed[mask]
    
    std_o = np.std(o)
    if std_o < epsilon:
        # Jos totuudessa ei ole vaihtelua, KGE ei toimi. 
        # Palautetaan NaN tai käytetään muuta logiikkaa.
        return np.nan 
    
    # 1. Korrelaatiokerroin (Pearson)
    r = np.corrcoef(o, s)[0, 1]
    
    # 2. Varianssin suhde (Alpha)
    alpha = np.std(s) / std_o
    
    # 3. Keskiarvojen suhde (Beta)
    beta = np.mean(s) / np.mean(o)
    
    # KGE-kaava
    kge = 1 - np.sqrt((r - 1)**2 + (alpha - 1)**2 + (beta - 1)**2)
    return kge

def generate_rmse_mae_correlation_for_given_groups(filtered_groups, corr_radar_timeseries, orig_radar_timeseries):
    start_dates = []
    end_dates = []
    corr_correlations = []
    corr_corre_p = []
    corr_MAE = []
    corr_RMSE = []
    orig_correlations = []
    orig_corre_p = []
    orig_MAE = []
    orig_RMSE = []
    event_sample_size = []
    nonzero_at_aws = []
    orig_rankcorrelations = []
    orig_rankcorre_p = []
    corr_rankcorrelations = []
    corr_rankcorre_p = []
    corr_kge = []
    orig_kge = []
    corr_percent_bias = []
    orig_percent_bias = []
    orig_non_filled_10min_count = []
    corr_non_filled_10min_count = []
    aws_10min_count = []
    total_timeslots_10min_count = []
    for i in range(len(filtered_groups)):
        #print(i, flush=True)
        name, group = filtered_groups[i]
        start_date = str(group.index.min())

        end_date = str(group.index.max())
        # Halutaan periaatteessa tulos myös siten, että ne arvot, jotka korjauksella 
        # menetetään saadaan merkittyä niinku about. 
        # eli jos orig timeseries otetaan 
        mini_corr = corr_radar_timeseries[start_date:end_date]
        mini_orig = orig_radar_timeseries[start_date:end_date]
        
        rainfall_5min_corr = mini_corr['5minkertymä']
        rainfall_5min_orig = mini_orig['5minkertymä']
        
        rainfall_10min = group['Sademäärä [mm]']
        # Resample the 5-minute data to 10-minute intervals
        rainfall_5min_resampled_corr = rainfall_5min_corr.resample('10min', closed = "right", label="right").sum() # (00:00, 00:10] -> 00:10
        # Alkuperäiselle 0 min ja 5 min mukaan eli colesed left ja label right
        rainfall_5min_resampled_orig = rainfall_5min_orig.resample('10min', closed = "right", label="right").sum() # (00:00, 00:10] -> 00:10

        # Tässä vaiheessa tulisi laskea kuinka paljon noita nollia tulee olemaan?
        orig_non_filled_10min_count.append(rainfall_5min_resampled_orig.count())
        corr_non_filled_10min_count.append(rainfall_5min_resampled_corr.count())
        aws_10min_count.append(rainfall_10min.count()) 
        # Tässä tyhjät tutkan arvot asetetaan nolliksi, sillä sieltä mistä ei ole havaintoa on reilua vaan laittaa nolla.

        rainfall_5min_resampled_corr = rainfall_5min_resampled_corr.reindex(
            pd.date_range(
                start=rainfall_10min.index.min(),
                end=rainfall_10min.index.max(),
                freq='10min'
                ),
            fill_value=0
        )
        rainfall_5min_resampled_orig = rainfall_5min_resampled_orig.reindex(
            pd.date_range(
                start=rainfall_10min.index.min(),
                end=rainfall_10min.index.max(),
                freq='10min'
                ),
            fill_value=0
        )

        # Align the datasets
        aligned_data = pd.DataFrame({
            'Rainfall_5min_resampled_corr': rainfall_5min_resampled_corr,
            'Rainfall_5min_resampled_orig': rainfall_5min_resampled_orig,
            'Rainfall_10min': rainfall_10min
        }).dropna()
        num_intervals = ((group.index.max() - group.index.min()) // pd.Timedelta(minutes=10)) + 1

        total_timeslots_10min_count.append(num_intervals)
        if len(aligned_data) == 0:
            print("error zero aligned during", start_date, end_date)
            
            continue
        if len(aligned_data) == 1:
            print("error one aligned during", start_date, end_date)
            continue
        first = mini_orig.index.min()
        last = mini_orig.index.max()
        start_dates.append(start_date)
        end_dates.append(end_date)
        
        scor=spearmanr(aligned_data['Rainfall_5min_resampled_corr'],aligned_data['Rainfall_10min'])
        #print("spearman corr:",flush=True)
        #print(scor,flush=True)
        # Calculate statistical metrics
        correlation_corr = pearsonr(aligned_data['Rainfall_5min_resampled_corr'],aligned_data['Rainfall_10min'])
        corr_correlations.append(correlation_corr.statistic)
        corr_corre_p.append(correlation_corr.pvalue)
        
        corr_rankcorrelations.append(scor.statistic)
        corr_rankcorre_p.append(scor.pvalue)

        mae = (aligned_data['Rainfall_5min_resampled_corr'] - aligned_data['Rainfall_10min']).abs().mean()
        corr_MAE.append(mae)
        rmse = np.sqrt(((aligned_data['Rainfall_5min_resampled_corr'] - aligned_data['Rainfall_10min']) ** 2).mean())
        corr_RMSE.append(rmse)
        #print(f"Correlation corr: ",flush=True)
        #print(correlation,flush=True)
        #print(f"Mean Absolute Error (MAE) corr: {mae:.2f}",flush=True)
        #print(f"Root Mean Squared Error (RMSE) corr: {rmse:.2f}",flush=True)
        kge = calculate_kge(aligned_data['Rainfall_5min_resampled_corr'], aligned_data['Rainfall_10min'])
        corr_kge.append(kge)
        correlation = pearsonr(aligned_data['Rainfall_5min_resampled_orig'],aligned_data['Rainfall_10min'])
        scor=spearmanr(aligned_data['Rainfall_5min_resampled_orig'],aligned_data['Rainfall_10min'])
        #print("spearman orig:",flush=True)
        #print(scor,flush=True)
        orig_correlations.append(correlation.statistic)
        orig_corre_p.append(correlation.pvalue)


        orig_rankcorrelations.append(scor.statistic)
        orig_rankcorre_p.append(scor.pvalue)

        mae = (aligned_data['Rainfall_5min_resampled_orig'] - aligned_data['Rainfall_10min']).abs().mean()
        orig_MAE.append(mae)
        rmse = np.sqrt(((aligned_data['Rainfall_5min_resampled_orig'] - aligned_data['Rainfall_10min']) ** 2).mean())
        orig_RMSE.append(rmse)

        kge = calculate_kge(aligned_data['Rainfall_5min_resampled_orig'], aligned_data['Rainfall_10min'])
        orig_kge.append(kge)

        #print(f"Correlation orig: ",flush=True)
        #print(correlation,flush=True)
        event_sample_size.append(len(aligned_data['Rainfall_5min_resampled_orig']))
        #print(f"Mean Absolute Error (MAE) orig: {mae:.2f}",flush=True)
        #print(f"Root Mean Squared Error (RMSE) orig: {rmse:.2f}",flush=True)
        nonzero_at_aws.append((aligned_data['Rainfall_10min'] > 0).sum())
        obs = np.asarray(aligned_data['Rainfall_10min'], dtype=float)
        
        corr_percent_bias.append((aligned_data['Rainfall_5min_resampled_corr']-obs).sum()*100/obs.sum())
        orig_percent_bias.append((aligned_data['Rainfall_5min_resampled_orig']-obs).sum()*100/obs.sum())
    return{
        'start_dates': start_dates,
        'end_dates': end_dates,
        'corr_correlations': corr_correlations,
        'corr_corre_p': corr_corre_p,
        'corr_MAE': corr_MAE,
        'corr_RMSE': corr_RMSE,
        'orig_correlations': orig_correlations,
        'orig_corre_p': orig_corre_p,
        'orig_MAE': orig_MAE,
        'orig_RMSE': orig_RMSE,
        'event_sample_size': event_sample_size,
        'nonzero_at_aws': nonzero_at_aws,
        'corr_rank_correlations': corr_rankcorrelations,
        'corr_rank_correlations_pvalue': orig_rankcorre_p,
        'orig_rank_correlations': orig_rankcorrelations,
        'orig_rank_correlations_pvalue': orig_rankcorre_p,
        'corr_kge': corr_kge,
        'orig_kge': orig_kge,
        'corr_percent_bias': corr_percent_bias,
        'orig_percent_bias': orig_percent_bias,
        'orig_non_filled_10min_count': orig_non_filled_10min_count,
        'corr_non_filled_10min_count': corr_non_filled_10min_count,
        'aws_10min_count': aws_10min_count,
        'total_timeslots_10min_count': total_timeslots_10min_count
    }


def plot_map(target_lat, target_lon, data_points, text, vmin, vmax, cbar_label="value"):
    # Extract data
    lats = [p[0] for p in data_points]
    lons = [p[1] for p in data_points]
    values = [p[2] for p in data_points]

    # 1. Define the Map Projection (ETRS-TM35FIN) and the Data CRS (Lat/Lon)
    map_crs = ccrs.TransverseMercator(
        central_longitude=27,
        central_latitude=0,
        false_easting=500000,
        false_northing=0,
        scale_factor=0.9996,
        globe=ccrs.Globe(ellipse='GRS80')
    )
    data_crs = ccrs.PlateCarree()

    # Create figure using map_crs
    fig, ax = plt.subplots(figsize=(10, 8), subplot_kw={'projection': map_crs})

    # 2. Add Coastlines and Map Features
    ax.add_feature(cfeature.COASTLINE, linewidth=1, edgecolor='black', zorder=1)
    ax.add_feature(cfeature.BORDERS, linestyle=':', alpha=0.5, zorder=1)
    ax.add_feature(cfeature.LAND, facecolor='#f9f9f9', zorder=0)
    ax.add_feature(cfeature.LAKES, zorder=2)

    # 3. Plot correlation dots (keep transform=data_crs since lons/lats are in degrees)
    scatter = ax.scatter(lons, lats, c=values, cmap='RdBu', vmin=vmin, vmax=vmax, 
                         edgecolors='black', s=100, label='Data Points', 
                         zorder=4, transform=data_crs)

    for i, (lat, lon) in enumerate(zip(lats, lons)):
        # Must include transform=data_crs so annotations align with the projected points
        ax.annotate(str(i+1), (lon, lat), xytext=(-12, 5),
                    textcoords='offset points', fontsize=9, 
                    fontweight='bold', zorder=6, transform=data_crs)

    # 4. Add Colorbar
    cbar = plt.colorbar(scatter, ax=ax, orientation='vertical', pad=0.08, aspect=40)
    cbar.set_label(cbar_label, fontsize=10)

    # 5. Plot target cross
    ax.scatter(target_lon, target_lat, marker='x', color='black', s=200, 
               linewidths=3, label='Target Center', zorder=5, transform=data_crs)

    # 6. Add Distance Rings
    # Since TransverseMercator uses meters, we can convert the target to meters and draw true Circles
    target_x, target_y = map_crs.transform_point(target_lon, target_lat, data_crs)
    radii_km = [50, 100, 150, 200, 250]
    
    for r_km in radii_km:
        r_meters = r_km * 1000
        ring = Circle((target_x, target_y), radius=r_meters, 
                      color='gray', fill=False, linestyle='--', 
                      alpha=0.6, zorder=2, transform=map_crs)
        ax.add_patch(ring)
        ax.text(target_x, target_y + r_meters, f'{r_km}km', 
                fontsize=8, color='gray', ha='center', va='bottom', transform=map_crs)

    # 7. Zoom the map (specify crs=data_crs since extent bounds are in degrees)
    ax.set_extent([min(lons)-1, max(lons)+1, min(lats)-0.75, max(lats)+0.75], crs=data_crs)

    # Formatting
    ax.set_title(text + ' (Rings: 50-250km)')
    gl = ax.gridlines(draw_labels=True, linestyle=':', alpha=0.3, zorder=3)
    gl.top_labels = False
    gl.right_labels = False

    plt.tight_layout()
    plt.savefig(text + ".png")

def save_indexed_plots(grouped_data, base_name, corr_radar_timeseries, orig_radar_timeseries, output_folder="plots"):
    """
    Saves individual group plots using a custom base name and the group's start time.
    """
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    for i in range(len(grouped_data)):
        #print(i, flush=True)
        name, group = grouped_data[i]
        
        # Halutaan periaatteessa tulos myös siten, että ne arvot, jotka korjauksella 
        # menetetään saadaan merkittyä niinku about. 
        # eli jos orig timeseries otetaan 
        plt.figure(figsize=(8, 5))
        
        # Ensure chronological order
        group = group.sort_index()
        
        # 1. Extract the earliest timestamp from the index
        start_time = group.index.min()
        end_date = str(group.index.max())
        start_date = str(group.index.min())
        mini_corr = corr_radar_timeseries[start_date:end_date]
        mini_orig = orig_radar_timeseries[start_date:end_date]

        rainfall_5min_corr = mini_corr['5minkertymä']
        rainfall_5min_orig = mini_orig['5minkertymä']
        
        rainfall_10min = group['Sademäärä [mm]']
        # Resample the 5-minute data to 10-minute intervals
        # label='right' ensures the sum of 12:00 and 12:05 is labeled as 12:10
        # closed='left' ensures 12:00 is included in the 12:00-12:10 bucket
        # nää ei mene samalla tavalla koska corr on täsmällinen ja orig ei ole sinänsä.
        # korjatulle 0 min 5 min ja 10 min. Label on 10 min eli right ja closed on left, sillä se 0 min kertymä on jo aiemmin
        rainfall_5min_resampled_corr = rainfall_5min_corr.resample('10min', closed = "right", label="right").sum()
        # Alkuperäiselle 0 min ja 5 min mukaan eli colesed left ja label right
        rainfall_5min_resampled_orig = rainfall_5min_orig.resample('10min', closed = "right", label="right").sum()
        
        # Align the datasets
        aligned_data = pd.DataFrame({
            'Rainfall_5min_resampled_corr': rainfall_5min_resampled_corr,
            'Rainfall_5min_resampled_orig': rainfall_5min_resampled_orig,
            'Rainfall_10min': rainfall_10min
        }).dropna()

        time_suffix = start_time.strftime("%Y%m%d%H%M")
        
        # 2. Construct the specific filename
        # Format: base_name_YYYYmmddHHMM.png
        file_name = f"{base_name}_{time_suffix}.png"
        
        
        if len(aligned_data) == 0:
            continue
        first = mini_orig.index.min()
        last = mini_orig.index.max()
        
        # Create a figure with two subplots sharing the same x-axis
        fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(18, 8))

        # Plot data on the first subplot
        ax1.step(aligned_data.index, aligned_data['Rainfall_5min_resampled_corr'], label='Corrected Resampled to 10 min')
        ax1.step(aligned_data.index, aligned_data['Rainfall_5min_resampled_orig'], label='Original Resampled to 10 min')
        ax1.set_ylabel('Z-S cumulation mm in past 10 min [mm]')
        ax1.legend(loc='upper left')
        ax1.set_ylim([0,0.6])

        ax1.grid(True)
        # Plot data on the second subplot
        #ax2.plot(aws.index, aws['Sateen intensiteetti'], marker='x', linestyle='-')

        ax2.step(aligned_data.index, aligned_data['Rainfall_10min'], label='Automatic weather station', where='post')
        ax2.set_xlabel('Datetime date hour')
        ax2.set_ylabel('Gauge cumulation in mm past 10 min')
        ax2.set_ylim([0,0.6])# 0.8
        ax2.legend(loc='upper left')
        ax2.grid(True)
        # Add a title to the figure

        kge_corr = str(calculate_kge(aligned_data['Rainfall_5min_resampled_corr'], aligned_data['Rainfall_10min']))
        kge_orig = str(calculate_kge(aligned_data['Rainfall_5min_resampled_orig'], aligned_data['Rainfall_10min']))
        
        fig.suptitle('Snowfall from Utajärvi radar vs. from automatic weather station\n'+base_name+'\n'+ start_date+" to "+end_date+"\nKGE_corr: "+kge_corr+ " KGE_orig: "+kge_orig)
        
        save_path = os.path.join(output_folder, file_name)
        plt.savefig(save_path)
        plt.close()
        
        print(f"Saved: {save_path}")

def iterate_files(filepath):
    results_overall = {}
    for key in list(locations.keys()):
        print("Opening",key, names[key],"at", locations[key])
        
        filepath_corr = os.path.join("/home/users/myllykos/Adaptively_Timestepped_and_Interpolated_Wind-Drift_Trajectory_Correction/data/radar_timeseries/corrected_at_aws",key)
        filepath_orig = os.path.join("/home/users/myllykos/Adaptively_Timestepped_and_Interpolated_Wind-Drift_Trajectory_Correction/data/radar_timeseries/uncorrected_at_aws",key)
        filepath_corr_HCLASS = os.path.join("/home/users/myllykos/Adaptively_Timestepped_and_Interpolated_Wind-Drift_Trajectory_Correction/data/radar_timeseries/corrected_HCLASS_at_aws",key)
        filepath_orig_HCLASS = os.path.join("/home/users/myllykos/Adaptively_Timestepped_and_Interpolated_Wind-Drift_Trajectory_Correction/data/radar_timeseries/uncorrected_HCLASS_at_aws",key)
        ds = open_and_preprocess_automatic_weather_station_dataset(os.path.join(filepath,key+".csv"))
        corr_radar_timeseries = open_and_preprocess_radar_dataset(filepath_corr,filepath_corr_HCLASS,zs_a = 100,zs_b = 2)
        orig_radar_timeseries = open_and_preprocess_radar_dataset(filepath_orig,filepath_orig_HCLASS,zs_a = 100,zs_b = 2)
        filtered_groups = divide_aws_timeseries_at_given_location(ds)
        results_overall[key] = generate_rmse_mae_correlation_for_given_groups(filtered_groups, corr_radar_timeseries, orig_radar_timeseries)
        
        # TÄHÄN arvot
        save_indexed_plots(filtered_groups, names[key], corr_radar_timeseries, orig_radar_timeseries, output_folder="continuous_events_plots/"+names[key])
        # timeseries_plots
        "timseries_plots/"+key
        corrcorr = np.array(results_overall[key]['corr_correlations'])
        corr_p = np.array(results_overall[key]['corr_corre_p']) < 0.01
        origcorr = np.array(results_overall[key]['orig_correlations'])
        orig_p = np.array(results_overall[key]['orig_corre_p']) < 0.01
        
        corr_RMSE = np.array(results_overall[key]['corr_RMSE'])
        orig_RMSE = np.array(results_overall[key]['orig_RMSE'])

        corr_MAE = np.array(results_overall[key]['corr_MAE'])
        orig_MAE = np.array(results_overall[key]['orig_MAE'])
        a = orig_p & corr_p & (corrcorr < origcorr)
        b = orig_p & corr_p & (corrcorr > origcorr)
        print("correction worse",a,np.sum(a*1.0))
        print("correction better",b,np.sum(b*1.0))
        print("difference", corrcorr - origcorr, "and average correlation change when both significant", np.mean(corrcorr[orig_p & corr_p] - origcorr[orig_p & corr_p]))
        results_overall[key]["significantly_corr_better"]=np.sum(b*1.0)/(np.sum(a*1.0)+np.sum(b*1.0))
        results_overall[key]["significantly_orig_better"]=np.sum(a*1.0)/(np.sum(a*1.0)+np.sum(b*1.0))
        a = (corr_RMSE > orig_RMSE)
        b = (corr_RMSE < orig_RMSE)
        print("RMSE",corr_RMSE, orig_RMSE)
        print("MAE",corr_MAE,orig_MAE)
        print("correction RMSE worse",a,np.sum(a*1.0))
        print("correction RMSE better",b,np.sum(b*1.0))
        print("difference", corr_RMSE - orig_RMSE, "and average RMSE change in events", np.mean(corr_RMSE - orig_RMSE))
        results_overall[key]["RMSE_diff"] = np.mean(orig_RMSE - corr_RMSE)
        results_overall[key]["MAE_diff"] = np.mean(orig_MAE - corr_MAE)

        results_overall[key]["RMSE_relative_diff"] = np.mean((orig_RMSE-corr_RMSE)/orig_RMSE)
        results_overall[key]["MAE_relative_diff"] = np.mean((orig_MAE-corr_MAE)/orig_MAE)
        
        print("corrcorr", corrcorr)
        print("event sample size",results_overall[key]['event_sample_size'])
        print("nonzero at aws in sample", results_overall[key]['nonzero_at_aws'])
        
        results_overall[key]["corr_diff"] = np.mean(corrcorr[orig_p & corr_p] - origcorr[orig_p & corr_p])
        results_overall[key]["avg_correlation_over_events_significant_for_both"] = np.mean(corrcorr[orig_p & corr_p])
        rank_corrcorr = np.array(results_overall[key]['corr_rank_correlations'])
        rank_origcorr = np.array(results_overall[key]['orig_rank_correlations'])
        orig_rank_p = np.array(results_overall[key]['orig_rank_correlations_pvalue'])<0.01
        corr_rank_p = np.array(results_overall[key]['corr_rank_correlations_pvalue'])<0.01
        is_finite = np.isfinite(rank_corrcorr) & np.isfinite(rank_origcorr)
        results_overall[key]["rank_corr_diff"] = np.mean(rank_corrcorr[orig_rank_p & corr_rank_p & is_finite] - rank_origcorr[orig_rank_p & corr_rank_p & is_finite])

        print("KGE_CORR", results_overall[key]['corr_kge'])

        print("KGE_ORIG", results_overall[key]['orig_kge'])

        corr_kge = np.array(results_overall[key]['corr_kge'])
        orig_kge = np.array(results_overall[key]['orig_kge'])
        a = (corr_kge < orig_kge) & ~np.isnan(orig_kge) & ~np.isnan(corr_kge)
        a = a & (orig_kge > -0.41)
        b = (corr_kge > orig_kge) & ~np.isnan(orig_kge) & ~np.isnan(corr_kge)
        b = b & (orig_kge > -0.41)
        print("correction worse",a,np.sum(a*1.0))
        print("correction better",b,np.sum(b*1.0))
        results_overall[key]["kge_corr_better"]=np.sum(b*1.0)/(np.sum(a*1.0)+np.sum(b*1.0))
        results_overall[key]["kge_orig_better"]=np.sum(a*1.0)/(np.sum(a*1.0)+np.sum(b*1.0))
        corr_kge_lt = corr_kge[~(np.isnan(corr_kge) | np.isnan(orig_kge)) & (orig_kge > -0.41)]
        orig_kge_lt = orig_kge[~(np.isnan(corr_kge) | np.isnan(orig_kge)) & (orig_kge > -0.41)]
        
        results_overall[key]["kge_diff_larger_than_mp41"] = np.mean(corr_kge_lt-orig_kge_lt)

        results_overall[key]["average_corr_percent_bias"] = np.mean(results_overall[key]["corr_percent_bias"])
        results_overall[key]["average_orig_percent_bias"] = np.mean(results_overall[key]["orig_percent_bias"])

        
        results_overall[key]["total_aws_overall"] = np.sum(results_overall[key]['aws_10min_count'])
        results_overall[key]["corr_non_filled_overall"] = np.sum(results_overall[key]['corr_non_filled_10min_count'])
        results_overall[key]["orig_non_filled_overall"] = np.sum(results_overall[key]['orig_non_filled_10min_count'])
        results_overall[key]["total_timeslots_overall"] = np.sum(results_overall[key]['total_timeslots_10min_count'])
        
    return results_overall


def create_whole_timeseries_describing_plots(results, key, filepath):
    # === Linear Correlation Benefit Plot ===
    linear_diff = np.array(results['corr_correlations']) - np.array(results['orig_correlations'])
    linear_p_corr = results['corr_corre_p']
    linear_p_orig = results['orig_corre_p']

    fig1, ax1 = plt.subplots(figsize=(14, 8))
    index = np.arange(len(results['start_dates']))
    bar_width = 0.4

    bars1 = ax1.bar(index, linear_diff, width=bar_width, color='C0')

    # Color black if either p-value > 0.01 (logical OR)
    for bar, p_corr, p_orig in zip(bars1, linear_p_corr, linear_p_orig):
        if p_corr > 0.01 or p_orig > 0.01:
            bar.set_color('black')

    legend_handles = [
        mpatches.Patch(color='C0', label='Significant Benefit'),
        mpatches.Patch(color='black', label='Not Significant (p > 0.01)')
    ]
    ax1.legend(handles=legend_handles)
    ax1.set_title('Linear Correlation Benefit from Correction - ' + names[key])
    ax1.set_xticks(index)
    ax1.set_xticklabels(results['start_dates'], rotation=45, ha='right')
    ax1.set_ylabel('Correlation Difference')
    ax1.grid(True, linestyle='--', alpha=0.7)
    plt.savefig(filepath + "_linear_benefit", dpi=300, bbox_inches='tight')
    plt.close()

    # === Rank Correlation Benefit Plot ===
    rank_diff = np.array(results['corr_rank_correlations']) - np.array(results['orig_rank_correlations'])
    rank_p_corr = results['corr_rank_correlations_pvalue']
    rank_p_orig = results['orig_rank_correlations_pvalue']

    fig2, ax2 = plt.subplots(figsize=(14, 8))

    bars2 = ax2.bar(index, rank_diff, width=bar_width, color='C1')

    for bar, p_corr, p_orig in zip(bars2, rank_p_corr, rank_p_orig):
        if p_corr > 0.01 or p_orig > 0.01:
            bar.set_color('black')

    legend_handles = [
        mpatches.Patch(color='C1', label='Significant Benefit'),
        mpatches.Patch(color='black', label='Not Significant (p > 0.01)')
    ]
    ax2.legend(handles=legend_handles)
    ax2.set_title('Rank Correlation Benefit from Correction - ' + names[key])
    ax2.set_xticks(index)
    ax2.set_xticklabels(results['start_dates'], rotation=45, ha='right')
    ax2.set_ylabel('Rank Correlation Difference')
    ax2.grid(True, linestyle='--', alpha=0.7)
    plt.savefig(filepath + "_rank_benefit", dpi=300, bbox_inches='tight')
    plt.close()

    # === KGE benefit plot with values only if orig > -0.41 ===
    # Calculate raw differences
        # Calculate raw differences
    kge_diff = np.array(results['corr_kge']) - np.array(results['orig_kge'])
    kge_orig = np.array(results['orig_kge'])
    kge_corr = np.array(results['corr_kge'])

    # Strict Dual Filter
    valid_mask = (kge_orig > -0.41)
    
    # Zero out anything that fails the condition
    plot_diff = np.where(valid_mask, kge_diff, 0.0)

    fig2, ax2 = plt.subplots(figsize=(14, 8))
    
    # Plot the valid bars
    bars2 = ax2.bar(index, plot_diff, width=bar_width, color='C1')

    # Track if we have filtered points to avoid duplicate legend entries
    has_filtered_points = False

    # Loop through and place a cross at the zero positions
    for idx, is_valid in zip(index, valid_mask):
        if not is_valid:
            # Place an 'X' marker exactly on the y=0 baseline
            ax2.scatter(idx, 0, marker='x', color='black', s=100, linewidths=2, zorder=3)
            has_filtered_points = True

    # Build clean legend handles
    legend_handles = [mpatches.Patch(color='C1', label='Valid Correction Benefit')]
    if has_filtered_points:
        # Create a proxy artist for the 'X' marker in the legend
        x_label = plt.Line2D([0], [0], marker='x', color='black', linestyle='', 
                             markersize=10, markeredgewidth=2, label='Filtered Out (KGE ≤ -0.41)')
        legend_handles.append(x_label)

    ax2.legend(handles=legend_handles)
    
    # Visual anchor for the baseline
    ax2.axhline(0, color='gray', linestyle='-', linewidth=0.8, zorder=1)
    
    ax2.set_title('KGE Benefit from Correction - ' + names[key])
    ax2.set_xticks(index)
    ax2.set_xticklabels(results['start_dates'], rotation=45, ha='right')
    ax2.set_ylabel('KGE Difference (Corrected - Original)')
    ax2.grid(True, linestyle='--', alpha=0.7)
    
    plt.savefig(filepath + "_KGE_benefit", dpi=300, bbox_inches='tight')
    plt.close()



if __name__ == '__main__':
    filepath="/home/users/myllykos/Adaptively_Timestepped_and_Interpolated_Wind-Drift_Trajectory_Correction/data/10m_prec"
    
    results_overall = iterate_files(filepath)
    value_tuple_list = []
    for k,v in results_overall.items():
        lat, lon = locations[k]
        value_tuple_list.append((lat,lon,v["rank_corr_diff"]))
        #print(v["rank_corr_diff"])
    #print(value_tuple_list)
    # lineaarinen korrelaatio rank korrelaatio ja MAE ja RMSE
    text = "Average benefit from significantly beneficial rank correlations"
    vmin = -0.4 
    vmax = 0.4
    cbar_label = "Benefit of correction"
    plot_map(radar_location[0], radar_location[1], value_tuple_list,text,vmin,vmax,cbar_label)
    

    value_tuple_list = []
    for k,v in results_overall.items():
        lat, lon = locations[k]
        value_tuple_list.append((lat,lon,v["corr_diff"]))
        #print(v["corr_diff"])
    #print(value_tuple_list)
    # lineaarinen korrelaatio rank korrelaatio ja MAE ja RMSE
    vmin = -0.2 
    vmax = 0.2
    text = "Average benefit from significantly beneficial correlations"
    cbar_label = "Benefit of correction"
    plot_map(radar_location[0], radar_location[1], value_tuple_list,text,vmin,vmax,cbar_label)
    
    value_tuple_list = []
    for k,v in results_overall.items():
        lat, lon = locations[k]
        value_tuple_list.append((lat,lon,v["significantly_corr_better"]))
    #print(value_tuple_list)
    # lineaarinen korrelaatio rank korrelaatio ja MAE ja RMSE
    vmin = 0.0
    vmax = 1.0
    text = "Proportion of significantly beneficial correlations"
    cbar_label = "Proportion of beneficial correction"
    plot_map(radar_location[0], radar_location[1], value_tuple_list, text,vmin,vmax,cbar_label)

    value_tuple_list = []
    for k,v in results_overall.items():
        lat, lon = locations[k]
        value_tuple_list.append((lat,lon,v["kge_corr_better"]))
    #print(value_tuple_list)
    # lineaarinen korrelaatio rank korrelaatio ja MAE ja RMSE
    vmin = 0.0 
    vmax = 1.0
    text = "Proportion of beneficial KGE"
    cbar_label = "Benefit of correction"
    plot_map(radar_location[0], radar_location[1], value_tuple_list, text,vmin,vmax,cbar_label)

    value_tuple_list = []
    for k,v in results_overall.items():
        lat, lon = locations[k]
        value_tuple_list.append((lat,lon,v["kge_diff_larger_than_mp41"]))
    #print(value_tuple_list)
    # lineaarinen korrelaatio rank korrelaatio ja MAE ja RMSE
    vmin = -0.40 
    vmax = 0.40
    text = "Average beneficial KGE"
    cbar_label = "Benefit of correction"
    plot_map(radar_location[0], radar_location[1], value_tuple_list, text,vmin,vmax,cbar_label)

    vmin = 1.0
    vmax = -1.0
    value_tuple_list = []
    for k,v in results_overall.items():
        lat, lon = locations[k]
        value_tuple_list.append((lat,lon,v["avg_correlation_over_events_significant_for_both"]))
        vmin = min(vmin,v["avg_correlation_over_events_significant_for_both"])
        vmax = max(vmax,v["avg_correlation_over_events_significant_for_both"])
    #print(value_tuple_list)
    # lineaarinen korrelaatio rank korrelaatio ja MAE ja RMSE
    cbar_label = "Average correlation"
    text = "Average corrected correlations over events significant for both"
    plot_map(radar_location[0], radar_location[1], value_tuple_list, text,vmin,vmax,cbar_label)

    vmin = 1.0
    vmax = -1.0
    value_tuple_list = []
    for k,v in results_overall.items():
        #print(k,names[k])
        lat, lon = locations[k]
        value_tuple_list.append((lat,lon,v["RMSE_diff"]))
        vmin = min(vmin,v["RMSE_diff"])
        vmax = max(vmax,v["RMSE_diff"])
        #print(v["RMSE_diff"])
    #print(value_tuple_list)
    # lineaarinen korrelaatio rank korrelaatio ja MAE ja RMSE
    
    text = "Average benefit for RMSE"
    cbar_label = "Benefit of correction"
    plot_map(radar_location[0], radar_location[1], value_tuple_list, text,vmin,vmax, cbar_label)

    vmin = 1.0
    vmax = -1.0
    value_tuple_list = []
    for k,v in results_overall.items():
        lat, lon = locations[k]
        value_tuple_list.append((lat,lon,v["MAE_diff"]))
        vmin = min(vmin,v["MAE_diff"])
        vmax = max(vmax,v["MAE_diff"])
        
        print(v["MAE_diff"])
    #print(value_tuple_list)
    # lineaarinen korrelaatio rank korrelaatio ja MAE ja RMSE
    
    text = "Average benefit for MAE"
    cbar_label = "Benefit of correction"
    plot_map(radar_location[0], radar_location[1], value_tuple_list, text,vmin,vmax,cbar_label)
    filepath="/home/myllykos/Documents/programming/MEPS_advection_based_adjustment_of_radar_measurements/timeseries_plots"
    
    vmin = -0.2
    vmax = 0.2
    value_tuple_list = []
    print("MAE_relative_diff")
    for k,v in results_overall.items():
        lat, lon = locations[k]
        value_tuple_list.append((lat,lon,v["MAE_relative_diff"]))
        #vmin = min(vmin,v["MAE_relative_diff"])
        #vmax = max(vmax,v["MAE_relative_diff"])
        
        print(v["MAE_relative_diff"])
    print(value_tuple_list)
    # lineaarinen korrelaatio rank korrelaatio ja MAE ja RMSE
    
    text = "Average benefit for relative MAE"
    cbar_label = "Benefit of correction"
    plot_map(radar_location[0], radar_location[1], value_tuple_list, text,vmin,vmax,cbar_label)
    
    print("RMSE_relative_diff")
    vmin = -0.2
    vmax = 0.2
    value_tuple_list = []
    for k,v in results_overall.items():
        lat, lon = locations[k]
        value_tuple_list.append((lat,lon,v["RMSE_relative_diff"]))
        #vmin = min(vmin,v["RMSE_relative_diff"])
        #vmax = max(vmax,v["RMSE_relative_diff"])
        
        print(v["RMSE_relative_diff"])
    # lineaarinen korrelaatio rank korrelaatio ja MAE ja RMSE
    
    text = "Average benefit for relative RMSE"
    cbar_label = "Benefit of correction"
    plot_map(radar_location[0], radar_location[1], value_tuple_list, text,vmin,vmax,cbar_label)


    for k,v in results_overall.items():
        create_whole_timeseries_describing_plots(results_overall[k], k, filepath+'/'+names[k])


    for k,v in results_overall.items():
        print(k,v['corr_kge'])
        print(k,v['orig_kge'])
    
    import math


    def format_sig_figs(val, sig_figs=4):
        if val == 0:
            return "0"
        # Lasketaan tarvittavien desimaalien määrä merkitsevien numeroiden mukaan
        decimals = sig_figs - 1 - int(math.floor(math.log10(abs(val))))
        if decimals <= 0:
            return f"{round(val, decimals):.0f}"
        return f"{val:.{decimals}f}"


    def generate_latex_table(results_overall):
        # Vaihdetaan round-mode=figures (merkitsevät numerot)
        latex_code = r"""\begin{tabular}{|c|l|*{7}{S[round-mode=figures,round-precision=4,table-format=-1.6]|}}
        \hline
        \textbf{\#} & \textbf{Station name} & {$\Delta$\textbf{Rank correlation}} & {$\Delta$\textbf{Correlation}} & {$\Delta$\textbf{RMSE}} & {$\Delta$\textbf{MAE}} & {$\Delta$\textbf{Relative RMSE}} & {$\Delta$\textbf{Relative MAE}} & {$\Delta$\textbf{KGE}} \\
        \hline
        \hline
        """

        # Lisätään rivit taulukkoon
        for i, (station, values) in enumerate(results_overall.items(), start=1):
            rank_corr = format_sig_figs(values.get("rank_corr_diff", 0))
            corr = format_sig_figs(values.get("corr_diff", 0))
            rmse = format_sig_figs(values.get("RMSE_diff", 0))
            mae = format_sig_figs(values.get("MAE_diff", 0))
            rel_rmse = format_sig_figs(values.get("RMSE_relative_diff", 0))
            rel_mae = format_sig_figs(values.get("MAE_relative_diff", 0))
            kge = format_sig_figs(values.get("kge_diff_larger_than_mp41", 0))

            latex_code += (
                f"    {i} & {names[station].replace('_', ' ')} & "
                f"{rank_corr} & {corr} & {rmse} & "
                f"{mae} & {rel_rmse} & {rel_mae} & {kge} \\\\\n"
            )

        # Taulukon lopetus
        latex_code += r"""\hline
        \end{tabular}"""
        print(latex_code)
        return latex_code



    generate_latex_table(results_overall)

    print("corr_MAE")
    for k,v in results_overall.items():
        print(k,np.mean(v['corr_MAE']))
    print("orig_MAE")
    for k,v in results_overall.items():
        print(k,np.mean(v['orig_MAE']))
    
    print("corr_RMSE")
    for k,v in results_overall.items():
        print(k,np.mean(v['corr_RMSE']))
    print("orig_RMSE")
    for k,v in results_overall.items():
        print(k,np.mean(v['orig_RMSE']))


    # JAtka tästä sitten.
    print("corr_corr")
    for k,v in results_overall.items():
        corrcorr = np.array(v['corr_correlations'])
        corr_p = np.array(v['corr_corre_p']) < 0.01
        origcorr = np.array(v['orig_correlations'])
        orig_p = np.array(v['orig_corre_p']) < 0.01
        is_finite = np.isfinite(corrcorr) & np.isfinite(origcorr)
        print(k,np.mean(corrcorr[is_finite]))
    
    print("orig_corr")
    for k,v in results_overall.items():
        corrcorr = np.array(v['corr_correlations'])
        corr_p = np.array(v['corr_corre_p']) < 0.01
        origcorr = np.array(v['orig_correlations'])
        orig_p = np.array(v['orig_corre_p']) < 0.01
        is_finite = np.isfinite(corrcorr) & np.isfinite(origcorr)
        print(k,np.mean(origcorr[is_finite]))
    
    print("corr_rankcorr")
    
        
    for k,v in results_overall.items():
        rank_corrcorr = np.array(v['corr_rank_correlations'])
        rank_origcorr = np.array(v['orig_rank_correlations'])
        orig_rank_p = np.array(v['orig_rank_correlations_pvalue'])<0.01
        corr_rank_p = np.array(v['corr_rank_correlations_pvalue'])<0.01
        is_finite = np.isfinite(rank_corrcorr) & np.isfinite(rank_origcorr)
        
    
        print(k,np.mean(rank_corrcorr[is_finite]))
    print("orig_rankcorr")
    
    for k,v in results_overall.items():
        rank_corrcorr = np.array(v['corr_rank_correlations'])
        rank_origcorr = np.array(v['orig_rank_correlations'])
        orig_rank_p = np.array(v['orig_rank_correlations_pvalue'])<0.01
        corr_rank_p = np.array(v['corr_rank_correlations_pvalue'])<0.01
        is_finite = np.isfinite(rank_corrcorr) & np.isfinite(rank_origcorr)
        
    
        print(k,np.mean(rank_origcorr[is_finite]))

    value_tuple_list1 = []
    value_tuple_list2 = []
    value_tuple_list3 = []
    a = 1
    for k,v in results_overall.items():

        lat, lon = locations[k]
        corr_pbias = np.mean(v["average_corr_percent_bias"])
        orig_pbias = np.mean(v["average_orig_percent_bias"])
        
        value_tuple_list1.append((lat,lon,corr_pbias))
        value_tuple_list2.append((lat,lon,orig_pbias))
        value_tuple_list3.append((lat,lon,np.abs(orig_pbias)-np.abs(corr_pbias)))
        sig = 3
        diff = np.abs(orig_pbias) - np.abs(corr_pbias)
        print(f"{a} & {names[k].replace('_', ' ')} & {corr_pbias:.2f} & {orig_pbias:.2f} & {diff:.2f} \\\\")
        a+=1

    text = "Percent Bias for Corrected"
    cbar_label = "Percent Bias %"
    plot_map(radar_location[0], radar_location[1], value_tuple_list1, text,-100,100,cbar_label)


    text = "Percent Bias for Original"
    cbar_label = "Percent Bias %"
    plot_map(radar_location[0], radar_location[1], value_tuple_list2, text,-100,100,cbar_label)


    text = "Benefit for Percent Bias"
    cbar_label = "Average benefit"
    plot_map(radar_location[0], radar_location[1], value_tuple_list3, text,-20,20,cbar_label)

    # Initialize the LaTeX table headers
    latex_table = []
    latex_table.append(r"\begin{table}[h]")
    latex_table.append(r"\centering")
    # 6 columns: Index, Key, P-Prop (>0.01), KGE Prop (Events/N), Rank P-Prop (<0.01), Total Cases
    latex_table.append(r"\begin{tabular}{llcccc}")
    latex_table.append(r"\hline")
    latex_table.append(r"Index & Key (k) & Linear ($p<0.01$) & KGE orig > -0.41 & Rank ($p<0.01$) & ($N$) \\")
    latex_table.append(r"\hline")

    for index, (key, v) in enumerate(results_overall.items()):
        # ----------------------------------------------------
        # 1. Original P-Value Filter Metric
        # ----------------------------------------------------
        orig_p = np.array(v['orig_corre_p'])
        corr_p = np.array(v['corr_corre_p'])
        total_cases = len(orig_p)
        
        if total_cases == 0:
            proportion = 0.0
        else:
            matching_cases = np.sum((orig_p < 0.01) & (corr_p < 0.01))
            proportion = (matching_cases / total_cases)

        # ----------------------------------------------------
        # 2. KGE Event Proportion (Events vs N)
        # ----------------------------------------------------
        corr_kge = np.array(v.get('corr_kge', np.nan))
        orig_kge = np.array(v.get('orig_kge', np.nan))
        
        # Filter out NaNs and filter for orig_kge > -0.41
        valid_mask = ~(np.isnan(corr_kge) | np.isnan(orig_kge)) & (orig_kge > -0.41)
        kge_event_count = np.sum(valid_mask)
        
        if total_cases == 0:
            kge_proportion = 0.0
        else:
            kge_proportion = kge_event_count / total_cases

        # ----------------------------------------------------
        # 3. Rank Correlation Metrics
        # ----------------------------------------------------
        orig_rank_p = np.array(v.get('orig_rank_correlations_pvalue', [])) < 0.01
        corr_rank_p = np.array(v.get('corr_rank_correlations_pvalue', [])) < 0.01
        total_rank_cases = len(orig_rank_p)
        
        if total_rank_cases == 0:
            rank_proportion = 0.0
        else:
            matching_rank_cases = np.sum(orig_rank_p & corr_rank_p)
            rank_proportion = matching_rank_cases / total_rank_cases

        # ----------------------------------------------------
        # 4. Generate LaTeX Row
        # ----------------------------------------------------
        row = (
            f"{index+1} & {names[key].replace("_"," ")} & {proportion:.4f} & "
            f"{kge_proportion:.4f} & {rank_proportion:.4f} & {total_cases} \\\\"
        )
        latex_table.append(row)

    # Close the LaTeX table formatting
    latex_table.append(r"\hline")
    latex_table.append(r"\end{tabular}")
    latex_table.append(r"\caption{Proportions of valid correlation and KGE criteria alongside vector sizes across overall results.}")
    latex_table.append(r"\label{tab:overall_results_with_n}")
    latex_table.append(r"\end{table}")

    # Print the final LaTeX code
    print("\n".join(latex_table))

    a = 1 
    print("#,station,total aws overall,corr non filled overall, orig non filled overall, total timeslots overall")
    for k,v in results_overall.items():

        lat, lon = locations[k]
        print(a,names[k].replace("_", " "), v["total_aws_overall"], v["corr_non_filled_overall"], v["orig_non_filled_overall"], v["total_timeslots_overall"])
        a += 1
    print("moi")
        