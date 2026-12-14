import xarray as xr
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import numpy as np
import matplotlib.tri as mtri
import matplotlib.colors as mcolors
import datetime as dt
import matplotlib.cm as cm
# 1. Define standard radar thresholds for snow (dBZ / relative intensity)
lumi_rajat = [5, 10, 18, 26, 34, 42, 55]

# 2. Hex codes ranging from faint blue to deep purple, magenta, and white
# Index 0 is transparent (no snow).

lumi_hex = [
        "#00f5d4",    # 5-10 dBZ: Very light snow (Bright Cyan/Teal)
        "#00bbf9",    # 10-18 dBZ: Light snow (Vibrant Electric Blue)
        "#00f000",    # 18-26 dBZ: Moderate snow (Neon Green)
        "#fee440",    # 26-34 dBZ: Heavy snow (Bright Yellow)
        "#f15bb5",    # 34-42 dBZ: Severe blizzard (Vibrant Magenta/Pink)
        "#ff0055"     # > 42 dBZ: Extreme snow (Intense Neon Red)
    ]

# 1. Lue ODIM H5 -tiedostot
def load_radar(filepath):
    ds = xr.open_dataset(filepath, group="sweep_0", engine="odim")
    return ds

# 2. Muunna polar-koordinaatit kartan koordinaateiksi
import numpy as np
import wradlib as wrl

def polar_to_cartesian(radar_ds):

    moment = radar_ds.wrl.georef.georeference(
        crs=wrl.georef.get_default_projection()
    )

    lon_grid = moment.x.values
    lat_grid = moment.y.values
    print(moment.x.min().item(), moment.x.max().item())
    print(moment.y.min().item(), moment.y.max().item())
    return lon_grid, lat_grid

# 3. Piirrä tutkakuva ja sääasemat
def plot_radar_and_stations(radar_ds, stations, time):
    # Tarkistetaan, mikä muuttuja sisältää heijastavuuden
    data_var = "DBZH"  # Oletusarvo
    
    if "DBZH" not in radar_ds:
        if "reflectivity" in radar_ds:
            data_var = "reflectivity"
        elif "dBZ" in radar_ds:
            data_var = "dBZ"
        else:
            print("Heijastavuusmuuttujaa ei löytynyt. Käytettävät muuttujat:")
            print(list(radar_ds.data_vars))
            return
    
    data = radar_ds[data_var]
    map_crs = ccrs.TransverseMercator(
        central_longitude=27,
        central_latitude=0,
        false_easting=500000,
        false_northing=0,
        scale_factor=0.9996,
        globe=ccrs.Globe(ellipse='GRS80')
    )
    
    lat = radar_ds["latitude"].values
    lon = radar_ds["longitude"].values
    print(radar_ds)
    #radar_ds["HCLASS"].plot()
    #plt.show()
    # Muunnetaan polar-koordinaatit kartan koordinaateiksi
    lon_grid, lat_grid = polar_to_cartesian(radar_ds)
    data = radar_ds[data_var]
    lat = radar_ds["latitude"].values
    lon = radar_ds["longitude"].values
    print(radar_ds)
    #radar_ds["HCLASS"].plot()
    #plt.show()
    # Muunnetaan polar-koordinaatit kartan koordinaateiksi
    lon_grid, lat_grid = polar_to_cartesian(radar_ds)
    data = radar_ds["DBZH"].values.T  # Varmista, että data on (360, 500)
    data[data< -300] =  np.nan
    # Luodaan kartta
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(1, 1, 1, projection=map_crs)
    ax.set_extent([lon_grid.min()-1, lon_grid.max()+1, lat_grid.min()-1, lat_grid.max()+1])


    radar_x, radar_y = map_crs.transform_point(
        float(lon), float(lat), src_crs=ccrs.PlateCarree()
    )

    # Set a symmetric radius around the radar (e.g., 30,000 meters = 30 km)
    radius_m = 250000  

    ax.set_extent(
        [radar_x - radius_m, radar_x + radius_m, radar_y - radius_m, radar_y + radius_m],
        crs=map_crs
    )

    #ax.set_extent(
    #    #[24.4,25.45,64.4,64.95],
    #    [27.0,28.3,64.1,64.5],
    #    crs=ccrs.PlateCarree()
    #)
    # 1. Base radar layer (drawn first)
    data_base = data.copy()
    data_base[data_base > 150] = np.nan

    lumi_cmap = mcolors.ListedColormap(lumi_hex)
    lumi_norm = mcolors.BoundaryNorm(lumi_rajat, ncolors=lumi_cmap.N)

    pm = ax.pcolormesh(
        lon_grid,
        lat_grid,
        data_base.T,
        cmap=lumi_cmap,
        norm=lumi_norm,
        shading="auto",
        alpha=0.7,
        transform=ccrs.PlateCarree(),
        zorder=2
    )

    # 2. Black overlay layer (drawn AFTER base layer + WITH transform=ccrs.PlateCarree())
    black_cmap = mcolors.ListedColormap(['black'])
    masked_z_top = np.ma.masked_where(~(data.T > 150), data.T)

    pm_top = ax.pcolormesh(
        lon_grid,
        lat_grid,
        masked_z_top,
        cmap=black_cmap,
        shading="auto",
        transform=ccrs.PlateCarree(),
        zorder=3
    )

    data[data>150] = np.nan

    pm = ax.pcolormesh(
        lon_grid,
        lat_grid,
        data.T,                  # Keep 2D shape matching (lon_grid, lat_grid)
        cmap=lumi_cmap,
        norm=lumi_norm,
        shading="auto",          # Handles both cell-center and cell-edge coordinates
        alpha=0.7,
        transform=ccrs.PlateCarree()
    )
    
    cbar = fig.colorbar(
        pm, 
        ax=ax, 
        orientation='horizontal', 
        pad=0.06,          # Space between the bottom of the map and the colorbar
        fraction=0.045,    # Controls the thickness/scale of the colorbar
        extend='max',
        spacing='proportional'
    )

    
    # Configure labels to line up with your specific dBZ ticks
    cbar.set_ticks(lumi_rajat)
    cbar.set_ticklabels(['0','5', '10', '18', '26', '34', '42'])
    cbar.set_label('Reflectivity (dBZ)', color='black', weight='bold', labelpad=10)
    cbar.ax.tick_params(labelsize=10)

    # Lisätään sääasemat pisteinä
    station_lons, station_lats = zip(*stations)
    print(station_lats, station_lons)
    ax.scatter(
        station_lats,
        station_lons,
        color='red',
        s=50,
        label='Automatic weather stations',
        transform=ccrs.PlateCarree(),
        edgecolor='white',
        zorder=4
    )
    
    ax.set_aspect('equal')

    # Lisätään kartan ominaisuudet
    ax.add_feature(cfeature.COASTLINE, linewidth=0.5)
    ax.add_feature(cfeature.BORDERS, linestyle=':', linewidth=0.5)
    gl = ax.gridlines(draw_labels=True, linestyle='--', alpha=0.5)

    gl.top_labels = False      # Keep top clean for the title
    gl.right_labels = False    # Keep right edge clean
    gl.rotate_labels = False   # Keep text horizontal

    # Make the Lat/Lon labels smaller (e.g., 8 pt)
    gl.xlabel_style = {'size': 8, 'color': 'dimgray'}
    gl.ylabel_style = {'size': 8, 'color': 'dimgray'}
    plt.legend()
    plt.title("Corrected radar on {day}.{month}.{year}, at {hour}:{minute} UTC".format(day=time.day,month=time.month,year=time.year, hour=time.hour,minute=time.minute), fontsize=14, pad=20, y=1.02)
    plt.show()

if __name__ == '__main__':
    # --- 4. Aja scripti ---
    neljas = "2024/12/30/202412301520.h5"
    viides = "2024/12/16/202412160940.h5"
    base = "/mnt/athras/corrected_field/"
    radar_files = ["202412160940_radar.polar.fiuta.h5"]
    radar_files = ["202411210525.h5"]
    print(radar_files)
    locations = locations = {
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

    stations = list(locations.values())

    for file in radar_files:
        radar_ds = load_radar(file)
        time = dt.datetime.strptime(file[:12],"%Y%m%d%H%M")
        
        #time = dt.datetime.strptime(file[-15:-3],"%Y%m%d%H%M")
        print(time)
        plot_radar_and_stations(radar_ds, stations, time)