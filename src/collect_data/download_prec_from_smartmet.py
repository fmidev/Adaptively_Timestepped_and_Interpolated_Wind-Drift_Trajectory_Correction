#http://smartmet.fmi.fi/timeseries?
# format=ascii&timeformat=sql&starttime=202406010000&
# endtime=202406301800&timestep=1h&fmisid=101268&
# producer=observations_fmi&tz=gmt&precision=double&
# param=time,WSP_PT10M_AVG,WD_PT10M_AVG,WG_PT1H_MAX,TA_PT1M_AVG,TD_PT1M_AVG,TA_PT12H_MAX,TA_PT12H_MIN&
# levels=0&separator=

#http://smartmet.fmi.fi/timeseries?
# precision=double&timestep=data&param=utctime,fmisid,
# stationname,stationlat,stationlon,distance,TA_PT1H_AVG&
# producer=observations_fmi&latlon=60.1757,24.9336&
# starttime=2018-05-14T00:00:00&endtime=2018-05-15T00:00:00&tz=UTC&format=debug


fmisids_UTA = [
    101851,
    101705,
    101743,
    101726,
    101773,
    101756,
    101690,
    101805,
    101826,
    101885,
    101603,
    101920,# Tämä nykyään lakkautettu, mutta löytyy aineistosta
    101873,
    101800,
    101776,
    101572,
    107113,
    108040,
    101537,
    101831,
    101787,
    126736
]
fmisids_NUR = [
    101773, 101756, 101603, 101636, 101609, 107113, 126736, 101725,
    101726, 101831, 101570, 101826, 101572, 101608, 101586, 101580,
    101651, 101628, 101581, 101800, 101705, 101421, 101537
]


fmisids = fmisids_UTA
#latlons = latlons_PET
#years = [2024]
#EI tuulta 101317 Juupajoki Hyytiälä,101555 Vesanto kirkonkylä,101367 Joutsa Savenaho,101520 Ähtäri Inha 
# Suureet: keskituulen nopeus, puuskanopeus,

#url = "http://smartmet.fmi.fi/download?
# producer=harmonie_skandinavia_mallipinta&
# bbox=15,58,45,70&param=temperature,WindVMS,WindUMS&
# timestep=60&levels=18,19,20,21,22,23,24,25,26,27,28,
# 29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,
# 46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,
# 63,64,65&timesteps=9&format=grib2"
    
import os
import requests

def download_file_as_temp(name):
    #alku 2024","11","21
    # loppu 2025 3 27
    url = ("http://smartmet.fmi.fi/timeseries?precision=double&timestep=data&param=utctime,TA_PT10M_AVG,PRI_PT10M_AVG,SND_PT1M_INSTANT,WAWA_PT10M_RANK&producer=observations_fmi&fmisid="+
        str(name)+
        "&starttime=2024-11-19T00:00:00&endtime=2025-03-28T00:00:00&tz=UTC&format=csv")
    os.makedirs('locs/', exist_ok=True)


    temp_path = 'locs/'+str(name)+'.csv'

    if os.path.exists(temp_path):
        print("file "+ temp_path + "exists. Skipping")
        return
    try:
        response = requests.get(url, stream=True)
        if response.status_code == 200:
            with open(temp_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
            
            print("File downloaded and saved")
    
    except Exception as e:
        if os.path.exists(temp_path):
            os.remove(temp_path)
        print("An error occurred during download or saving:", str(e))


if __name__ == '__main__':
    for name in fmisids:
        download_file_as_temp(name)