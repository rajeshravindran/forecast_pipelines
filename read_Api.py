import os
import requests
import pandas as pd
from dotenv import load_dotenv
import datetime
import numpy as np

load_dotenv()

eia_api_key = os.getenv('EIA_API_KEY')

api_url = "https://api.eia.gov/v2/"
api_path = "electricity/rto/region-data/"

get_request = api_url + api_path + "data/?frequency=hourly&data[0]=value"
get_request = get_request + "&api_key="+ eia_api_key

data = requests.get(get_request).json()

df = pd.DataFrame(data['response']['data'])

ts = df[["period","value"]].copy()
ts["period"] = pd.to_datetime(ts["period"])
ts = ts.sort_values("period")

ts = ts.rename(columns={"period":"ds", "value":"y"})
ts["unique_id"]=1
ts = ts[["unique_id","ds","y"]]
ts["y"] = pd.to_numeric(ts['y'])

os.environ['NIXTLA_ID_AS_COL'] = '1'

from statsforecast import StatsForecast

from statsforecast.models import(
    DynamicOptimizedTheta,
    SeasonalNaive,
    AutoARIMA,
    HoltWinters,
    MSTL
)

from utilsforecast.plotting import plot_series

auto_arima = AutoARIMA()
s_naive = SeasonalNaive(season_length=24)
theta = DynamicOptimizedTheta(season_length=24)

mstl1 = MSTL(
    season_length=[24,24*7],
    trend_forecaster=AutoARIMA(),
    alias="MSTL_ARIMA_TREND"
)

mstl2 = MSTL(
    season_length=[24,24*7],
    trend_forecaster=HoltWinters(),
    alias="MSTL_HOLT_TREND"
)

#combine models to a list
stats_models = [auto_arima,s_naive, theta, mstl1, mstl2]

sf = StatsForecast(
    models=stats_models,
    freq='h',
    fallback_model=AutoARIMA(),
    n_jobs=-1
)

#TRAIN TEST SPLIT
test_length = 5
train_end = datetime.datetime.now() - datetime.timedelta(hours=test_length)
print (train_end)

train = ts[ts["ds"] <= train_end]
test = ts[ts["ds"] > train_end]

print(f"Train size: {len(train)}")
print(f"Test size: {len(test)}")

#plot_series(train, engine="plotly").show()
#plot_series(test, engine="plotly").show()

forecast_stats = sf.forecast(df=train, h=72, level=[95])

p=sf.plot(test, forecast_stats, engine="plotly",level=[95])
p.update_layout(height=400)
#p.show()

#model evaluation
def mape(y,yhat):
    mape = np.mean(abs(y-yhat)/y)
    return mape

def rmse(y,yhat):
    rmse = (np.mean((y-yhat)**2))**0.5
    return rmse

def coverage(y,lower,upper):
    coverage = sum((y<=upper) & (y>=lower))/len(y)
    return coverage

fc = forecast_stats.merge(test, how="left", on="ds")
fc_performance = None


for i in [str(m) for m in stats_models]:
    m = mape(y=fc["y"], yhat=fc[i])
    r = rmse(y=fc["y"], yhat=fc[i])
    c = coverage(y=fc["y"], lower=fc[i + "-lo-95"], upper = fc[i + "-hi-95"])
    perf = {
        "model":i,
        "mape":m,
        "rmse":r,
        "coverage":c
    }
    if fc_performance is None:
        fc_performance = pd.DataFrame([perf])
    else:
        fc_performance = pd.concat([fc_performance,pd.DataFrame([perf])])

fc_performance.reset_index(drop=True, inplace=True)

print(fc_performance.sort_values("rmse"))






