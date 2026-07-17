# --- Cell 1 ---
import pandas as pd
import random
import os
import numpy as np

from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression

from sklearn.model_selection import train_test_split

import seaborn as sns
import matplotlib as mpl
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split

from sklearn.metrics import mean_absolute_error


# --- Cell 2 ---
import random
import pandas as pd
import numpy as np
import seaborn as sns


# --- Cell 3 ---
from sklearn.ensemble import ExtraTreesRegressor


# --- Cell 4 ---
le = LabelEncoder()


# --- Cell 5 ---
from google.colab import drive
drive.mount('/content/gdrive/')


# --- Cell 6 ---
def seed_everything(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)

seed_everything(42) # Seed 고정


# --- Cell 7 ---
!unzip -qq "/content/gdrive/MyDrive/풍력 대회.zip"


# --- Cell 8 ---
train = pd.read_csv('./train.csv')
test = pd.read_csv('./test.csv')


# --- Cell 9 ---
train


# --- Cell 10 ---
test


# --- Cell 11 ---
train.info()


# --- Cell 12 ---
test.info()


# --- Cell 15 ---
sns.boxplot(x='pressure', data=train)


# --- Cell 16 ---
sns.boxplot(x='pressure', data=test)


# --- Cell 18 ---
index_1 = train[train['pressure'] <=850].index
for i in index_1:
  train['pressure'][i] = 1016.152817
index_1 = test[test['pressure'] <=850].index
for i in index_1:
  test['pressure'][i] = 1016.152817


index_1 = train[train['pressure'] >=1100].index
for i in index_1:
  train['pressure'][i] = 1016.152817

index_2 = test[test['pressure'] >=1200].index
for i in index_2:
  test['pressure'][i] = 1016.152817


# --- Cell 21 ---
#대기밀도
import math

def air_density(pressure, temperature, relative_humidity):
    """
    Calculate air density in kg/m^3 given pressure in Pa, temperature in K, and relative humidity as a fraction.
    """
    # Calculate saturation vapor pressure
    e_s = 6.1078 * 10 ** ((7.5 * temperature) / (temperature + 237.3))
    # Calculate vapor pressure
    e = relative_humidity * e_s
    # Calculate dry air pressure
    p_dry = pressure - e
    # Calculate air density
    rho = (p_dry / (287.058 * temperature)) + ((e / (287.058 * temperature)) * (1 - 0.378 * (e / p_dry)))
    return rho
  
train['air_density'] = 0.0
test['air_density'] = 0.0

for i in range(19275):
  train['air_density'][i] = air_density(train['pressure'][i],train['temperature'][i],train['humidity'][i])
for i in range(19275):
  test['air_density'][i] = air_density(test['pressure'][i],test['temperature'][i],test['humidity'][i])


# --- Cell 23 ---
#절대습도

def calculate_absolute_humidity(wind_speed, wind_direction, temperature, pressure, humidity):

    # Calculate dew point temperature
    T = temperature
    RH = 0.5  # Assuming relative humidity of 50%
    a = 17.27
    b = 237.7
    alpha = ((a * T) / (b + T)) + math.log(RH)
    dew_point = (b * alpha) / (a - alpha)

    # Calculate saturation vapor pressure
    e_s = 6.112 * math.exp((17.67 * dew_point) / (dew_point + 243.5))

    # Calculate actual vapor pressure
    e_a = e_s * (humidity / 100)

    # Calculate absolute humidity
    R_d = 287.058  # Specific gas constant for dry air
    R_v = 461.495  # Specific gas constant for water vapor
    T_K = temperature + 273.15  # Temperature in Kelvin
    e_a_Pa = e_a * 100  # Convert vapor pressure to Pascals
    rho_d = (pressure * 100) / (R_d * T_K)  # Density of dry air in kg/m^3
    rho_v = (e_a_Pa / (R_v * T_K))  # Density of water vapor in kg/m^3
    absolute_humidity = (rho_v / (rho_d + rho_v)) * 1000  # Absolute humidity in g/m^3

    return absolute_humidity



train['absolute_humidity'] = 0.0
test['absolute_humidity'] = 0.0


for i in range(19275):
  train['absolute_humidity'][i] = calculate_absolute_humidity(train['wind_speed'][i],train['wind_direction'][i],train['temperature'][i],train['pressure'][i],train['humidity'][i])

for i in range(19275):
  test['absolute_humidity'][i] = calculate_absolute_humidity(test['wind_speed'][i],test['wind_direction'][i],test['temperature'][i],test['pressure'][i],test['humidity'][i])


# --- Cell 25 ---
#공기분압
def calculate_air_pressure(pressure, temperature, relative_humidity):
    R_d = 287.058  # Specific gas constant for dry air
    R_v = 461.495  # Specific gas constant for water vapor
    T_K = temperature + 273.15  # Temperature in Kelvin

    # Calculate saturation vapor pressure
    T_C = temperature  # Temperature in Celsius
    e_s = 6.112 * math.exp((17.67 * T_C) / (T_C + 243.5))

    # Calculate actual vapor pressure
    e = e_s * (relative_humidity / 100)

    # Calculate air density
    rho_d = (pressure * 100) / (R_d * T_K)  # Density of dry air in kg/m^3
    rho_v = (e * 100) / (R_v * T_K)  # Density of water vapor in kg/m^3
    rho = rho_d + rho_v  # Total density of air in kg/m^3

    # Calculate air pressure
    air_pressure = rho * R_d * T_K / 100  # Air pressure in hPa

    return air_pressure

train['air_pressure'] = 0.0
test['air_pressure'] = 0.0


for i in range(19275):
  train['air_pressure'][i] = calculate_air_pressure(train['pressure'][i],train['temperature'][i],train['humidity'][i])

for i in range(19275):
  test['air_pressure'][i] = calculate_air_pressure(test['pressure'][i],test['temperature'][i],test['humidity'][i])


# --- Cell 27 ---
 # X는 독립변수이므로 종속변수를 제거합니다. 또한 target 이외의 분석에 활용하지 않는 데이터(id)를 제거합니다.
train_x = train.drop(columns=['id', 'target'])
 # y는 종속변수로 값을 설정합니다.
train_y = train['target']

# train에서와 마찬가지로 분석에 활용하지 않는 데이터(id)를 제거합니다.
test_x = test.drop(columns=['id'])

le = LabelEncoder()
le = le.fit(train_x['snowing'])
train_x['snowing'] = le.transform(train_x['snowing'])

for label in np.unique(test_x['snowing']):
    if label not in le.classes_:
        le.classes_ = np.append(le.classes_, label)
    test_x['snowing'] = le.transform(test_x['snowing'])
print('Done.')


# --- Cell 29 ---
from sklearn.preprocessing import MaxAbsScaler

scaler = MaxAbsScaler()
scaler.fit(train_x)
transformed_train_X = scaler.transform(train_x)
transformed_test_X = scaler.transform(test_x)




# --- Cell 31 ---
!pip install optuna


# --- Cell 32 ---
import optuna
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

# 데이터 로드 및 전처리 (X_train, X_valid, y_train, y_valid)

def objective(trial):
    n_estimators = trial.suggest_int('n_estimators', 100, 1000, 10)
    max_depth = trial.suggest_int('max_depth', 1, 50, 1)
    min_samples_split = trial.suggest_int('min_samples_split', 2, 30)
    bootstrap = trial.suggest_categorical('bootstrap', [True, False])
    

    model = ExtraTreesRegressor(
        n_estimators=n_estimators,
         min_samples_split=min_samples_split,
        max_depth=max_depth,
        bootstrap=bootstrap,
        random_state=42
    )
    
    model.fit(X_train, y_train)
    preds = model.predict(X_valid)
    score = mean_absolute_error(y_valid, preds)
    return score

X_train, X_valid, y_train, y_valid = train_test_split(train_x, train_y, test_size = 0.2)

study = optuna.create_study(direction='minimize')
study.optimize(objective, n_trials=150)

print('Number of finished trials:', len(study.trials))
print('Best trial:', study.best_trial.params)
print('Best score:', study.best_value)


# --- Cell 37 ---
from sklearn.ensemble import ExtraTreesRegressor
from sklearn import metrics
params ={'n_estimators': 400, 'max_depth': 30, 'min_samples_split': 2, 'bootstrap': False}
model = ExtraTreesRegressor(**params)
model.fit(transformed_train_X, train_y)

# 테스트 데이터에 대한 예측
preds = model.predict(transformed_test_X)
print('Done.')
submit = pd.read_csv('./sample_submission.csv')

submit['target'] = preds
submit.head()

submit.to_csv('./  MaxAbsScaler().csv', index=False)

