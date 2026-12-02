import matplotlib.pyplot as plt
import pandas as pd
import numpy as np


emg = pd.read_csv('./results/hdsemg_sinais_dpn_seed1_8x4.csv')
plt.figure()
plt.plot(emg['tempo_s'], emg['E_0_0_uV'])
plt.show()
