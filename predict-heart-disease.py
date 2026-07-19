import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2" #Hide tensorflow warnings

import tensorflow as tf
from tensorflow import keras
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

keras.utils.set_random_seed(42)

df = pd.read_csv("heart.csv")

print(df.shape)

print(df.head())

df.target.value_counts(normalize=True, dropna=False)