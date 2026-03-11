import tkinter as tk
import tensorflow as tf
import numpy as np

import sys
import os

if getattr(sys, 'frozen', False):
    base_path = sys._MEIPASS
else:
    base_path = os.path.abspath(".")

model_path = os.path.join(base_path, "iris_model.h5")

model = tf.keras.models.load_model(model_path)
classes = ["Setosa", "Versicolor", "Virginica"]

def predict():
    sl = float(entry_sl.get())
    sw = float(entry_sw.get())
    pl = float(entry_pl.get())
    pw = float(entry_pw.get())

    data = np.array([[sl, sw, pl, pw]])
    prediction = model.predict(data)

    result = classes[np.argmax(prediction)]

    label_result.config(text="Resultado: " + result)

window = tk.Tk()
window.title("Clasificador de Flores Iris")

tk.Label(window, text="Sepal length").pack()
entry_sl = tk.Entry(window)
entry_sl.pack()

tk.Label(window, text="Sepal width").pack()
entry_sw = tk.Entry(window)
entry_sw.pack()

tk.Label(window, text="Petal length").pack()
entry_pl = tk.Entry(window)
entry_pl.pack()

tk.Label(window, text="Petal width").pack()
entry_pw = tk.Entry(window)
entry_pw.pack()

tk.Button(window, text="Predecir", command=predict).pack()

label_result = tk.Label(window, text="Resultado:")
label_result.pack()

window.mainloop()