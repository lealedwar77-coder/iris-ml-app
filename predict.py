import tensorflow as tf
import numpy as np

model = tf.keras.models.load_model("iris_model.h5")

print("IA de clasificación de flores Iris")

sepal_length = float(input("Sepal length: "))
sepal_width = float(input("Sepal width: "))
petal_length = float(input("Petal length: "))
petal_width = float(input("Petal width: "))

data = np.array([[sepal_length, sepal_width, petal_length, petal_width]])

prediction = model.predict(data)

classes = ["Setosa", "Versicolor", "Virginica"]

result = classes[np.argmax(prediction)]

print("La flor es:", result)