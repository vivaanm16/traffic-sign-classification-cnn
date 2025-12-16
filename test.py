import cv2
import numpy as np
import os
import sys
import tensorflow as tf
import matplotlib.pyplot as plt

IMG_WIDTH = 30
IMG_HEIGHT = 30


model = tf.keras.models.load_model('my_model.keras')
image = cv2.imread("image1.png")
image = cv2.resize(image, (IMG_WIDTH, IMG_HEIGHT))
image = np.expand_dims(image, axis=0)

predictions = model.predict(image)
predicted_class = np.argmax(predictions, axis=1)
print(predicted_class)


