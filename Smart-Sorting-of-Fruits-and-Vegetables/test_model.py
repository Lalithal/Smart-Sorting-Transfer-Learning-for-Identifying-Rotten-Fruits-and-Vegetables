import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import pickle

# Load model
model = tf.keras.models.load_model("healthy_vs_rotten.keras")

# Load class indices
with open("class_indices.pkl", "rb") as f:
    class_indices = pickle.load(f)

class_names = dict((v, k) for k, v in class_indices.items())

# Folder containing test images
test_folder = "test_images"   # create this folder and put images inside

for img_name in os.listdir(test_folder):

    img_path = os.path.join(test_folder, img_name)

    img = image.load_img(img_path, target_size=(224,224))
    img_array = image.img_to_array(img)
    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)

    predicted_index = np.argmax(prediction)
    predicted_class = class_names[predicted_index]
    confidence = prediction[0][predicted_index] * 100

    print("\nImage:", img_name)
    print("Predicted:", predicted_class)
    print("Confidence:", f"{confidence:.2f}%")
