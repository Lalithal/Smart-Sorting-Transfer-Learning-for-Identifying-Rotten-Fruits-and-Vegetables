from flask import Flask, render_template, request
from tensorflow.keras.preprocessing import image
import tensorflow as tf
import numpy as np
import pickle
import os

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# 🔥 Load NEW VGG16 Model
model = tf.keras.models.load_model("fruit_vgg16_model.keras")

# 🔥 Load Class Indices (Generated during training)
with open("class_indices.pkl", "rb") as f:
    class_indices = pickle.load(f)

# Reverse dictionary (index → class name)
class_names = {v: k for k, v in class_indices.items()}

print("Class Mapping:", class_names)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/about")
def about():
    return render_template("about.html")


@app.route("/inspect")
def inspect():
    return render_template("inspect.html")


@app.route("/predict", methods=["POST"])
def predict():
    file = request.files["file"]

    if file:
        filepath = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
        file.save(filepath)

        # 🔥 VGG16 requires 224x224
        img = image.load_img(filepath, target_size=(224, 224))
        img_array = image.img_to_array(img)

        # Normalize same as training
        img_array = img_array.astype("float32") / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        # 🔥 Prediction
        prediction = model.predict(img_array)

        predicted_index = np.argmax(prediction[0])
        predicted_class = class_names[predicted_index]
        confidence = round(float(prediction[0][predicted_index]) * 100, 2)

        return render_template(
            "output.html",
            prediction=predicted_class,
            confidence=confidence,
            image_path=filepath
        )

    return "No file uploaded"


if __name__ == "__main__":
    app.run(debug=True)