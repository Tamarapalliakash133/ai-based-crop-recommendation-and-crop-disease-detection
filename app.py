from flask import Flask, request, render_template
import pickle
from keras.models import load_model
from PIL import Image
import tensorflow as tf
import numpy as np
import math

model = pickle.load(open("akashh.pkl", "rb"))
stand = pickle.load(open("stand.pkl","rb"))
enco = pickle.load(open("enco.pkl","rb"))
seq_model = load_model("deep_data.keras")
class_names = ["Apple - Apple Scab",
               "Apple - Black Rot",
               "Apple - Cedar Apple Rust",
               "Apple - healthy",
               "Bell pepper - Bacterial Spot",
               "Cherry - Healthy",
               "Cherry - Powdere Mildew",
               "Corn(Maize) - Cercospora",
               "Corn(Maize) - Common Rust",
               "Corn(Maize) - Healthy",
               "Corn(Maize) - Northern Leaf Blight",
               "Grape - Black Rot",
               "Grape - Esca(Black Maesles)",
               "Grape - Healthy",
               "Grape - Leaf Blight",
               "Peach - Bacterial Spot",
               "Peach - Healthy",
               "Potato - Early Blight",
               "Potato - Healthy",
               "Potato - Late Blight",
               "Strawberry - Healthy",
               "Strawberry - Laef Scorch",
               "Tomato - Bacterial Spot",
               "Tomato - Early Blight",
               "Tomato - Healthy",
               "Tomato - Late Blight",
               "Tomato - Septoria Leaf Spot",
               "Tomato - Yellow Leaf Curl Virus"]

app = Flask(__name__)

@app.route("/",methods = ["GET"])
def scis():
    return render_template("proc.html")

@app.route("/text-data", methods=["POST"])
def rock():
    answer = None
    try:
        ph = float(request.form.get("ph"))
        N = float(request.form.get("nitro"))
        P = float(request.form.get("pho"))
        K = float(request.form.get("ko"))
        temp = float(request.form.get("temp"))
        humidity = float(request.form.get("humi"))
        rainfall = float(request.form.get("rain"))

        list_pred = [[ph,N,P,K,temp,humidity,rainfall]]
        list_pred1 = stand.transform(list_pred)
        pred = model.predict(list_pred1)[0]
        answer = enco.inverse_transform([pred])[0]

    except Exception as e:
         answer = str(e)

    return render_template("proc.html", answer=answer)

@app.route("/image-data",methods = ["POST"])
def stone():
    detect = None
    try:
        ima = request.files.get("image")
        if not ima:
            detect = "please upload file"
        else:
            imag = Image.open(ima)
            imag = imag.resize((128,128))
            imag = np.array(imag) / 255.0
            imag = np.expand_dims(imag,axis = 0)
            predict = seq_model.predict(imag)
            prob = np.max(predict)
            index = np.argmax(predict[0]) - 1
            if prob  < 0.7:
                 detect = "Sorry to say we can't detect the disease😞"
            else:
                detect = class_names[index]
    except Exception as e:
            detect = str(e)
    
    return render_template("proc.html",detect = detect)

    
if __name__ == "__main__":
    app.run(debug=True)
