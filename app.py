from flask import Flask, render_template, request, session, redirect, url_for
from flask_sqlalchemy import SQLAlchemy
from flask_login import UserMixin, login_user, logout_user, LoginManager, login_required, current_user
from werkzeug.utils import secure_filename
import os
import numpy as np
import tensorflow as tf
import cv2
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model, Model
from tensorflow.keras.preprocessing import image
from dotenv import load_dotenv
load_dotenv()

from tensorflow.compat.v1 import ConfigProto, InteractiveSession
config = ConfigProto()
config.gpu_options.per_process_gpu_memory_fraction = 0.2
config.gpu_options.allow_growth = True
tf_session = InteractiveSession(config=config)

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY")

app.config['SQLALCHEMY_DATABASE_URI'] = os.environ.get("DATABASE_URL")

db = SQLAlchemy(app)

login_manager = LoginManager(app)
login_manager.login_view = 'login'

class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(100), unique=True, nullable=False)
    email = db.Column(db.String(100), unique=True, nullable=False)
    password = db.Column(db.String(100), unique=True, nullable=False)

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

@app.route("/")
def home():
    return render_template("home.html")

@app.route("/menu")
@login_required
def menu():
    return render_template("menu.html", username=current_user.username)

@app.route("/signup", methods=['POST', 'GET'])
def signup():
    if request.method == 'POST':
        username = request.form.get("username")
        email = request.form.get("email")
        password = request.form.get("password")
        user = User.query.filter_by(email=email).first()
        if user:
            return render_template("signup.html", a="Email Already Exists")
        db.engine.execute(f"INSERT INTO `user`(`username`,`email`,`password`) VALUES('{username}','{email}','{password}')")
        return render_template("login.html")
    return render_template("signup.html")

@app.route("/login", methods=['POST', 'GET'])
def login():
    if request.method == 'POST':
        email = request.form.get("email")
        password = request.form.get("password")
        user = User.query.filter_by(email=email, password=password).first()
        if user and password:
            login_user(user)
            session['username'] = user.username
            return redirect(url_for('menu'))
        else:
            return render_template("login.html", a="Invalid Username & Password")
    return render_template("login.html")

@app.route('/know_about_deepFake.html')
def know_about_deepfake():
    return render_template('know_about_deepFake.html')

@app.route('/know_history.html')
def know_history():
    return render_template('know_history.html')

# Load Deepfake Detection Model
MODEL_PATH = 'modell.h5'
model = load_model(MODEL_PATH)

# Grad-CAM Functions
def get_gradcam_heatmap(model, img_path, last_conv_layer_name='block5_conv3', pred_index=None):
    img = image.load_img(img_path, target_size=(300, 300))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array /= 255.0

    grad_model = Model([model.inputs], [model.get_layer(last_conv_layer_name).output, model.output])

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        if pred_index is None:
            pred_index = tf.argmax(predictions[0])
        class_channel = predictions[:, pred_index]

    grads = tape.gradient(class_channel, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
    return heatmap.numpy()

def save_gradcam_overlay(img_path, heatmap, output_path='static/gradcam_result.jpg', alpha=0.4):
    img = cv2.imread(img_path)
    img = cv2.resize(img, (300, 300))
    heatmap = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    superimposed_img = heatmap * alpha + img
    cv2.imwrite(output_path, superimposed_img)

def model_predict(img_path, model):
    img = image.load_img(img_path, target_size=(300, 300))
    x = image.img_to_array(img)
    x = x / 255.0
    x = np.expand_dims(x, axis=0)
    preds = model.predict(x)
    return preds[0][0]

@app.route("/prediction", methods=['POST', 'GET'])
def prediction():
    return render_template("prediction.html")

@app.route('/predict', methods=['GET', 'POST'])
def upload():
    if request.method == 'POST':
        f = request.files['file']

        basepath = os.path.dirname(__file__)
        filename = secure_filename(f.filename)

        # Create static/uploads/ path
        static_folder = os.path.join(basepath, 'static')
        upload_static_folder = os.path.join(static_folder, 'uploads')
        os.makedirs(upload_static_folder, exist_ok=True)

        #  Save uploaded image inside static/uploads/
        file_path = os.path.join(upload_static_folder, filename)
        f.save(file_path)

        # Predict
        score = model_predict(file_path, model)
        result = "Real Face Detected" if score >= 0.5 else "Fake Face Detected"
        # Save prediction and score to session
        session['prediction'] = result
        session['score'] = round(score * 100, 2)  # as percentage
        session['filename'] = filename

        #dynamically choode Grad Cam layer 
        if result.startswith('Real'):
            selected_layer = 'top_conv'
        else:
            selected_layer = 'block5_conv3'

        print(f"Prediction: {result}, using Grad-CAM Layer: {selected_layer}")

        # Grad-CAM
        heatmap = get_gradcam_heatmap(model, file_path, last_conv_layer_name=selected_layer)
        save_gradcam_overlay(file_path, heatmap)

        #  Save data to session
        session['prediction'] = result
        session['filename'] = filename
        session['score'] = round(score * 100, 2)
        return redirect(url_for('result'))
    return None


@app.route('/result')
def result():
    prediction = session.get('prediction')
    score = session.get('score')
    filename = session.get('filename')

    # Explain why it was classified
    if prediction.startswith('Real'):
        explanation = "The model focused on natural facial features and found no artifacts or inconsistencies."
    else:
        explanation = "The model detected inconsistencies typical of deepfakes, such as irregular facial textures or unnatural lighting."



    return render_template(
        'result.html',
        prediction=prediction,
        score=score,
        reason=explanation,
        original_path='static/uploads/' + filename,  # ✅ This will now be publicly accessible
        heatmap_path='static/gradcam_result.jpg',
        download_link='static/gradcam_result.jpg'
    )

if __name__ == "__main__":
    app.run(debug=True, use_reloader=True)
