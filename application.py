import pickle
from flask import Flask, request, render_template
import numpy as np

application = Flask(__name__)
app = application

# Load Model
regressor_model = pickle.load(open('models/regressor.pkl', 'rb'))

# Home Route
@app.route('/')
def index():
    return render_template('home.html')


# Prediction Route
@app.route('/predictdata', methods=['GET', 'POST'])
def predict_datapoint():

    if request.method == "POST":

        MedInc = float(request.form['MedInc'])
        HouseAge = float(request.form['HouseAge'])
        AveRooms = float(request.form['AveRooms'])
        AveBedrms = float(request.form['AveBedrms'])
        Population = float(request.form['Population'])
        AveOccup = float(request.form['AveOccup'])
        Latitude = float(request.form['Latitude'])
        Longitude = float(request.form['Longitude'])

        data = np.array([[MedInc, HouseAge, AveRooms, AveBedrms,
                          Population, AveOccup, Latitude, Longitude]])

        prediction = regressor_model.predict(data)

        output = round(prediction[0], 2)

        return render_template(
            'home.html',
            price=output
        )

    return render_template('home.html')


if __name__ == "__main__":
    app.run(debug=True)