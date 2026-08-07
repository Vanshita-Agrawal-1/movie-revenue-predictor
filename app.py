from flask import Flask, jsonify, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)

# Load your pre-trained model
model = joblib.load('model.pkl')


@app.route('/')
def home():
  # Render the main HTML interface
  return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
  try:
    data = request.get_json()

    budget = float(data['budget'])
    popularity = float(data['popularity'])
    runtime = float(data['runtime'])
    release_year = int(data['release_year'])
    release_month = int(data['release_month'])
    vote_count = float(data['vote_count'])

    # --- GUARDRAIL HERE ---
    if budget <= 10000:
      return jsonify({
          'status': 'success',
          'predicted_revenue': '$0.00',
          'raw_value': 0.0,
      })

if __name__ == '__main__':
  app.run(debug=True, port=5000)