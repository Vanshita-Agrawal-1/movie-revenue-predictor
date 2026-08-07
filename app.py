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
    # Get JSON payload sent from JavaScript fetch API
    data = request.get_json()

    # Extract features from request
    budget = float(data['budget'])
    popularity = float(data['popularity'])
    runtime = float(data['runtime'])
    release_year = int(data['release_year'])
    release_month = int(data['release_month'])
    vote_count = float(data['vote_count'])

    # Structure into DataFrame matching training feature columns
    input_df = pd.DataFrame(
        [[
            budget,
            popularity,
            runtime,
            release_year,
            release_month,
            vote_count,
        ]],
        columns=[
            'budget',
            'popularity',
            'runtime',
            'release_year',
            'release_month',
            'vote_count',
        ],
    )

    # Make prediction
    prediction = model.predict(input_df)[0]

    # Return JSON response
    return jsonify({
        'status': 'success',
        'predicted_revenue': f'${prediction:,.2f}',
        'raw_value': float(prediction),
    })

  except Exception as e:
    return jsonify({'status': 'error', 'message': str(e)}), 400


if __name__ == '__main__':
  app.run(debug=True, port=5000)