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

    # --- BUSINESS LOGIC GUARDRAIL ---
    # If budget is $0 or unrealistically low, return $0 revenue directly
    if budget <= 10000:
      return jsonify({
          'status': 'success',
          'predicted_revenue': '$0.00',
          'raw_value': 0.0,
      })

    # Prepare DataFrame for model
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

    prediction = model.predict(input_df)[0]

    # Ensure model prediction is never negative
    prediction = max(0, prediction)

    return jsonify({
        'status': 'success',
        'predicted_revenue': f'${prediction:,.2f}',
        'raw_value': float(prediction),
    })

  except Exception as e:
    return jsonify({'status': 'error', 'message': str(e)}), 400

if __name__ == '__main__':
  app.run(debug=True, port=5000)