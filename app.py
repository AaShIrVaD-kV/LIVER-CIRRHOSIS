from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np
import os

app = Flask(__name__)

BASE   = os.path.dirname(os.path.abspath(__file__))

# Always load the optimised RF (trained on raw unscaled data)
# rf_best.pkl  = optimised RandomForest  (uses RAW features, no scaling)
# rf_model.pkl = best overall model      (may be LR/GB — uses scaled features)
rf_model   = joblib.load(os.path.join(BASE, 'rf_best.pkl'))
scaler     = joblib.load(os.path.join(BASE, 'scaler.pkl'))

# ── Encoding maps (alphabetical LabelEncoder order used during training) ──────
HEPATOMEGALY_MAP = {'N': 0, 'Unknown': 1, 'Y': 2}
STATUS_MAP       = {'C': 0, 'CL': 1, 'D': 2}
EDEMA_MAP        = {'N': 0, 'S': 1, 'Unknown': 2, 'Y': 3}
SPIDERS_MAP      = {'N': 0, 'Unknown': 1, 'Y': 2}
ASCITES_MAP      = {'N': 0, 'Unknown': 1, 'Y': 2}

# TOP 13 FEATURES (in training order):
# Hepatomegaly, N_Days, Status, Albumin, Platelets,
# Edema, Spiders, Copper, Prothrombin, Bilirubin, Age, Ascites, SGOT

STAGE_LABELS = {1: 'Stage 1', 2: 'Stage 2', 3: 'Stage 3', 4: 'Stage 4'}
STAGE_DESC   = {
    1: 'Early stage – minimal liver damage. Regular monitoring recommended.',
    2: 'Mild progression – lifestyle changes and close follow-up advised.',
    3: 'Moderate stage – medical treatment intervention strongly recommended.',
    4: 'Advanced stage – immediate specialist medical attention required.'
}

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()

        hepatomegaly = HEPATOMEGALY_MAP.get(data.get('Hepatomegaly', 'Unknown'), 1)
        status       = STATUS_MAP.get(data.get('Status', 'C'), 0)
        edema        = EDEMA_MAP.get(data.get('Edema', 'Unknown'), 2)
        spiders      = SPIDERS_MAP.get(data.get('Spiders', 'Unknown'), 1)
        ascites      = ASCITES_MAP.get(data.get('Ascites', 'Unknown'), 1)

        # Raw (unscaled) feature array — RF is scale-invariant
        features = np.array([[
            hepatomegaly,                   # Hepatomegaly
            float(data['N_Days']),          # N_Days
            status,                         # Status
            float(data['Albumin']),         # Albumin
            float(data['Platelets']),       # Platelets
            edema,                          # Edema
            spiders,                        # Spiders
            float(data['Copper']),          # Copper
            float(data['Prothrombin']),     # Prothrombin
            float(data['Bilirubin']),       # Bilirubin
            float(data['Age']),             # Age
            ascites,                        # Ascites
            float(data.get('SGOT', 60.0)), # SGOT (default median ~60 if missing)
        ]])

        # RF uses raw features directly (no scaler needed)
        pred    = int(rf_model.predict(features)[0])
        proba   = rf_model.predict_proba(features)[0].tolist()
        classes = [int(c) for c in rf_model.classes_]

        return jsonify({
            'stage':         pred,
            'label':         STAGE_LABELS[pred],
            'description':   STAGE_DESC[pred],
            'probabilities': {str(c): round(p * 100, 1) for c, p in zip(classes, proba)}
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    app.run(debug=True)
