from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import os
from werkzeug.utils import secure_filename
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from models.ml_pipeline import (
    load_dataset, train, predict_single, predict_all_models,
    get_confusion_matrix, generate_insights, state
)

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'dataset'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max
ALLOWED_EXTENSIONS = {'csv'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/')
def index():
    return render_template('index.html')


# ── Dataset Upload ─────────────────────────────────────────────────────────────
@app.route('/upload', methods=['POST'])
def upload():
    try:
        if 'file' not in request.files:
            return jsonify({'success': False, 'error': 'No file provided'})
        f = request.files['file']
        if not f or not allowed_file(f.filename):
            return jsonify({'success': False, 'error': 'Only CSV files are allowed'})

        filename = secure_filename(f.filename)
        save_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
        f.save(save_path)

        df = pd.read_csv(save_path)
        has_class = 'class' in df.columns
        preview = df.head(5).to_dict(orient='records')

        return jsonify({
            'success': True,
            'filename': filename,
            'rows': len(df),
            'columns': df.columns.tolist(),
            'has_class': has_class,
            'preview': preview,
            'saved_path': save_path,
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})


# ── Training ───────────────────────────────────────────────────────────────────
@app.route('/train', methods=['POST'])
def train_route():
    try:
        body = request.get_json(silent=True) or {}
        csv_path = body.get('csv_path', 'dataset/land_cover_data.csv')

        df, total = load_dataset(csv_path)
        s = train(df)
        s['total_samples'] = total

        accs_pct = {k: round(v * 100, 2) for k, v in s['accuracies'].items()}
        feat_imp = {
            model: {f: round(v * 100, 2) for f, v in imp.items()}
            for model, imp in s['feature_importance'].items()
        }

        return jsonify({
            'success': True,
            'accuracies': accs_pct,
            'best_model': s['best_model'],
            'total_data': total,
            'feature_names': s['feature_names'],
            'feature_importance': feat_imp,
            'class_labels': s['class_labels'],
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})


# ── Evaluate CSV (Evaluation Mode) ────────────────────────────────────────────
@app.route('/evaluate_csv', methods=['POST'])
def evaluate_csv():
    """Run a labeled CSV through all trained models and return metrics."""
    try:
        if not state['trained']:
            return jsonify({'success': False, 'error': 'Models not trained yet'})
        body = request.get_json(silent=True) or {}
        csv_path = body.get('csv_path', '')
        model_name = body.get('model', state['best_model'])
        if not csv_path or not os.path.exists(csv_path):
            return jsonify({'success': False, 'error': 'CSV path not found'})
        df = pd.read_csv(csv_path).dropna()
        if 'class' not in df.columns:
            return jsonify({'success': False, 'error': "CSV must have a 'class' column for evaluation"})
        missing = [f for f in state['feature_names'] if f not in df.columns]
        if missing:
            return jsonify({'success': False, 'error': f"Missing columns: {missing}"})
        X = df[state['feature_names']].values
        y_true = df['class'].tolist()
        results = {}
        for name, clf in state['models'].items():
            Xp = X.copy()
            if name in state['scalers']:
                Xp = state['scalers'][name].transform(Xp)
            y_pred = clf.predict(Xp).tolist()
            acc = round(accuracy_score(y_true, y_pred) * 100, 2)
            labels = sorted(set(y_true))
            cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()
            results[name] = {'accuracy': acc, 'predictions': y_pred, 'cm': cm, 'labels': labels}
        primary = results[model_name]
        table_rows = [
            {'index': i + 1, 'actual': y_true[i], 'predicted': primary['predictions'][i],
             'match': y_true[i] == primary['predictions'][i]}
            for i in range(min(20, len(y_true)))
        ]
        return jsonify({
            'success': True, 'results': results,
            'model': model_name, 'table': table_rows, 'total': len(y_true),
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})


# ── Predict CSV (Prediction Mode) ──────────────────────────────────────────────
@app.route('/predict_csv', methods=['POST'])
def predict_csv():
    """Run an unlabeled CSV through the selected model and return predictions."""
    try:
        if not state['trained']:
            return jsonify({'success': False, 'error': 'Models not trained yet'})
        body = request.get_json(silent=True) or {}
        csv_path = body.get('csv_path', '')
        model_name = body.get('model', state['best_model'])
        if not csv_path or not os.path.exists(csv_path):
            return jsonify({'success': False, 'error': 'CSV path not found'})
        df = pd.read_csv(csv_path).dropna()
        if 'class' in df.columns:
            df = df.drop('class', axis=1)
        missing = [f for f in state['feature_names'] if f not in df.columns]
        if missing:
            return jsonify({'success': False, 'error': f"Missing columns: {missing}"})
        X = df[state['feature_names']].values
        clf = state['models'][model_name]
        if model_name in state['scalers']:
            X = state['scalers'][model_name].transform(X)
        predictions = clf.predict(X).tolist()
        from collections import Counter
        dist = dict(Counter(predictions))
        table_rows = [{'index': i + 1, 'predicted': predictions[i]} for i in range(len(predictions))]
        return jsonify({
            'success': True, 'model': model_name,
            'predictions': predictions, 'table': table_rows,
            'distribution': dist, 'total': len(predictions),
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})


# ── Change Detection ───────────────────────────────────────────────────────────
@app.route('/change_detection', methods=['POST'])
def change_detection():
    """Predict on two CSVs (past + current) and compute per-class growth."""
    try:
        if not state['trained']:
            return jsonify({'success': False, 'error': 'Models not trained yet'})

        body = request.get_json(silent=True) or {}
        past_path    = body.get('past_path', '')
        current_path = body.get('current_path', '')
        model_name   = body.get('model', state['best_model'])

        for label, path in [('Past', past_path), ('Current', current_path)]:
            if not path or not os.path.exists(path):
                return jsonify({'success': False, 'error': f'{label} CSV path not found'})

        def predict_distribution(csv_path):
            df = pd.read_csv(csv_path).dropna()
            if 'class' in df.columns:
                df = df.drop('class', axis=1)
            missing = [f for f in state['feature_names'] if f not in df.columns]
            if missing:
                raise ValueError(f"Missing columns: {missing}")
            X = df[state['feature_names']].values
            clf = state['models'][model_name]
            if model_name in state['scalers']:
                X = state['scalers'][model_name].transform(X)
            preds = clf.predict(X).tolist()
            from collections import Counter
            return dict(Counter(preds)), len(preds)

        past_dist,    past_total    = predict_distribution(past_path)
        current_dist, current_total = predict_distribution(current_path)

        # Union of all classes seen in either dataset
        all_classes = sorted(set(list(past_dist.keys()) + list(current_dist.keys())))

        growth = {}
        for cls in all_classes:
            p = past_dist.get(cls, 0)
            c = current_dist.get(cls, 0)
            diff = c - p
            growth[cls] = {
                'past':    p,
                'current': c,
                'diff':    diff,
                'trend':   'increase' if diff > 0 else ('decrease' if diff < 0 else 'stable'),
            }

        # Insights
        sorted_growth = sorted(growth.items(), key=lambda x: x[1]['diff'], reverse=True)
        most_increased = sorted_growth[0]
        most_decreased = sorted_growth[-1]

        insights = []
        if most_increased[1]['diff'] > 0:
            cls = most_increased[0]
            val = most_increased[1]['diff']
            insights.append({
                'type': 'increase',
                'icon': 'fa-arrow-trend-up',
                'title': f'{cls} — Most Increased',
                'body': f'{cls} area grew by {val} units (+{round(val/max(most_increased[1]["past"],1)*100,1)}%). '
                        f'This indicates significant {cls.lower()} expansion between the two time periods.',
            })
        if most_decreased[1]['diff'] < 0:
            cls = most_decreased[0]
            val = abs(most_decreased[1]['diff'])
            insights.append({
                'type': 'decrease',
                'icon': 'fa-arrow-trend-down',
                'title': f'{cls} — Most Decreased',
                'body': f'{cls} area reduced by {val} units (-{round(val/max(most_decreased[1]["past"],1)*100,1)}%). '
                        f'This may indicate land conversion or degradation of {cls.lower()} cover.',
            })
        stable = [cls for cls, v in growth.items() if v['diff'] == 0]
        if stable:
            insights.append({
                'type': 'stable',
                'icon': 'fa-minus',
                'title': f'Stable: {", ".join(stable)}',
                'body': f'No change detected in {", ".join(stable)} between the two periods.',
            })

        return jsonify({
            'success':       True,
            'model':         model_name,
            'past_total':    past_total,
            'current_total': current_total,
            'past_dist':     past_dist,
            'current_dist':  current_dist,
            'growth':        growth,
            'all_classes':   all_classes,
            'insights':      insights,
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})
def predict_route():
    try:
        if not state['trained']:
            return jsonify({'success': False, 'error': 'Models not trained yet'})
        data = request.json
        pred = predict_single(data['model'], data['features'])
        return jsonify({'success': True, 'prediction': pred, 'model_used': data['model']})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})


@app.route('/predict_all', methods=['POST'])
def predict_all_route():
    try:
        if not state['trained']:
            return jsonify({'success': False, 'error': 'Models not trained yet'})
        preds = predict_all_models(request.json['features'])
        return jsonify({'success': True, 'predictions': preds, 'best_model': state['best_model']})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})


# ── Analytics ──────────────────────────────────────────────────────────────────
@app.route('/confusion_matrix/<model_name>')
def cm_route(model_name):
    try:
        result = get_confusion_matrix(model_name)
        return jsonify({'success': True, **result})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})


@app.route('/insights')
def insights_route():
    try:
        return jsonify({'success': True, 'insights': generate_insights()})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})


@app.route('/model_info')
def model_info():
    if not state['trained']:
        return jsonify({'trained': False})
    return jsonify({
        'trained': True,
        'models': list(state['models'].keys()),
        'best_model': state['best_model'],
        'accuracies': {k: round(v * 100, 2) for k, v in state['accuracies'].items()},
        'feature_names': state['feature_names'],
    })


if __name__ == '__main__':
    app.run(debug=True)
