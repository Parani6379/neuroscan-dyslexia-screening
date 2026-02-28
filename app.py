from flask import Flask, render_template, request, redirect, url_for, session
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

app = Flask(__name__)
app.secret_key = 'neuroscan_secret_2024'

# ─── Load Dataset ────────────────────────────────────────────────
df = pd.read_csv('Dyslexia_Attention_Screen_Dataset.csv')

FEATURES = ['Reading_Test_Score', 'Phonological_Awareness_Score',
            'Memory_Test_Score', 'Attention_Assessment_Score']

# ─── Train ML Model once at startup ──────────────────────────────
le = LabelEncoder()
y  = le.fit_transform(df['Risk_Level'])
ml = RandomForestClassifier(n_estimators=150, random_state=42)
ml.fit(df[FEATURES], y)

# ─── Helper: score interpretation ────────────────────────────────
def interpret(score):
    if score >= 80: return 'Excellent',  '#10b981'
    if score >= 65: return 'Good',       '#3b82f6'
    if score >= 50: return 'Average',    '#f59e0b'
    return              'Below Average', '#ef4444'

# ─── Helper: build all analytics for a child ─────────────────────
def get_child_data(child_id):
    row = df[df['Child_ID'] == child_id.upper()]
    if row.empty:
        return None
    row = row.iloc[0]

    scores = {
        'reading':      int(row['Reading_Test_Score']),
        'phonological': int(row['Phonological_Awareness_Score']),
        'memory':       int(row['Memory_Test_Score']),
        'attention':    int(row['Attention_Assessment_Score']),
    }

    # ── Step 4: Fetch record + Run ML ──
    feat = pd.DataFrame([list(scores.values())], columns=FEATURES)
    risk_pred  = le.inverse_transform(ml.predict(feat))[0]
    risk_proba = {c: round(float(p)*100,1)
                  for c, p in zip(le.classes_, ml.predict_proba(feat)[0])}
    feat_imp   = {k: round(float(v)*100,1)
                  for k, v in zip(
                      ['reading','phonological','memory','attention'],
                      ml.feature_importances_)}

    # ── Peer comparisons ──
    def peer_avg(mask):
        g = df[mask]
        return {k: round(float(g[c].mean()),1) for k,c in {
            'reading':'Reading_Test_Score',
            'phonological':'Phonological_Awareness_Score',
            'memory':'Memory_Test_Score',
            'attention':'Attention_Assessment_Score'
        }.items()} | {'n': len(g)}

    grade_avg  = peer_avg(df['Grade']     == row['Grade'])
    school_avg = peer_avg(df['School_ID'] == row['School_ID'])
    age_avg    = peer_avg(df['Age']       == row['Age'])
    ds_avg     = {k: round(float(df[c].mean()),1) for k,c in {
        'reading':'Reading_Test_Score',
        'phonological':'Phonological_Awareness_Score',
        'memory':'Memory_Test_Score',
        'attention':'Attention_Assessment_Score'
    }.items()}

    # ── Percentile ──
    student_avg = float(np.mean(list(scores.values())))
    percentile  = round(float(np.mean(df[FEATURES].mean(axis=1) < student_avg)*100),1)

    # ── Suggestions ──
    tips = []
    if scores['reading']      < 65: tips.append(('📖','Reading',      'Use structured phonics programs and daily 1-on-1 reading sessions with a specialist.'))
    if scores['phonological'] < 65: tips.append(('🔊','Phonological',  'Practice rhyming, syllable clapping and sound-blending for 15–20 min daily.'))
    if scores['memory']       < 65: tips.append(('🧩','Memory',        'Use memory games, chunking strategies and spaced repetition techniques.'))
    if scores['attention']    < 65: tips.append(('🎯','Attention',      'Break tasks into short bursts, use visual timers and a distraction-free environment.'))
    if not tips:
        tips.append(('✅','All Areas','Scores are within range. Keep encouraging regular reading and learning activities.'))

    # ── Histogram data ──
    bins = list(range(0,105,10))
    def hist(col):
        c,e = np.histogram(df[col], bins=bins)
        return {'counts':c.tolist(),'edges':e.tolist()}

    school_risk = df[df['School_ID']==row['School_ID']]['Risk_Level'].value_counts().to_dict()
    weighted    = round(100-(scores['reading']*0.35+scores['phonological']*0.30
                            +scores['memory']*0.20+scores['attention']*0.15),1)

    return dict(
        child_id        = row['Child_ID'],
        name            = row['Student_Name'],
        age             = int(row['Age']),
        grade           = int(row['Grade']),
        gender          = row['Gender'],
        school          = row['School_ID'],
        date            = row['Assessment_Date'],
        scores          = scores,
        actual_risk     = row['Risk_Level'],
        ml_risk         = risk_pred,
        risk_proba      = risk_proba,
        feat_imp        = feat_imp,
        percentile      = percentile,
        student_avg     = round(student_avg,1),
        weighted_risk   = weighted,
        grade_avg       = grade_avg,
        school_avg      = school_avg,
        age_avg         = age_avg,
        ds_avg          = ds_avg,
        risk_dist       = df['Risk_Level'].value_counts().to_dict(),
        school_risk     = school_risk,
        interp          = {k:{'label':interpret(v)[0],'color':interpret(v)[1]}
                           for k,v in scores.items()},
        weakest         = min(scores, key=scores.get),
        strongest       = max(scores, key=scores.get),
        eval_note       = row['Professional_Evaluation'],
        tips            = [{'icon':i,'area':a,'tip':t} for i,a,t in tips],
        hist            = {
            'reading':hist('Reading_Test_Score'),
            'phonological':hist('Phonological_Awareness_Score'),
            'memory':hist('Memory_Test_Score'),
            'attention':hist('Attention_Assessment_Score'),
        },
        total_students  = len(df),
        total_schools   = df['School_ID'].nunique(),
    )


# ════════════════════════════════════════════════════════════
# STEP 1 — Landing page  →  points user to /login
# ════════════════════════════════════════════════════════════
@app.route('/')
def home():
    session.clear()
    return render_template('index.html')


# ════════════════════════════════════════════════════════════
# STEP 2 — Separate /login route  (GET shows form, POST processes)
# STEP 3 — Child_ID form
# STEP 4 — Fetch record + run ML
# STEP 5 — Redirect to /dashboard
# ════════════════════════════════════════════════════════════
@app.route('/login', methods=['GET', 'POST'])
def login():
    error = None

    if request.method == 'POST':
        child_id = request.form.get('child_id', '').strip().upper()

        # Step 4: Fetch record from dataset
        if not child_id:
            error = 'Please enter a Child ID.'
        else:
            data = get_child_data(child_id)
            if data is None:
                error = f'Child ID "{child_id}" was not found. Please check and try again.'
            else:
                # Step 4: Run ML — done inside get_child_data()
                # Step 5: Store in session, redirect to dashboard
                session['child_id'] = child_id
                return redirect(url_for('dashboard'))

    # GET or failed POST → show login page
    return render_template('login.html', error=error)


# ════════════════════════════════════════════════════════════
# Dashboard — receives all data via render_template
# ════════════════════════════════════════════════════════════
@app.route('/dashboard')
def dashboard():
    child_id = session.get('child_id')
    if not child_id:
        return redirect(url_for('login'))

    data = get_child_data(child_id)
    if data is None:
        session.clear()
        return redirect(url_for('login'))

    return render_template('dashboard.html', d=data)


@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('login'))


if __name__ == '__main__':
    app.run(debug=True, port=5000)
