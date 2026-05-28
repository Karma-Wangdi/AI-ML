"""
Fake News Detector — Web App (v2 with web-search credibility augmentation)
Place this file inside the fake_news_model/ folder alongside:
  model.pkl, tfidf.pkl, scaler.pkl, model_card.json

Install:  pip install flask joblib scikit-learn scipy nltk requests
Run:      python app.py
Open:     http://localhost:5000

Web augmentation:
  Sign up free at https://serpapi.com (100 searches/month free tier)
  Set SERPAPI_KEY below, or set env var:  export SERPAPI_KEY=your_key
  If no key is set, app falls back to ML-only predictions.
"""

import os, re, string, json, time
import joblib, requests
import numpy as np
from flask import Flask, request, jsonify, render_template_string

import nltk
for pkg in ('stopwords', 'wordnet', 'omw-1.4'):
    nltk.download(pkg, quiet=True)
from nltk.corpus import stopwords
from nltk.stem   import WordNetLemmatizer
from scipy.sparse import hstack

# ── Config ────────────────────────────────────────────────────────────────────
SERPAPI_KEY  = os.environ.get('SERPAPI_KEY', '')   # set env var or paste key here
WEB_WEIGHT   = 0.30   # 30% web signal, 70% ML model
WEB_TIMEOUT  = 5      # seconds before giving up on search

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE   = os.path.dirname(__file__)
model  = joblib.load(os.path.join(BASE, 'model.pkl'))
tfidf  = joblib.load(os.path.join(BASE, 'tfidf.pkl'))
scaler = joblib.load(os.path.join(BASE, 'scaler.pkl'))
with open(os.path.join(BASE, 'model_card.json')) as f:
    card = json.load(f)

META_COLS = card.get('meta_cols',
    ['headline_question','title_caps_ratio','exclamation_count',
      'has_media_tag','has_url','title_len','text_len'])

CREDIBLE_SOURCES     = set(card.get('credible_sources', [
    'reuters.com','bbc.com','bbc.co.uk','apnews.com','npr.org',
    'theguardian.com','nytimes.com','washingtonpost.com','economist.com',
    'ft.com','bloomberg.com','who.int','gov.uk','cdc.gov'
]))
DISREPUTABLE_SOURCES = set(card.get('disreputable_sources', [
    'infowars.com','naturalnews.com','breitbart.com','beforeitsnews.com',
    'worldnewsdailyreport.com','empirenews.net'
]))

# ── Preprocessing ─────────────────────────────────────────────────────────────
STOP_WORDS   = set(stopwords.words('english'))
BIAS_WORDS   = set(card.get('bias_words_removed', [
    'reuters','new','york','times','nytimes','breitbart','fox',
    'news','donald','trump','hillary','clinton','obama','video','watch',
    'cnn','msnbc','politico','huffington','post','daily','mail',
    'guardian','washington','buzzfeed','infowars','naturalnews'
]))
REMOVE_WORDS = STOP_WORDS | BIAS_WORDS
lemmatizer   = WordNetLemmatizer()

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(f'[{re.escape(string.punctuation)}]', '', text)
    text = re.sub(r'\d+', '', text)
    tokens = [lemmatizer.lemmatize(w) for w in text.split()
              if w not in REMOVE_WORDS and len(w) > 2]
    return ' '.join(tokens)

def caps_ratio(t):
    t = str(t); letters = sum(c.isalpha() for c in t)
    return sum(c.isupper() for c in t) / letters if letters else 0

def extract_meta(title, body, full_text):
    return [
        1 if str(title).strip().endswith('?') else 0,   # headline_question
        caps_ratio(title),                                # title_caps_ratio
        str(full_text).count('!'),                        # exclamation_count
        1 if re.search(r'\[video\]|\(video\)|video:', str(title).lower()) else 0,  # has_media_tag
        1 if re.search(r'https?://|www\.', str(body)) else 0,                      # has_url
        len(str(title)),                                  # title_len
        len(str(body)),                                   # text_len
    ]

# ── Web credibility check ─────────────────────────────────────────────────────
def web_credibility_score(title):
    """
    Returns float in [-1, +1].
    +1 = strongly corroborated by credible sources.
    -1 = found only on disreputable sources / completely absent.
      0 = neutral / search unavailable.
    """
    if not SERPAPI_KEY:
        return 0.0   # no key → neutral, ML-only mode

    try:
        resp = requests.get(
            'https://serpapi.com/search',
            params={'q': title[:120], 'api_key': SERPAPI_KEY, 'num': 10, 'hl': 'en', 'gl': 'us'},
            timeout=WEB_TIMEOUT
        )
        results = resp.json().get('organic_results', [])
    except Exception:
        return 0.0   # search failed silently → neutral

    if not results:
        return -0.15  # no results at all is mildly suspicious

    credible_hits, disreputable_hits = 0, 0
    for r in results:
        raw = r.get('link', '')
        domain = raw.replace('https://','').replace('http://','').replace('www.','').split('/')[0]
        if any(cd in domain for cd in CREDIBLE_SOURCES):
            credible_hits += 1
        if any(dd in domain for dd in DISREPUTABLE_SOURCES):
            disreputable_hits += 1

    score = (credible_hits - disreputable_hits * 2) / max(len(results), 1)
    return max(-1.0, min(1.0, score))

# ── Prediction pipeline ───────────────────────────────────────────────────────
def predict(title, body):
    full_text   = title + ' ' + body
    cleaned     = clean_text(full_text)
    meta        = extract_meta(title, body, full_text)
    tfidf_vec   = tfidf.transform([cleaned])
    meta_scaled = scaler.transform([meta])
    X           = hstack([tfidf_vec, meta_scaled])

    ml_label = int(model.predict(X)[0])
    if hasattr(model, 'predict_proba'):
        ml_proba_real = float(model.predict_proba(X)[0][1])
    elif hasattr(model, 'decision_function'):
        score = float(model.decision_function(X)[0])
        ml_proba_real = float(1 / (1 + np.exp(-score)))  # sigmoid
    else:
        ml_proba_real = float(ml_label)

    # Web credibility blend
    web_score    = web_credibility_score(title)
    web_proba    = (web_score + 1) / 2        # rescale [-1,+1] → [0,1]
    final_proba  = (1 - WEB_WEIGHT) * ml_proba_real + WEB_WEIGHT * web_proba

    label        = 1 if final_proba >= 0.5 else 0
    confidence   = final_proba if label == 1 else (1 - final_proba)

    return {
        'label'      : label,
        'confidence' : round(float(confidence), 4),
        'ml_score'   : round(ml_proba_real, 4),
        'web_score'  : round(web_score, 4),
        'web_enabled': bool(SERPAPI_KEY),
        'meta'       : [round(v, 4) if isinstance(v, float) else v for v in meta],
    }

# ── HTML ──────────────────────────────────────────────────────────────────────
HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Fake News Detector</title>
<link href="https://fonts.googleapis.com/css2?family=Playfair+Display:wght@400;700;900&family=IBM+Plex+Mono:wght@300;400;500&display=swap" rel="stylesheet">
<style>
  :root {
    --bg:      #080b10;
    --surface: #0e1118;
    --card:    #131720;
    --border:  #1e2535;
    --accent:  #e8c547;
    --real:    #3ddc84;
    --fake:    #ff3d6b;
    --text:    #dde3f0;
    --muted:   #4a5578;
    --mono:    'IBM Plex Mono', monospace;
    --serif:   'Playfair Display', serif;
  }
  *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: var(--bg); color: var(--text);
    font-family: var(--mono); min-height: 100vh; overflow-x: hidden;
  }
  body::before {
    content: ''; position: fixed; inset: 0;
    background-image: url("data:image/svg+xml,%3Csvg viewBox='0 0 256 256' xmlns='http://www.w3.org/2000/svg'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.9' numOctaves='4' stitchTiles='stitch'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23n)' opacity='0.04'/%3E%3C/svg%3E");
    pointer-events: none; z-index: 0;
  }
  body::after {
    content: ''; position: fixed; inset: 0;
    background: repeating-linear-gradient(to bottom, transparent 0px, transparent 3px, rgba(0,0,0,0.07) 3px, rgba(0,0,0,0.07) 4px);
    pointer-events: none; z-index: 0;
  }
  .wrap { position: relative; z-index: 1; max-width: 780px; margin: 0 auto; padding: 56px 24px 80px; }

  .masthead { border-bottom: 1px solid var(--border); padding-bottom: 28px; margin-bottom: 48px; animation: fadeDown 0.6s ease both; }
  .eyebrow  { font-size: 10px; letter-spacing: 0.25em; text-transform: uppercase; color: var(--muted); margin-bottom: 10px; }
  h1 { font-family: var(--serif); font-size: clamp(38px,7vw,64px); font-weight: 900; line-height: 1; letter-spacing: -0.02em; }
  h1 .r { color: var(--real); } h1 .f { color: var(--fake); }
  .sub  { margin-top: 12px; font-size: 11px; color: var(--muted); letter-spacing: 0.08em; }
  .badge { display: inline-block; margin-top: 14px; padding: 4px 10px; border: 1px solid var(--border); font-size: 10px; color: var(--accent); letter-spacing: 0.1em; }
  .web-pill { display: inline-block; margin-top: 8px; margin-left: 8px; padding: 4px 10px; border: 1px solid var(--border); font-size: 10px; letter-spacing: 0.1em; }
  .web-pill.on  { color: var(--real); border-color: var(--real); }
  .web-pill.off { color: var(--muted); }

  .form-card { background: var(--card); border: 1px solid var(--border); padding: 32px; animation: fadeUp 0.7s 0.1s ease both; }
  .field { margin-bottom: 24px; }
  .field label { display: block; font-size: 10px; letter-spacing: 0.2em; text-transform: uppercase; color: var(--accent); margin-bottom: 8px; }
  .field input, .field textarea {
    width: 100%; background: var(--surface); border: 1px solid var(--border);
    color: var(--text); font-family: var(--mono); font-size: 13px;
    padding: 12px 14px; outline: none; resize: vertical; transition: border-color 0.2s; line-height: 1.6;
  }
  .field input:focus, .field textarea:focus { border-color: var(--accent); }
  .field textarea { min-height: 160px; }
  .btn {
    background: var(--accent); color: #080b10; border: none; font-family: var(--mono);
    font-size: 12px; font-weight: 500; letter-spacing: 0.2em; text-transform: uppercase;
    padding: 14px 36px; cursor: pointer; transition: opacity 0.2s, transform 0.1s;
  }
  .btn:hover { opacity: 0.85; } .btn:active { transform: scale(0.98); } .btn:disabled { opacity: 0.35; cursor: not-allowed; }

  .result { margin-top: 28px; border: 1px solid var(--border); overflow: hidden; display: none; animation: fadeUp 0.5s ease both; }
  .result.visible { display: block; }
  .result-header { padding: 28px 32px 24px; border-bottom: 1px solid var(--border); display: flex; align-items: center; gap: 28px; }
  .verdict-word { font-family: var(--serif); font-size: clamp(44px,8vw,60px); font-weight: 900; line-height: 1; }
  .verdict-word.real { color: var(--real); } .verdict-word.fake { color: var(--fake); }
  .verdict-right { flex: 1; }
  .conf-label { font-size: 10px; letter-spacing: 0.2em; text-transform: uppercase; color: var(--muted); margin-bottom: 4px; }
  .conf-pct   { font-size: 22px; font-weight: 500; }
  .conf-track { height: 4px; background: var(--border); margin-top: 10px; width: 100%; max-width: 200px; }
  .conf-fill  { height: 100%; width: 0%; transition: width 0.9s cubic-bezier(0.16,1,0.3,1); }
  .conf-fill.real { background: var(--real); } .conf-fill.fake { background: var(--fake); }

  .signals { padding: 20px 32px; display: grid; grid-template-columns: repeat(auto-fill, minmax(138px, 1fr)); gap: 10px; }
  .chip { border: 1px solid var(--border); padding: 9px 12px; font-size: 10px; letter-spacing: 0.06em; }
  .chip .chip-name { color: var(--muted); display: block; margin-bottom: 3px; }
  .chip .chip-val  { font-size: 12px; font-weight: 500; color: var(--text); }
  .chip.on { border-color: var(--fake); background: rgba(255,61,107,0.06); }
  .chip.on .chip-name { color: var(--fake); } .chip.on .chip-val { color: var(--fake); }

  /* web score row */
  .web-row { padding: 12px 32px; border-top: 1px solid var(--border); display: flex; gap: 24px; font-size: 11px; }
  .web-item { display: flex; flex-direction: column; gap: 3px; }
  .web-item .wl { color: var(--muted); font-size: 10px; letter-spacing: 0.15em; text-transform: uppercase; }
  .web-item .wv { font-weight: 500; }
  .wv.pos { color: var(--real); } .wv.neg { color: var(--fake); } .wv.neu { color: var(--muted); }

  .spin { display: inline-block; width: 13px; height: 13px; border: 2px solid #080b10; border-top-color: transparent; border-radius: 50%; animation: rotate 0.6s linear infinite; vertical-align: middle; margin-right: 7px; }

  .history { margin-top: 40px; animation: fadeUp 0.7s 0.2s ease both; }
  .hist-title { font-size: 10px; letter-spacing: 0.2em; text-transform: uppercase; color: var(--muted); margin-bottom: 12px; }
  .hist-list  { list-style: none; }
  .hist-item  { display: flex; align-items: center; gap: 14px; padding: 10px 0; border-bottom: 1px solid var(--border); font-size: 12px; }
  .h-badge    { font-size: 10px; font-weight: 500; letter-spacing: 0.1em; padding: 2px 8px; flex-shrink: 0; }
  .h-badge.real { color: var(--real); border: 1px solid var(--real); }
  .h-badge.fake { color: var(--fake); border: 1px solid var(--fake); }
  .h-title { color: var(--muted); flex: 1; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .h-conf  { color: var(--muted); flex-shrink: 0; }

  @keyframes fadeDown { from { opacity:0; transform:translateY(-16px); } to { opacity:1; transform:none; } }
  @keyframes fadeUp   { from { opacity:0; transform:translateY(16px);  } to { opacity:1; transform:none; } }
  @keyframes rotate   { to { transform: rotate(360deg); } }
</style>
</head>
<body>
<div class="wrap">

  <header class="masthead">
    <p class="eyebrow">ML-Powered Verification Tool</p>
    <h1><span class="r">Real</span> or <span class="f">Fake?</span></h1>
    <p class="sub">Supervised classifier · TF-IDF + structural signals + live web credibility check</p>
    <span class="badge" id="badge">Loading model…</span>
    <span class="web-pill" id="webPill">⬤ Checking web…</span>
  </header>

  <div class="form-card">
    <div class="field">
      <label>Article Headline</label>
      <input id="titleIn" type="text" placeholder="Paste the article headline here…" autocomplete="off">
    </div>
    <div class="field">
      <label>Article Body</label>
      <textarea id="bodyIn" placeholder="Paste the full article content here…"></textarea>
    </div>
    <button class="btn" id="btn" onclick="analyse()">Analyse Article</button>
  </div>

  <div class="result" id="result">
    <div class="result-header">
      <div class="verdict-word" id="vWord">—</div>
      <div class="verdict-right">
        <div class="conf-label">Combined Confidence</div>
        <div class="conf-pct" id="vConf">—</div>
        <div class="conf-track"><div class="conf-fill" id="vBar"></div></div>
      </div>
    </div>
    <div class="signals" id="signals"></div>
    <div class="web-row" id="webRow" style="display:none">
      <div class="web-item">
        <span class="wl">ML Score</span>
        <span class="wv" id="wML">—</span>
      </div>
      <div class="web-item">
        <span class="wl">Web Credibility</span>
        <span class="wv" id="wWeb">—</span>
      </div>
      <div class="web-item">
        <span class="wl">Blend</span>
        <span class="wv" id="wBlend">70% ML · 30% Web</span>
      </div>
    </div>
  </div>

  <div class="history" id="histWrap" style="display:none">
    <p class="hist-title">Recent Analyses</p>
    <ul class="hist-list" id="histList"></ul>
  </div>

</div>
<script>
const SIG_NAMES = ['❓ Question Headline','🔠 Caps Ratio','❗ Exclamations','📹 Media Tag','🔗 Contains URL','📏 Title Length','📄 Body Length'];
let log = [];

fetch('/model_info').then(r=>r.json()).then(d=>{
  document.getElementById('badge').textContent =
    `F1 ${d.val_f1.toFixed(4)}  ·  Acc ${d.val_accuracy.toFixed(4)}`;
  const pill = document.getElementById('webPill');
  if (d.web_augmented) {
    pill.textContent = '⬤ Web augmentation ON';
    pill.className = 'web-pill on';
  } else {
    pill.textContent = '⬤ Web augmentation OFF';
    pill.className = 'web-pill off';
  }
});

async function analyse() {
  const title = document.getElementById('titleIn').value.trim();
  const body  = document.getElementById('bodyIn').value.trim();
  if (!title && !body) { alert('Please enter a headline or article body.'); return; }
  const btn = document.getElementById('btn');
  btn.disabled = true;
  btn.innerHTML = '<span class="spin"></span>Analysing…';
  try {
    const res = await fetch('/predict', {
      method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({title, body})
    });
    showResult(await res.json(), title);
  } catch(e) { alert('Error: '+e.message); }
  finally { btn.disabled=false; btn.textContent='Analyse Article'; }
}

function showResult(d, title) {
  const real = d.label === 1;
  const cls  = real ? 'real' : 'fake';
  const word = real ? 'REAL' : 'FAKE';
  const pct  = (d.confidence * 100).toFixed(1) + '%';

  const vw = document.getElementById('vWord');
  vw.textContent = word; vw.className = `verdict-word ${cls}`;
  document.getElementById('vConf').textContent = pct;
  document.getElementById('vConf').style.color = `var(--${cls})`;

  const bar = document.getElementById('vBar');
  bar.className = `conf-fill ${cls}`;
  setTimeout(()=> bar.style.width = (d.confidence * 100) + '%', 50);

  const sigsEl = document.getElementById('signals');
  sigsEl.innerHTML = '';
  d.meta.forEach((val, i) => {
    const on = val > 0.15 || (Number.isInteger(val) && val > 0);
    const disp = typeof val === 'number' && !Number.isInteger(val) ? val.toFixed(3) : val;
    sigsEl.innerHTML += `<div class="chip${on?' on':''}">
      <span class="chip-name">${SIG_NAMES[i]||'Signal '+(i+1)}</span>
      <span class="chip-val">${disp}</span></div>`;
  });

  // Web row
  if (d.web_enabled) {
    const webRow = document.getElementById('webRow');
    webRow.style.display = 'flex';
    const ws = d.web_score;
    const wClass = ws > 0.1 ? 'pos' : ws < -0.1 ? 'neg' : 'neu';
    document.getElementById('wML').textContent  = (d.ml_score * 100).toFixed(1) + '% real';
    document.getElementById('wML').className    = 'wv';
    document.getElementById('wWeb').textContent = ws > 0 ? `+${ws.toFixed(3)} credible` : `${ws.toFixed(3)} credible`;
    document.getElementById('wWeb').className   = `wv ${wClass}`;
  }

  const rEl = document.getElementById('result');
  rEl.classList.add('visible');
  rEl.style.borderColor = `var(--${cls})`;
  rEl.scrollIntoView({behavior:'smooth', block:'nearest'});

  log.unshift({word, cls, pct, title: title||'(no title)'});
  if (log.length > 8) log.pop();
  document.getElementById('histWrap').style.display = 'block';
  document.getElementById('histList').innerHTML = log.map(h =>
    `<li class="hist-item">
      <span class="h-badge ${h.cls}">${h.word}</span>
      <span class="h-title">${h.title}</span>
      <span class="h-conf">${h.pct}</span>
    </li>`).join('');
}

document.getElementById('titleIn').addEventListener('keydown', e => {
  if (e.key === 'Enter') analyse();
});
</script>
</body>
</html>"""

# ── Flask routes ──────────────────────────────────────────────────────────────
app = Flask(__name__)

@app.route('/')
def index():
    return render_template_string(HTML)

@app.route('/model_info')
def model_info():
    return jsonify(card)

@app.route('/predict', methods=['POST'])
def predict_route():
    data  = request.get_json()
    title = data.get('title', '')
    body  = data.get('body',  '')
    result = predict(title, body)
    return jsonify(result)

if __name__ == '__main__':
    web_status = f"ON (key set)" if SERPAPI_KEY else "OFF (no SERPAPI_KEY — ML only)"
    print(f"\n✅  Model loaded")
    print(f"    Val F1      : {card['val_f1']:.4f}  |  Acc: {card['val_accuracy']:.4f}")
    print(f"    Web search  : {web_status}")
    print("\n🌐  Open http://localhost:5000 in your browser\n")
    app.run(debug=False, port=5000)
