"""Native WSGI entry point for Namecheap cPanel / Passenger."""
import hashlib
import io
import logging
import os
import sqlite3
import time
from pathlib import Path
from urllib.parse import urlsplit
from flask import Flask, Request, jsonify, request, send_from_directory
from werkzeug.exceptions import RequestEntityTooLarge
from inference import InputError, UnavailableError, MAX_BYTES, ROOT, predict_bytes, status

class MemoryUploadRequest(Request):
    def _get_file_stream(self, total_content_length, content_type, filename=None, content_length=None):
        return io.BytesIO()

application = Flask(__name__, static_folder='static')
application.request_class = MemoryUploadRequest
application.config.update(MAX_CONTENT_LENGTH=MAX_BYTES + 128 * 1024, MAX_FORM_MEMORY_SIZE=256 * 1024)
VAR = Path(os.environ.get('AGROAI_STATE_DIR', ROOT / 'var'))
VAR.mkdir(mode=0o700, parents=True, exist_ok=True)
RATE_DB = VAR / 'limits.sqlite3'
with sqlite3.connect(RATE_DB) as db:
    db.execute('CREATE TABLE IF NOT EXISTS limits (key TEXT PRIMARY KEY, start INTEGER NOT NULL, count INTEGER NOT NULL)')

@application.after_request
def headers(response):
    response.headers.update({'X-Content-Type-Options': 'nosniff', 'X-Frame-Options': 'DENY', 'Referrer-Policy': 'strict-origin-when-cross-origin', 'Permissions-Policy': 'camera=(self), microphone=(), geolocation=()',
      'Content-Security-Policy': "default-src 'self'; img-src 'self' blob: data:; style-src 'self'; script-src 'self'; connect-src 'self'; font-src 'self'; frame-ancestors 'none'; form-action 'self'; base-uri 'none'"})
    if request.is_secure:
        response.headers['Strict-Transport-Security'] = 'max-age=31536000'
    if request.path.startswith(('/predict', '/api')):
        response.headers['Cache-Control'] = 'no-store'
        response.headers['X-Robots-Tag'] = 'noindex, nofollow'
    return response

@application.get('/')
def home():
    return send_from_directory(ROOT / 'templates', 'index.html')

@application.get('/api/status')
@application.get('/health')
def health():
    return jsonify(status())

@application.post('/predict')
def predict():
    origin = request.headers.get('Origin')
    if origin and urlsplit(origin).netloc != request.host:
        return jsonify(error='Open AgroAI directly to analyze your photo.'), 403
    key = hashlib.sha256((request.remote_addr or 'unknown').encode()).hexdigest()
    now = int(time.time())
    with sqlite3.connect(RATE_DB, timeout=5) as db:
        db.execute('BEGIN IMMEDIATE')
        db.execute('DELETE FROM limits WHERE start < ?', (now - 3600,))
        row = db.execute('SELECT start,count FROM limits WHERE key=?', (key,)).fetchone()
        if row and now - row[0] < 60 and row[1] >= 6:
            return jsonify(error='Please wait a minute before running another analysis.'), 429
        start, count = (row[0], row[1] + 1) if row and now - row[0] < 60 else (now, 1)
        db.execute('INSERT OR REPLACE INTO limits VALUES (?,?,?)', (key, start, count))
    file = request.files.get('file')
    if not file:
        return jsonify(error='Choose a leaf photo first.'), 400
    try:
        return jsonify(predict_bytes(file.stream.read(MAX_BYTES + 1), request.form.get('pipeline', 'dl'), request.form.get('top_k', 5)))
    except InputError as error:
        return jsonify(error=str(error)), 400
    except UnavailableError as error:
        return jsonify(error=str(error)), 503
    except Exception:
        logging.exception('AgroAI inference failed')
        return jsonify(error='Analysis could not finish. Please try again later.'), 503

@application.errorhandler(RequestEntityTooLarge)
def too_large(_):
    return jsonify(error='Choose an image smaller than 8 MB.'), 413

if __name__ == '__main__':
    application.run(host='127.0.0.1', port=8878, debug=False, threaded=True)
