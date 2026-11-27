import io,os,tempfile
os.environ['AGROAI_STATE_DIR']=tempfile.mkdtemp(prefix='agroai-test-')
import pytest,numpy as np
from PIL import Image
import inference
from wsgi_app import application
@pytest.fixture
def client():
 with application.test_client() as client:yield client

def photo(size=(64,64),noise=False):
 b=io.BytesIO();im=Image.effect_noise(size,64).convert('RGB') if noise else Image.new('RGB',size,(30,140,50));im.save(b,format='PNG');b.seek(0);return b

def test_home_and_private_headers(client):
 r=client.get('/');assert r.status_code==200 and b'Good growing' in r.data
 assert "script-src 'self'" in r.headers['Content-Security-Policy']
 assert len(client.get('/api/status').json['classes'])==15
 assert client.get('/static/uploads/photo.jpg').status_code==404

def test_image_and_parameter_validation(client):
 assert client.post('/predict',data={'file':(io.BytesIO(b'bad'),'bad.png')},environ_base={'REMOTE_ADDR':'192.0.2.1'}).status_code==400
 for pipe,top in [('invented','5'),('dl','0'),('dl','99'),('dl','bad')]:
  assert client.post('/predict',data={'file':(photo(),'leaf.png'),'pipeline':pipe,'top_k':top},environ_base={'REMOTE_ADDR':'192.0.2.2'}).status_code==400
 assert client.post('/predict',headers={'Origin':'https://evil.example'},data={'file':(photo(),'leaf.png')}).status_code==403

def test_predictions_do_not_create_public_files(client,monkeypatch):
 monkeypatch.setattr(inference,'deep_probabilities',lambda _:np.array([.9]+[.1/14]*14))
 r=client.post('/predict',data={'file':(photo(),'../../outside.png'),'top_k':'3'},environ_base={'REMOTE_ADDR':'192.0.2.3'})
 assert r.status_code==200 and len(r.json['predictions'])==3 and r.json['image_url'] is None
 assert r.headers['Cache-Control']=='no-store' and not (inference.ROOT/'static'/'uploads').exists()

def test_large_photo_does_not_spool_to_disk(client,monkeypatch):
 import werkzeug.formparser
 monkeypatch.setattr(werkzeug.formparser,'SpooledTemporaryFile',lambda *a,**k:(_ for _ in ()).throw(AssertionError('Image spooled to disk')))
 monkeypatch.setattr(inference,'deep_probabilities',lambda _:np.array([.9]+[.1/14]*14))
 b=photo((1300,1300),True);assert len(b.getvalue())>512000
 assert client.post('/predict',data={'file':(b,'leaf.png')},environ_base={'REMOTE_ADDR':'192.0.2.7'}).status_code==200

def test_unavailable_model_is_not_a_fake_prediction(client,monkeypatch):
 monkeypatch.setattr(inference,'deep_probabilities',lambda _:(_ for _ in ()).throw(inference.UnavailableError('Unavailable')))
 r=client.post('/predict',data={'file':(photo(),'leaf.png')},environ_base={'REMOTE_ADDR':'192.0.2.4'})
 assert r.status_code==503 and 'predictions' not in r.json

def test_concurrent_inference_rejected():
 inference.LOCK.acquire()
 try:
  with pytest.raises(inference.UnavailableError):inference.predict_bytes(photo().getvalue())
 finally:inference.LOCK.release()

def test_size_and_request_limits(client):
 assert client.post('/predict',data={'file':(io.BytesIO(b'x'*(inference.MAX_BYTES+1)),'leaf.png')},environ_base={'REMOTE_ADDR':'192.0.2.5'}).status_code==400
 for _ in range(6):client.post('/predict',environ_base={'REMOTE_ADDR':'192.0.2.6'})
 assert client.post('/predict',environ_base={'REMOTE_ADDR':'192.0.2.6'}).status_code==429

def test_invalid_model_output_rejected(monkeypatch):
 monkeypatch.setattr(inference,'deep_probabilities',lambda _:np.array([float('nan')]*15))
 with pytest.raises(inference.UnavailableError):inference.predict_bytes(photo().getvalue())

def test_asgi_entry_routes():
 from fastapi.testclient import TestClient
 from app import app
 with TestClient(app) as client:
  assert client.get('/api/status').status_code==200 and client.post('/predict').status_code==400
