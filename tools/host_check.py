"""Run from cPanel's Python script runner after installing requirements-namecheap.txt."""
import sys,io,json,resource,platform
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from PIL import Image
import inference
from wsgi_app import application
photo=io.BytesIO();Image.new('RGB',(224,224),(35,125,45)).save(photo,format='PNG')
result=inference.predict_bytes(photo.getvalue())
assert len(result['predictions'])==5 and result['image_url'] is None
with application.test_client() as client:
 assert client.get('/').status_code==200
 assert client.get('/api/status').status_code==200
 assert client.post('/predict',data={'file':(io.BytesIO(b'bad image'),'bad.png')}).status_code==400
print(json.dumps({'passed':True,'runtime':sys.version.split()[0],'libc':platform.libc_ver(),'classes':len(inference.labels()),'inference_seconds':result['took'],'peak_rss_mb':round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024 if sys.platform!='darwin' else 1024*1024),1),'note':'Synthetic test checks plumbing, not accuracy.'}))
