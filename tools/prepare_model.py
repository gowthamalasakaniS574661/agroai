"""Build the deployment model from the verified original Git LFS artifact."""
import os
os.environ.setdefault('TF_NUM_INTRAOP_THREADS','1')
os.environ.setdefault('TF_NUM_INTEROP_THREADS','1')
os.environ.setdefault('CUDA_VISIBLE_DEVICES','-1')
import hashlib
from pathlib import Path
import numpy as np
import tensorflow as tf
root=Path(__file__).resolve().parents[1]
original=root/'model'/'best_model.keras'
with original.open('rb') as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()
if digest!='e456cff892a95df555478537ca1b21bf4cb332b1984b154db1892299150c3ae5':raise SystemExit('Original Git LFS model checksum mismatch.')
model=tf.keras.models.load_model(original,compile=False,safe_mode=True)
converter=tf.lite.TFLiteConverter.from_keras_model(model)
path=root/'model'/'best_model.tflite';path.write_bytes(converter.convert())
interpreter=tf.lite.Interpreter(model_path=str(path),num_threads=1);interpreter.allocate_tensors()
inp=interpreter.get_input_details()[0];out=interpreter.get_output_details()[0]
rng=np.random.default_rng(20)
for image in [np.zeros((1,224,224,3),np.float32),rng.random((1,224,224,3),dtype=np.float32)]:
 expected=np.asarray(model(image,training=False));interpreter.set_tensor(inp['index'],image);interpreter.invoke();actual=interpreter.get_tensor(out['index']);np.testing.assert_allclose(actual,expected,rtol=1e-3,atol=1e-4)
print('Float32 conversion verified against the original model on two test inputs. Bytes:',path.stat().st_size)
