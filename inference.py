"""Shared inference for ASGI development and Namecheap's WSGI Passenger runtime."""
import io
import json
import os
import threading
import time
from pathlib import Path
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '-1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('TF_NUM_INTRAOP_THREADS', '1')
os.environ.setdefault('TF_NUM_INTEROP_THREADS', '1')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / 'model'
FS_DIR = ROOT / 'fs_saved'
MAX_BYTES = 8 * 1024 * 1024
MAX_PIXELS = 20_000_000
Image.MAX_IMAGE_PIXELS = MAX_PIXELS
LOCK = threading.Lock()
_model = None
_lite = None
_classical = None
_extractor = None
class InputError(ValueError):
    pass
class UnavailableError(RuntimeError):
    pass

def real_artifact(path):
    if not path.is_file() or path.stat().st_size <= 1024:
        return False
    with path.open('rb') as stream:
        return stream.read(7) != b'version'

def labels():
    with (MODEL_DIR / 'class_indices.json').open() as stream:
        mapping = json.load(stream)
    return {int(value): key for key, value in mapping.items()}

def status():
    return {'service': 'AgroAI', 'version': '2.0.0', 'privacy': 'Images are processed in memory and are not retained.',
            'classes': list(labels().values()), 'max_upload_mb': MAX_BYTES // (1024 * 1024),
            'pipelines': {'dl': {'available': any(real_artifact(MODEL_DIR / name) for name in ['best_model.tflite', 'best_model.inference.keras', 'best_model.keras', 'best_model.h5']), 'loaded': _model is not None or _lite is not None, 'name': 'Leaf CNN'},
                          'classical': {'available': real_artifact(FS_DIR / 'SVM_variance_fs.joblib') and real_artifact(FS_DIR / 'variance_selector.joblib') and (ROOT / 'model' / 'mobilenet_v2_weights_tf_dim_ordering_tf_kernels_1.0_224_no_top.h5').is_file(), 'loaded': _classical is not None, 'name': 'MobileNet + SVM'}}}

def decode_image(contents):
    if not contents or len(contents) > MAX_BYTES:
        raise InputError('Choose an image smaller than 8 MB.')
    try:
        with Image.open(io.BytesIO(contents)) as source:
            if source.format not in {'JPEG', 'PNG', 'WEBP'}:
                raise InputError('Use a JPEG, PNG or WebP photo.')
            if source.width * source.height > MAX_PIXELS or min(source.size) < 32:
                raise InputError('Use a clear photo between 32 pixels and 20 megapixels.')
            source.seek(0)
            image = ImageOps.exif_transpose(source).convert('RGB')
            image.load()
            return image
    except InputError:
        raise
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as error:
        raise InputError('This file could not be read as a photo. Try another image.') from error

def load_deep():
    global _model
    if _model is None:
        candidates = [MODEL_DIR / name for name in ['best_model.inference.keras', 'best_model.keras', 'best_model.h5']]
        path = next((p for p in candidates if real_artifact(p)), None)
        if path is None:
            raise UnavailableError('The trained model is not installed yet. Please try again after setup.')
        try:
            import tensorflow as tf
            _model = tf.keras.models.load_model(path, compile=False, safe_mode=True)
        except Exception as error:
            raise UnavailableError('The prediction model could not be started. Please try again later.') from error
    return _model

def deep_probabilities(inp):
    global _lite
    path = MODEL_DIR / 'best_model.tflite'
    if real_artifact(path):
        if _lite is None:
            try:
                from ai_edge_litert.interpreter import Interpreter
            except ImportError:
                import tensorflow as tf
                Interpreter = tf.lite.Interpreter
            _lite = Interpreter(model_path=str(path), num_threads=1)
            _lite.allocate_tensors()
        detail = _lite.get_input_details()[0]
        _lite.set_tensor(detail['index'], inp)
        _lite.invoke()
        return _lite.get_tensor(_lite.get_output_details()[0]['index'])[0]
    return np.asarray(load_deep()(inp, training=False))[0]

def load_classical():
    global _classical, _extractor
    if not status()['pipelines']['classical']['available']:
        raise UnavailableError('The classical pipeline is not configured on this deployment. Choose Leaf CNN.')
    if _classical is None:
        import joblib
        from tensorflow.keras.applications import MobileNetV2
        classifier = joblib.load(FS_DIR / 'SVM_variance_fs.joblib')
        selector = joblib.load(FS_DIR / 'variance_selector.joblib')
        weights = MODEL_DIR / 'mobilenet_v2_weights_tf_dim_ordering_tf_kernels_1.0_224_no_top.h5'
        _extractor = MobileNetV2(weights=str(weights), include_top=False, pooling='avg', input_shape=(224, 224, 3))
        _classical = (classifier, selector)
    return (*_classical, _extractor)

def predict_bytes(contents, pipeline='dl', top_k=5):
    if pipeline not in {'dl', 'classical'}:
        raise InputError('Choose a supported analysis model.')
    try:
        top_k = int(top_k)
    except (TypeError, ValueError) as error:
        raise InputError('Result count must be between 1 and 5.') from error
    if not 1 <= top_k <= 5:
        raise InputError('Result count must be between 1 and 5.')
    image = decode_image(contents)
    if not LOCK.acquire(blocking=False):
        image.close()
        raise UnavailableError('Another analysis is running. Please try again shortly.')
    start = time.perf_counter()
    try:
        mapping = labels()
        inp = np.expand_dims(np.asarray(image.resize((224, 224)), dtype=np.float32) / 255.0, 0)
        if pipeline == 'dl':
            probs = deep_probabilities(inp)
            ordered_labels = [mapping[i] for i in range(len(mapping))]
        else:
            clf, selector, extractor = load_classical()
            features = selector.transform(np.asarray(extractor(inp, training=False)))
            if not hasattr(clf, 'predict_proba'):
                raise UnavailableError('This classical model does not provide ranked probabilities.')
            probs = np.asarray(clf.predict_proba(features))[0]
            ordered_labels = [mapping.get(int(c), str(c)) if isinstance(c, (int, np.integer)) else str(c) for c in clf.classes_]
        if probs.ndim != 1 or len(probs) != len(ordered_labels) or not np.isfinite(probs).all() or (probs < 0).any() or (probs > 1).any() or not np.isclose(probs.sum(), 1, atol=0.05):
            raise UnavailableError('This model returned an incompatible result. Analysis was not saved.')
        ranked = np.argsort(probs)[::-1][:top_k]
        predictions = [{'label': ordered_labels[int(i)], 'confidence': float(probs[int(i)])} for i in ranked]
        return {'pipeline': pipeline, 'predictions': predictions, 'image_url': None,
                'took': round(time.perf_counter() - start, 3), 'uncertain': predictions[0]['confidence'] < 0.55,
                'notice': 'Model scores are estimates, not a confirmed diagnosis. Use only tomato, potato or bell pepper leaf photos; other images can still receive confident scores.'}
    finally:
        image.close()
        LOCK.release()
