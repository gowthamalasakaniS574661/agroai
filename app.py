"""ASGI development entry point; Namecheap serves native WSGI through Passenger."""
from fastapi import FastAPI
from starlette.middleware.wsgi import WSGIMiddleware
from wsgi_app import application
app = FastAPI(title='AgroAI', docs_url=None, redoc_url=None, openapi_url=None)
app.mount('/', WSGIMiddleware(application))
