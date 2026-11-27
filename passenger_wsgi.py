import os
import sys
from pathlib import Path
root = str(Path(__file__).resolve().parent)
sys.path.insert(0, root)
os.chdir(root)
from wsgi_app import application
