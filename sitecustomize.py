import os
import sys

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.join(REPO_ROOT, "sponge_real")
if os.path.isdir(PROJECT_ROOT):
    PROJECT_ROOT = os.path.abspath(PROJECT_ROOT)
    if PROJECT_ROOT not in sys.path:
        sys.path.insert(0, PROJECT_ROOT)
