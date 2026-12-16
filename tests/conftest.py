"""Keep ordinary tests from writing to the user's persistent JAX cache."""

import os

os.environ["RESEARCH_JAX_CACHE_DIR"] = ""
os.environ["RESEARCH_RUNTIME_DB"] = ""
