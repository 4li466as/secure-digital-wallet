"""Google Cloud Vision Web Detection (reverse image search) adapter.

Wraps the official ``google-cloud-vision`` client.  The adapter never modifies
the existing MPI or CUDA implementations; it is called from the analysis
orchestrator as one optional component.
"""

from .client import *  # noqa: F401,F403
from .client import (  # noqa: F401
    MODEL_LABEL,
    COMPONENT_NAME,
    dependency_status,
    credentials_status,
    status,
    model_status,
    search,
    run,
    run_all,
    detect_web,
    web_detection,
    analyze,
    component,
)
