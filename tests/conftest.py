import os, sys
SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
if SRC not in sys.path:
    sys.path.insert(0, SRC)


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "realsense: Requires physical Intel RealSense D435 camera hardware",
    )
    config.addinivalue_line(
        "markers",
        "gpu: Requires CUDA GPU and PP_GPU_TESTS=1",
    )
