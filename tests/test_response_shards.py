"""Exercise the full response sharding suite even on one-device systems."""
import os
from pathlib import Path
import subprocess
import sys


def test_response_shards():
    # Logical CPU devices must be configured before the first JAX import.
    # Isolate this setting from the running test process and other suites.
    env = dict(os.environ, JAX_PLATFORMS="cpu", JAX_NUM_CPU_DEVICES="3",
               XLA_FLAGS="--xla_force_host_platform_device_count=3")
    subprocess.run([sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider",
                    str(Path(__file__).with_name("check_response_shards.py"))],
                   env=env, check=True)
