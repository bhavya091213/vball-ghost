from __future__ import annotations

import pytest

from vbghost.config import raw_dataset_available, tracking_root

EXTRAS_AVAILABLE = tracking_root().is_dir()
RAW_AVAILABLE = raw_dataset_available()

needs_extras = pytest.mark.skipif(not EXTRAS_AVAILABLE, reason="extras annotations not on disk")
needs_raw = pytest.mark.skipif(not RAW_AVAILABLE, reason="raw Volleyball dataset not on disk")
