"""A backup of the folder with the data."""

import contextlib
import shutil
import time


def copied(source, target):
    """A copy of the folder. A thread of a test before this one can close a database in this moment."""
    for _ in range(20):
        with contextlib.suppress(shutil.Error):
            return shutil.copytree(source, target)
        shutil.rmtree(target)
        time.sleep(0.1)
    raise AssertionError("it is never quiet")
