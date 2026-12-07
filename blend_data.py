"""Fresh artifact root, unchanged time grids and native data bindings."""
from pathlib import Path

from k_data import Data as Parent, TASKS, SEEDS, DEVICE, L, H, REFERENCE, ROOT as PREVIOUS

ROOT=Path("reports_blend")


def archive(task,fold):
    return PREVIOUS/task/fold


class Data(Parent):
    def __init__(self,task):
        super().__init__(task)
        self.root=ROOT/task
