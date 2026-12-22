"""Make the source package available to CLI subprocesses during tests."""
import os
from pathlib import Path

source = str(Path(__file__).resolve().parents[1] / "src")
os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, (source, os.environ.get("PYTHONPATH", ""))))

import pytest
from kognos.index import SqliteIndex
from kognos.models import CallerContext

@pytest.fixture
def setup(tmp_path):
    vault = tmp_path / "vault"
    vault.mkdir()
    (vault / "a.md").write_text('''---
title: Alpha
ontology_class: Policy
collection: policies
classification: internal
zones: [advisory]
owner: team
approval_status: approved
recorded_at: 2020-01-01
valid_from: 2020-01-01
sections:
  - anchor: secret
    classification: confidential
supersedes: [[old]]
---
Root alpha.
## Public
Alpha policy. related:: [[b|Bee]]
## Secret
Hidden alpha password.
''')
    (vault / "b.md").write_text('''---
collection: policies
classification: internal
zones: [advisory]
approval_status: approved
recorded_at: 2021-01-01
---
# Next
Alpha [[c]]
''')
    (vault / "c.md").write_text('''---
collection: policies
classification: internal
zones: [advisory]
approval_status: draft
---
# Draft
Alpha [[a]]
''')
    index = SqliteIndex()
    assert index.rebuild_from_vault(vault) == 3
    caller = CallerContext("agent", "help", ["policies"], ["advisory"], "internal")
    return vault, index, caller

