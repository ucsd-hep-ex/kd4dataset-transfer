"""Add newly registered runs to the command snapshot. Existing entries are never rewritten."""
import json
import os

from kd4dataset_transfer import registry, runs  # noqa: F401

path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'snapshots', 'commands.json')
frozen = json.load(open(path)) if os.path.exists(path) else {}
added = [r.id for r in runs.RUNS.values() if r.id not in frozen]
for r in runs.RUNS.values():
    frozen.setdefault(r.id, runs.weaver_command(r, runs.NRP))
json.dump(frozen, open(path, 'w'), indent=1)
print('added %d run(s): %s' % (len(added), added))
