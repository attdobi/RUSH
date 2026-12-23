"""The public lab has the two system prompts, never the per-batch inputs."""
import hashlib
import json

from scripts.build_drafter_prompts import OUTPUT, export


def test_public_drafter_templates():
    raw = OUTPUT.read_text(encoding='utf-8')
    assert raw == export(), 'Refresh with python -m scripts.build_drafter_prompts'
    data = json.loads(raw)
    assert set(data) == {'schema', 'area', 'original', 'contrastive'}
    # Historical prompt checked against the 15 recorded batches. A future
    # change to the default writer must not silently rewrite that history.
    assert hashlib.sha256(data['original'].encode()).hexdigest() == (
        '3c6fdeb0b0ae9adfa865dcbafecfa6508dbd2f04d075099a9c59617f5ee0fe8a'
    )
    assert 'training_role' in data['contrastive']
    assert 'data:image/' not in raw
