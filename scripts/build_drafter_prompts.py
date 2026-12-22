"""Export static GenAI system prompts only. No run records or user messages."""
import json
from pathlib import Path

from pipeline.experiment.focused_training import writer_templates

OUTPUT = Path(__file__).resolve().parents[1] / 'web' / 'drafter.json'


def export() -> str:
    prompts = writer_templates()
    return json.dumps({'schema': 'rush.drafter/1', 'area': 'Generative_AI',
                       'original': prompts['original'], 'contrastive': prompts['contrastive']},
                      ensure_ascii=False, indent=2) + '\n'


if __name__ == '__main__':
    OUTPUT.write_text(export(), encoding='utf-8')
