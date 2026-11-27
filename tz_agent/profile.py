"""Профиль задания: редактируется перед стартом без изменения агентов."""
import json
from pathlib import Path
P = json.loads((Path(__file__).resolve().parents[1] / 'profile.json').read_text(encoding='utf-8'))
if not isinstance(P['weights'], dict) or not P['weights'] or any(not isinstance(v, (int,float)) or v <= 0 for v in P['weights'].values()):
    raise ValueError('profile.json: веса должны быть положительными')
