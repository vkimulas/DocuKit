"""Optional local multilingual embedding model. No implicit downloads or cloud calls."""
import os
from functools import lru_cache
from pathlib import Path

@lru_cache(maxsize=1)
def encoder(path):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(path,local_files_only=True,trust_remote_code=False,device='cpu')

def local_encoder():
    path=os.getenv('SPECGUARD_EMBEDDING_PATH','').strip()
    if not path:return None
    if not Path(path).is_dir(): raise ValueError('Путь к локальной модели embeddings не существует')
    return encoder(str(Path(path).resolve()))
