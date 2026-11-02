"""在工作线程加载并复用本地级联，避免阻塞异步执行图。"""
import asyncio
from functools import lru_cache
from pathlib import Path
import sys
from threading import Lock
from types import SimpleNamespace

from app.core.config import get_settings

_router_lock = Lock()


@lru_cache(maxsize=1)
def _get_router():
    # 本地从 backend 启动时补充兄弟目录；Docker 通过 PYTHONPATH 指向挂载目录。
    project_root = Path(__file__).resolve().parents[3]
    if (project_root / "intent_classifier").is_dir() and str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    from intent_classifier.cascade import build_pipeline
    from intent_classifier.common import DEFAULT_CLASSIFIER_MODEL, ROOT

    settings = get_settings()
    args = SimpleNamespace(
        cpu=settings.INTENT_CPU, cpu_threads=settings.INTENT_CPU_THREADS,
        classifier_model=Path(settings.INTENT_CLASSIFIER_MODEL) if settings.INTENT_CLASSIFIER_MODEL else DEFAULT_CLASSIFIER_MODEL,
        embedding_model=Path(settings.INTENT_EMBEDDING_MODEL) if settings.INTENT_EMBEDDING_MODEL else ROOT / "embedding_model/bge-base-zh-v1.5",
        rules_file=ROOT / "intent_classifier/routers/rules/data/rules.json",
        routes_file=ROOT / "intent_classifier/routers/vector/data/examples.jsonl",
        vector_threshold=settings.INTENT_VECTOR_THRESHOLD,
        vector_margin=settings.INTENT_VECTOR_MARGIN,
        classifier_threshold=settings.INTENT_CLASSIFIER_THRESHOLD,
        classifier_margin=settings.INTENT_CLASSIFIER_MARGIN,
    )
    return build_pipeline(args, settings.INTENT_ROUTES)[0]


def _classify_sync(query: str) -> dict:
    # 同一进程仅初始化一次；串行访问本地模型，避免并发抢占设备。
    with _router_lock:
        return _get_router().route(query)


async def classify_local(query: str) -> dict:
    return await asyncio.to_thread(_classify_sync, query)
