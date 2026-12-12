"""In-memory, thread-safe progress registry for long-running summarize/ask jobs."""
import threading
import time

_TTL_SECONDS = 60
_JOBS: dict[tuple[str, str], dict] = {}
_LOCK = threading.Lock()


def _now() -> float:
    return time.monotonic()


def _prune_locked(now: float) -> None:
    stale = [k for k, j in _JOBS.items()
             if j["finished_at"] is not None and now - j["finished_at"] > _TTL_SECONDS]
    for k in stale:
        del _JOBS[k]


def start(doc_id: str, mode: str) -> None:
    with _LOCK:
        now = _now()
        _prune_locked(now)
        _JOBS[(doc_id, mode)] = {"stage": None, "done": None, "total": None, "detail": None,
                                 "started": now, "finished_at": None}


def update(doc_id: str, mode: str, stage: str, done: int | None = None,
           total: int | None = None, detail: str | None = None) -> None:
    with _LOCK:
        job = _JOBS.get((doc_id, mode))
        if job is None:
            return
        job.update(stage=stage, done=done, total=total, detail=detail)


def finish(doc_id: str, mode: str) -> None:
    with _LOCK:
        job = _JOBS.get((doc_id, mode))
        if job is not None:
            job["finished_at"] = _now()


def get(doc_id: str, mode: str) -> dict | None:
    with _LOCK:
        now = _now()
        _prune_locked(now)
        job = _JOBS.get((doc_id, mode))
        if job is None:
            return None
        return {"stage": job["stage"], "done": job["done"], "total": job["total"],
                "detail": job["detail"], "finished": job["finished_at"] is not None,
                "elapsed": round(now - job["started"], 2)}


def _reset() -> None:
    with _LOCK:
        _JOBS.clear()
