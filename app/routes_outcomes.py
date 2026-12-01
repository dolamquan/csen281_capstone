"""Track-record routes: accuracy on resolved live fires, the labelled export, and background job status.

    GET /api/outcomes/summary     model card, scores on resolved live fires, pending count, drift, limits
    GET /api/outcomes/export.csv  resolved live fires as labelled training rows (streamed CSV)
    GET /api/jobs/status          [{name, interval_s, last_run_ms, ok, message}]
"""
import io
from collections.abc import Callable, Iterator

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from app import outcomes

CSV_CHUNK_ROWS = 500


def build_router(get_store: Callable, get_live: Callable, get_jobs: Callable | None = None) -> APIRouter:
    """`get_live` may raise HTTPException(503) when live mode is off; `get_jobs` returns a Scheduler or None."""
    router = APIRouter()

    def live_or_none():
        try:
            return get_live()
        except HTTPException:
            return None

    @router.get('/api/outcomes/summary')
    def outcomes_summary() -> dict:
        return outcomes.summary(get_store(), live_or_none())

    @router.get('/api/outcomes/export.csv')
    def outcomes_export() -> StreamingResponse:
        store, live = get_store(), live_or_none()
        frame = outcomes.labelled_frame(live.outcome_rows() if live is not None else [], list(store.features))

        def chunks() -> Iterator[str]:
            for start in range(0, max(len(frame), 1), CSV_CHUNK_ROWS):
                buf = io.StringIO()
                frame.iloc[start:start + CSV_CHUNK_ROWS].to_csv(buf, index=False, header=start == 0)
                yield buf.getvalue()

        return StreamingResponse(chunks(), media_type='text/csv',
                                 headers={'Content-Disposition': 'attachment; filename="live_labelled.csv"'})

    @router.get('/api/jobs/status')
    def jobs_status() -> list[dict]:
        scheduler = get_jobs() if get_jobs is not None else None
        return scheduler.status() if scheduler is not None else []

    return router
