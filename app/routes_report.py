"""POST /api/report: the scenario Result JSON in, a printable HTML plan report out (see app/report.py)."""
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import HTMLResponse
from pydantic import ValidationError

from app.limits import heavy
from app.report import CSP, ReportInput, render_report

MAX_BODY_BYTES = 2 * 1024 * 1024
MAX_ERRORS_SHOWN = 5


async def _read_capped(request: Request) -> bytes:
    declared = request.headers.get('content-length')
    if declared is not None and declared.isdigit() and int(declared) > MAX_BODY_BYTES:
        raise HTTPException(status_code=413, detail='Scenario is larger than 2 MB')
    body = bytearray()
    async for chunk in request.stream():
        body += chunk
        if len(body) > MAX_BODY_BYTES:
            raise HTTPException(status_code=413, detail='Scenario is larger than 2 MB')
    return bytes(body)


def build_router() -> APIRouter:
    router = APIRouter()

    @router.post('/api/report', response_class=HTMLResponse, dependencies=[Depends(heavy)],
                 summary='Printable plan report (HTML) for a region scenario result')
    async def report(request: Request) -> HTMLResponse:
        body = await _read_capped(request)
        if not body.strip():
            raise HTTPException(status_code=422, detail='Send the scenario result as JSON')
        try:
            data = ReportInput.model_validate_json(body)
        except ValidationError as exc:
            errors = [{'loc': list(err['loc']), 'msg': err['msg']} for err in exc.errors()[:MAX_ERRORS_SHOWN]]
            raise HTTPException(status_code=422, detail=errors) from None
        return HTMLResponse(render_report(data), headers={
            'Content-Security-Policy': CSP,
            'X-Content-Type-Options': 'nosniff',
            'Referrer-Policy': 'no-referrer',
            'Cache-Control': 'no-store',
        })

    return router
