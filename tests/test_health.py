from httpx import ASGITransport, AsyncClient

from app.main import create_app


async def test_health_ok() -> None:
    app = create_app()
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "version": app.version}


async def test_openapi_lists_health() -> None:
    async with AsyncClient(transport=ASGITransport(app=create_app()), base_url="http://test") as c:
        resp = await c.get("/openapi.json")
    assert resp.status_code == 200
    assert "/health" in resp.json()["paths"]


async def test_demo_page_served() -> None:
    async with AsyncClient(transport=ASGITransport(app=create_app()), base_url="http://test") as c:
        resp = await c.get("/demo/")
    assert resp.status_code == 200
    assert "/stream" in resp.text
