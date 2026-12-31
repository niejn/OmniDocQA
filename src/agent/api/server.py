"""Public API entry point for the product support service."""
from support_api import app, warmup


def create_app():
    return app


def run_server(host: str = "127.0.0.1", port: int = 8000):
    import uvicorn

    warmup()
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    run_server()
