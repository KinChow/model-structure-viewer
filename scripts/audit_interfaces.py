"""Opt-in pytest plugin for full-suite HTTP and CLI execution gates."""
from fastapi import FastAPI

from model_structure_viewer import cli
from model_structure_viewer.api import app

_http = set()
_commands = set()
_original = FastAPI.__call__


async def _observe(self, scope, receive, send):
    async def respond(event):
        if self is app and event["type"] == "http.response.start" and 200 <= event["status"] < 300:
            _http.add((scope["method"], scope["path"]))
        await send(event)

    await _original(self, scope, receive, respond)


def pytest_sessionstart(session):
    FastAPI.__call__ = _observe


def pytest_sessionfinish(session, exitstatus):
    import inspect

    from coverage import Coverage

    FastAPI.__call__ = _original
    if exitstatus:
        return
    routes = {(m, r.path) for r in app.routes if r.path.startswith("/api/") for m in r.methods}
    coverage = Coverage.current()
    lines = set(coverage.get_data().lines(cli.__file__) or [])
    commands = {k: v for k, v in vars(cli).items() if k.startswith("cmd_") and inspect.isfunction(v)}
    for name, command in commands.items():
        body, start = inspect.getsourcelines(command)
        if lines.intersection(range(start + 1, start + len(body))):
            _commands.add(name)
    print(f"HTTP 2xx {len(routes & _http)}/{len(routes)}, CLI {len(_commands)}/{len(commands)}")
    if not routes or not commands or routes - _http or commands.keys() - _commands:
        print("Uncovered interfaces", routes - _http, commands.keys() - _commands)
        session.exitstatus = 1
