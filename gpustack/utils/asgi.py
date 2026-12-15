from starlette.types import Scope


def get_route_path(scope: Scope) -> str:
    """Return the ASGI request path with ``root_path`` stripped when mounted."""
    path: str = scope["path"]
    root_path = scope.get("root_path", "")
    if not root_path or not path.startswith(root_path):
        return path
    if path == root_path:
        return ""
    if path[len(root_path)] == "/":
        return path[len(root_path) :]
    return path
