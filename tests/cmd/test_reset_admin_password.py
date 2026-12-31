import argparse

import pytest
from datetime import datetime, timezone
from unittest.mock import MagicMock

from gpustack.cmd import reset_admin_password
from gpustack.schemas.users import AuthProviderEnum, UserPublic, UserUpdate


def _admin_user(user_id: int = 1) -> UserPublic:
    now = datetime.now(timezone.utc)
    return UserPublic(
        id=user_id,
        username="admin",
        is_admin=True,
        is_active=True,
        full_name="Admin User",
        source=AuthProviderEnum.Local.value,
        require_password_change=False,
        created_at=now,
        updated_at=now,
    )


def test_reset_admin_password_updates_user_by_id(monkeypatch, capsys):
    """CLI must target PUT /v2/users/{id} with require_password_change=True so
    password rotation goes through the admin endpoint rather than /users/me."""
    admin = _admin_user(user_id=7)
    generated = "ResetPassw0rd!"

    users_client = MagicMock()
    users_client.get.return_value = admin
    clientset_instance = MagicMock()
    clientset_instance.users = users_client
    clientset_cls = MagicMock(return_value=clientset_instance)

    monkeypatch.setattr(reset_admin_password, "ClientSet", clientset_cls)
    monkeypatch.setattr(
        reset_admin_password, "generate_secure_password", lambda: generated
    )

    args = argparse.Namespace(
        server_url="http://127.0.0.1:8080",
        api_key="gpustack_test_key",
        data_dir=None,
        jwt_secret_key=None,
        admin_username="admin",
    )
    reset_admin_password.run(args)

    users_client.get.assert_called_once_with("me")
    users_client.update.assert_called_once()
    target_id, payload = users_client.update.call_args.args
    assert target_id == admin.id
    assert isinstance(payload, UserUpdate)
    assert payload.password == generated
    assert payload.require_password_change is True
    assert f"Reset admin password: {generated}" in capsys.readouterr().out


def test_reset_admin_password_exits_non_zero_on_failure(monkeypatch):
    """A failed reset must not exit 0 - the other subcommands that log a
    fatal error exit 1, and callers check the exit code, not the log."""
    clientset_cls = MagicMock(side_effect=RuntimeError("cannot connect"))
    monkeypatch.setattr(reset_admin_password, "ClientSet", clientset_cls)

    args = argparse.Namespace(
        server_url="http://127.0.0.1:8080",
        api_key="gpustack_test_key",
        data_dir=None,
        jwt_secret_key=None,
        admin_username="admin",
    )

    with pytest.raises(SystemExit) as exc_info:
        reset_admin_password.run(args)

    assert exc_info.value.code == 1
