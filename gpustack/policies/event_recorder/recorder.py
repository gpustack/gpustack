from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from enum import Enum
from logging import Logger
from typing import Dict, Iterator, List, Optional
from gpustack.schemas.models import Model

_QUIET_SELECTOR_INFO: ContextVar[bool] = ContextVar(
    "_QUIET_SELECTOR_INFO", default=False
)


@contextmanager
def quiet_selector_info_logs() -> Iterator[None]:
    """Downgrade per-probe selector info logs while counting group capacity."""
    token = _QUIET_SELECTOR_INFO.set(True)
    try:
        yield
    finally:
        _QUIET_SELECTOR_INFO.reset(token)


def log_selector_info(selector_logger: Logger, msg: str, *args) -> None:
    """Emit selector info at debug while probing a group placement."""
    if _QUIET_SELECTOR_INFO.get():
        selector_logger.debug(msg, *args)
    else:
        selector_logger.info(msg, *args)


class EventLevelEnum(str, Enum):
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


class Event:
    def __init__(
        self,
        level: EventLevelEnum,
        action: str,
        message: str,
        reason: Optional[str] = None,
        **kwargs,
    ):
        self.level = level
        self.action = action
        self.message = message
        self.reason = reason
        self.timestamp = datetime.now(timezone.utc).isoformat()
        for key, value in kwargs.items():
            setattr(self, key, value)


class EventCollector:
    def __init__(self, model: Model, event_logger: Optional[Logger] = None):
        self.events: List[Event] = []
        self._event_logger = event_logger
        self._model = model
        self._event_keys: Dict[str, True] = {}

    def add(self, event_level: EventLevelEnum, action: str, message: str, **kwargs):
        key = f"{event_level}-{action}-{message}"
        if key in self._event_keys:
            return

        self.events.append(Event(event_level, action, message, **kwargs))
        self._event_keys[key] = True

        if self._event_logger:
            if event_level == EventLevelEnum.ERROR:
                self._event_logger.error(
                    "Action: %s, %s, %s, model: %s",
                    action,
                    message,
                    kwargs,
                    self._model.readable_source,
                )
            elif event_level == EventLevelEnum.WARNING:
                self._event_logger.warning(
                    "Action: %s, %s, %s, model: %s",
                    action,
                    message,
                    kwargs,
                    self._model.readable_source,
                )
            else:
                log_selector_info(
                    self._event_logger,
                    "Action: %s, %s, %s, model: %s",
                    action,
                    message,
                    kwargs,
                    self._model.readable_source,
                )
