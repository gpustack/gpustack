"""Engine compatibility policy. Resource and launch invariants stay at their call sites."""

from typing import List, Literal, Optional

from pydantic import BaseModel, Field

from gpustack.utils.redaction import collect_secrets, redact_text

SchedulerValidation = Literal["strict", "warn"]


class EngineCompatibilityError(ValueError):
    """A known engine rule, distinct from a parsing or resource failure."""


def server_validation() -> Optional[SchedulerValidation]:
    from gpustack.config.config import get_global_config

    return getattr(get_global_config(), "scheduler_validation", None)


def validation_mode(model, role=None) -> SchedulerValidation:
    """Resolve the server mandate before consulting saved preferences."""
    return (
        server_validation()
        or getattr(role, "scheduler_validation", None)
        or getattr(model, "scheduler_validation", None)
        or "strict"
    )


def preserve_validation_preferences(
    model, stored=None, *, worker=False, preserve_omitted_roles=True
) -> None:
    """Preserve hidden controls and omitted role preferences on sparse writes."""
    locked = worker or server_validation() is not None
    if locked:
        model.scheduler_validation = getattr(stored, "scheduler_validation", None)
    previous = {role.name: role for role in getattr(stored, "roles", None) or []}
    for role in model.roles or []:
        if locked or (
            preserve_omitted_roles
            and "scheduler_validation" not in role.model_fields_set
        ):
            role.scheduler_validation = getattr(
                previous.get(role.name), "scheduler_validation", None
            )


class EngineValidation(BaseModel):
    """One placement's policy and actual violations. Never share across candidates."""

    mode: SchedulerValidation
    warnings: List[str] = Field(default_factory=list)

    @classmethod
    def for_model(cls, model, *, config=None) -> "EngineValidation":
        return cls(
            mode=getattr(config, "scheduler_validation", None) or validation_mode(model)
        )

    @classmethod
    def from_placement(cls, instance) -> Optional["EngineValidation"]:
        """Reuse the saved mode without appending to the placement's warnings."""
        decision = getattr(instance, "scheduler_validation_result", None)
        return cls(mode=decision.mode) if decision else None

    @classmethod
    def for_launch(cls, instance) -> "EngineValidation":
        # The Worker has its own Config. Only the server decides the launch policy.
        return cls.from_placement(instance) or cls(mode="strict")

    def warn(self, message: str) -> bool:
        """Return False when the caller must use its normal rejection path."""
        if self.mode != "warn":
            return False
        if message not in self.warnings:
            self.warnings.append(message)
        return True

    def check(self, message: str) -> None:
        if not self.warn(message):
            raise EngineCompatibilityError(message)

    def redact_warnings(self, model: BaseModel) -> None:
        """Mask model secrets before persisting or reporting the final warnings."""
        if self.warnings:
            secrets = collect_secrets(model.model_dump())
            self.warnings = [redact_text(message, secrets) for message in self.warnings]


def skip_legacy_pairing(model) -> bool:
    """Only legacy deployments can opt out of pairing without a policy decision."""
    from gpustack.utils.envs import should_skip_model_evaluation

    return (
        should_skip_model_evaluation(getattr(model, "env", None))
        and not server_validation()
        and not getattr(model, "scheduler_validation", None)
        and not any(
            getattr(role, "scheduler_validation", None)
            for role in getattr(model, "roles", None) or []
            if role.name in ("prefill", "decode")
        )
    )


def pair_validation(
    model, left: str = "prefill", right: str = "decode"
) -> EngineValidation:
    """A pair-wide waiver requires both participating roles to permit it."""
    from gpustack.schemas.models import find_role

    allowed = all(
        validation_mode(model, find_role(model, name)) == "warn"
        for name in (left, right)
    )
    return EngineValidation(mode="warn" if allowed else "strict")


def skip_legacy_architecture(model) -> bool:
    from gpustack.utils.envs import should_skip_model_evaluation

    return (
        (
            getattr(model, "_deployment_skip_model_evaluation", False)
            or should_skip_model_evaluation(model.env)
        )
        and not server_validation()
        and not getattr(model, "scheduler_validation", None)
    )
