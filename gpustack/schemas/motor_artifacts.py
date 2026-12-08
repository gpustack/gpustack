"""MindIE-Motor image variants and the engine combinations they support."""

from typing import List, Literal, Tuple

from packaging.specifiers import InvalidSpecifier, SpecifierSet
from packaging.version import InvalidVersion, Version
from pydantic import BaseModel, ConfigDict, Field, field_validator

EngineCoordinate = Tuple[str, str, str]
_VERSION_OPERATORS = ('>', '<', '=', '!', '~')


def normalize_motor_engine(value: str) -> str:
    if not isinstance(value, str):
        raise ValueError('Motor engine must be a string')
    engine = value.lower().replace('_', '-')
    return 'vllm-ascend' if engine == 'vllm' else engine


def normalize_motor_chip(value: str) -> str:
    if not isinstance(value, str):
        raise ValueError('Motor chip must be a string')
    chip = value.lower()
    return {'910b': 'a2', '950': 'a5'}.get(chip, chip)


def published_version(value: str) -> str:
    try:
        return str(Version(value))
    except InvalidVersion as exc:
        raise ValueError('version must be a published version') from exc


class MotorVariant(BaseModel):
    model_config = ConfigDict(extra='forbid')

    engine: Literal['vllm-ascend', 'sglang']
    engine_version: str
    chip: Literal['a2', 'a3', 'a5']
    os: str
    python: str

    _engine = field_validator('engine', mode='before')(normalize_motor_engine)
    _chip = field_validator('chip', mode='before')(normalize_motor_chip)
    _version = field_validator('engine_version')(published_version)


class MotorCompatibility(BaseModel):
    model_config = ConfigDict(extra='forbid')

    engine: Literal['vllm-ascend', 'sglang']
    engine_versions: List[str] = Field(min_length=1)
    """Exact engine versions or PEP 440 ranges for this chip."""
    chip: Literal['a2', 'a3', 'a5']

    _engine = field_validator('engine', mode='before')(normalize_motor_engine)
    _chip = field_validator('chip', mode='before')(normalize_motor_chip)

    @field_validator('engine_versions')
    @classmethod
    def validate_versions(cls, versions: List[str]) -> List[str]:
        try:
            return [
                (
                    str(SpecifierSet(requirement))
                    if requirement.startswith(_VERSION_OPERATORS)
                    else published_version(requirement)
                )
                for requirement in versions
            ]
        except InvalidSpecifier as exc:
            raise ValueError('invalid Motor engine version range') from exc

    def matches(self, engine: EngineCoordinate) -> bool:
        name, version, chip = engine
        if (
            normalize_motor_engine(name) != self.engine
            or normalize_motor_chip(chip) != self.chip
        ):
            return False
        try:
            actual = Version(version)
        except InvalidVersion:
            return False
        return any(
            (
                SpecifierSet(requirement).contains(actual, prereleases=True)
                if requirement.startswith(_VERSION_OPERATORS)
                else str(actual) == requirement
            )
            for requirement in self.engine_versions
        )


class MotorRecipeImage(BaseModel):
    """Apply verified engine compatibility to an exact Motor release variant."""

    model_config = ConfigDict(extra='forbid')

    release: str
    variant: MotorVariant
    compatibility: List[MotorCompatibility] = Field(min_length=1)

    _release = field_validator('release')(published_version)

    @property
    def coordinates(self) -> Tuple[str, ...]:
        variant = self.variant
        return (
            self.release,
            variant.engine,
            variant.engine_version,
            variant.chip,
            variant.os,
            variant.python,
        )
