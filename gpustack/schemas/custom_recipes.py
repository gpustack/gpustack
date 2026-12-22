"""Deployment recipes managed in the UI, one model per row, an Org's own or
the platform's.

They sit above every catalog source's recipes: a row naming a model that
already has a recipe adds its configurations to it, one naming a new model
becomes a recipe of its own. The platform's merge lands in
``catalog_model_entries`` with the rest; an Org's join that when the Org reads
recipes, and only then, so no other Org sees them.
"""

from datetime import datetime
from hashlib import sha256
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, ValidationError, model_validator
from sqlalchemy import JSON, Column, ForeignKey, Integer, String, UniqueConstraint
from sqlmodel import SQLModel, Field as SQLField

from gpustack.api.exceptions import ClientFacingValidationError
from gpustack.mixins import BaseModelMixin
from .recipes import Recipe, RecipeOrigin, RecipeVariant

# ``RecipeOrigin.source`` of a configuration managed in the UI.
CUSTOM_RECIPE_SOURCE = "custom"


class CustomRecipeBase(SQLModel):
    # The model's repository, as the recipe it joins is named.
    name: str
    # The recipe as written: its configurations, and the model's details where
    # no other recipe has them.
    recipe: Dict[str, Any] = SQLField(
        sa_column=Column(JSON, nullable=False), default_factory=dict
    )
    # The Org it is of; NULL is the platform's, which every Org sees.
    owner_principal_id: Optional[int] = SQLField(
        default=None,
        sa_column=Column(
            Integer, ForeignKey("principals.id", ondelete="CASCADE"), nullable=True
        ),
    )


def model_key(name: str) -> str:
    """Hub names are case insensitive, local paths are case sensitive."""
    name = name.strip().rstrip("/")
    return name if name.startswith("/") else name.lower()


def recipe_scope_key(owner: Optional[int], name: str) -> str:
    """A bounded, collation-independent lookup key for an immutable owner and model."""
    return sha256(f"{owner}:{model_key(name)}".encode()).hexdigest()


def _scope_key(context) -> str:
    params = context.get_current_parameters()
    return recipe_scope_key(params.get("owner_principal_id"), params["name"])


_revision = Column(Integer, nullable=False)


class CustomRecipe(CustomRecipeBase, BaseModelMixin, table=True):
    __tablename__ = "custom_recipes"
    # The scope key includes the owner even for platform rows with a NULL FK.
    scope_key: str = SQLField(
        sa_column=Column(String(64), nullable=False, default=_scope_key)
    )
    revision: int = SQLField(default=1, sa_column=_revision)
    __mapper_args__ = {"version_id_col": _revision}
    __table_args__ = (
        UniqueConstraint("scope_key", name="uix_custom_recipes_name_per_owner"),
    )
    id: Optional[int] = SQLField(default=None, primary_key=True)


class CustomRecipeVariantIn(RecipeVariant):
    # Written by the server: a custom configuration's origin is the UI.
    origin: Optional[RecipeOrigin] = None


class CustomRecipeIn(Recipe):
    """A recipe as the UI submits it. What the server works out itself — the
    configurations' origin and verification, the checkpoints' fingerprints —
    may be left out."""

    variants: List[CustomRecipeVariantIn]

    @model_validator(mode="wrap")
    @classmethod
    def _validate_document(cls, value, handler):
        # The HTTP validation handler can display raw input. Keep credentials
        # out of errors even when several roles have invalid environments.
        try:
            return handler(value)
        except ValidationError as exc:
            first = exc.errors(include_input=False)[0]
            path = ".".join(map(str, first["loc"]))
            raise ClientFacingValidationError(f"{path}: {first['msg']}") from exc


class CustomRecipePublic(BaseModel):
    revision: int
    id: int
    name: str
    owner_principal_id: Optional[int] = None
    recipe: Recipe
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None

    model_config = ConfigDict(from_attributes=True)


class CustomRecipesPublic(BaseModel):
    items: List[CustomRecipePublic]


class RecipeVariantRef(BaseModel):
    # The recipe as ``/recipes`` lists it, and the configuration's name in it.
    recipe_id: str
    name: str


class RecipeExportRequest(BaseModel):
    variants: Optional[List[RecipeVariantRef]] = None
    """Configurations to export; omitted means every one made in the UI."""


class CustomRecipeImportRequest(BaseModel):
    content: str
    """A recipe document's text; the client reads the file and sends it."""


class CustomRecipeImportResult(BaseModel):
    # The custom recipes written, by model: new ones, and those the document
    # added configurations to or replaced some of.
    created: List[str]
    updated: List[str]
    # The configurations the document holds.
    variants: int
