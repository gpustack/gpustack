"""Deployment recipes an admin manages in the UI, one model per row.

They sit above every catalog source's recipes: a row naming a model that
already has a recipe adds its configurations to it, one naming a new model
becomes a recipe of its own. The merge lands in ``catalog_model_entries`` with
the rest, so everything that reads recipes reads them from there.
"""

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict
from sqlalchemy import JSON, Column, UniqueConstraint
from sqlmodel import SQLModel, Field as SQLField

from gpustack.mixins import BaseModelMixin
from .recipes import Recipe, RecipeOrigin, RecipeVariant

# ``RecipeOrigin.source`` of a configuration managed in the UI.
CUSTOM_RECIPE_SOURCE = "custom"


class CustomRecipeBase(SQLModel):
    # The model's repository, as the recipe it joins is named.
    name: str
    # The recipe as written: its configurations, and the model's details where
    # no other recipe has them.
    recipe: Dict[str, Any] = SQLField(sa_column=Column(JSON), default_factory=dict)


class CustomRecipe(CustomRecipeBase, BaseModelMixin, table=True):
    __tablename__ = "custom_recipes"
    __table_args__ = (UniqueConstraint("name", name="uix_custom_recipes_name"),)
    id: Optional[int] = SQLField(default=None, primary_key=True)


class CustomRecipeVariantIn(RecipeVariant):
    # Written by the server: a custom configuration's origin is the UI.
    origin: Optional[RecipeOrigin] = None


class CustomRecipeIn(Recipe):
    """A recipe as the UI submits it. What the server works out itself — the
    configurations' origin and verification, the checkpoints' fingerprints —
    may be left out."""

    variants: List[CustomRecipeVariantIn]


class CustomRecipePublic(BaseModel):
    id: int
    name: str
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
