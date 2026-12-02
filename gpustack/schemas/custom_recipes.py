"""Deployment recipes managed in the UI, one model per row, an Org's own or
the platform's.

They sit above every catalog source's recipes: a row naming a model that
already has a recipe adds its configurations to it, one naming a new model
becomes a recipe of its own. The platform's merge lands in
``catalog_model_entries`` with the rest; an Org's join that when the Org reads
recipes, and only then, so no other Org sees them.
"""

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict
from sqlalchemy import JSON, Column, ForeignKey, Integer, UniqueConstraint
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


class CustomRecipe(CustomRecipeBase, BaseModelMixin, table=True):
    __tablename__ = "custom_recipes"
    # One per model in each Org. The platform's, whose owner is NULL, which a
    # unique constraint does not compare, are kept one per model by the routes.
    __table_args__ = (
        UniqueConstraint(
            "name", "owner_principal_id", name="uix_custom_recipes_name_per_owner"
        ),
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


class CustomRecipePublic(BaseModel):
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
