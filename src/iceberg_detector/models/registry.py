"""Model Registry for managing ML model versions and deployments."""

import json
import logging
import shutil
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from .detection import BaseDetector

logger = logging.getLogger(__name__)


class ModelStatus(str, Enum):
    """Model deployment status."""

    STAGING = "staging"
    PRODUCTION = "production"
    ARCHIVED = "archived"
    EXPERIMENTAL = "experimental"


class ModelMetadata(BaseModel):
    """Metadata for a registered model."""

    model_id: str
    name: str
    version: str
    model_type: str
    status: ModelStatus = ModelStatus.STAGING
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime | None = None
    metrics: dict[str, float] = Field(default_factory=dict)
    hyperparameters: dict[str, Any] = Field(default_factory=dict)
    feature_names: list[str] = Field(default_factory=list)
    tags: set[str] = Field(default_factory=set)
    description: str = ""
    training_data_hash: str | None = None
    model_hash: str | None = None
    deployment_config: dict[str, Any] = Field(default_factory=dict)


@dataclass
class ModelVersion:
    """Represents a specific version of a model."""

    metadata: ModelMetadata
    model_path: Path
    detector: BaseDetector | None = None
    _loaded: bool = False

    def load(self) -> BaseDetector:
        """Load the model if not already loaded."""
        if not self._loaded or self.detector is None:
            self.detector = joblib.load(self.model_path)
            self._loaded = True
        return self.detector

    def unload(self) -> None:
        """Unload the model from memory."""
        self.detector = None
        self._loaded = False


class ModelRegistry:
    """Registry for managing ML model versions and deployments."""

    def __init__(self, registry_path: str | Path):
        """Initialize the model registry.

        Args:
            registry_path: Path to the registry directory
        """
        self.registry_path = Path(registry_path)
        self.registry_path.mkdir(parents=True, exist_ok=True)

        self.models_dir = self.registry_path / "models"
        self.models_dir.mkdir(exist_ok=True)

        self.metadata_file = self.registry_path / "registry.json"
        self.models: dict[str, ModelVersion] = {}
        self.production_model: str | None = None

        self._load_registry()

    def _load_registry(self) -> None:
        """Load existing registry from disk."""
        if self.metadata_file.exists():
            try:
                with open(self.metadata_file) as f:
                    registry_data = json.load(f)

                for model_id, metadata_dict in registry_data.get("models", {}).items():
                    metadata = ModelMetadata(**metadata_dict)
                    model_path = self.models_dir / model_id / "model.pkl"

                    if model_path.exists():
                        self.models[model_id] = ModelVersion(
                            metadata=metadata, model_path=model_path
                        )

                        if metadata.status == ModelStatus.PRODUCTION:
                            self.production_model = model_id

                logger.info(f"Loaded {len(self.models)} models from registry")

            except Exception as e:
                logger.error(f"Error loading registry: {e}")
                self.models = {}

    def _save_registry(self) -> None:
        """Save registry metadata to disk."""
        registry_data = {
            "models": {
                model_id: model.metadata.model_dump(mode="json")
                for model_id, model in self.models.items()
            },
            "production_model": self.production_model,
            "updated_at": datetime.utcnow().isoformat(),
        }

        with open(self.metadata_file, "w") as f:
            json.dump(registry_data, f, indent=2, default=str)

    def register_model(
        self,
        detector: BaseDetector,
        name: str,
        version: str,
        model_type: str,
        metrics: dict[str, float] | None = None,
        hyperparameters: dict[str, Any] | None = None,
        feature_names: list[str] | None = None,
        tags: set[str] | None = None,
        description: str = "",
        auto_promote: bool = False,
    ) -> str:
        """Register a new model in the registry.

        Args:
            detector: The detector model to register
            name: Model name
            version: Model version
            model_type: Type of model (e.g., 'random_forest', 'lstm')
            metrics: Model performance metrics
            hyperparameters: Model hyperparameters
            feature_names: List of feature names used
            tags: Set of tags for the model
            description: Model description
            auto_promote: Whether to automatically promote to production

        Returns:
            Model ID
        """
        # Generate unique model ID
        model_id = f"{name}_{version}_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}"

        # Create model directory
        model_dir = self.models_dir / model_id
        model_dir.mkdir(parents=True, exist_ok=True)

        # Save model
        model_path = model_dir / "model.pkl"
        joblib.dump(detector, model_path)

        # Create metadata
        metadata = ModelMetadata(
            model_id=model_id,
            name=name,
            version=version,
            model_type=model_type,
            metrics=metrics or {},
            hyperparameters=hyperparameters or {},
            feature_names=feature_names or [],
            tags=tags or set(),
            description=description,
            status=ModelStatus.PRODUCTION if auto_promote else ModelStatus.STAGING,
        )

        # Register model
        self.models[model_id] = ModelVersion(
            metadata=metadata, model_path=model_path, detector=detector, _loaded=True
        )

        # Auto-promote if requested
        if auto_promote:
            self.promote_to_production(model_id)

        # Save registry
        self._save_registry()

        logger.info(f"Registered model {model_id} with status {metadata.status}")
        return model_id

    def get_model(self, model_id: str) -> ModelVersion | None:
        """Get a specific model version.

        Args:
            model_id: Model ID

        Returns:
            ModelVersion or None if not found
        """
        return self.models.get(model_id)

    def get_production_model(self) -> ModelVersion | None:
        """Get the current production model.

        Returns:
            Production ModelVersion or None
        """
        if self.production_model:
            return self.models.get(self.production_model)
        return None

    def promote_to_production(self, model_id: str) -> bool:
        """Promote a model to production.

        Args:
            model_id: Model ID to promote

        Returns:
            True if successful
        """
        if model_id not in self.models:
            logger.error(f"Model {model_id} not found")
            return False

        # Demote current production model
        if self.production_model and self.production_model != model_id:
            old_model = self.models[self.production_model]
            old_model.metadata.status = ModelStatus.ARCHIVED
            old_model.metadata.updated_at = datetime.utcnow()
            logger.info(f"Demoted {self.production_model} from production")

        # Promote new model
        new_model = self.models[model_id]
        new_model.metadata.status = ModelStatus.PRODUCTION
        new_model.metadata.updated_at = datetime.utcnow()
        self.production_model = model_id

        # Save registry
        self._save_registry()

        logger.info(f"Promoted {model_id} to production")
        return True

    def list_models(
        self,
        status: ModelStatus | None = None,
        model_type: str | None = None,
        tags: set[str] | None = None,
    ) -> list[ModelMetadata]:
        """List models in the registry.

        Args:
            status: Filter by status
            model_type: Filter by model type
            tags: Filter by tags (models must have all specified tags)

        Returns:
            List of model metadata
        """
        models = []

        for model in self.models.values():
            metadata = model.metadata

            # Apply filters
            if status and metadata.status != status:
                continue
            if model_type and metadata.model_type != model_type:
                continue
            if tags and not tags.issubset(metadata.tags):
                continue

            models.append(metadata)

        # Sort by creation date (newest first)
        models.sort(key=lambda m: m.created_at, reverse=True)
        return models

    def compare_models(
        self, model_ids: list[str], metrics: list[str] | None = None
    ) -> pd.DataFrame:
        """Compare metrics across multiple models.

        Args:
            model_ids: List of model IDs to compare
            metrics: Specific metrics to compare (None for all)

        Returns:
            DataFrame with model comparisons
        """
        comparison_data = []

        for model_id in model_ids:
            if model_id not in self.models:
                continue

            model = self.models[model_id]
            row = {
                "model_id": model_id,
                "name": model.metadata.name,
                "version": model.metadata.version,
                "type": model.metadata.model_type,
                "status": model.metadata.status,
                "created_at": model.metadata.created_at,
            }

            # Add metrics
            if metrics:
                for metric in metrics:
                    row[metric] = model.metadata.metrics.get(metric, np.nan)
            else:
                row.update(model.metadata.metrics)

            comparison_data.append(row)

        return pd.DataFrame(comparison_data)

    def delete_model(self, model_id: str) -> bool:
        """Delete a model from the registry.

        Args:
            model_id: Model ID to delete

        Returns:
            True if successful
        """
        if model_id not in self.models:
            logger.error(f"Model {model_id} not found")
            return False

        # Don't delete production model
        if model_id == self.production_model:
            logger.error(f"Cannot delete production model {model_id}")
            return False

        # Remove model files
        model_dir = self.models_dir / model_id
        if model_dir.exists():
            shutil.rmtree(model_dir)

        # Remove from registry
        del self.models[model_id]

        # Save registry
        self._save_registry()

        logger.info(f"Deleted model {model_id}")
        return True

    def update_metrics(self, model_id: str, metrics: dict[str, float]) -> bool:
        """Update model metrics.

        Args:
            model_id: Model ID
            metrics: New metrics to add/update

        Returns:
            True if successful
        """
        if model_id not in self.models:
            logger.error(f"Model {model_id} not found")
            return False

        model = self.models[model_id]
        model.metadata.metrics.update(metrics)
        model.metadata.updated_at = datetime.utcnow()

        self._save_registry()

        logger.info(f"Updated metrics for model {model_id}")
        return True

    def add_tags(self, model_id: str, tags: set[str]) -> bool:
        """Add tags to a model.

        Args:
            model_id: Model ID
            tags: Tags to add

        Returns:
            True if successful
        """
        if model_id not in self.models:
            logger.error(f"Model {model_id} not found")
            return False

        model = self.models[model_id]
        model.metadata.tags.update(tags)
        model.metadata.updated_at = datetime.utcnow()

        self._save_registry()

        logger.info(f"Added tags to model {model_id}: {tags}")
        return True

    def rollback_production(self) -> bool:
        """Rollback to the previous production model.

        Returns:
            True if successful
        """
        # Find the most recent archived model that was in production
        archived_models = [
            model
            for model in self.models.values()
            if model.metadata.status == ModelStatus.ARCHIVED
        ]

        if not archived_models:
            logger.error("No archived models to rollback to")
            return False

        # Sort by update time to find the most recently archived
        archived_models.sort(
            key=lambda m: m.metadata.updated_at or m.metadata.created_at, reverse=True
        )

        previous_model = archived_models[0]
        return self.promote_to_production(previous_model.metadata.model_id)

    def export_model(self, model_id: str, export_path: str | Path) -> bool:
        """Export a model and its metadata.

        Args:
            model_id: Model ID to export
            export_path: Path to export to

        Returns:
            True if successful
        """
        if model_id not in self.models:
            logger.error(f"Model {model_id} not found")
            return False

        export_path = Path(export_path)
        export_path.mkdir(parents=True, exist_ok=True)

        model = self.models[model_id]

        # Copy model file
        model_export_path = export_path / "model.pkl"
        shutil.copy2(model.model_path, model_export_path)

        # Export metadata
        metadata_export_path = export_path / "metadata.json"
        with open(metadata_export_path, "w") as f:
            json.dump(model.metadata.model_dump(mode="json"), f, indent=2, default=str)

        logger.info(f"Exported model {model_id} to {export_path}")
        return True

    def import_model(
        self, import_path: str | Path, override_status: ModelStatus | None = None
    ) -> str | None:
        """Import a model and its metadata.

        Args:
            import_path: Path to import from
            override_status: Override the imported status

        Returns:
            Model ID if successful, None otherwise
        """
        import_path = Path(import_path)

        model_file = import_path / "model.pkl"
        metadata_file = import_path / "metadata.json"

        if not model_file.exists() or not metadata_file.exists():
            logger.error(f"Missing model or metadata file in {import_path}")
            return None

        try:
            # Load metadata
            with open(metadata_file) as f:
                metadata_dict = json.load(f)

            metadata = ModelMetadata(**metadata_dict)

            # Override status if requested
            if override_status:
                metadata.status = override_status

            # Generate new model ID to avoid conflicts
            model_id = f"{metadata.name}_{metadata.version}_imported_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}"
            metadata.model_id = model_id

            # Create model directory
            model_dir = self.models_dir / model_id
            model_dir.mkdir(parents=True, exist_ok=True)

            # Copy model file
            new_model_path = model_dir / "model.pkl"
            shutil.copy2(model_file, new_model_path)

            # Register model
            self.models[model_id] = ModelVersion(
                metadata=metadata, model_path=new_model_path
            )

            # Save registry
            self._save_registry()

            logger.info(f"Imported model as {model_id}")
            return model_id

        except Exception as e:
            logger.error(f"Error importing model: {e}")
            return None
