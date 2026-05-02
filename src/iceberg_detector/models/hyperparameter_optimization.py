"""Hyperparameter optimization for iceberg detection models.

This module provides comprehensive hyperparameter optimization capabilities for both
Random Forest and LSTM models using various search strategies including grid search,
random search, and Bayesian optimization.
"""

import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import ParameterGrid, ParameterSampler

try:
    import optuna

    OPTUNA_AVAILABLE = True
except ImportError:
    OPTUNA_AVAILABLE = False

try:
    from skopt import gp_minimize
    from skopt.space import Categorical, Integer, Real

    SCIKIT_OPTIMIZE_AVAILABLE = True
except ImportError:
    SCIKIT_OPTIMIZE_AVAILABLE = False

from .lstm import LSTMDetector
from .random_forest import RandomForestDetector

logger = logging.getLogger(__name__)


class HyperparameterOptimizer:
    """Hyperparameter optimizer for iceberg detection models."""

    def __init__(
        self,
        optimization_method: str = "random_search",
        n_trials: int = 50,
        cv_folds: int = 3,
        scoring_metric: str = "f1",
        random_state: int = 42,
        n_jobs: int = -1,
    ):
        """Initialize hyperparameter optimizer.

        Args:
            optimization_method: Method to use ('grid_search', 'random_search', 'bayesian', 'optuna')
            n_trials: Number of trials for optimization
            cv_folds: Number of cross-validation folds
            scoring_metric: Scoring metric ('f1', 'accuracy', 'roc_auc')
            random_state: Random state for reproducibility
            n_jobs: Number of parallel jobs (-1 for all cores)
        """
        self.optimization_method = optimization_method
        self.n_trials = n_trials
        self.cv_folds = cv_folds
        self.scoring_metric = scoring_metric
        self.random_state = random_state
        self.n_jobs = n_jobs

        # Optimization history
        self.optimization_results: list[dict[str, Any]] = []
        self.best_params_history: dict[str, dict[str, Any]] = {}

        # Validate optimization method availability
        self._validate_optimization_method()

        logger.info(
            f"Initialized hyperparameter optimizer with method: {optimization_method}"
        )

    def _validate_optimization_method(self) -> None:
        """Validate that the selected optimization method is available."""
        if self.optimization_method == "optuna" and not OPTUNA_AVAILABLE:
            logger.warning("Optuna not available, falling back to random_search")
            self.optimization_method = "random_search"

        if self.optimization_method == "bayesian" and not SCIKIT_OPTIMIZE_AVAILABLE:
            logger.warning(
                "scikit-optimize not available, falling back to random_search"
            )
            self.optimization_method = "random_search"

    def optimize_random_forest(
        self,
        features: pd.DataFrame,
        labels: pd.Series,
        param_space: dict[str, Any] | None = None,
        validation_split: float = 0.2,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Optimize Random Forest hyperparameters.

        Args:
            features: Training features
            labels: Training labels
            param_space: Custom parameter space (uses default if None)
            validation_split: Validation split ratio

        Returns:
            Tuple of (best_params, optimization_results)
        """
        logger.info("Starting Random Forest hyperparameter optimization")
        start_time = time.perf_counter()

        # Default parameter space
        if param_space is None:
            param_space = self._get_default_rf_param_space()

        # Choose optimization strategy
        if self.optimization_method == "grid_search":
            best_params, results = self._grid_search_rf(
                features, labels, param_space, validation_split
            )
        elif self.optimization_method == "random_search":
            best_params, results = self._random_search_rf(
                features, labels, param_space, validation_split
            )
        elif self.optimization_method == "bayesian":
            best_params, results = self._bayesian_search_rf(
                features, labels, param_space, validation_split
            )
        elif self.optimization_method == "optuna":
            best_params, results = self._optuna_search_rf(
                features, labels, param_space, validation_split
            )
        else:
            raise ValueError(f"Unknown optimization method: {self.optimization_method}")

        optimization_time = (time.perf_counter() - start_time) * 1000

        # Store results
        optimization_result = {
            "model_type": "random_forest",
            "method": self.optimization_method,
            "best_params": best_params,
            "best_score": results["best_score"],
            "optimization_time_ms": optimization_time,
            "n_trials": results["n_trials"],
            "n_trials_completed": results["n_trials"],
            "timestamp": datetime.now(),
            "param_space": param_space,
            "trial_results": results.get("trial_results", []),
        }

        self.optimization_results.append(optimization_result)
        self.best_params_history["random_forest"] = best_params

        logger.info(
            f"Random Forest optimization completed - Best {self.scoring_metric}: {results['best_score']:.3f}"
        )

        return best_params, optimization_result

    def optimize_lstm(
        self,
        features: pd.DataFrame,
        labels: pd.Series,
        param_space: dict[str, Any] | None = None,
        training_config: dict[str, Any] | None = None,
        validation_split: float = 0.2,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Optimize LSTM hyperparameters.

        Args:
            features: Training features
            labels: Training labels
            param_space: Custom parameter space (uses default if None)
            training_config: Training configuration (epochs, batch_size, etc.)
            validation_split: Validation split ratio

        Returns:
            Tuple of (best_params, optimization_results)
        """
        logger.info("Starting LSTM hyperparameter optimization")
        start_time = time.perf_counter()

        # Default parameter space
        if param_space is None:
            param_space = self._get_default_lstm_param_space()

        # Default training config
        if training_config is None:
            training_config = {
                "num_epochs": 20,  # Reduced for faster optimization
                "batch_size": 32,
                "learning_rate": 0.001,
                "patience": 5,
            }

        # Choose optimization strategy
        if self.optimization_method == "grid_search":
            best_params, results = self._grid_search_lstm(
                features, labels, param_space, training_config, validation_split
            )
        elif self.optimization_method == "random_search":
            best_params, results = self._random_search_lstm(
                features, labels, param_space, training_config, validation_split
            )
        elif self.optimization_method == "bayesian":
            best_params, results = self._bayesian_search_lstm(
                features, labels, param_space, training_config, validation_split
            )
        elif self.optimization_method == "optuna":
            best_params, results = self._optuna_search_lstm(
                features, labels, param_space, training_config, validation_split
            )
        else:
            raise ValueError(f"Unknown optimization method: {self.optimization_method}")

        optimization_time = (time.perf_counter() - start_time) * 1000

        # Store results
        optimization_result = {
            "model_type": "lstm",
            "method": self.optimization_method,
            "best_params": best_params,
            "best_score": results["best_score"],
            "optimization_time_ms": optimization_time,
            "n_trials": results["n_trials"],
            "n_trials_completed": results["n_trials"],
            "timestamp": datetime.now(),
            "param_space": param_space,
            "training_config": training_config,
            "trial_results": results.get("trial_results", []),
        }

        self.optimization_results.append(optimization_result)
        self.best_params_history["lstm"] = best_params

        logger.info(
            f"LSTM optimization completed - Best {self.scoring_metric}: {results['best_score']:.3f}"
        )

        return best_params, optimization_result

    def _get_default_rf_param_space(self) -> dict[str, Any]:
        """Get default Random Forest parameter space."""
        return {
            "n_estimators": [50, 100, 200, 300],
            "max_depth": [5, 10, 15, 20, None],
            "min_samples_split": [2, 5, 10, 15],
            "min_samples_leaf": [1, 2, 4, 8],
            "confidence_threshold": [0.5, 0.6, 0.7, 0.8],
        }

    def _get_default_lstm_param_space(self) -> dict[str, Any]:
        """Get default LSTM parameter space."""
        return {
            "hidden_dim": [32, 64, 128, 256],
            "num_layers": [1, 2, 3],
            "dropout": [0.1, 0.2, 0.3, 0.4],
            "use_attention": [True, False],
            "bidirectional": [True, False],
            "confidence_threshold": [0.5, 0.6, 0.7, 0.8],
            "sequence_length": [10, 15, 20, 25],
        }

    def _evaluate_rf_params(
        self,
        params: dict[str, Any],
        features: pd.DataFrame,
        labels: pd.Series,
        validation_split: float,
    ) -> float:
        """Evaluate Random Forest parameters using cross-validation.

        Args:
            params: Parameters to evaluate
            features: Training features
            labels: Training labels
            validation_split: Validation split ratio

        Returns:
            Cross-validation score
        """
        try:
            # Create and train Random Forest detector
            detector = RandomForestDetector(**params)
            results = detector.train(features, labels, validation_split)

            # Return the appropriate metric
            if self.scoring_metric == "f1":
                return results.get("cv_mean_f1", 0.0)
            elif self.scoring_metric == "accuracy":
                return results.get("test_accuracy", 0.0)
            elif self.scoring_metric == "roc_auc":
                return results.get("auc_score", 0.0)
            else:
                return results.get("test_accuracy", 0.0)

        except Exception as e:
            logger.warning(f"Error evaluating RF params {params}: {e}")
            return 0.0

    def _evaluate_lstm_params(
        self,
        params: dict[str, Any],
        features: pd.DataFrame,
        labels: pd.Series,
        training_config: dict[str, Any],
        validation_split: float,
    ) -> float:
        """Evaluate LSTM parameters using validation.

        Args:
            params: Parameters to evaluate
            features: Training features
            labels: Training labels
            training_config: Training configuration
            validation_split: Validation split ratio

        Returns:
            Validation score
        """
        try:
            # Create and train LSTM detector
            detector = LSTMDetector(**params)
            results = detector.train(
                features=features,
                labels=labels,
                validation_split=validation_split,
                **training_config,
            )

            # Return the appropriate metric
            if self.scoring_metric == "f1":
                # Calculate F1 from classification report
                class_report = results.get("classification_report", {})
                return class_report.get("1", {}).get("f1-score", 0.0)
            elif self.scoring_metric == "accuracy":
                return results.get("accuracy", 0.0)
            elif self.scoring_metric == "roc_auc":
                return results.get("auc_score", 0.0)
            else:
                return results.get("accuracy", 0.0)

        except Exception as e:
            logger.warning(f"Error evaluating LSTM params {params}: {e}")
            return 0.0

    def _grid_search_rf(
        self,
        features: pd.DataFrame,
        labels: pd.Series,
        param_space: dict[str, Any],
        validation_split: float,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Grid search for Random Forest."""
        logger.info("Performing grid search for Random Forest")

        param_grid = list(ParameterGrid(param_space))
        n_combinations = min(len(param_grid), self.n_trials)

        best_score = -1.0
        best_params = {}
        trial_results = []

        for i, params in enumerate(param_grid[:n_combinations]):
            logger.info(f"Grid search trial {i+1}/{n_combinations}")

            score = self._evaluate_rf_params(params, features, labels, validation_split)
            trial_results.append({"params": params, "score": score})

            if score > best_score:
                best_score = score
                best_params = params.copy()

        return best_params, {
            "best_score": best_score,
            "n_trials": n_combinations,
            "trial_results": trial_results,
        }

    def _random_search_rf(
        self,
        features: pd.DataFrame,
        labels: pd.Series,
        param_space: dict[str, Any],
        validation_split: float,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Random search for Random Forest."""
        logger.info("Performing random search for Random Forest")

        param_sampler = ParameterSampler(
            param_space, n_iter=self.n_trials, random_state=self.random_state
        )

        best_score = -1.0
        best_params = {}
        trial_results = []

        for i, params in enumerate(param_sampler):
            logger.info(f"Random search trial {i+1}/{self.n_trials}")

            score = self._evaluate_rf_params(params, features, labels, validation_split)
            trial_results.append({"params": params, "score": score})

            if score > best_score:
                best_score = score
                best_params = params.copy()

        return best_params, {
            "best_score": best_score,
            "n_trials": self.n_trials,
            "trial_results": trial_results,
        }

    def _grid_search_lstm(
        self,
        features: pd.DataFrame,
        labels: pd.Series,
        param_space: dict[str, Any],
        training_config: dict[str, Any],
        validation_split: float,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Grid search for LSTM."""
        logger.info("Performing grid search for LSTM")

        param_grid = list(ParameterGrid(param_space))
        n_combinations = min(len(param_grid), self.n_trials)

        best_score = -1.0
        best_params = {}
        trial_results = []

        for i, params in enumerate(param_grid[:n_combinations]):
            logger.info(f"LSTM grid search trial {i+1}/{n_combinations}")

            score = self._evaluate_lstm_params(
                params, features, labels, training_config, validation_split
            )
            trial_results.append({"params": params, "score": score})

            if score > best_score:
                best_score = score
                best_params = params.copy()

        return best_params, {
            "best_score": best_score,
            "n_trials": n_combinations,
            "trial_results": trial_results,
        }

    def _random_search_lstm(
        self,
        features: pd.DataFrame,
        labels: pd.Series,
        param_space: dict[str, Any],
        training_config: dict[str, Any],
        validation_split: float,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Random search for LSTM."""
        logger.info("Performing random search for LSTM")

        param_sampler = ParameterSampler(
            param_space, n_iter=self.n_trials, random_state=self.random_state
        )

        best_score = -1.0
        best_params = {}
        trial_results = []

        for i, params in enumerate(param_sampler):
            logger.info(f"LSTM random search trial {i+1}/{self.n_trials}")

            score = self._evaluate_lstm_params(
                params, features, labels, training_config, validation_split
            )
            trial_results.append({"params": params, "score": score})

            if score > best_score:
                best_score = score
                best_params = params.copy()

        return best_params, {
            "best_score": best_score,
            "n_trials": self.n_trials,
            "trial_results": trial_results,
        }

    def _bayesian_search_rf(
        self,
        features: pd.DataFrame,
        labels: pd.Series,
        param_space: dict[str, Any],
        validation_split: float,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Bayesian optimization for Random Forest using scikit-optimize."""
        if not SCIKIT_OPTIMIZE_AVAILABLE:
            logger.warning(
                "scikit-optimize not available, falling back to random search"
            )
            return self._random_search_rf(
                features, labels, param_space, validation_split
            )

        logger.info("Performing Bayesian optimization for Random Forest")

        # Define search space for scikit-optimize
        dimensions = []
        param_names = []

        for param_name, param_values in param_space.items():
            if param_name == "n_estimators":
                dimensions.append(Integer(min(param_values), max(param_values)))
            elif param_name == "max_depth":
                # Handle None in max_depth
                dimensions.append(Integer(5, 30))
            elif param_name == "min_samples_split":
                dimensions.append(Integer(min(param_values), max(param_values)))
            elif param_name == "min_samples_leaf":
                dimensions.append(Integer(min(param_values), max(param_values)))
            elif param_name == "confidence_threshold":
                dimensions.append(Real(min(param_values), max(param_values)))

            param_names.append(param_name)

        def objective(params):
            param_dict = dict(zip(param_names, params, strict=False))
            # Handle max_depth None case
            if "max_depth" in param_dict and param_dict["max_depth"] > 25:
                param_dict["max_depth"] = None

            score = self._evaluate_rf_params(
                param_dict, features, labels, validation_split
            )
            return -score  # Minimize negative score

        # Perform optimization
        result = gp_minimize(
            objective,
            dimensions,
            n_calls=self.n_trials,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
        )

        # Extract best parameters
        best_params = dict(zip(param_names, result.x, strict=False))
        if "max_depth" in best_params and best_params["max_depth"] > 25:
            best_params["max_depth"] = None

        return best_params, {
            "best_score": -result.fun,
            "n_trials": len(result.y_iters),
            "convergence": result.y_iters,
        }

    def _bayesian_search_lstm(
        self,
        features: pd.DataFrame,
        labels: pd.Series,
        param_space: dict[str, Any],
        training_config: dict[str, Any],
        validation_split: float,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Bayesian optimization for LSTM using scikit-optimize."""
        if not SCIKIT_OPTIMIZE_AVAILABLE:
            logger.warning(
                "scikit-optimize not available, falling back to random search"
            )
            return self._random_search_lstm(
                features, labels, param_space, training_config, validation_split
            )

        logger.info("Performing Bayesian optimization for LSTM")

        # Define search space
        dimensions = [
            Integer(32, 256, name="hidden_dim"),
            Integer(1, 3, name="num_layers"),
            Real(0.1, 0.5, name="dropout"),
            Categorical([True, False], name="use_attention"),
            Categorical([True, False], name="bidirectional"),
            Real(0.5, 0.9, name="confidence_threshold"),
            Integer(10, 30, name="sequence_length"),
        ]

        param_names = [
            "hidden_dim",
            "num_layers",
            "dropout",
            "use_attention",
            "bidirectional",
            "confidence_threshold",
            "sequence_length",
        ]

        def objective(params):
            param_dict = dict(zip(param_names, params, strict=False))
            score = self._evaluate_lstm_params(
                param_dict, features, labels, training_config, validation_split
            )
            return -score  # Minimize negative score

        # Perform optimization
        result = gp_minimize(
            objective,
            dimensions,
            n_calls=self.n_trials,
            random_state=self.random_state,
            n_jobs=1,  # LSTM training doesn't parallelize well
        )

        # Extract best parameters
        best_params = dict(zip(param_names, result.x, strict=False))

        return best_params, {
            "best_score": -result.fun,
            "n_trials": len(result.y_iters),
            "convergence": result.y_iters,
        }

    def _optuna_search_rf(
        self,
        features: pd.DataFrame,
        labels: pd.Series,
        param_space: dict[str, Any],
        validation_split: float,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Optuna optimization for Random Forest."""
        if not OPTUNA_AVAILABLE:
            logger.warning("Optuna not available, falling back to random search")
            return self._random_search_rf(
                features, labels, param_space, validation_split
            )

        logger.info("Performing Optuna optimization for Random Forest")

        def objective(trial):
            # Suggest hyperparameters
            params = {
                "n_estimators": trial.suggest_categorical(
                    "n_estimators", param_space["n_estimators"]
                ),
                "max_depth": trial.suggest_categorical(
                    "max_depth", param_space["max_depth"]
                ),
                "min_samples_split": trial.suggest_categorical(
                    "min_samples_split", param_space["min_samples_split"]
                ),
                "min_samples_leaf": trial.suggest_categorical(
                    "min_samples_leaf", param_space["min_samples_leaf"]
                ),
                "confidence_threshold": trial.suggest_categorical(
                    "confidence_threshold", param_space["confidence_threshold"]
                ),
            }

            score = self._evaluate_rf_params(params, features, labels, validation_split)
            return score

        # Create study
        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=self.random_state),
        )

        # Optimize
        study.optimize(objective, n_trials=self.n_trials)

        return study.best_params, {
            "best_score": study.best_value,
            "n_trials": len(study.trials),
            "study": study,
        }

    def _optuna_search_lstm(
        self,
        features: pd.DataFrame,
        labels: pd.Series,
        param_space: dict[str, Any],
        training_config: dict[str, Any],
        validation_split: float,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Optuna optimization for LSTM."""
        if not OPTUNA_AVAILABLE:
            logger.warning("Optuna not available, falling back to random search")
            return self._random_search_lstm(
                features, labels, param_space, training_config, validation_split
            )

        logger.info("Performing Optuna optimization for LSTM")

        def objective(trial):
            # Suggest hyperparameters
            params = {
                "hidden_dim": trial.suggest_categorical(
                    "hidden_dim", param_space["hidden_dim"]
                ),
                "num_layers": trial.suggest_categorical(
                    "num_layers", param_space["num_layers"]
                ),
                "dropout": trial.suggest_categorical("dropout", param_space["dropout"]),
                "use_attention": trial.suggest_categorical(
                    "use_attention", param_space["use_attention"]
                ),
                "bidirectional": trial.suggest_categorical(
                    "bidirectional", param_space["bidirectional"]
                ),
                "confidence_threshold": trial.suggest_categorical(
                    "confidence_threshold", param_space["confidence_threshold"]
                ),
                "sequence_length": trial.suggest_categorical(
                    "sequence_length", param_space["sequence_length"]
                ),
            }

            score = self._evaluate_lstm_params(
                params, features, labels, training_config, validation_split
            )
            return score

        # Create study
        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=self.random_state),
        )

        # Optimize
        study.optimize(objective, n_trials=self.n_trials)

        return study.best_params, {
            "best_score": study.best_value,
            "n_trials": len(study.trials),
            "study": study,
        }

    def get_optimization_summary(self) -> pd.DataFrame:
        """Get summary of all optimization results.

        Returns:
            DataFrame with optimization summary
        """
        if not self.optimization_results:
            return pd.DataFrame()

        summary_data = []
        for result in self.optimization_results:
            summary_data.append(
                {
                    "model_type": result["model_type"],
                    "method": result["method"],
                    "best_score": result["best_score"],
                    "n_trials": result["n_trials_completed"],
                    "optimization_time_ms": result["optimization_time_ms"],
                    "timestamp": result["timestamp"],
                    "best_params": (
                        str(result["best_params"])[:100] + "..."
                        if len(str(result["best_params"])) > 100
                        else str(result["best_params"])
                    ),
                }
            )

        return pd.DataFrame(summary_data)

    def save_optimization_results(self, output_path: Path) -> None:
        """Save optimization results to file.

        Args:
            output_path: Path to save results
        """
        import json

        # Prepare results for JSON serialization
        serializable_results = []
        for result in self.optimization_results:
            serializable_result = result.copy()
            serializable_result["timestamp"] = result["timestamp"].isoformat()

            # Handle non-serializable objects
            if "study" in serializable_result:
                del serializable_result["study"]  # Optuna study object
            if "convergence" in serializable_result:
                serializable_result["convergence"] = [
                    float(x) for x in serializable_result["convergence"]
                ]

            serializable_results.append(serializable_result)

        optimization_report = {
            "optimization_summary": {
                "total_optimizations": len(self.optimization_results),
                "methods_used": list(
                    set(r["method"] for r in self.optimization_results)
                ),
                "models_optimized": list(
                    set(r["model_type"] for r in self.optimization_results)
                ),
                "report_generated": datetime.now().isoformat(),
            },
            "best_parameters": self.best_params_history,
            "optimization_results": serializable_results,
            "optimizer_config": {
                "optimization_method": self.optimization_method,
                "n_trials": self.n_trials,
                "cv_folds": self.cv_folds,
                "scoring_metric": self.scoring_metric,
                "random_state": self.random_state,
            },
        }

        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(optimization_report, f, indent=2, default=str)

        logger.info(f"Optimization results saved to {output_path}")

    def get_best_params(self, model_type: str) -> dict[str, Any] | None:
        """Get best parameters for a model type.

        Args:
            model_type: Model type ('random_forest' or 'lstm')

        Returns:
            Best parameters or None if not found
        """
        return self.best_params_history.get(model_type)


def optimize_model_hyperparameters(
    features: pd.DataFrame,
    labels: pd.Series,
    model_type: str,
    optimization_method: str = "random_search",
    n_trials: int = 50,
    param_space: dict[str, Any] | None = None,
    save_results: bool = True,
    output_dir: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Convenience function to optimize model hyperparameters.

    Args:
        features: Training features
        labels: Training labels
        model_type: Model type ('random_forest' or 'lstm')
        optimization_method: Optimization method to use
        n_trials: Number of trials
        param_space: Custom parameter space
        save_results: Whether to save results to disk
        output_dir: Directory to save results (uses default if None)

    Returns:
        Tuple of (best_params, optimization_results)
    """
    # Create optimizer
    optimizer = HyperparameterOptimizer(
        optimization_method=optimization_method, n_trials=n_trials
    )

    # Perform optimization
    if model_type == "random_forest":
        best_params, results = optimizer.optimize_random_forest(
            features=features, labels=labels, param_space=param_space
        )
    elif model_type == "lstm":
        best_params, results = optimizer.optimize_lstm(
            features=features, labels=labels, param_space=param_space
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    # Save results if requested
    if save_results:
        if output_dir is None:
            output_dir = Path("models/hyperopt_results")

        output_path = (
            output_dir
            / f"{model_type}_optimization_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        )
        optimizer.save_optimization_results(output_path)

    return best_params, results
