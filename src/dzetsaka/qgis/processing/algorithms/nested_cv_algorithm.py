"""Nested Cross-Validation Algorithm for dzetsaka.

This module provides a QGIS Processing algorithm for performing nested
cross-validation to evaluate model performance without bias.
"""

import os

from qgis.core import (
    QgsProcessingAlgorithm,
    QgsProcessingException,
    QgsProcessingParameterEnum,
    QgsProcessingParameterField,
    QgsProcessingParameterFileDestination,
    QgsProcessingParameterNumber,
    QgsProcessingParameterRasterLayer,
    QgsProcessingParameterVectorLayer,
)
from qgis.PyQt.QtCore import QCoreApplication
from qgis.PyQt.QtGui import QIcon

from dzetsaka import classifier_config
from dzetsaka.qgis.layer_sources import vector_layer_source
from dzetsaka.qgis.processing import metadata_helpers
from dzetsaka.scripts.validation.pipeline_nested_cv import evaluate_nested_cv, write_results_csv

plugin_path = os.path.abspath(os.path.join(os.path.dirname(__file__), *([".."] * 7)))


class NestedCVAlgorithm(QgsProcessingAlgorithm):
    """Nested cross-validation for unbiased model evaluation.

    Evaluates classification models using nested cross-validation,
    which separates hyperparameter tuning from performance estimation.
    """

    INPUT_RASTER = "INPUT_RASTER"
    INPUT_LAYER = "INPUT_LAYER"
    INPUT_COLUMN = "INPUT_COLUMN"
    TRAIN = "TRAIN"
    TRAIN_ALGORITHMS = classifier_config.UI_DISPLAY_NAMES
    TRAIN_ALGORITHMS_CODE = classifier_config.CLASSIFIER_CODES
    INNER_CV = "INNER_CV"
    OUTER_CV = "OUTER_CV"
    USE_SMOTE = "USE_SMOTE"
    USE_CLASS_WEIGHTS = "USE_CLASS_WEIGHTS"
    OUTPUT_RESULTS = "OUTPUT_RESULTS"

    def shortHelpString(self):
        """Return the short help string for this algorithm."""
        return self.tr(
            """Nested Cross-Validation for Unbiased Model Evaluation.

<h3>What is Nested CV?</h3>
Standard cross-validation can overestimate model performance because
the same data is used for both hyperparameter tuning AND evaluation.

Nested CV solves this by using TWO loops:
- <b>Inner loop</b>: Tunes hyperparameters (selects best parameters)
- <b>Outer loop</b>: Evaluates model performance (estimates true accuracy)

This separation ensures test data is never used for tuning.

<h3>Parameters</h3>
- <b>Inner CV folds</b>: Number of folds for hyperparameter tuning (3-5)
- <b>Outer CV folds</b>: Number of folds for model evaluation (3-10)
- <b>Use SMOTE</b>: Apply oversampling for imbalanced datasets
- <b>Use Class Weights</b>: Apply cost-sensitive learning

<h3>Output</h3>
CSV file with:
- Accuracy and mean F1 score of each outer fold
- Mean and standard deviation over the folds
- Best hyperparameters of each fold

Polygons are kept whole in the outer folds when every class has enough of them.
Otherwise pixels are split at random, which gives optimistic scores.

<h3>Performance Comparison</h3>
<table>
<tr><th>Method</th><th>Bias</th><th>Speed</th></tr>
<tr><td>Standard CV</td><td>Overestimates</td><td>Fast</td></tr>
<tr><td>Nested CV</td><td>Unbiased</td><td>Slower</td></tr>
</table>

<h3>Tips</h3>
- Start with inner=3, outer=5 for balanced speed/accuracy
- Use SMOTE for datasets with >2x class imbalance
- Larger outer_cv gives more reliable performance estimates
- Compare nested CV results with standard training for reference
""",
        )

    def name(self):
        """Returns the algorithm name."""
        return "Nested cross-validation"

    def icon(self):
        """Return the algorithm icon."""
        return QIcon(os.path.join(plugin_path, "icon.png"))

    def initAlgorithm(self, config=None):
        """Initialize the algorithm parameters."""
        # Input raster
        self.addParameter(QgsProcessingParameterRasterLayer(self.INPUT_RASTER, self.tr("Input raster")))

        # Training vector layer
        self.addParameter(
            QgsProcessingParameterVectorLayer(
                self.INPUT_LAYER,
                self.tr("Training layer"),
            ),
        )

        # Class field
        self.addParameter(
            QgsProcessingParameterField(
                self.INPUT_COLUMN,
                self.tr("Class field"),
                parentLayerParameterName=self.INPUT_LAYER,
                optional=False,
            ),
        )

        # Classifier selection
        self.addParameter(QgsProcessingParameterEnum(self.TRAIN, self.tr("Classifier"), self.TRAIN_ALGORITHMS, 0))

        # Inner CV folds
        self.addParameter(
            QgsProcessingParameterNumber(
                self.INNER_CV,
                self.tr("Inner CV folds (hyperparameter tuning)"),
                type=QgsProcessingParameterNumber.Integer,
                minValue=2,
                maxValue=10,
                defaultValue=3,
            ),
        )

        # Outer CV folds
        self.addParameter(
            QgsProcessingParameterNumber(
                self.OUTER_CV,
                self.tr("Outer CV folds (model evaluation)"),
                type=QgsProcessingParameterNumber.Integer,
                minValue=3,
                maxValue=10,
                defaultValue=5,
            ),
        )

        # Use SMOTE
        self.addParameter(
            QgsProcessingParameterEnum(
                self.USE_SMOTE,
                self.tr("Apply SMOTE oversampling"),
                ["No", "Yes"],
                defaultValue=0,
            ),
        )

        # Use class weights
        self.addParameter(
            QgsProcessingParameterEnum(
                self.USE_CLASS_WEIGHTS,
                self.tr("Apply class weights"),
                ["No", "Yes"],
                defaultValue=0,
            ),
        )

        # Output results file
        self.addParameter(
            QgsProcessingParameterFileDestination(
                self.OUTPUT_RESULTS,
                self.tr("Output results file"),
                fileFilter="CSV (*.csv)",
            ),
        )

    def processAlgorithm(self, parameters, context, feedback):
        """Process the algorithm with given parameters."""
        raster = self.parameterAsRasterLayer(parameters, self.INPUT_RASTER, context)
        layer = self.parameterAsVectorLayer(parameters, self.INPUT_LAYER, context)
        class_field = self.parameterAsFields(parameters, self.INPUT_COLUMN, context)[0]
        classifier_code = self.TRAIN_ALGORITHMS_CODE[self.parameterAsEnum(parameters, self.TRAIN, context)]
        output_path = self.parameterAsFileOutput(parameters, self.OUTPUT_RESULTS, context)

        try:
            results = evaluate_nested_cv(
                raster_path=raster.source(),
                vector_path=vector_layer_source(layer),
                class_field=class_field,
                classifier=classifier_code,
                inner_cv=self.parameterAsInt(parameters, self.INNER_CV, context),
                outer_cv=self.parameterAsInt(parameters, self.OUTER_CV, context),
                extra_param={
                    "USE_SMOTE": self.parameterAsEnum(parameters, self.USE_SMOTE, context) == 1,
                    "USE_CLASS_WEIGHTS": self.parameterAsEnum(parameters, self.USE_CLASS_WEIGHTS, context) == 1,
                },
                feedback=feedback,
            )
        except Exception as exc:
            raise QgsProcessingException(f"Nested cross-validation failed: {exc!s}") from exc
        if feedback.isCanceled():
            return {}

        write_results_csv(results, output_path)
        counts = ", ".join(f"{cls}: {count}" for cls, count in results["class_counts"].items())
        feedback.pushInfo(f"Pixels per class: {counts}")
        if results["by_polygon"]:
            feedback.pushInfo("Outer folds keep polygons whole.")
        else:
            feedback.pushWarning("Too few polygons per class to keep them whole: the scores are optimistic.")
        for fold in results["folds"]:
            feedback.pushInfo(f"Fold {fold['fold']}: accuracy {fold['accuracy']:.3f}, F1 {fold['f1_macro']:.3f}")
        mean = sum(fold["accuracy"] for fold in results["folds"]) / len(results["folds"])
        feedback.pushInfo(f"Mean accuracy: {mean:.3f}")
        return {self.OUTPUT_RESULTS: output_path}

    def tr(self, string):
        """Translate string using Qt's translation system."""
        return QCoreApplication.translate("Processing", string)

    def createInstance(self):
        """Create a new instance of this algorithm."""
        return NestedCVAlgorithm()

    def displayName(self):
        """Returns the translated algorithm name."""
        return self.tr(self.name())

    def group(self):
        """Returns the name of the group this algorithm belongs to."""
        return self.tr(self.groupId())

    def groupId(self):
        """Returns the unique ID of the group this algorithm belongs to."""
        return metadata_helpers.get_group_id()

    def helpUrl(self):
        """Returns a URL to the algorithm's help/documentation."""
        return metadata_helpers.get_help_url("nested_cv")

    def tags(self):
        """Returns tags for the algorithm for better searchability."""
        common = metadata_helpers.get_common_tags()
        specific = metadata_helpers.get_algorithm_specific_tags("validation")
        return common + specific
