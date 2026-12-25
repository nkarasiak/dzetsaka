# dzetsaka User Guide

Welcome to dzetsaka! This guide will help you get started with remote sensing image classification in QGIS.

## Table of Contents

- [Quick Start](#quick-start)
- [Interface Overview](#interface-overview)
- [Basic Workflow](#basic-workflow)
- [Recipes](#recipes)
- [Algorithm Selection](#algorithm-selection)
- [Advanced Features](#advanced-features)
- [Tips & Best Practices](#tips--best-practices)

## Quick Start

### 5-Minute Classification

1. **Load your data** into QGIS:
   - Raster layer (satellite/aerial image)
   - Vector layer with training polygons (each polygon labeled with a class name or number)

2. **Open dzetsaka**: `Plugins → dzetsaka → Classification tool`

3. **Configure**:
   - Input raster: Select your image
   - Training layer: Select your vector file
   - Field: Select the column with the classes: names (forest, water, urban) or numbers above 0
   - Algorithm: Choose "Random Forest" (good default)
   - Output raster: Choose save location

4. **Click "Run classification"** - Done!

## Interface Overview

The dzetsaka panel holds everything:

- **Image** and **Training data**: layers of the project, or files opened with "…"
- **Class field**: the field with the class names or numbers. The number of classes is written below it, and **List…** shows
  every class with its number of polygons. ⚠ marks the classes with too little data to check their accuracy
  - With names, dzetsaka numbers the classes from 1 in alphabetical order. The map holds the numbers; the names are
    in its legend, in the report and in the saved model, so they also show on other images classified with it
- **Algorithm**: one of the 11 algorithms, or **Use a saved model…**
- **Save map as**: leave it empty for a temporary file
- **Accuracy report**: keeps part of the training data aside to check the result
- **More options**: recipe, confidence map, tuning, rare classes, band importance, saving the model

When something is missing or wrong, the panel says what, and **Run classification** is disabled.

## Basic Workflow

### 1. Prepare Training Data

**Vector layer requirements:**
- Polygon or point features
- Integer field with class labels (1, 2, 3, etc.)
- At least 5-10 samples per class (more is better)
- Classes should be mutually exclusive

**Example attribute table:**
```
| ID | Class | Name   |
|----|-------|--------|
| 1  | 1     | Forest |
| 2  | 1     | Forest |
| 3  | 2     | Water  |
| 4  | 3     | Urban  |
```

### 2. Classify

1. Fill in the panel and click **Run classification**
2. The map is added to the project, and the accuracy report opens
3. To reuse the model later, fill **Save model as** under **More options** before running

### 3. Classify New Images

1. In **Algorithm**, choose **Use a saved model…** and select the file
2. Choose the new image and click **Run classification**

For many images, use `Plugins → dzetsaka → Batch Classification...`

**Requirements:**
- New image must have same number of bands as training image
- Same band order and wavelengths recommended

## Recipes

A recipe is a set of options. Choose one under **More options → Recipe**; **Manage…** creates, imports and exports them.

### Built-in Recipes

- **Fast (Default)**: Random Forest with sensible defaults
- **CatBoost Quick**: High accuracy with minimal tuning
- **Precision Mode**: Extra Trees with cross-validation

## Algorithm Selection

### Decision Guide

**Choose GMM if:**
- You have limited samples
- No dependencies installed
- Need very fast classification
- Baseline comparison needed

**Choose Random Forest if:**
- General-purpose classification (best default)
- You have 100+ samples per class
- Balanced accuracy and speed needed

**Choose SVM if:**
- You have limited samples (50-100 per class)
- High accuracy required
- Processing time is not critical

**Choose XGBoost/CatBoost if:**
- Maximum accuracy required
- Large training dataset available (1000+ samples)
- Have time for hyperparameter tuning

**Choose KNN if:**
- Simple, interpretable model needed
- Irregular class boundaries

### Algorithm Comparison

| Algorithm | Speed | Accuracy | Memory | Samples Needed |
|-----------|-------|----------|--------|----------------|
| GMM       | ⚡⚡⚡  | ⭐⭐     | 💾     | 10+            |
| RF        | ⚡⚡   | ⭐⭐⭐⭐  | 💾💾   | 100+           |
| SVM       | ⚡     | ⭐⭐⭐⭐  | 💾💾   | 50+            |
| XGB       | ⚡     | ⭐⭐⭐⭐⭐ | 💾💾💾 | 500+           |
| CB        | ⚡⚡   | ⭐⭐⭐⭐⭐ | 💾💾   | 500+           |

## Advanced Features

### Hyperparameter Optimization

**Automatic Grid Search** (default for most algorithms):
- 3-5 fold cross-validation
- Algorithm-specific parameter grids
- No configuration needed

**Optuna Optimization** (advanced):
1. Install optuna: `pip install optuna`
2. Enable in Advanced Options
3. Set number of trials (default: 100)
4. Algorithm explores parameter space intelligently

### Confidence Mapping

Generate confidence scores for each pixel:

1. Enable "Confidence Map" in output section
2. Output shows probability/confidence per pixel
3. Use for uncertainty analysis
4. Filter low-confidence areas

**Interpretation:**
- High values (80-100): Model is confident
- Low values (0-30): Model is uncertain
- Useful for identifying mixed pixels

### SMOTE Sampling

Balance imbalanced datasets:

1. Install imbalanced-learn: `pip install imbalanced-learn`
2. Enable in Advanced Options
3. Automatically generates synthetic samples for minority classes

**When to use:**
- One class has 10x more samples than others
- Minority class is being ignored by classifier

### SHAP Explainability

Understand model predictions:

1. Install SHAP: `pip install shap`
2. Use Processing algorithm: "Explain Model (SHAP)"
3. Generates feature importance maps
4. Shows which bands contribute most to each class

### Spatial Cross-Validation

Avoid spatial autocorrelation bias:

**SLOO (Spatial Leave-One-Out):**
- Leave entire spatial blocks out
- Better accuracy estimation
- Use Processing algorithm: "Learn with Spatial Sampling"

**STAND (Stratified Spatial):**
- Spatial stratification + CV
- Use Processing algorithm: "Learn with STAND CV"

## Tips & Best Practices

### Training Data Quality

✅ **Do:**
- Collect diverse samples across the study area
- Include edge cases and variations
- Label consistently
- Balance class representation

❌ **Don't:**
- Cluster all samples in one area
- Mix spectral dates in training
- Use fewer than 5 samples per class
- Mislabel ambiguous pixels

### Model Selection

- Start with **Random Forest** - best general-purpose algorithm
- Try **CatBoost** if RF is insufficient
- Use **GMM** for quick tests
- Save time with **recipes** for repeated tasks

### Performance Optimization

**For large rasters:**
- Classification processes in memory-efficient blocks (512MB limit)
- Use mask to exclude areas (e.g., water, clouds)
- Consider tiling very large images

**For faster training:**
- Limit training samples (10,000 max often sufficient)
- Use Extra Trees instead of XGBoost for faster training
- Disable cross-validation for quick tests

### Validation

Always validate your results:
1. Set aside 30-50% for validation
2. Review confusion matrix
3. Check overall accuracy and kappa
4. Examine per-class accuracies
5. Visually inspect classification errors

### Common Issues

**"Import Error: sklearn"**
- Solution: Install scikit-learn via Settings → Dependencies

**"Different projections" error**
- Solution: Reproject vector to match raster CRS

**Low accuracy (<60%)**
- Check: Training data quality
- Check: Sufficient samples per class
- Try: Different algorithm or hyperparameter optimization

**Classification shows only one class**
- Check: Class labels are integers (not strings)
- Check: All classes have samples
- Try: SMOTE if classes are imbalanced

## Next Steps

- Explore the **Processing Toolbox** (Ctrl+Alt+T) for batch workflows
- Build **QGIS Models** combining dzetsaka with other tools
- Check **GitHub issues** for latest updates and community tips
- Read algorithm-specific docs in `/docs/algorithms/`

---

**Need help?** Open an issue at: https://github.com/nkarasiak/dzetsaka/issues
