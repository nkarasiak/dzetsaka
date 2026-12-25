"""Vector dataset train/validation splitting utilities.

This module provides functionality to split vector datasets for machine learning
training and validation using stratified splitting.
"""

from __future__ import annotations

import os
import random
import tempfile
from typing import Any

try:
    from osgeo import ogr
except ImportError:
    import ogr  # type: ignore[no-redef]

OGR_BACKEND: Any | None = None
_DEFAULT_OGR = ogr


def _get_ogr():
    return OGR_BACKEND or _DEFAULT_OGR


def open_vector_layer(source: str):
    """Open a vector source and return ``(dataset, layer)``.

    ``source`` is a file path, optionally followed by the options QGIS adds to layer URIs:
    ``path.gpkg|layername=training``, ``|layerid=2`` or ``|subset="Class" > 0``.
    Keep a reference to the dataset for as long as the layer is used.

    Raises
    ------
    RuntimeError
        If the file or the layer cannot be opened.

    """
    # The subset comes last and may itself contain "|"
    head, _, subset = str(source).partition("|subset=")
    path, *parts = head.split("|")
    options = {key.lower(): value for key, _, value in (part.partition("=") for part in parts)}

    dataset = _get_ogr().Open(path)
    if dataset is None:
        raise RuntimeError(f"Cannot open vector file: {path}")
    if options.get("layername"):
        layer = dataset.GetLayerByName(options["layername"])
    elif options.get("layerid"):
        layer = dataset.GetLayer(int(options["layerid"]))
    else:
        layer = dataset.GetLayer()
    if layer is None:
        raise RuntimeError(f"Layer not found in {source}")
    if subset:
        layer.SetAttributeFilter(subset)
    return dataset, layer


def number_text_classes(names) -> dict[str, int]:
    """Give a number to each class name, from 1, in alphabetical order.

    Returns an empty dict when every name is a class number written as text ("1", "2"...):
    those are used as they are.
    """
    names = {str(name).strip() for name in names} - {""}

    def is_class_number(name):
        try:
            return float(name).is_integer() and 0 <= float(name) <= 65535
        except (ValueError, OverflowError):
            return False

    if all(is_class_number(name) for name in names):
        return {}
    return {name: number for number, name in enumerate(sorted(names, key=lambda n: (n.casefold(), n)), start=1)}


def read_text_classes(sources: list[str], class_field: str) -> dict[str, int]:
    """Return the number of each class name of a text field, or an empty dict if it holds numbers.

    Several sources (training and validation data) share one numbering.
    """
    names: set[str] = set()
    is_text = []
    for source in sources:
        dataset, layer = open_vector_layer(source)
        index = layer.GetLayerDefn().GetFieldIndex(class_field)
        if index < 0:
            raise RuntimeError(f"Field '{class_field}' not found in {source}")
        text = layer.GetLayerDefn().GetFieldDefn(index).GetTypeName() == "String"
        if text:
            names.update(feature.GetField(index) or "" for feature in layer)
        is_text.append(text)
        del layer, dataset

    numbers = number_text_classes(names)
    if numbers and not all(is_text):
        raise RuntimeError(f"The '{class_field}' field holds names in one layer and numbers in the other.")
    return numbers


def write_class_numbers(source: str, class_field: str, class_numbers: dict[str, int], output: str) -> None:
    """Copy the features that have a class to a GeoPackage, with the class number in ``class_number``."""
    dataset, layer = open_vector_layer(source)
    index = layer.GetLayerDefn().GetFieldIndex(class_field)
    out_dataset = _get_ogr().GetDriverByName("GPKG").CreateDataSource(output)
    out_layer = out_dataset.CreateLayer("classes", layer.GetSpatialRef(), layer.GetGeomType())
    out_layer.CreateField(ogr.FieldDefn("class_number", ogr.OFTInteger))
    out_layer.StartTransaction()
    for feature in layer:
        number = class_numbers.get((feature.GetField(index) or "").strip())
        geometry = feature.GetGeometryRef()
        if number is None or geometry is None:
            continue
        copy = ogr.Feature(out_layer.GetLayerDefn())
        copy.SetGeometry(geometry)
        copy.SetField("class_number", number)
        out_layer.CreateFeature(copy)
        copy = None
    out_layer.CommitTransaction()
    del out_layer, out_dataset, layer, dataset


def _driver_for_path(path: str) -> str:
    """Return the OGR driver name appropriate for the given file extension."""
    ext = os.path.splitext(path)[1].lower()
    _DRIVERS = {
        ".gpkg": "GPKG",
        ".geojson": "GeoJSON",
        ".json": "GeoJSON",
        ".shp": "ESRI Shapefile",
    }
    return _DRIVERS.get(ext, "ESRI Shapefile")


def count_polygons_per_class(vector_path: str, class_field: str) -> dict[Any, int]:
    """Count how many vector features per class exist in a layer."""
    try:
        ds, layer = open_vector_layer(vector_path)
    except RuntimeError:
        return {}

    class_counts: dict[Any, int] = {}
    for feature in layer:
        label = feature.GetField(class_field)
        if label in (None, ""):
            continue
        class_counts[label] = class_counts.get(label, 0) + 1

    del layer, ds
    return class_counts


def split_vector_stratified(
    vector_path: str,
    class_field: str,
    train_percent: int | float,
    train_output: str | None = None,
    validation_output: str | None = None,
    use_percent: bool = True,
) -> tuple[str, str]:
    """Split vector dataset into train/validation subsets using stratified sampling.

    Creates two new shapefiles by splitting the input vector layer's features
    while maintaining class distribution (stratified split).

    Args:
        vector_path: Path to input vector file (shapefile, GeoJSON, etc.)
        class_field: Name of the field containing class labels
        train_percent: If use_percent=True, percentage (1-99) for training.
            If use_percent=False, absolute number of samples for training.
        train_output: Optional path for training output shapefile.
            If None, creates in temp directory.
        validation_output: Optional path for validation output shapefile.
            If None, creates in temp directory.
        use_percent: If True, train_percent is a percentage.
            If False, train_percent is an absolute count.

    Returns:
        Tuple of (train_path, validation_path) - paths to output shapefiles

    Raises:
        RuntimeError: If vector cannot be opened, has no features, or OGR operations fail
        ValueError: If train_percent is not in valid range

    Example:
        >>> # Using temp directory with percentage (default)
        >>> train_shp, valid_shp = split_vector_stratified("training_data.shp", "class", train_percent=70)
        >>> # Specifying output paths
        >>> train_shp, valid_shp = split_vector_stratified(
        ...     "training_data.shp",
        ...     "class",
        ...     train_percent=70,
        ...     train_output="/path/to/train.shp",
        ...     validation_output="/path/to/valid.shp",
        ... )
        >>> # Using absolute count
        >>> train_shp, valid_shp = split_vector_stratified(
        ...     "training_data.shp", "class", train_percent=100, use_percent=False
        ... )

    """
    if use_percent and not (1 <= train_percent <= 99):
        raise ValueError(f"train_percent must be between 1 and 99 when use_percent=True, got {train_percent}")

    # Open input vector
    ds, lyr = open_vector_layer(vector_path)

    # Extract features and labels
    features = []
    labels = []
    srs = lyr.GetSpatialRef()
    defn = lyr.GetLayerDefn()
    field_names = [defn.GetFieldDefn(i).GetName() for i in range(defn.GetFieldCount())]

    for feat in lyr:
        label = feat.GetField(class_field)
        if label in (None, ""):
            continue
        features.append(feat.Clone())
        labels.append(label)

    ds = None  # noqa: F841 - closes the dataset

    if len(features) < 2:
        raise RuntimeError("Not enough features for splitting (need at least 2 features).")

    # Calculate split parameters based on mode
    if use_percent:
        # train_percent is percentage - convert to train_size ratio
        train_size = train_percent / 100.0
        validation_size = 1.0 - train_size
    else:
        # train_percent is absolute count
        train_size = int(train_percent)
        validation_size = None  # Let splitter calculate based on train_size

    # Perform reproducible stratified split.
    train_feats, validation_feats = _stratified_split(
        features=features,
        labels=labels,
        train_size=train_size,
        test_size=validation_size,
        random_state=0,
    )

    # Determine output paths
    if train_output and validation_output:
        train_path = train_output
        valid_path = validation_output
    else:
        # Create output directory in temp
        out_dir = tempfile.mkdtemp(prefix="dzetsaka_vector_split_")
        # GeoPackage: shapefiles cut field names to 10 characters, the class field is then not found
        train_path = train_output or os.path.join(out_dir, "train.gpkg")
        valid_path = validation_output or os.path.join(out_dir, "validation.gpkg")

    # Select OGR driver based on output file extension
    driver_name = _driver_for_path(train_path)
    driver = ogr.GetDriverByName(driver_name)
    if driver is None:
        raise RuntimeError(f"OGR driver '{driver_name}' unavailable.")

    validation_driver = ogr.GetDriverByName(_driver_for_path(valid_path)) or driver

    # Write train and validation vector files
    _write_shapefile_subset(driver, train_path, train_feats, srs, defn, field_names)
    _write_shapefile_subset(validation_driver, valid_path, validation_feats, srs, defn, field_names)

    return train_path, valid_path


def _write_shapefile_subset(
    driver: ogr.Driver,
    output_path: str,
    features: list,
    srs: ogr.SpatialReference,
    defn: ogr.FeatureDefn,
    field_names: list[str],
) -> None:
    """Write a subset of features to a new shapefile.

    Args:
        driver: OGR driver for shapefile creation
        output_path: Path for output shapefile
        features: List of OGR features to write
        srs: Spatial reference system
        defn: Feature definition from source layer
        field_names: List of field names to copy

    Raises:
        RuntimeError: If shapefile creation fails

    """
    # Remove existing file if present
    if os.path.exists(output_path):
        driver.DeleteDataSource(output_path)

    # Create new datasource
    out_ds = driver.CreateDataSource(output_path)
    if out_ds is None:
        raise RuntimeError(f"Unable to create output vector: {output_path}")

    # Create layer with same spatial reference and geometry type
    # Name the GeoPackage id column so that it cannot clash with a copied "fid" field
    options = ["FID=dzetsaka_fid"] if driver.GetName() == "GPKG" else []
    out_lyr = out_ds.CreateLayer("subset", srs, defn.GetGeomType(), options)

    # Add fields
    for field_name in field_names:
        src_field = defn.GetFieldDefn(defn.GetFieldIndex(field_name))
        out_lyr.CreateField(src_field)

    out_defn = out_lyr.GetLayerDefn()

    # Copy features
    for src_feat in features:
        out_feat = ogr.Feature(out_defn)

        # Copy geometry
        geom = src_feat.GetGeometryRef()
        if geom is not None:
            out_feat.SetGeometry(geom.Clone())

        # Copy attributes
        # By position: some formats rename fields on creation
        for index, field_name in enumerate(field_names):
            value = src_feat.GetField(field_name)
            if value is not None:
                out_feat.SetField(index, value)

        out_lyr.CreateFeature(out_feat)
        out_feat = None

    out_ds = None  # Close and flush


def _stratified_split(
    features: list[Any],
    labels: list[Any],
    train_size: float | int,
    test_size: float | int | None = None,
    random_state: int = 0,
) -> tuple[list[Any], list[Any]]:
    """Split features into stratified train/test subsets.

    This keeps plugin startup independent from optional ML dependencies while
    preserving deterministic, class-balanced splitting for vector sampling.
    """
    if len(features) != len(labels):
        raise ValueError("features and labels must have the same length")
    if len(features) < 2:
        raise ValueError("Need at least two samples to split")

    n_samples = len(features)
    n_train, n_test = _resolve_split_sizes(
        n_samples=n_samples,
        train_size=train_size,
        test_size=test_size,
    )

    class_to_indices: dict[Any, list[int]] = {}
    for idx, label in enumerate(labels):
        class_to_indices.setdefault(label, []).append(idx)

    if len(class_to_indices) < 2:
        raise ValueError("Need at least two classes for stratified splitting")

    min_class_count = min(len(indices) for indices in class_to_indices.values())
    if min_class_count < 2:
        raise ValueError("The least populated class has fewer than 2 samples")

    n_classes = len(class_to_indices)
    if n_train < n_classes or n_test < n_classes:
        raise ValueError("train/test split too small to keep all classes in both subsets")

    train_counts = _allocate_train_counts(class_to_indices, n_train, n_samples)
    rng = random.Random(random_state)  # nosec B311

    train_indices: list[int] = []
    test_indices: list[int] = []
    for label, indices in class_to_indices.items():
        shuffled = list(indices)
        rng.shuffle(shuffled)
        split_at = train_counts[label]
        train_indices.extend(shuffled[:split_at])
        test_indices.extend(shuffled[split_at:])

    rng.shuffle(train_indices)
    rng.shuffle(test_indices)

    train_features = [features[idx] for idx in train_indices]
    test_features = [features[idx] for idx in test_indices]
    return train_features, test_features


def _resolve_split_sizes(
    n_samples: int,
    train_size: float | int,
    test_size: float | int | None,
) -> tuple[int, int]:
    """Resolve validated absolute train/test sizes."""
    n_train = _resolve_size(train_size, n_samples, "train_size")
    if test_size is None:
        n_test = n_samples - n_train
    else:
        # Derive n_test from n_train to avoid rounding mismatch
        # (e.g. round(0.5*17) + round(0.5*17) = 8+8 = 16 != 17)
        n_test = n_samples - n_train

    if n_train <= 0 or n_test <= 0:
        raise ValueError("train and test subsets must both be non-empty")
    return n_train, n_test


def _resolve_size(size: float | int, n_samples: int, name: str) -> int:
    """Convert a ratio/count split parameter to an absolute integer count."""
    if isinstance(size, float):
        if not 0.0 < size < 1.0:
            raise ValueError(f"{name} as float must be in (0, 1), got {size}")
        resolved = round(size * n_samples)
    else:
        resolved = int(size)

    if not 0 < resolved < n_samples:
        raise ValueError(f"{name} must be between 1 and {n_samples - 1}, got {size}")
    return resolved


def _allocate_train_counts(class_to_indices: dict[Any, list[int]], n_train: int, n_total: int) -> dict[Any, int]:
    """Allocate train counts per class using largest remainder rounding."""
    counts = {label: len(indices) for label, indices in class_to_indices.items()}
    base: dict[Any, int] = {}
    remainders: list[tuple[float, Any]] = []

    for label, count in counts.items():
        expected = (count * n_train) / n_total
        assigned = int(expected)
        assigned = max(1, min(count - 1, assigned))
        base[label] = assigned
        remainders.append((expected - int(expected), label))

    assigned_total = sum(base.values())
    delta = n_train - assigned_total

    if delta > 0:
        for _, label in sorted(remainders, reverse=True):
            if delta == 0:
                break
            if base[label] < counts[label] - 1:
                base[label] += 1
                delta -= 1
    elif delta < 0:
        for _, label in sorted(remainders):
            if delta == 0:
                break
            if base[label] > 1:
                base[label] -= 1
                delta += 1

    if delta != 0:
        for label, count in counts.items():
            if delta == 0:
                break
            while delta > 0 and base[label] < count - 1:
                base[label] += 1
                delta -= 1
            while delta < 0 and base[label] > 1:
                base[label] -= 1
                delta += 1

    if delta != 0:
        raise ValueError("Unable to satisfy stratified split constraints for the requested sizes")

    return base
