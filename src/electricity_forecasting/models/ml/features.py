import pandas as pd

from .constants import IDENTIFIER_COLUMNS, TARGET_COLUMNS


def add_series_identity_features(data: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Add stable numeric series identity features for tree models.

    Args:
        data: Feature matrix containing ``unique_id`` and ``series_group``.

    Returns:
        Tuple of ``(data_with_identity_features, unique_id_mapping)``.
    """
    result = data.copy()
    unique_ids = sorted(str(item) for item in result["unique_id"].dropna().unique())
    id_mapping = {unique_id: index for index, unique_id in enumerate(unique_ids)}
    result["series_code"] = result["unique_id"].astype(str).map(id_mapping).astype("int32")
    result["is_aggregate"] = result["series_group"].eq("aggregate").astype("int8")
    return result, id_mapping


def get_model_feature_columns(data: pd.DataFrame) -> list[str]:
    """Select numeric model input columns and exclude labels/identifiers.

    Args:
        data: Feature matrix prepared for ML modeling.

    Returns:
        Ordered list of numeric feature columns.

    Raises:
        ValueError: If no usable feature columns are found.
    """
    excluded_columns = IDENTIFIER_COLUMNS | TARGET_COLUMNS
    feature_columns = [
        column
        for column in data.columns
        if column not in excluded_columns and pd.api.types.is_numeric_dtype(data[column])
    ]
    if not feature_columns:
        raise ValueError("No numeric model feature columns were found")
    return feature_columns


def filter_feature_matrix(
    data: pd.DataFrame,
    horizons: list[int],
    series_groups: list[str],
    max_client_series: int | None = None,
) -> pd.DataFrame:
    """Filter feature rows for requested horizons and series groups.

    Args:
        data: Full feature matrix.
        horizons: Horizon steps to retain.
        series_groups: Series groups to retain, for example ``aggregate`` and ``client``.
        max_client_series: Optional cap on client IDs ranked by train target volume.

    Returns:
        Filtered feature matrix.

    Raises:
        ValueError: If filtering removes all rows.
    """
    filtered = data[data["horizon_steps"].isin(horizons) & data["series_group"].isin(series_groups)].copy()
    if max_client_series is not None and "client" in set(series_groups):
        client_train = filtered[filtered["series_group"].eq("client") & filtered["split"].eq("train")]
        ranked_clients = (
            client_train.groupby("unique_id", observed=True)["y"]
            .sum()
            .sort_values(ascending=False)
            .head(max_client_series)
            .index.tolist()
        )
        keep_mask = filtered["series_group"].ne("client") | filtered["unique_id"].isin(ranked_clients)
        filtered = filtered[keep_mask].copy()

    if filtered.empty:
        raise ValueError("No feature rows remain after horizon/group/client filtering")
    return filtered.sort_values(["series_group", "unique_id", "horizon_steps", "target_ds"])
