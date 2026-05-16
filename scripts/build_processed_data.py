# ruff: noqa: B008

import json
from pathlib import Path

import pandas as pd
import typer
from loguru import logger
from rich.console import Console

console = Console()
app = typer.Typer(add_completion=False, help="Build processed electricity forecasting datasets.")

DEFAULT_RAW_FILE = Path("data/raw/uci_electricity/LD2011_2014.txt")
DEFAULT_OUTPUT_DIR = Path("data/processed")
DEFAULT_REPORTS_DIR = Path("reports")
EXPECTED_FREQ = "15min"
VALID_TARGET_UNITS = {"kw", "kwh"}


def read_raw_wide(raw_file: Path) -> pd.DataFrame:
    """Read and normalize the raw wide electricity file.

    Args:
        raw_file: Path to LD2011_2014.txt.

    Returns:
        Wide DataFrame with timestamp column named ``ds``.
    """
    if not raw_file.exists():
        raise FileNotFoundError(f"Raw data file not found: {raw_file}")

    logger.info("Reading raw file: {}", raw_file)
    data = pd.read_csv(raw_file, sep=";", decimal=",", low_memory=False)
    data = data.rename(columns={data.columns[0]: "ds"})
    data["ds"] = pd.to_datetime(data["ds"], errors="raise")
    data = data.sort_values("ds").reset_index(drop=True)
    return data


def get_client_columns(data: pd.DataFrame) -> list[str]:
    """Return client columns from a wide raw DataFrame."""
    return [column for column in data.columns if column != "ds"]


def validate_wide_data(data: pd.DataFrame, client_columns: list[str]) -> None:
    """Validate core assumptions before writing processed artifacts."""
    if data["ds"].duplicated().any():
        duplicate_count = int(data["ds"].duplicated().sum())
        raise ValueError(f"Found duplicate timestamps: {duplicate_count}")

    diffs = data["ds"].diff().dropna()
    bad_step_count = int((diffs != pd.Timedelta(EXPECTED_FREQ)).sum())
    if bad_step_count > 0:
        raise ValueError(f"Found {bad_step_count} timestamp steps that are not {EXPECTED_FREQ}")

    values = data[client_columns]
    missing_count = int(values.isna().sum().sum())
    if missing_count > 0:
        raise ValueError(f"Found missing values in raw client columns: {missing_count}")

    negative_count = int(values.lt(0).sum().sum())
    if negative_count > 0:
        raise ValueError(f"Found negative load values: {negative_count}")


def convert_target_unit(data: pd.DataFrame, client_columns: list[str], target_unit: str) -> pd.DataFrame:
    """Convert client load values to the requested target unit.

    Args:
        data: Wide DataFrame with ``ds`` and client columns.
        client_columns: Meter/client columns to convert.
        target_unit: Either ``kw`` or ``kwh``.

    Returns:
        Converted wide DataFrame.
    """
    if target_unit not in VALID_TARGET_UNITS:
        allowed = ", ".join(sorted(VALID_TARGET_UNITS))
        raise ValueError(f"Unsupported target unit: {target_unit}. Allowed: {allowed}")

    converted = data.copy()
    if target_unit == "kwh":
        converted[client_columns] = converted[client_columns] / 4.0
    return converted


def select_clients(
    data: pd.DataFrame,
    client_columns: list[str],
    selected_clients: list[str] | None,
    top_n_clients: int,
    min_nonzero_ratio: float,
) -> list[str]:
    """Select clients for the long-format modeling dataset."""
    if selected_clients:
        unknown_clients = sorted(set(selected_clients) - set(client_columns))
        if unknown_clients:
            raise ValueError(f"Unknown selected clients: {unknown_clients}")
        return selected_clients

    values = data[client_columns]
    nonzero_ratio = values.ne(0).mean()
    mean_load = values.mean()
    eligible_clients = nonzero_ratio[nonzero_ratio >= min_nonzero_ratio].index.tolist()

    if not eligible_clients:
        raise ValueError(
            "No clients passed min_nonzero_ratio. Lower --min-nonzero-ratio or provide --selected-client explicitly."
        )

    ranked_clients = mean_load.loc[eligible_clients].sort_values(ascending=False)
    return ranked_clients.head(top_n_clients).index.tolist()


def write_wide_parquet(data: pd.DataFrame, output_dir: Path) -> Path:
    """Write the full wide processed dataset."""
    path = output_dir / "electricity_wide.parquet"
    logger.info("Writing wide parquet: {}", path)
    data.to_parquet(path, index=False)
    return path


def write_aggregate_parquet(data: pd.DataFrame, client_columns: list[str], output_dir: Path) -> Path:
    """Write aggregate total-load time series."""
    path = output_dir / "electricity_aggregate.parquet"
    aggregate = pd.DataFrame({"ds": data["ds"], "y": data[client_columns].sum(axis=1)})
    logger.info("Writing aggregate parquet: {}", path)
    aggregate.to_parquet(path, index=False)
    return path


def write_selected_long_parquet(
    data: pd.DataFrame,
    selected_clients: list[str],
    output_dir: Path,
) -> Path:
    """Write selected clients in long forecasting format."""
    path = output_dir / "electricity_long_selected.parquet"
    logger.info("Melting selected clients to long format: {} clients", len(selected_clients))
    long_data = data[["ds", *selected_clients]].melt(
        id_vars="ds",
        value_vars=selected_clients,
        var_name="unique_id",
        value_name="y",
    )
    long_data = long_data[["unique_id", "ds", "y"]].sort_values(["unique_id", "ds"])
    logger.info("Writing selected long parquet: {}", path)
    long_data.to_parquet(path, index=False)
    return path


def ensure_output_allowed(paths: list[Path], overwrite: bool) -> None:
    """Validate that processed-data outputs can be written.

    Args:
        paths: Output artifact paths that will be created.
        overwrite: Whether existing artifacts may be replaced.

    Raises:
        FileExistsError: If any output already exists and overwrite is false.
    """
    existing_paths = [path for path in paths if path.exists()]
    if existing_paths and not overwrite:
        formatted = "\n".join(str(path) for path in existing_paths)
        raise FileExistsError(
            f"Refusing to overwrite existing processed-data outputs. Pass --overwrite to replace them:\n{formatted}"
        )


def write_metadata(
    output_dir: Path,
    reports_dir: Path,
    raw_file: Path,
    target_unit: str,
    selected_clients: list[str],
    output_paths: dict[str, Path],
    data: pd.DataFrame,
) -> Path:
    """Write processing metadata JSON."""
    metadata_path = reports_dir / "processed_data_manifest.json"
    metadata = {
        "raw_file": str(raw_file),
        "target_unit": target_unit,
        "row_count": int(len(data)),
        "start_timestamp": data["ds"].min().isoformat(),
        "end_timestamp": data["ds"].max().isoformat(),
        "frequency": EXPECTED_FREQ,
        "selected_client_count": len(selected_clients),
        "selected_clients": selected_clients,
        "outputs": {name: str(path) for name, path in output_paths.items()},
        "notes": {
            "wide": "All client series preserved in wide format.",
            "aggregate": "Total load across all clients at each timestamp.",
            "long_selected": "Selected clients only, in unique_id/ds/y format for modeling.",
        },
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    logger.info("Wrote metadata: {}", metadata_path)
    return metadata_path


@app.command()
def main(
    raw_file: Path = typer.Option(
        DEFAULT_RAW_FILE,
        "--raw-file",
        help="Path to the raw LD2011_2014.txt file.",
    ),
    output_dir: Path = typer.Option(
        DEFAULT_OUTPUT_DIR,
        "--output-dir",
        help="Directory where processed datasets will be written.",
    ),
    reports_dir: Path = typer.Option(
        DEFAULT_REPORTS_DIR,
        "--reports-dir",
        help="Directory where processing metadata will be written.",
    ),
    target_unit: str = typer.Option(
        "kw",
        "--target-unit",
        help="Target value unit: kw keeps raw values, kwh divides every 15-minute value by 4.",
    ),
    selected_client: list[str] | None = typer.Option(
        None,
        "--selected-client",
        help="Client to include in long selected output. Can be passed multiple times.",
    ),
    top_n_clients: int = typer.Option(
        30,
        "--top-n-clients",
        min=1,
        help="Number of high-load active clients to select when no explicit clients are provided.",
    ),
    min_nonzero_ratio: float = typer.Option(
        0.05,
        "--min-nonzero-ratio",
        min=0.0,
        max=1.0,
        help="Minimum nonzero ratio for automatic client selection.",
    ),
    write_long: bool = typer.Option(
        True,
        "--write-long/--no-write-long",
        help="Whether to write selected clients in long format.",
    ),
    overwrite: bool = typer.Option(
        False,
        "--overwrite",
        help="Overwrite existing processed data and manifest artifacts.",
    ),
) -> None:
    """Build cleaned wide, aggregate, and selected-long parquet artifacts."""
    output_dir = output_dir.resolve()
    reports_dir = reports_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    output_paths_to_check = [
        output_dir / "electricity_wide.parquet",
        output_dir / "electricity_aggregate.parquet",
        reports_dir / "processed_data_manifest.json",
    ]
    if write_long:
        output_paths_to_check.append(output_dir / "electricity_long_selected.parquet")
    ensure_output_allowed(output_paths_to_check, overwrite=overwrite)

    data = read_raw_wide(raw_file=raw_file)
    client_columns = get_client_columns(data)
    validate_wide_data(data=data, client_columns=client_columns)
    data = convert_target_unit(data=data, client_columns=client_columns, target_unit=target_unit)

    selected_clients = select_clients(
        data=data,
        client_columns=client_columns,
        selected_clients=selected_client,
        top_n_clients=top_n_clients,
        min_nonzero_ratio=min_nonzero_ratio,
    )

    output_paths: dict[str, Path] = {}
    output_paths["wide"] = write_wide_parquet(data=data, output_dir=output_dir)
    output_paths["aggregate"] = write_aggregate_parquet(
        data=data,
        client_columns=client_columns,
        output_dir=output_dir,
    )
    if write_long:
        output_paths["long_selected"] = write_selected_long_parquet(
            data=data,
            selected_clients=selected_clients,
            output_dir=output_dir,
        )

    metadata_path = write_metadata(
        output_dir=output_dir,
        reports_dir=reports_dir,
        raw_file=raw_file,
        target_unit=target_unit,
        selected_clients=selected_clients,
        output_paths=output_paths,
        data=data,
    )

    console.print("\n[bold green]Processed data build complete.[/bold green]")
    for name, path in output_paths.items():
        console.print(f"{name}: [cyan]{path}[/cyan]")
    console.print(f"Manifest: [cyan]{metadata_path}[/cyan]")


if __name__ == "__main__":
    app()
