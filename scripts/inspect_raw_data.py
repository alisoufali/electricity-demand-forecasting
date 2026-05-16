# ruff: noqa: B008

import json
from pathlib import Path

import pandas as pd
import typer
from loguru import logger
from rich.console import Console

console = Console()
app = typer.Typer(add_completion=False, help="Inspect raw UCI electricity load data.")

DEFAULT_RAW_FILE = Path("data/raw/uci_electricity/LD2011_2014.txt")
DEFAULT_REPORTS_DIR = Path("reports")
EXPECTED_FREQ = "15min"


def read_raw_wide(raw_file: Path, max_rows: int | None) -> pd.DataFrame:
    """Read the raw UCI electricity file into a wide pandas DataFrame.

    Args:
        raw_file: Path to LD2011_2014.txt.
        max_rows: Optional maximum number of rows to read after the header.

    Returns:
        Wide DataFrame with a normalized ``ds`` timestamp column.
    """
    if not raw_file.exists():
        raise FileNotFoundError(f"Raw data file not found: {raw_file}")

    logger.info("Reading raw file: {}", raw_file)
    data = pd.read_csv(
        raw_file,
        sep=";",
        decimal=",",
        nrows=max_rows,
        low_memory=False,
    )

    first_column = data.columns[0]
    data = data.rename(columns={first_column: "ds"})
    data["ds"] = pd.to_datetime(data["ds"], errors="raise")
    data = data.sort_values("ds").reset_index(drop=True)
    return data


def get_client_columns(data: pd.DataFrame) -> list[str]:
    """Return meter/client columns from a raw wide DataFrame."""
    return [column for column in data.columns if column != "ds"]


def summarize_timestamp_index(data: pd.DataFrame) -> dict[str, object]:
    """Build timestamp-level validation metrics."""
    timestamp_diffs = data["ds"].diff().dropna()
    expected_delta = pd.Timedelta(EXPECTED_FREQ)
    expected_index = pd.date_range(
        start=data["ds"].min(),
        end=data["ds"].max(),
        freq=EXPECTED_FREQ,
    )

    return {
        "rows": int(len(data)),
        "start_timestamp": data["ds"].min().isoformat(),
        "end_timestamp": data["ds"].max().isoformat(),
        "duplicate_timestamps": int(data["ds"].duplicated().sum()),
        "expected_frequency": EXPECTED_FREQ,
        "observed_unique_step_count": int(timestamp_diffs.nunique()),
        "non_15min_step_count": int((timestamp_diffs != expected_delta).sum()),
        "expected_rows_from_range": int(len(expected_index)),
        "missing_timestamp_count": int(len(expected_index) - data["ds"].nunique()),
    }


def summarize_clients(data: pd.DataFrame, client_columns: list[str]) -> pd.DataFrame:
    """Compute per-client activity and value-quality metrics."""
    values = data[client_columns]
    nonzero_mask = values.ne(0)

    first_nonzero: dict[str, str | None] = {}
    last_nonzero: dict[str, str | None] = {}
    for client in client_columns:
        active_rows = nonzero_mask[client]
        if active_rows.any():
            first_nonzero[client] = data.loc[active_rows, "ds"].iloc[0].isoformat()
            last_nonzero[client] = data.loc[active_rows, "ds"].iloc[-1].isoformat()
        else:
            first_nonzero[client] = None
            last_nonzero[client] = None

    summary = pd.DataFrame(
        {
            "client_id": client_columns,
            "dtype": [str(values[column].dtype) for column in client_columns],
            "missing_count": values.isna().sum().astype(int).to_numpy(),
            "negative_count": values.lt(0).sum().astype(int).to_numpy(),
            "zero_count": values.eq(0).sum().astype(int).to_numpy(),
            "zero_ratio": values.eq(0).mean().to_numpy(),
            "nonzero_count": nonzero_mask.sum().astype(int).to_numpy(),
            "nonzero_ratio": nonzero_mask.mean().to_numpy(),
            "mean_load": values.mean().to_numpy(),
            "std_load": values.std(ddof=0).to_numpy(),
            "min_load": values.min().to_numpy(),
            "max_load": values.max().to_numpy(),
            "total_load": values.sum().to_numpy(),
            "first_nonzero_ds": [first_nonzero[client] for client in client_columns],
            "last_nonzero_ds": [last_nonzero[client] for client in client_columns],
        }
    )
    return summary.sort_values("client_id").reset_index(drop=True)


def summarize_dataset(data: pd.DataFrame, client_summary: pd.DataFrame) -> dict[str, object]:
    """Build dataset-level summary metrics."""
    client_columns = client_summary["client_id"].tolist()
    values = data[client_columns]
    total_load = values.sum(axis=1)

    return {
        "row_count": int(len(data)),
        "client_count": int(len(client_columns)),
        "all_zero_client_count": int((client_summary["nonzero_count"] == 0).sum()),
        "active_client_count": int((client_summary["nonzero_count"] > 0).sum()),
        "total_missing_values": int(values.isna().sum().sum()),
        "total_negative_values": int(values.lt(0).sum().sum()),
        "global_min_load": float(values.min().min()),
        "global_max_load": float(values.max().max()),
        "mean_total_load": float(total_load.mean()),
        "max_total_load": float(total_load.max()),
        "rows_with_zero_total_load": int(total_load.eq(0).sum()),
    }


def make_markdown_table(data: pd.DataFrame, columns: list[str]) -> str:
    """Render a small DataFrame subset as a markdown table without extra dependencies."""
    rows = data[columns].copy()
    for column in rows.columns:
        if pd.api.types.is_numeric_dtype(rows[column]):
            rows[column] = rows[column].map(lambda value: f"{value:.6g}")
        else:
            rows[column] = rows[column].astype(str)

    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join(["---"] * len(columns)) + " |"
    body = ["| " + " | ".join(row) + " |" for row in rows.to_numpy(dtype=str)]
    return "\n".join([header, separator, *body])


def ensure_output_allowed(paths: list[Path], overwrite: bool) -> None:
    """Validate that inspection outputs can be written.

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
            f"Refusing to overwrite existing raw-inspection outputs. Pass --overwrite to replace them:\n{formatted}"
        )


def write_markdown_report(
    reports_dir: Path,
    raw_file: Path,
    timestamp_summary: dict[str, object],
    dataset_summary: dict[str, object],
    client_summary: pd.DataFrame,
) -> Path:
    """Write a markdown inspection report."""
    report_path = reports_dir / "data_inspection_report.md"
    top_clients = client_summary.sort_values("mean_load", ascending=False).head(10)
    all_zero_clients = client_summary.loc[client_summary["nonzero_count"] == 0, "client_id"]

    markdown = [
        "# Raw Data Inspection Report",
        "",
        f"Raw file: `{raw_file}`",
        "",
        "## Timestamp validation",
        "",
    ]
    for key, value in timestamp_summary.items():
        markdown.append(f"- **{key}**: {value}")

    markdown.extend(["", "## Dataset summary", ""])
    for key, value in dataset_summary.items():
        markdown.append(f"- **{key}**: {value}")

    markdown.extend(
        [
            "",
            "## Top 10 clients by mean load",
            "",
            make_markdown_table(
                top_clients,
                ["client_id", "mean_load", "max_load", "nonzero_ratio", "first_nonzero_ds"],
            ),
            "",
            "## All-zero clients in inspected range",
            "",
            ", ".join(all_zero_clients.tolist()) if not all_zero_clients.empty else "None",
            "",
            "## Raw format notes",
            "",
            "- Separator is semicolon (`;`).",
            "- Decimal separator is comma (`,`).",
            "- The first column is the timestamp column and is normalized to `ds`.",
            "- Meter columns are named like `MT_001`, `MT_002`, ... `MT_370`.",
            "- Values are kW readings at 15-minute intervals; interval kWh is `kW / 4`.",
            "",
        ]
    )

    report_path.write_text("\n".join(markdown), encoding="utf-8")
    return report_path


@app.command()
def main(
    raw_file: Path = typer.Option(
        DEFAULT_RAW_FILE,
        "--raw-file",
        help="Path to the raw LD2011_2014.txt file.",
    ),
    reports_dir: Path = typer.Option(
        DEFAULT_REPORTS_DIR,
        "--reports-dir",
        help="Directory where reports and tables will be written.",
    ),
    max_rows: int | None = typer.Option(
        None,
        "--max-rows",
        min=1,
        help="Optional maximum number of data rows to inspect.",
    ),
    overwrite: bool = typer.Option(
        False,
        "--overwrite",
        help="Overwrite existing inspection report/table artifacts.",
    ),
) -> None:
    """Inspect raw electricity data and write quality artifacts."""
    reports_dir = reports_dir.resolve()
    tables_dir = reports_dir / "tables"
    reports_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    output_paths = [
        reports_dir / "data_inspection_report.md",
        tables_dir / "client_activity_summary.csv",
        tables_dir / "timestamp_summary.json",
        tables_dir / "dataset_summary.json",
    ]
    ensure_output_allowed(output_paths, overwrite=overwrite)

    data = read_raw_wide(raw_file=raw_file, max_rows=max_rows)
    client_columns = get_client_columns(data)
    timestamp_summary = summarize_timestamp_index(data)
    client_summary = summarize_clients(data=data, client_columns=client_columns)
    dataset_summary = summarize_dataset(data=data, client_summary=client_summary)

    client_summary_path = tables_dir / "client_activity_summary.csv"
    timestamp_summary_path = tables_dir / "timestamp_summary.json"
    dataset_summary_path = tables_dir / "dataset_summary.json"

    client_summary.to_csv(client_summary_path, index=False)
    timestamp_summary_path.write_text(
        json.dumps(timestamp_summary, indent=2),
        encoding="utf-8",
    )
    dataset_summary_path.write_text(
        json.dumps(dataset_summary, indent=2),
        encoding="utf-8",
    )
    report_path = write_markdown_report(
        reports_dir=reports_dir,
        raw_file=raw_file,
        timestamp_summary=timestamp_summary,
        dataset_summary=dataset_summary,
        client_summary=client_summary,
    )

    console.print("\n[bold green]Raw data inspection complete.[/bold green]")
    console.print(f"Report: [cyan]{report_path}[/cyan]")
    console.print(f"Client summary: [cyan]{client_summary_path}[/cyan]")
    console.print(f"Timestamp summary: [cyan]{timestamp_summary_path}[/cyan]")
    console.print(f"Dataset summary: [cyan]{dataset_summary_path}[/cyan]")


if __name__ == "__main__":
    app()
