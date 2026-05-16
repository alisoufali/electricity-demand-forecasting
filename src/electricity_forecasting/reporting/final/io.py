import shutil
from pathlib import Path

import pandas as pd
from loguru import logger

from electricity_forecasting.schemas import FinalReportManifest


def read_csv_table(project_root: Path, relative_path: str) -> pd.DataFrame:
    """Read a required CSV table relative to the project root.

    Args:
        project_root: Repository root directory.
        relative_path: CSV path relative to the repository root.

    Returns:
        Parsed CSV table.

    Raises:
        FileNotFoundError: If the required table does not exist.
        ValueError: If the parsed table is empty.
    """
    path = project_root / relative_path
    if not path.exists():
        raise FileNotFoundError(f"Required table does not exist: {path}")
    table = pd.read_csv(path)
    if table.empty:
        raise ValueError(f"Required table is empty: {path}")
    return table


def ensure_output_allowed(paths: list[Path], overwrite: bool) -> None:
    """Validate that generated outputs can be written.

    Args:
        paths: Output paths that will be created.
        overwrite: Whether existing outputs may be overwritten.

    Raises:
        FileExistsError: If any output exists and overwrite is false.
    """
    existing_paths = [path for path in paths if path.exists()]
    if existing_paths and not overwrite:
        formatted = "\n".join(str(path) for path in existing_paths)
        raise FileExistsError(
            f"Refusing to overwrite existing final-report outputs. Pass --overwrite to replace them:\n{formatted}"
        )


def to_markdown_table(table: pd.DataFrame, max_rows: int | None = None) -> str:
    """Convert a table to markdown with stable index handling.

    Args:
        table: DataFrame to render.
        max_rows: Optional maximum number of rows to include.

    Returns:
        Markdown table string.
    """
    render_table = table.copy()
    if max_rows is not None:
        render_table = render_table.head(max_rows)
    return render_table.to_markdown(index=False)


def format_float(value: object, digits: int = 2) -> str:
    """Format numeric values for reports while preserving missing values.

    Args:
        value: Value to format.
        digits: Number of decimal places.

    Returns:
        Human-readable string.
    """
    if pd.isna(value):
        return "n/a"
    return f"{float(value):.{digits}f}"


def write_text(path: Path, content: str) -> None:
    """Write text content with UTF-8 encoding.

    Args:
        path: Destination path.
        content: Text content.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content.rstrip() + "\n", encoding="utf-8")
    logger.info("Wrote text artifact: {}", path)


def write_csv(path: Path, table: pd.DataFrame) -> None:
    """Write a CSV artifact.

    Args:
        path: Destination path.
        table: DataFrame to write.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    logger.info("Wrote table artifact: {}", path)


def write_manifest(path: Path, manifest: FinalReportManifest) -> None:
    """Write the final report manifest.

    Args:
        path: Destination path.
        manifest: Pydantic manifest object.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    logger.info("Wrote manifest artifact: {}", path)


def remove_python_caches(project_root: Path) -> int:
    """Remove Python cache directories and compiled files from the project tree.

    Args:
        project_root: Repository root directory.

    Returns:
        Number of removed filesystem entries.
    """
    removed_count = 0
    for cache_dir in project_root.rglob("__pycache__"):
        shutil.rmtree(cache_dir)
        removed_count += 1
    for pyc_file in project_root.rglob("*.pyc"):
        pyc_file.unlink(missing_ok=True)
        removed_count += 1
    return removed_count
