# ruff: noqa: B008

import json
import shutil
import subprocess
import zipfile
from datetime import UTC, datetime
from pathlib import Path

import typer
from loguru import logger
from rich.console import Console

console = Console()

app = typer.Typer(
    add_completion=False,
    help="Download raw data for the electricity demand forecasting project.",
)

UCI_ELECTRICITY_URL = "https://archive.ics.uci.edu/static/public/321/electricityloaddiagrams20112014.zip"

DEFAULT_OUTPUT_DIR = Path("data/raw/uci_electricity").resolve()
DEFAULT_ZIP_NAME = "electricityloaddiagrams20112014.zip"
EXPECTED_RAW_FILE_NAME = "LD2011_2014.txt"


def ensure_aria2c_available() -> None:
    """Fail early with a useful message if aria2c is not installed."""
    if shutil.which("aria2c") is None:
        raise RuntimeError(
            "aria2c was not found on PATH. Install it first, for example:\n"
            "  Ubuntu/Debian: sudo apt install aria2\n"
            "  Arch:          sudo pacman -S aria2\n"
            "  macOS:         brew install aria2"
        )


def remove_existing_outputs(
    zip_path: Path,
    output_dir: Path,
    expected_raw_file: Path,
) -> None:
    """Remove old downloaded/extracted outputs when --overwrite is used."""
    if zip_path.exists():
        logger.info("Removing existing zip file: {}", zip_path)
        zip_path.unlink()

    aria2_control_file = zip_path.with_name(zip_path.name + ".aria2")
    if aria2_control_file.exists():
        logger.info("Removing existing aria2 control file: {}", aria2_control_file)
        aria2_control_file.unlink()

    if expected_raw_file.exists():
        logger.info("Removing existing extracted raw file: {}", expected_raw_file)
        expected_raw_file.unlink()

    metadata_path = output_dir / "dataset_metadata.json"
    if metadata_path.exists():
        logger.info("Removing existing metadata file: {}", metadata_path)
        metadata_path.unlink()


def download_with_aria2c(
    url: str,
    output_dir: Path,
    zip_name: str,
    connections: int,
    continue_download: bool,
) -> Path:
    """Download a file using aria2c through subprocess."""
    ensure_aria2c_available()

    output_dir.mkdir(parents=True, exist_ok=True)
    zip_path = output_dir / zip_name

    command = [
        "aria2c",
        f"--dir={output_dir}",
        f"--out={zip_name}",
        f"--continue={'true' if continue_download else 'false'}",
        f"--max-connection-per-server={connections}",
        f"--split={connections}",
        "--min-split-size=1M",
        "--file-allocation=none",
        "--summary-interval=5",
        "--auto-file-renaming=false",
        "--allow-overwrite=true",
        url,
    ]

    logger.info("Downloading dataset with aria2c")
    logger.info("Output zip: {}", zip_path)
    logger.debug("aria2c command: {}", " ".join(command))

    try:
        subprocess.run(command, check=True)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"aria2c failed with exit code {exc.returncode}") from exc

    if not zip_path.exists():
        raise FileNotFoundError(f"Download finished but zip file was not found: {zip_path}")

    return zip_path


def extract_zip_file(
    zip_path: Path,
    output_dir: Path,
    overwrite: bool,
) -> list[Path]:
    """Extract zip contents safely into output_dir."""
    extracted_paths: list[Path] = []

    logger.info("Extracting zip file: {}", zip_path)

    with zipfile.ZipFile(zip_path, mode="r") as archive:
        for member in archive.infolist():
            if member.is_dir():
                continue

            source_name = Path(member.filename).name

            # Skip hidden/system metadata files.
            if not source_name or source_name.startswith("."):
                continue
            if member.filename.startswith("__MACOSX/"):
                continue

            target_path = output_dir / source_name

            if target_path.exists() and not overwrite:
                logger.info("Already extracted, skipping: {}", target_path)
                extracted_paths.append(target_path)
                continue

            logger.info("Extracting {} -> {}", member.filename, target_path)
            with archive.open(member, mode="r") as source_file, target_path.open("wb") as target_file:
                shutil.copyfileobj(source_file, target_file, length=1024 * 1024)

            extracted_paths.append(target_path)

    return extracted_paths


def write_metadata(
    output_dir: Path,
    url: str,
    zip_path: Path,
    extracted_paths: list[Path],
    expected_raw_file: Path,
    remove_zip: bool,
) -> None:
    """Write reproducibility metadata for the downloaded dataset."""
    metadata_path = output_dir / "dataset_metadata.json"

    metadata = {
        "dataset": {
            "name": "ElectricityLoadDiagrams20112014",
            "uci_dataset_id": 321,
            "source_url": url,
            "domain": "electricity consumption / smart-meter time series",
        },
        "download": {
            "downloaded_at_utc": datetime.now(UTC).isoformat(),
            "tool": "aria2c",
            "zip_path": None if remove_zip else str(zip_path),
            "zip_size_bytes": None if remove_zip or not zip_path.exists() else zip_path.stat().st_size,
            "extracted_files": [
                {
                    "path": str(path),
                    "size_bytes": path.stat().st_size if path.exists() else None,
                }
                for path in extracted_paths
            ],
            "expected_raw_file": str(expected_raw_file),
        },
        "raw_format_notes": {
            "main_file": EXPECTED_RAW_FILE_NAME,
            "separator": ";",
            "decimal": ",",
            "timestamp_column": "first column",
            "frequency": "15 minutes",
            "clients": 370,
            "important_note": (
                "The raw file is wide-format. Each client is a separate column. "
                "Later ingestion should convert it into long format with columns: "
                "unique_id, ds, y."
            ),
        },
    }

    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    logger.info("Wrote metadata: {}", metadata_path)


@app.command()
def main(
    output_dir: Path = typer.Option(
        DEFAULT_OUTPUT_DIR,
        "--output-dir",
        "-o",
        help="Directory where the raw dataset zip and extracted files will be stored.",
    ),
    url: str = typer.Option(
        UCI_ELECTRICITY_URL,
        "--url",
        help="Direct URL for the UCI electricity dataset zip file.",
    ),
    zip_name: str = typer.Option(
        DEFAULT_ZIP_NAME,
        "--zip-name",
        help="Local filename for the downloaded zip file.",
    ),
    connections: int = typer.Option(
        8,
        "--connections",
        "-x",
        min=1,
        max=16,
        help="Number of aria2c connections/splits.",
    ),
    overwrite: bool = typer.Option(
        False,
        "--overwrite",
        help="Remove existing zip/extracted files before downloading again.",
    ),
    remove_zip: bool = typer.Option(
        False,
        "--remove-zip",
        help="Remove the downloaded zip file after successful extraction.",
    ),
) -> None:
    """
    Download and extract the UCI ElectricityLoadDiagrams20112014 dataset.

    The dataset is downloaded from the official UCI static file URL using aria2c.
    """
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    zip_path = output_dir / zip_name
    expected_raw_file = output_dir / EXPECTED_RAW_FILE_NAME

    if overwrite:
        remove_existing_outputs(
            zip_path=zip_path,
            output_dir=output_dir,
            expected_raw_file=expected_raw_file,
        )

    if zip_path.exists() and not overwrite:
        logger.info("Zip file already exists, skipping download: {}", zip_path)
    else:
        zip_path = download_with_aria2c(
            url=url,
            output_dir=output_dir,
            zip_name=zip_name,
            connections=connections,
            continue_download=not overwrite,
        )

    extracted_paths = extract_zip_file(
        zip_path=zip_path,
        output_dir=output_dir,
        overwrite=overwrite,
    )

    if not expected_raw_file.exists():
        extracted_names = ", ".join(path.name for path in extracted_paths)
        raise FileNotFoundError(
            f"Expected raw file was not found: {expected_raw_file}\nExtracted files: {extracted_names}"
        )

    if remove_zip:
        logger.info("Removing zip file because --remove-zip was provided: {}", zip_path)
        zip_path.unlink(missing_ok=True)

        aria2_control_file = zip_path.with_name(zip_path.name + ".aria2")
        aria2_control_file.unlink(missing_ok=True)

    write_metadata(
        output_dir=output_dir,
        url=url,
        zip_path=zip_path,
        extracted_paths=extracted_paths,
        expected_raw_file=expected_raw_file,
        remove_zip=remove_zip,
    )

    console.print("\n[bold green]Dataset download complete.[/bold green]")
    console.print(f"Raw file: [cyan]{expected_raw_file}[/cyan]")
    console.print(f"Metadata: [cyan]{output_dir / 'dataset_metadata.json'}[/cyan]")


if __name__ == "__main__":
    app()
