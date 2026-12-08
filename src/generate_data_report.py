"""Generate a fresh machine-readable data quality report."""

from pathlib import Path

from src.data_preprocessing import load_dataset
from src.model_training import _data_quality_report


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    frame = load_dataset(root / "data" / "SeoulBikeData.csv")
    report = _data_quality_report(frame, root / "reports")
    print(
        f"Validated {report['rows']} rows, {report['columns']} columns, "
        f"{report['unique_dates']} dates, {report['duplicate_date_hour_records']} duplicate date-hour records."
    )


if __name__ == "__main__":
    main()
