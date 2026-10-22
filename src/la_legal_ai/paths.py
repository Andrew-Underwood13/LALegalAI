from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
REPORTS_DIR = PROJECT_ROOT / "reports"
INDEXES_DIR = PROJECT_ROOT / "indexes"
WEB_DIR = PROJECT_ROOT / "web"
MIGRATIONS_DIR = PROJECT_ROOT / "database" / "migrations"
WORK_DIR = PROJECT_ROOT / "work"
