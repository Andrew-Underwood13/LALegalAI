from __future__ import annotations

import argparse
import json
from pathlib import Path

from .postgres_store import (
    DEFAULT_CHUNKS,
    DEFAULT_MIGRATIONS,
    apply_migrations,
    connect,
    load_chunks,
    load_cross_references,
    status,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare and inspect the PostgreSQL/pgvector retrieval store."
    )
    parser.add_argument("command", choices=("migrate", "load", "status"))
    parser.add_argument("--database-url")
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS)
    parser.add_argument("--migrations", type=Path, default=DEFAULT_MIGRATIONS)
    parser.add_argument("--batch-size", type=int, default=1000)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    with connect(args.database_url) as connection:
        if args.command == "migrate":
            result = {"applied_migrations": apply_migrations(connection, args.migrations)}
        elif args.command == "load":
            apply_migrations(connection, args.migrations)
            result = load_chunks(connection, args.chunks, args.batch_size)
            result["reference_graph"] = load_cross_references(
                connection, args.chunks, args.batch_size
            )
            result["database_status"] = status(connection)
        else:
            result = status(connection)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
