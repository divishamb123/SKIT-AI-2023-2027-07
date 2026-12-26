"""
test_database_models.py — Model definitions against the real database schema

Both faults below were found only when the services ran on a real PostgreSQL server:
every queued audio job failed, and creation times were 5.5 hours off.
"""

from pathlib import Path
import re

import pytest
from sqlalchemy import DateTime, Enum

from shared.db.models import Base

MIGRATIONS = Path(__file__).resolve().parents[2] / "shared/db/alembic/versions"
SQL = "\n".join(p.read_text(encoding="utf-8") for p in MIGRATIONS.glob("*.py"))
COLUMNS = [c for table in Base.metadata.tables.values() for c in table.columns]
ENUMS = [c for c in COLUMNS if isinstance(c.type, Enum)]
TIMES = [c for c in COLUMNS if isinstance(c.type, DateTime) and c.default is not None]


@pytest.mark.parametrize("column", ENUMS, ids=str)
def test_enum_values_exist_in_the_database_type(column):
    match = re.search(rf"{column.type.name} AS ENUM\s*\(([^)]*)\)", SQL)
    assert match, f"No migration creates {column.type.name}"
    assert column.type.enums == re.findall(r"'([^']+)'", match.group(1))


@pytest.mark.parametrize("column", TIMES, ids=str)
def test_default_times_carry_a_time_zone(column):
    assert column.default.arg(None).tzinfo is not None
