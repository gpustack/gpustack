from datetime import datetime

import pytest
from sqlalchemy import create_engine, DateTime, Integer, String
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import DeclarativeBase, mapped_column, Session

from gpustack.mixins import active_record  # noqa: F401 (registers ORM listeners)


class Base(DeclarativeBase):
    pass


class Record(Base):
    __tablename__ = "records"
    id = mapped_column(Integer, primary_key=True)
    name = mapped_column(String, unique=True)
    updated_at = mapped_column(DateTime)

    def _should_preserve_updated_at(self, _state):
        return True


@pytest.mark.parametrize("loaded", [True, False])
def test_failed_flush_restores_the_timestamp_or_leaves_it_unloaded(loaded):
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    previous = datetime(2026, 1, 1)
    with Session(engine, expire_on_commit=False) as session:
        record = Record(name="record", updated_at=previous)
        session.add_all([record, Record(name="taken", updated_at=previous)])
        session.commit()
        if not loaded:
            session.expire(record, ["updated_at"])
        record.name = "taken"
        with pytest.raises(IntegrityError):
            session.flush()
        assert "_preserved_updated_at" not in session.info
        if loaded:
            assert record.__dict__["updated_at"] == previous
        else:
            assert "updated_at" not in record.__dict__
        session.rollback()
        assert record.updated_at == previous
