"""Convert ``sqlite3`` errors of the session store into ``SessionStorageError``.

Each class below also subclasses the ``sqlite3`` class it replaces, so code that catches
``sqlite3.OperationalError`` or ``sqlite3.DatabaseError`` keeps working. They are module-level
classes, not built on demand, so the errors can be pickled.
"""

import sqlite3
from collections.abc import Generator
from contextlib import contextmanager

from chatflow_agent.exceptions import SessionStorageError

_USER_CODE_MARK = "_chatflow_user_code"


class SessionStorageOperationalError(SessionStorageError, sqlite3.OperationalError):
    """The database is locked, cannot be opened, is read-only, is full, and similar."""


class SessionStorageIntegrityError(SessionStorageError, sqlite3.IntegrityError):
    """A database constraint failed."""


class SessionStorageProgrammingError(SessionStorageError, sqlite3.ProgrammingError):
    """SQLite was used incorrectly, for example with a value it cannot bind."""


class SessionStorageDataError(SessionStorageError, sqlite3.DataError):
    """A value is out of the range SQLite accepts."""


class SessionStorageInternalError(SessionStorageError, sqlite3.InternalError):
    """SQLite reported an internal error."""


class SessionStorageNotSupportedError(SessionStorageError, sqlite3.NotSupportedError):
    """The SQLite library does not support the operation."""


class SessionStorageDatabaseError(SessionStorageError, sqlite3.DatabaseError):
    """Any other database error, such as a corrupted file."""


class SessionStorageInterfaceError(SessionStorageError, sqlite3.InterfaceError):
    """The ``sqlite3`` module was misused."""


class _SessionStorageGenericError(SessionStorageError, sqlite3.Error):
    """An error that belongs to none of the classes above."""


# Subclasses before their bases: the first match is the closest one.
_CONVERSIONS: tuple[tuple[type[sqlite3.Error], type[SessionStorageError]], ...] = (
    (sqlite3.OperationalError, SessionStorageOperationalError),
    (sqlite3.IntegrityError, SessionStorageIntegrityError),
    (sqlite3.ProgrammingError, SessionStorageProgrammingError),
    (sqlite3.DataError, SessionStorageDataError),
    (sqlite3.InternalError, SessionStorageInternalError),
    (sqlite3.NotSupportedError, SessionStorageNotSupportedError),
    (sqlite3.DatabaseError, SessionStorageDatabaseError),
    (sqlite3.InterfaceError, SessionStorageInterfaceError),
    (sqlite3.Error, _SessionStorageGenericError),
)


def _converted(err: sqlite3.Error) -> SessionStorageError:
    """Build the equivalent of ``err`` with its arguments and, on Python 3.11+, SQLite codes."""
    target = next(new for old, new in _CONVERSIONS if isinstance(err, old))
    converted = target(*err.args)
    for name in ("sqlite_errorcode", "sqlite_errorname"):
        if hasattr(err, name):
            setattr(converted, name, getattr(err, name))
    return converted


@contextmanager
def storage_errors() -> Generator[None, None, None]:
    """Raise ``sqlite3`` errors of this block as ``SessionStorageError``, keeping the cause."""
    try:
        yield
    except sqlite3.Error as err:
        if isinstance(err, SessionStorageError) or getattr(err, _USER_CODE_MARK, False):
            raise
        raise _converted(err) from err


@contextmanager
def user_code() -> Generator[None, None, None]:
    """Let ``sqlite3`` errors of a caller's callback leave ``storage_errors()`` unchanged."""
    try:
        yield
    except sqlite3.Error as err:
        setattr(err, _USER_CODE_MARK, True)
        raise
