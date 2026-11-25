"""People controls: the `coriqo-people-snapshot` format, its readers and the checks over it."""
from .catalogue import NOT_BUILT, PEOPLE_CATALOGUE
from .checks import PARAMS_KEY, PEOPLE_REGISTRY, SNAPSHOT_KEY
from .readers import READERS, REMOTE_READERS, SnapshotReadError, read_csv_folder, read_json_file, read_snapshot
from .snapshot import COLLECTIONS, FORMAT, FORMAT_VERSION, missing_for_check, snapshot_hash, validate_snapshot

__all__ = [
    "COLLECTIONS", "FORMAT", "FORMAT_VERSION", "NOT_BUILT", "PARAMS_KEY", "PEOPLE_CATALOGUE", "PEOPLE_REGISTRY",
    "READERS", "REMOTE_READERS", "SNAPSHOT_KEY", "SnapshotReadError", "missing_for_check", "read_csv_folder", "read_json_file",
    "read_snapshot", "snapshot_hash", "validate_snapshot",
]
