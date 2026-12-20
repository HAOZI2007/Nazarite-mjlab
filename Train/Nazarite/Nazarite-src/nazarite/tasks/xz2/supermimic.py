"""Task catalog for XZ2 SuperMimic environments."""

XZ2_SUPERMIMIC_TASKS = {
    "Nazarite-XZ2-SuperMimic-Flat": "flat",
    "Nazarite-XZ2-SuperMimic-Rough": "rough",
}


def get_xz2_supermimic_mode(task_id: str) -> str:
    """Resolve an XZ2 SuperMimic task ID to its terrain mode."""
    try:
        return XZ2_SUPERMIMIC_TASKS[task_id]
    except KeyError as exc:
        available = ", ".join(XZ2_SUPERMIMIC_TASKS)
        raise ValueError(f"Unknown XZ2 SuperMimic task {task_id!r}. Available: {available}") from exc
