import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import REAL

revision = "0006"
down_revision = "0005"

CLASSES = ["seizure", "lpd", "gpd", "lrda", "grda", "other"]

recordings = sa.table(
    "recordings",
    sa.column("id"),
    sa.column("status"),
    sa.column("model_version"),
    sa.column("top_class"),
    sa.column("top_confidence"),
)
predictions = sa.table(
    "predictions",
    sa.column("recording_id"),
    sa.column("model_version"),
    sa.column("probabilities"),
)


def strongest_finding(windows: list[list[float]]) -> tuple[str, float]:
    best_class, best_confidence = CLASSES[0], -1.0
    for window in windows:
        for class_name, probability in zip(CLASSES, window):
            if probability > best_confidence:
                best_class, best_confidence = class_name, probability
    return best_class, best_confidence


def upgrade() -> None:
    op.add_column("recordings", sa.Column("top_class", sa.Text()))
    op.add_column("recordings", sa.Column("top_confidence", REAL()))
    connection = op.get_bind()
    completed_recordings = connection.execute(
        sa.select(recordings.c.id, recordings.c.model_version).where(recordings.c.status == "completed")
    ).all()
    for recording_id, model_version in completed_recordings:
        windows = connection.scalars(
            sa.select(predictions.c.probabilities).where(
                predictions.c.recording_id == recording_id,
                predictions.c.model_version == model_version,
            )
        ).all()
        if not windows:
            continue
        top_class, top_confidence = strongest_finding(windows)
        connection.execute(
            sa.update(recordings)
            .where(recordings.c.id == recording_id)
            .values(top_class=top_class, top_confidence=top_confidence)
        )


def downgrade() -> None:
    op.drop_column("recordings", "top_confidence")
    op.drop_column("recordings", "top_class")
