import sqlalchemy as sa
from alembic import op

revision = "0008"
down_revision = "0007"


def upgrade() -> None:
    op.add_column("recordings", sa.Column("label", sa.Text()))


def downgrade() -> None:
    op.drop_column("recordings", "label")
