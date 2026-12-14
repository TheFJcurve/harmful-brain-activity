from alembic import op

revision = "0005"
down_revision = "0004"


def upgrade() -> None:
    op.execute(
        """
        UPDATE users SET email = lower(email)
        WHERE email <> lower(email)
          AND NOT EXISTS (SELECT 1 FROM users other WHERE other.email = lower(users.email));
        """
    )


def downgrade() -> None:
    pass
