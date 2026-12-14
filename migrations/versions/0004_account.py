from alembic import op

revision = "0004"
down_revision = "0003"


def upgrade() -> None:
    op.execute(
        """
        ALTER TABLE users ADD COLUMN created_at timestamptz NOT NULL DEFAULT now();
        ALTER TABLE api_keys
            ADD COLUMN name text NOT NULL DEFAULT '',
            ADD COLUMN created_at timestamptz NOT NULL DEFAULT now(),
            ADD COLUMN last_used_at timestamptz;
        CREATE INDEX api_keys_user ON api_keys (user_id);
        CREATE INDEX sessions_user ON sessions (user_id);
        """
    )


def downgrade() -> None:
    op.execute(
        """
        DROP INDEX sessions_user;
        DROP INDEX api_keys_user;
        ALTER TABLE api_keys DROP COLUMN last_used_at, DROP COLUMN created_at, DROP COLUMN name;
        ALTER TABLE users DROP COLUMN created_at;
        """
    )
