from alembic import op

revision = "0003"
down_revision = "0002"


def upgrade() -> None:
    op.execute(
        """
        ALTER TABLE users ADD COLUMN password_hash text;  -- argon2id; NULL means API keys only
        CREATE TABLE sessions (
            token_sha256 bytea PRIMARY KEY,
            user_id bigint NOT NULL REFERENCES users ON DELETE CASCADE,
            expires_at timestamptz NOT NULL
        );
        CREATE INDEX recordings_user ON recordings (user_id, created_at);
        """
    )


def downgrade() -> None:
    op.execute(
        """
        DROP INDEX recordings_user;
        DROP TABLE sessions;
        ALTER TABLE users DROP COLUMN password_hash;
        """
    )
