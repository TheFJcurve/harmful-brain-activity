from alembic import op

revision = "0002"
down_revision = "0001"


def upgrade() -> None:
    op.execute(
        """
        DELETE FROM api_keys;
        ALTER TABLE api_keys RENAME COLUMN secret_sha256 TO secret_hmac;
        ALTER TABLE api_keys ADD COLUMN expires_at timestamptz NOT NULL;
        ALTER TABLE recordings DROP COLUMN filename;
        CREATE INDEX recordings_created ON recordings (created_at);
        """
    )


def downgrade() -> None:
    op.execute(
        """
        DROP INDEX recordings_created;
        ALTER TABLE recordings ADD COLUMN filename text NOT NULL DEFAULT '';
        ALTER TABLE api_keys DROP COLUMN expires_at;
        ALTER TABLE api_keys RENAME COLUMN secret_hmac TO secret_sha256;
        """
    )
