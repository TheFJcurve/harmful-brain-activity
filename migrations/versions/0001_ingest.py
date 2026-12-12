from alembic import op

revision = "0001"
down_revision = None


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE users (
            id bigserial PRIMARY KEY,
            email text UNIQUE NOT NULL
        );
        CREATE TABLE api_keys (
            prefix text PRIMARY KEY,
            user_id bigint NOT NULL REFERENCES users ON DELETE CASCADE,
            secret_sha256 bytea NOT NULL,
            revoked_at timestamptz
        );
        CREATE TABLE recordings (
            id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
            user_id bigint NOT NULL REFERENCES users ON DELETE CASCADE,
            filename text NOT NULL,
            status text NOT NULL DEFAULT 'queued'
                CHECK (status IN ('queued', 'running', 'completed', 'failed')),
            error text,
            duration_s real,
            model_version text,
            created_at timestamptz NOT NULL DEFAULT now(),
            updated_at timestamptz NOT NULL DEFAULT now()
        );
        CREATE TABLE features (
            recording_id uuid NOT NULL REFERENCES recordings ON DELETE CASCADE,
            feature_version text NOT NULL,
            window_start_s integer NOT NULL,
            vals real[] NOT NULL,
            PRIMARY KEY (recording_id, feature_version, window_start_s)
        );
        CREATE TABLE predictions (
            recording_id uuid NOT NULL REFERENCES recordings ON DELETE CASCADE,
            model_version text NOT NULL,
            window_start_s integer NOT NULL,
            probabilities real[] NOT NULL,
            PRIMARY KEY (recording_id, model_version, window_start_s)
        );
        CREATE TABLE webhooks (
            id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
            user_id bigint NOT NULL REFERENCES users ON DELETE CASCADE,
            url text NOT NULL,
            secret text NOT NULL,
            events text[] NOT NULL,
            created_at timestamptz NOT NULL DEFAULT now()
        );
        CREATE TABLE webhook_deliveries (
            id bigserial PRIMARY KEY,
            webhook_id uuid NOT NULL REFERENCES webhooks ON DELETE CASCADE,
            payload jsonb NOT NULL,
            status text NOT NULL DEFAULT 'pending'
                CHECK (status IN ('pending', 'delivered', 'failed')),
            attempts integer NOT NULL DEFAULT 0,
            next_attempt_at timestamptz NOT NULL DEFAULT now(),
            last_error text
        );
        CREATE INDEX webhook_deliveries_due ON webhook_deliveries (next_attempt_at)
            WHERE status = 'pending';
        """
    )


def downgrade() -> None:
    op.execute(
        "DROP TABLE webhook_deliveries, webhooks, predictions, features, recordings, api_keys, users"
    )
