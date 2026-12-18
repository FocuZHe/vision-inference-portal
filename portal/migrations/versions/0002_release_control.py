"""Immutable benchmark reports and versioned routing for M2."""

from alembic import op

revision = "0002_release_control"
down_revision = "0001_monitoring"


def upgrade() -> None:
    op.execute("""
        CREATE TABLE benchmark_reports (
            id uuid PRIMARY KEY,
            model_id text NOT NULL REFERENCES model_versions(model_id),
            report_sha256 text NOT NULL UNIQUE CHECK (report_sha256 ~ '^[0-9a-f]{64}$'),
            environment_fingerprint text NOT NULL CHECK (environment_fingerprint ~ '^[0-9a-f]{64}$'),
            artifact_sha256 text NOT NULL CHECK (artifact_sha256 ~ '^[0-9a-f]{64}$'),
            batch_sha256 text NOT NULL CHECK (batch_sha256 ~ '^[0-9a-f]{64}$'),
            canonical_report jsonb NOT NULL,
            passed boolean NOT NULL,
            recorded_at timestamptz NOT NULL DEFAULT now()
        );
        CREATE FUNCTION prevent_benchmark_rewrite() RETURNS trigger LANGUAGE plpgsql AS $$
        BEGIN RAISE EXCEPTION 'benchmark reports are append-only'; END; $$;
        CREATE TRIGGER benchmark_immutable BEFORE UPDATE OR DELETE OR TRUNCATE ON benchmark_reports
        FOR EACH STATEMENT EXECUTE FUNCTION prevent_benchmark_rewrite();

        CREATE TABLE release_bundles (
            id uuid PRIMARY KEY,
            deployment_unit text NOT NULL CHECK (deployment_unit IN ('detection','quality')),
            name text NOT NULL,
            manifest_sha256 text NOT NULL UNIQUE CHECK (manifest_sha256 ~ '^[0-9a-f]{64}$'),
            benchmark_id uuid REFERENCES benchmark_reports(id),
            created_at timestamptz NOT NULL DEFAULT now(),
            sealed_at timestamptz,
            UNIQUE (deployment_unit,id)
        );
        CREATE TABLE release_bundle_members (
            bundle_id uuid NOT NULL REFERENCES release_bundles(id),
            role text NOT NULL CHECK (role IN ('detection','quality_score','event_detection')),
            model_id text NOT NULL REFERENCES model_versions(model_id),
            PRIMARY KEY (bundle_id,role), UNIQUE (bundle_id,model_id)
        );
        CREATE FUNCTION guard_sealed_bundle_members() RETURNS trigger LANGUAGE plpgsql AS $$
        DECLARE target uuid;
        BEGIN
            target := CASE WHEN TG_OP = 'DELETE' THEN OLD.bundle_id ELSE NEW.bundle_id END;
            IF (SELECT sealed_at FROM release_bundles WHERE id=target FOR UPDATE) IS NOT NULL
                OR (TG_OP = 'UPDATE' AND OLD.bundle_id <> NEW.bundle_id) THEN
                RAISE EXCEPTION 'release bundle members are sealed';
            END IF;
            IF TG_OP = 'DELETE' THEN RETURN OLD; END IF;
            RETURN NEW;
        END; $$;
        CREATE TRIGGER release_members_immutable BEFORE INSERT OR UPDATE OR DELETE ON release_bundle_members
        FOR EACH ROW EXECUTE FUNCTION guard_sealed_bundle_members();
        CREATE FUNCTION guard_release_seal() RETURNS trigger LANGUAGE plpgsql AS $$
        DECLARE roles text[];
        BEGIN
            IF TG_OP = 'INSERT' THEN
                IF NEW.sealed_at IS NOT NULL THEN RAISE EXCEPTION 'release bundle must be inserted unsealed'; END IF;
                RETURN NEW;
            END IF;
            IF OLD.sealed_at IS NOT NULL THEN RAISE EXCEPTION 'release bundle is sealed'; END IF;
            IF TG_OP = 'DELETE' THEN RETURN OLD; END IF;
            IF NEW.sealed_at IS NOT NULL THEN
                SELECT array_agg(role ORDER BY role) INTO roles FROM release_bundle_members WHERE bundle_id=NEW.id;
                IF NEW.deployment_unit = 'detection' AND roles IS DISTINCT FROM ARRAY['detection']::text[]
                    OR NEW.deployment_unit = 'quality' AND roles IS DISTINCT FROM ARRAY['event_detection','quality_score']::text[] THEN
                    RAISE EXCEPTION 'release bundle does not contain the required members';
                END IF;
                IF NEW.deployment_unit = 'detection' AND NEW.benchmark_id IS NULL THEN
                    RAISE EXCEPTION 'detection bundle requires a benchmark report';
                END IF;
            END IF;
            RETURN NEW;
        END; $$;
        CREATE TRIGGER release_sealed BEFORE INSERT OR UPDATE OR DELETE ON release_bundles
        FOR EACH ROW EXECUTE FUNCTION guard_release_seal();

        CREATE TABLE serving_routes (
            environment text NOT NULL,
            deployment_unit text NOT NULL CHECK (deployment_unit IN ('detection','quality')),
            active_bundle_id uuid NOT NULL,
            previous_bundle_id uuid,
            active_endpoint text NOT NULL,
            revision bigint NOT NULL DEFAULT 1,
            maintenance boolean NOT NULL DEFAULT false,
            changed_at timestamptz NOT NULL DEFAULT now(),
            PRIMARY KEY (environment,deployment_unit),
            FOREIGN KEY (deployment_unit,active_bundle_id) REFERENCES release_bundles(deployment_unit,id),
            FOREIGN KEY (deployment_unit,previous_bundle_id) REFERENCES release_bundles(deployment_unit,id)
        );

        CREATE TABLE deployment_operations (
            id uuid PRIMARY KEY,
            environment text NOT NULL,
            deployment_unit text NOT NULL,
            action text NOT NULL CHECK (action IN ('publish','rollback')),
            state text NOT NULL,
            idempotency_key text NOT NULL UNIQUE,
            operator text NOT NULL,
            reason text NOT NULL,
            source_bundle_id uuid REFERENCES release_bundles(id),
            target_bundle_id uuid NOT NULL REFERENCES release_bundles(id),
            expected_revision bigint NOT NULL,
            details jsonb NOT NULL DEFAULT '{}',
            started_at timestamptz NOT NULL DEFAULT now(),
            completed_at timestamptz,
            FOREIGN KEY(environment,deployment_unit) REFERENCES serving_routes(environment,deployment_unit)
        );
        CREATE UNIQUE INDEX one_active_rollout ON deployment_operations(environment,deployment_unit)
            WHERE completed_at IS NULL;
        CREATE TABLE deployment_journal (
            sequence bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
            operation_id uuid NOT NULL REFERENCES deployment_operations(id),
            state text NOT NULL,
            details jsonb NOT NULL DEFAULT '{}',
            recorded_at timestamptz NOT NULL DEFAULT now()
        );
    """)


def downgrade() -> None:
    op.execute("""
        DROP TABLE deployment_journal, deployment_operations, serving_routes,
            release_bundle_members, release_bundles, benchmark_reports;
        DROP FUNCTION guard_release_seal(), guard_sealed_bundle_members(), prevent_benchmark_rewrite();
    """)
