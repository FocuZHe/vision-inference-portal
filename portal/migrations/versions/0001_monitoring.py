"""M1 observability, samples, assessments and leased jobs."""

from alembic import op

revision = "0001_monitoring"
down_revision = None


def upgrade() -> None:
    op.execute("""
        CREATE TABLE portal_clock (
            singleton boolean PRIMARY KEY DEFAULT true CHECK (singleton),
            revision bigint NOT NULL DEFAULT 0
        );
        INSERT INTO portal_clock DEFAULT VALUES;

        CREATE TABLE collector_checkpoints (
            source text NOT NULL,
            generation text NOT NULL,
            byte_offset bigint NOT NULL CHECK (byte_offset >= 0),
            anchor_sha256 text NOT NULL,
            accepted bigint NOT NULL DEFAULT 0,
            rejected bigint NOT NULL DEFAULT 0,
            observed_at timestamptz NOT NULL DEFAULT now(),
            PRIMARY KEY (source, generation)
        );

        CREATE TABLE collector_rejections (
            source text NOT NULL,
            generation text NOT NULL,
            byte_offset bigint NOT NULL,
            reason text NOT NULL,
            observed_at timestamptz NOT NULL DEFAULT now(),
            PRIMARY KEY (source, generation, byte_offset)
        );

        CREATE TABLE inference_events (
            event_day date NOT NULL,
            event_time timestamptz NOT NULL,
            event_id uuid NOT NULL,
            schema_version smallint NOT NULL DEFAULT 1,
            workload text NOT NULL CHECK (workload IN ('acceptance','production')),
            source text NOT NULL,
            request_id text NOT NULL,
            input_kind text NOT NULL CHECK (input_kind IN ('frame','batch','video','unknown')),
            frame_count integer CHECK (frame_count >= 0),
            input_width integer CHECK (input_width > 0),
            input_height integer CHECK (input_height > 0),
            http_status integer CHECK (http_status BETWEEN 100 AND 599),
            error_code text,
            unhandled boolean NOT NULL DEFAULT false,
            service_latency_ms double precision CHECK (service_latency_ms >= 0),
            end_to_end_ms double precision CHECK (end_to_end_ms >= 0),
            queue_ms double precision CHECK (queue_ms >= 0),
            inference_ms double precision CHECK (inference_ms >= 0),
            requested_version text,
            served_version text,
            routing_mode text NOT NULL CHECK (routing_mode IN ('active','pinned','legacy_body','legacy_direct','unknown')),
            route_revision bigint,
            artifact_sha256 text,
            sample_id uuid,
            prediction_summary jsonb,
            ingested_at timestamptz NOT NULL DEFAULT now(),
            PRIMARY KEY (event_day, event_id),
            CHECK (event_day = (event_time AT TIME ZONE 'UTC')::date)
        ) PARTITION BY RANGE (event_day);

        CREATE INDEX inference_events_time ON inference_events (workload, event_time);
        CREATE INDEX inference_events_version_time ON inference_events (workload, served_version, event_time);
        CREATE INDEX inference_events_source_time ON inference_events (workload, source, event_time);

        CREATE TABLE metric_minutes (
            minute timestamptz NOT NULL,
            workload text NOT NULL,
            source text NOT NULL,
            served_version text NOT NULL DEFAULT '',
            routing_mode text NOT NULL,
            input_kind text NOT NULL,
            requests bigint NOT NULL,
            successful_requests bigint NOT NULL,
            known_frame_requests bigint NOT NULL,
            errors bigint NOT NULL,
            unknown_status bigint NOT NULL,
            success_frames bigint,
            measured_latency bigint NOT NULL,
            end_to_end_ms double precision[],
            known_end_to_end bigint NOT NULL,
            service_latency_ms double precision[],
            PRIMARY KEY (minute, workload, source, served_version, routing_mode, input_kind)
        );

        CREATE TABLE resource_samples (
            observed_at timestamptz NOT NULL,
            source text NOT NULL,
            gpu_used_mib integer CHECK (gpu_used_mib >= 0),
            gpu_util_percent double precision CHECK (gpu_util_percent BETWEEN 0 AND 100),
            memory_bytes bigint CHECK (memory_bytes >= 0),
            health text,
            restart_count integer CHECK (restart_count >= 0),
            PRIMARY KEY (source, observed_at)
        );

        CREATE TABLE model_versions (
            model_id text PRIMARY KEY,
            family text NOT NULL,
            weight_ref text NOT NULL,
            weight_sha256 text NOT NULL,
            artifact_ref text,
            artifact_sha256 text,
            batch_ref text,
            batch_sha256 text,
            registered_at timestamptz NOT NULL DEFAULT now(),
            source_metadata jsonb NOT NULL DEFAULT '{}',
            notes text NOT NULL DEFAULT ''
        );

        CREATE TABLE samples (
            id uuid PRIMARY KEY,
            source text NOT NULL CHECK (source IN ('upload','historical','fixture','sampled')),
            kind text NOT NULL CHECK (kind IN ('image','video')),
            display_name text NOT NULL,
            content_sha256 text NOT NULL,
            object_ref text NOT NULL,
            byte_size bigint NOT NULL CHECK (byte_size > 0),
            captured_at timestamptz,
            created_at timestamptz NOT NULL DEFAULT now(),
            annotation_status text NOT NULL DEFAULT 'none',
            retention_class text NOT NULL DEFAULT 'fifo' CHECK (retention_class IN ('fifo','pinned')),
            pinned_at timestamptz,
            sample_reasons text[] NOT NULL DEFAULT '{}',
            UNIQUE (source, content_sha256)
        );
        CREATE INDEX samples_fifo ON samples (created_at) WHERE retention_class = 'fifo';

        CREATE TABLE review_marks (
            sample_id uuid NOT NULL REFERENCES samples(id) ON DELETE CASCADE,
            frame_index integer NOT NULL CHECK (frame_index >= 0),
            model_id text NOT NULL REFERENCES model_versions(model_id),
            reviewer text NOT NULL,
            mark text NOT NULL CHECK (mark IN ('correct','false_positive','false_negative')),
            updated_at timestamptz NOT NULL DEFAULT now(),
            PRIMARY KEY (sample_id, frame_index, model_id, reviewer)
        );

        CREATE TABLE datasets (
            id uuid PRIMARY KEY,
            name text NOT NULL,
            content_sha256 text NOT NULL UNIQUE,
            coco jsonb NOT NULL,
            created_at timestamptz NOT NULL DEFAULT now()
        );

        CREATE TABLE dataset_members (
            dataset_id uuid NOT NULL REFERENCES datasets(id),
            image_id bigint NOT NULL,
            sample_id uuid NOT NULL REFERENCES samples(id),
            PRIMARY KEY (dataset_id, image_id)
        );

        CREATE TABLE jobs (
            id uuid PRIMARY KEY,
            kind text NOT NULL CHECK (kind IN ('comparison','evaluation')),
            idempotency_key text NOT NULL UNIQUE,
            payload jsonb NOT NULL,
            status text NOT NULL DEFAULT 'queued' CHECK (status IN ('queued','running','succeeded','failed')),
            attempts integer NOT NULL DEFAULT 0,
            locked_at timestamptz,
            lease_expires_at timestamptz,
            lease_token uuid,
            created_at timestamptz NOT NULL DEFAULT now(),
            completed_at timestamptz,
            result jsonb,
            error text
        );
        CREATE INDEX jobs_claim ON jobs (created_at, id) WHERE status = 'queued';
        CREATE INDEX jobs_expiring ON jobs (lease_expires_at) WHERE status = 'running';

        CREATE TABLE worker_switch (
            singleton boolean PRIMARY KEY DEFAULT true CHECK (singleton),
            paused boolean NOT NULL DEFAULT false
        );
        INSERT INTO worker_switch DEFAULT VALUES;
    """)


def downgrade() -> None:
    op.execute("""
        DROP TABLE worker_switch, jobs, dataset_members, datasets, review_marks, samples,
            model_versions, resource_samples, metric_minutes, inference_events,
            collector_rejections, collector_checkpoints, portal_clock;
    """)
