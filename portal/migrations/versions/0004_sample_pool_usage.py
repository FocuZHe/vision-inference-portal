"""Track owned sample bytes for ring retention."""

from alembic import op


revision = "0004_sample_pool_usage"
down_revision = "0003_sampling_budget"


def upgrade() -> None:
    op.execute("""
        CREATE TABLE sample_pool_usage (
            singleton boolean PRIMARY KEY CHECK (singleton),
            byte_size bigint NOT NULL CHECK (byte_size >= 0)
        );
        INSERT INTO sample_pool_usage(singleton,byte_size)
            SELECT true,coalesce(sum(byte_size),0) FROM samples WHERE source='sampled';
        CREATE FUNCTION sync_sample_pool_usage() RETURNS trigger LANGUAGE plpgsql AS $$
        DECLARE delta bigint := 0;
        BEGIN
            IF TG_OP IN ('DELETE','UPDATE') THEN
                IF OLD.source='sampled' THEN delta := delta - OLD.byte_size; END IF;
            END IF;
            IF TG_OP IN ('INSERT','UPDATE') THEN
                IF NEW.source='sampled' THEN delta := delta + NEW.byte_size; END IF;
            END IF;
            IF delta <> 0 THEN
                UPDATE sample_pool_usage SET byte_size=byte_size+delta WHERE singleton;
            END IF;
            RETURN NULL;
        END; $$;
        CREATE TRIGGER count_sample_pool_bytes AFTER INSERT OR UPDATE OF source,byte_size OR DELETE ON samples
            FOR EACH ROW EXECUTE FUNCTION sync_sample_pool_usage();
    """)


def downgrade() -> None:
    op.execute("""
        DROP TRIGGER count_sample_pool_bytes ON samples;
        DROP FUNCTION sync_sample_pool_usage();
        DROP TABLE sample_pool_usage;
    """)
