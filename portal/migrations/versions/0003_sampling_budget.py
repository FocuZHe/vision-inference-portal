from alembic import op


revision = "0003_sampling_budget"
down_revision = "0002_release_control"


def upgrade() -> None:
    op.execute("""
        CREATE TABLE sampling_budget (
            local_day date PRIMARY KEY,
            baseline_frames integer NOT NULL DEFAULT 0 CHECK (baseline_frames BETWEEN 0 AND 2000),
            directed_frames integer NOT NULL DEFAULT 0 CHECK (directed_frames BETWEEN 0 AND 5000),
            admitted_bytes bigint NOT NULL DEFAULT 0 CHECK (admitted_bytes BETWEEN 0 AND 1750000000)
        );
        CREATE TABLE sampling_admissions (
            local_day date NOT NULL REFERENCES sampling_budget(local_day) ON DELETE CASCADE,
            frame_key text NOT NULL,
            sample_id uuid REFERENCES samples(id) ON DELETE SET NULL,
            decision text NOT NULL CHECK (decision IN ('baseline','directed','quota','duplicate','not_selected')),
            PRIMARY KEY (local_day,frame_key)
        );
    """)


def downgrade() -> None:
    op.execute("DROP TABLE sampling_admissions, sampling_budget")
