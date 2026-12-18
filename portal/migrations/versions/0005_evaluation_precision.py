from alembic import op


revision = "0005_evaluation_precision"
down_revision = "0004_sample_pool_usage"


def upgrade() -> None:
    op.execute("""
        UPDATE jobs
        SET result = result || jsonb_build_object(
            'model_precision', result->>'precision',
            'precision', (result->>'tp')::numeric / nullif((result->>'tp')::numeric + (result->>'fp')::numeric, 0)
        )
        WHERE kind='evaluation' AND result->>'precision'='FP32'
    """)


def downgrade() -> None:
    op.execute("""
        UPDATE jobs
        SET result = (result - 'model_precision') || jsonb_build_object('precision', 'FP32')
        WHERE kind='evaluation' AND result->>'model_precision'='FP32'
    """)
