"""Persist answer accuracy runs and their reports."""

import sqlalchemy as sa
from alembic import op

revision = "24ec4579b3aa"
down_revision = "c4e8f1a2b3d4"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "answer_accuracy_run",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("dataset_sha256", sa.String(64), nullable=False),
        sa.Column(
            "started_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.Column("deadline_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("finished_at", sa.DateTime(timezone=True)),
        sa.Column("passed", sa.Integer()),
        sa.Column("total", sa.Integer()),
        sa.Column("report", sa.JSON()),
        sa.Column("error", sa.String(80)),
    )
    op.create_index(
        "uq_answer_accuracy_run_active",
        "answer_accuracy_run",
        [sa.text("(1)")],
        unique=True,
        postgresql_where=sa.text("finished_at IS NULL"),
    )
    op.create_index(
        "ix_answer_accuracy_run_history", "answer_accuracy_run", ["started_at", "id"]
    )
    op.create_index(
        "ix_answer_accuracy_run_series",
        "answer_accuracy_run",
        ["dataset_sha256", "finished_at"],
        postgresql_where=sa.text("passed IS NOT NULL"),
    )


def downgrade() -> None:
    op.drop_table("answer_accuracy_run")
