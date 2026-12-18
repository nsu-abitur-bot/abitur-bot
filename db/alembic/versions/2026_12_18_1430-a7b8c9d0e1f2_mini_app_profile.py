"""Add Mini App profile table."""

import sqlalchemy as sa
from alembic import op

revision = "a7b8c9d0e1f2"
down_revision = "24ec4579b3aa"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "mini_app_profile",
        sa.Column("instance_id", sa.String(64), primary_key=True),
        sa.Column("platform", sa.String(8), primary_key=True),
        sa.Column("external_id", sa.BigInteger(), primary_key=True),
        sa.Column("exam_score", sa.Integer(), nullable=True),
        sa.Column(
            "completed_steps",
            sa.JSON(),
            nullable=False,
            server_default=sa.text("'[]'"),
        ),
        sa.Column("updated_at", sa.DateTime(), nullable=False),
        sa.CheckConstraint(
            "exam_score IS NULL OR (exam_score >= 0 AND exam_score <= 400)",
            name="ck_mini_app_profile_exam_score",
        ),
    )


def downgrade() -> None:
    op.drop_table("mini_app_profile")
