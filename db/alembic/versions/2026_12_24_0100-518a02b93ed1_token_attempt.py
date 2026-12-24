"""Persist response token reservations and confirmed usage."""

import sqlalchemy as sa
from alembic import op

revision = "518a02b93ed1"
down_revision = "a7b8c9d0e1f2"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "token_attempt",
        sa.Column("id", sa.BigInteger(), primary_key=True),
        sa.Column("day", sa.Date(), nullable=False),
        sa.Column("question_id", sa.BigInteger(), nullable=False),
        sa.Column("input_tokens", sa.BigInteger(), nullable=False),
        sa.Column("output_tokens", sa.BigInteger(), nullable=False),
        sa.Column("embedding_tokens", sa.BigInteger(), nullable=False),
        sa.Column("confirmed", sa.Boolean(), nullable=False),
        sa.CheckConstraint(
            "input_tokens >= 0 AND output_tokens >= 0 AND embedding_tokens >= 0",
            name="ck_token_attempt_nonnegative",
        ),
    )
    op.create_index("ix_token_attempt_day", "token_attempt", ["day"])


def downgrade() -> None:
    op.drop_table("token_attempt")
