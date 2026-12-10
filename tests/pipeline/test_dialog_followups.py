"""Regression scenarios for the follow-ups lost by PR #493."""

import pytest

from pipeline.llm_client import _build_messages
from rag.dialog_context import prior_search_history


@pytest.mark.parametrize(
    ("topic", "clarification", "reply", "expected"),
    [
        (
            "Расскажи про магистратуру ФИТ",
            "Что вас интересует: общежитие или документы?",
            "А общежитие?",
            "магистратуру ФИТ",
        ),
        (
            "Как заселиться в общежитие?",
            "Вы поступаете в бакалавриат или магистратуру?",
            "В магистратуру",
            "заселиться в общежитие",
        ),
    ],
)
def test_clarification_keeps_topic_and_assistant_question(
    topic, clarification, reply, expected
):
    history = [
        {"role": "user", "content": topic},
        {"role": "assistant", "content": clarification},
    ]
    search = prior_search_history(reply, f"user: {topic}\nassistant: {clarification}")
    assert search is not None and expected in search
    assert clarification not in search
    messages = _build_messages("Новые подтверждённые сведения", history, reply)
    assert expected in "\n".join(str(message.content) for message in messages[1:])
    assert any(
        message.type == "ai" and message.content == clarification for message in messages
    )
    assert messages[-1].content == reply


def test_independent_question_after_clarification_drops_old_scope():
    history = [
        {"role": "user", "content": "Расскажи про магистратуру ФИТ"},
        {"role": "assistant", "content": "Общежитие или документы?"},
    ]
    question = "Какие программы бакалавриата есть на ФЭН?"
    assert (
        prior_search_history(
            question,
            "user: Расскажи про магистратуру ФИТ\nassistant: Общежитие или документы?",
        )
        is None
    )
    assert len(_build_messages("контекст", history, question)) == 2


def test_level_reply_keeps_user_scope_through_repeated_retriever_filtering():
    question = "В магистратуру"
    first = prior_search_history(
        question,
        "user: Как заселиться в общежитие на бакалавриате ФИТ?\n"
        "assistant: Вы поступаете в бакалавриат или магистратуру?",
    )
    assert first is not None and "общежитие" in first and "ФИТ" in first
    assert "бакалавриат" not in first
    assert prior_search_history(question, first) == first
