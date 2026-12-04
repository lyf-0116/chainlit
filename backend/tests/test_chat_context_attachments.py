import asyncio
import json
import uuid
from contextlib import contextmanager
from unittest.mock import Mock, patch

import pytest

from chainlit.chat_context import (
    ATTACHMENT_CONTEXT_METADATA_KEY,
    chat_context,
    chat_contexts,
    collect_elements_context,
    freeze_message_context,
    get_message_context_content,
    trim_context_by_groups,
)
from chainlit.context import ChainlitContext, context_var
from chainlit.element import Dataframe, File, Image, Pdf
from chainlit.emitter import ChainlitEmitter
from chainlit.message import Message


@contextmanager
def sync_chainlit_context(session=None):
    """Sync context for tests that exercise the synchronous context API."""
    mock_loop = Mock(spec=asyncio.AbstractEventLoop)
    mock_session = session or Mock()
    mock_session.id = "test_session"
    mock_session.thread_id = "thread_123"

    with patch("asyncio.get_running_loop", return_value=mock_loop):
        mock_context = ChainlitContext(session=mock_session)
        token = context_var.set(mock_context)
        try:
            yield mock_context
        finally:
            context_var.reset(token)


@pytest.fixture(autouse=True)
def clear_chat_contexts():
    chat_contexts.clear()
    yield
    chat_contexts.clear()


class TestElementContextText:
    """Model-only text outlet on Element (never part of to_dict)."""

    def test_csv_file_from_path_renders_header_and_rows(self, tmp_path):
        csv_path = tmp_path / "sales.csv"
        csv_path.write_text(
            "name,age,city\nalice,30,Beijing\nbob,25,Shanghai\n",
            encoding="utf-8",
        )

        with sync_chainlit_context():
            element = File(name="sales.csv", path=str(csv_path), mime="text/csv")
            text = element.to_context_text()

        assert text is not None
        assert "sales.csv" in text
        assert "name,age,city" in text
        assert "alice,30,Beijing" in text
        assert "bob,25,Shanghai" in text

    def test_csv_row_limit_keeps_header_and_caps_rows(self, tmp_path):
        csv_path = tmp_path / "many.csv"
        rows = ["id,value"] + [f"row{i},v{i}" for i in range(30)]
        csv_path.write_text("\n".join(rows) + "\n", encoding="utf-8")

        with sync_chainlit_context():
            element = File(name="many.csv", path=str(csv_path), mime="text/csv")
            text = element.to_context_text()

        assert "id,value" in text
        assert "row0,v0" in text
        assert "row19,v19" in text
        assert "row20,v20" not in text
        assert "row29,v29" not in text
        assert "showing 20 of 30 data rows" in text

    def test_csv_from_bytes_content(self):
        with sync_chainlit_context():
            element = File(
                name="data.csv",
                content=b"a,b\n1,2\n3,4\n",
                mime="text/csv",
            )
            text = element.to_context_text()

        assert "a,b" in text
        assert "1,2" in text
        assert "3,4" in text

    def test_csv_gbk_encoded_content(self, tmp_path):
        csv_path = tmp_path / "gbk.csv"
        csv_path.write_bytes("姓名,年龄\n张三,30\n".encode("gb18030"))

        with sync_chainlit_context():
            element = File(name="gbk.csv", path=str(csv_path), mime="text/csv")
            text = element.to_context_text()

        assert "姓名,年龄" in text
        assert "张三,30" in text

    def test_dataframe_split_json_becomes_header_rows(self):
        pd = pytest.importorskip("pandas")

        with sync_chainlit_context():
            df = pd.DataFrame({"product": ["a", "b"], "price": [1.5, 2.5]})
            element = Dataframe(name="products.csv", data=df)
            text = element.to_context_text()

            # The UI/persistence contract (orient=split JSON) is unchanged.
            parsed = json.loads(element.content)
            assert parsed["columns"] == ["product", "price"]
            assert parsed["data"] == [["a", 1.5], ["b", 2.5]]

        assert "product,price" in text
        assert "a,1.5" in text
        assert "b,2.5" in text

    def test_dataframe_row_limit(self):
        pd = pytest.importorskip("pandas")

        with sync_chainlit_context():
            df = pd.DataFrame({"i": range(50), "v": [f"x{i}" for i in range(50)]})
            element = Dataframe(name="big.csv", data=df)
            text = element.to_context_text()

        assert "i,v" in text
        assert "49,x49" not in text
        assert "showing 20 of 50 data rows" in text

    def test_image_context_keeps_only_name(self):
        with sync_chainlit_context():
            element = Image(
                name="cat.png", url="https://example.com/cat.png", size="medium"
            )
            text = element.to_context_text()

        assert text == "[Image attachment: cat.png]"
        assert "example.com" not in text

    def test_pdf_context_keeps_name_and_page(self):
        with sync_chainlit_context():
            element = Pdf(
                name="report.pdf",
                url="https://example.com/report.pdf",
                page=7,
            )
            text = element.to_context_text()

        assert "report.pdf" in text
        assert "page 7" in text
        assert "example.com" not in text

    def test_pdf_context_without_page_has_no_page_marker(self):
        with sync_chainlit_context():
            element = Pdf(name="scan.pdf", content=b"%PDF-1.4 fake")
            text = element.to_context_text()

        assert text == "[PDF attachment: scan.pdf]"
        assert "page" not in text

    def test_text_file_content_is_capped(self):
        with sync_chainlit_context():
            element = File(name="notes.txt", content=("a" * 5000), mime="text/plain")
            text = element.to_context_text()

        assert "notes.txt" in text
        assert text.count("a") <= 4000 + 100
        assert "truncated" in text

    def test_binary_file_falls_back_to_name_only(self):
        with sync_chainlit_context():
            element = File(name="blob.bin", content=b"\x00\x01\x02\x03")
            text = element.to_context_text()

        assert "blob.bin" in text
        assert "\x00" not in text

    def test_unreadable_csv_falls_back_to_name_without_raising(self):
        with sync_chainlit_context():
            element = File(name="missing.csv", path="/nonexistent/missing.csv")
            text = element.to_context_text()

        assert text == "[File attachment: missing.csv]"

    def test_to_context_alias_matches_to_context_text(self, tmp_path):
        csv_path = tmp_path / "a.csv"
        csv_path.write_text("x\n1\n", encoding="utf-8")
        with sync_chainlit_context():
            element = File(name="a.csv", path=str(csv_path), mime="text/csv")
            assert element.to_context() == element.to_context_text()

    def test_to_dict_contract_has_no_context_key(self):
        pd = pytest.importorskip("pandas")
        expected_keys = {
            "id",
            "threadId",
            "type",
            "url",
            "chainlitKey",
            "name",
            "display",
            "objectKey",
            "size",
            "props",
            "page",
            "autoPlay",
            "playerConfig",
            "language",
            "forId",
            "mime",
        }
        with sync_chainlit_context():
            csv_element = File(name="sales.csv", content=b"a,b\n1,2\n", mime="text/csv")
            image_element = Image(name="cat.png", url="https://example.com/c.png")
            pdf_element = Pdf(name="r.pdf", content=b"pdf")
            dataframe_element = Dataframe(name="d.csv", data=pd.DataFrame({"a": [1]}))

            for element in (
                csv_element,
                image_element,
                pdf_element,
                dataframe_element,
            ):
                element.to_context_text()  # rendering must not change the dict
                element_dict = element.to_dict()
                assert set(element_dict.keys()) == expected_keys
                assert not any("context" in key.lower() for key in element_dict)


class TestChatContextAttachmentIntegration:
    """Attachments flow through ChatContext.add/to_openai and persistence."""

    def _csv_element(self, tmp_path):
        csv_path = tmp_path / "sales.csv"
        csv_path.write_text(
            "name,age,city\nalice,30,Beijing\nbob,25,Shanghai\n",
            encoding="utf-8",
        )
        with sync_chainlit_context():
            return File(name="sales.csv", path=str(csv_path), mime="text/csv")

    def test_add_freezes_snippet_into_metadata_merging_existing(self, tmp_path):
        csv_element = self._csv_element(tmp_path)
        with sync_chainlit_context():
            message = Message(
                content="看看这份数据",
                type="user_message",
                elements=[csv_element],
                metadata={"location": "http://localhost:8000/"},
            )
            chat_context.add(message)

            frozen = message.metadata[ATTACHMENT_CONTEXT_METADATA_KEY]
            assert "name,age,city" in frozen
            assert "alice,30,Beijing" in frozen
            # Existing metadata keys are preserved (frontend sends location).
            assert message.metadata["location"] == "http://localhost:8000/"

    def test_to_openai_includes_attachment_block_on_user_message(self, tmp_path):
        csv_element = self._csv_element(tmp_path)
        with sync_chainlit_context():
            user_message = Message(
                content="帮我分析销售",
                type="user_message",
                elements=[csv_element],
            )
            assistant_reply = "好的, 数据里 Alice 30 岁。"
            assistant_message = Message(
                content=assistant_reply, type="assistant_message"
            )
            chat_context.add(user_message)
            chat_context.add(assistant_message)

            result = chat_context.to_openai()

        assert len(result) == 2
        assert result[0]["role"] == "user"
        assert result[0]["content"].startswith("帮我分析销售")
        assert "name,age,city" in result[0]["content"]
        assert "alice,30,Beijing" in result[0]["content"]
        # Assistant messages keep their exact content and no attachment block.
        assert result[1] == {
            "role": "assistant",
            "content": assistant_reply,
        }

    def test_plain_message_content_is_unchanged(self):
        with sync_chainlit_context():
            message = Message(content="just a question", type="user_message")
            chat_context.add(message)

            result = chat_context.to_openai()

        assert result == [{"role": "user", "content": "just a question"}]

    def test_frozen_snippet_survives_step_dict_roundtrip(self, tmp_path):
        csv_element = self._csv_element(tmp_path)
        with sync_chainlit_context():
            message = Message(
                content="刷新后还能看到吗",
                type="user_message",
                elements=[csv_element],
            )
            chat_context.add(message)
            step_dict = message.to_dict()

            # The SQLAlchemy data layer stores metadata as a JSON string.
            step_dict["metadata"] = json.dumps(step_dict["metadata"])

            restored = Message.from_dict(step_dict)
            assert restored.elements == []  # elements are not rebuilt on resume

            chat_contexts.clear()
            chat_context.add(restored)
            result = chat_context.to_openai()

        assert len(result) == 1
        assert "刷新后还能看到吗" in result[0]["content"]
        assert "name,age,city" in result[0]["content"]
        assert "bob,25,Shanghai" in result[0]["content"]
        # Metadata was normalized back to a dict on the restored message.
        assert isinstance(restored.metadata, dict)
        assert ATTACHMENT_CONTEXT_METADATA_KEY in restored.metadata

    def test_freeze_is_idempotent_for_duplicate_add(self, tmp_path):
        csv_element = self._csv_element(tmp_path)
        with sync_chainlit_context():
            message = Message(
                content="重复添加", type="user_message", elements=[csv_element]
            )
            chat_context.add(message)
            first_frozen = message.metadata[ATTACHMENT_CONTEXT_METADATA_KEY]
            chat_context.add(message)
            second_frozen = message.metadata[ATTACHMENT_CONTEXT_METADATA_KEY]

        assert first_frozen == second_frozen
        assert len(chat_contexts["test_session"]) == 1

    def test_collect_elements_context_ignores_non_list_and_mocks(self):
        mock_message = Mock()
        mock_message.elements = Mock()  # not a real list
        mock_message.content = "mock content"
        assert collect_elements_context(mock_message) is None
        assert get_message_context_content(mock_message) == "mock content"
        assert freeze_message_context(mock_message) is None


class TestGroupAwareTrimming:
    """Window trimming keeps question+attachment+answer groups atomic."""

    @staticmethod
    def _pairs(count, padding=100):
        messages = []
        for index in range(count):
            messages.append(
                {"role": "user", "content": f"问题{index} " + ("q" * padding)}
            )
            messages.append(
                {"role": "assistant", "content": f"回答{index} " + ("a" * padding)}
            )
        return messages

    def test_max_groups_keeps_latest_complete_pairs(self):
        trimmed = trim_context_by_groups(self._pairs(5), max_groups=2)

        user_contents = [m["content"] for m in trimmed if m["role"] == "user"]
        assistant_contents = [m["content"] for m in trimmed if m["role"] == "assistant"]
        assert [c[:3] for c in user_contents] == ["问题3", "问题4"]
        assert [c[:3] for c in assistant_contents] == ["回答3", "回答4"]
        # Strict alternation: no orphan answer and no adjacent users.
        assert [m["role"] for m in trimmed] == [
            "user",
            "assistant",
            "user",
            "assistant",
        ]

    def test_char_budget_evicts_oldest_whole_groups(self):
        pairs = self._pairs(4, padding=50)  # each pair ~ 108 chars
        # Budget fits one pair (~108 chars) but not two (~216): the oldest
        # whole groups are evicted until only the latest complete pair stays.
        trimmed = trim_context_by_groups(pairs, max_chars=150)

        assert len(trimmed) == 2
        assert trimmed[0]["role"] == "user"
        assert trimmed[0]["content"].startswith("问题3")
        assert trimmed[1]["role"] == "assistant"
        assert trimmed[1]["content"].startswith("回答3")

        # A larger budget keeps the two latest complete pairs together.
        two_pairs = trim_context_by_groups(pairs, max_chars=240)
        assert [m["role"] for m in two_pairs] == [
            "user",
            "assistant",
            "user",
            "assistant",
        ]
        assert two_pairs[0]["content"].startswith("问题2")
        assert two_pairs[-1]["content"].startswith("回答3")

    def test_token_budget_uses_char_estimate(self):
        pairs = self._pairs(3, padding=100)
        # max_tokens=30 -> ~120 chars budget -> only the last pair (~206 chars?
        # one pair is ~206 chars, which still exceeds; the last group is kept
        # atomically even if it is over budget).
        trimmed = trim_context_by_groups(pairs, max_tokens=30)

        assert len(trimmed) == 2
        assert trimmed[0]["content"].startswith("问题2")
        assert trimmed[1]["content"].startswith("回答2")

    def test_leading_system_message_is_pinned(self):
        messages = [{"role": "system", "content": "you are helpful"}]
        messages.extend(self._pairs(4))
        trimmed = trim_context_by_groups(messages, max_groups=1)

        assert trimmed[0] == {"role": "system", "content": "you are helpful"}
        assert trimmed[1]["content"].startswith("问题3")
        assert trimmed[2]["content"].startswith("回答3")

    def test_without_budget_returns_all_messages(self):
        messages = self._pairs(3)
        trimmed = trim_context_by_groups(messages)
        assert trimmed == messages

    def test_empty_context(self):
        assert trim_context_by_groups([]) == []

    def test_to_openai_max_groups_keeps_attachment_with_its_question(self, tmp_path):
        csv_path = tmp_path / "latest.csv"
        csv_path.write_text("k,v\n1,10\n2,20\n", encoding="utf-8")

        with sync_chainlit_context():
            latest_csv = File(name="latest.csv", path=str(csv_path), mime="text/csv")
            for index in range(4):
                chat_context.add(Message(content=f"旧问题{index}", type="user_message"))
                chat_context.add(
                    Message(content=f"旧回答{index}", type="assistant_message")
                )
            chat_context.add(
                Message(
                    content="最新问题带附件",
                    type="user_message",
                    elements=[latest_csv],
                )
            )
            chat_context.add(Message(content="最新回答", type="assistant_message"))

            # Keep the last 2 groups: group 3 (plain) and group 4 (with CSV).
            result = chat_context.to_openai(max_groups=2)

        roles = [m["role"] for m in result]
        assert roles == ["user", "assistant", "user", "assistant"]
        assert result[0]["content"] == "旧问题3"
        assert result[1]["content"] == "旧回答3"
        assert "最新问题带附件" in result[2]["content"]
        assert "k,v" in result[2]["content"]
        assert "1,10" in result[2]["content"]
        assert result[3]["content"] == "最新回答"
        # Older attachment-free groups were dropped entirely.
        assert not any("旧问题0" in m["content"] for m in result)


@pytest.mark.asyncio
async def test_emitter_process_message_freezes_elements(
    mock_chainlit_context, tmp_path
):
    """End-to-end through ChainlitEmitter.process_message (socket path)."""
    csv_path = tmp_path / "dropped.csv"
    csv_path.write_text("a,b\n1,2\n", encoding="utf-8")

    async with mock_chainlit_context as ctx:
        ctx.session.files = {
            "file-id-1": {
                "id": "file-id-1",
                "path": str(csv_path),
                "name": "dropped.csv",
                "type": "text/csv",
                "size": len(csv_path.read_bytes()),
            }
        }

        payload = {
            "message": {
                "id": str(uuid.uuid4()),
                "threadId": "",
                "name": "User",
                "type": "user_message",
                "output": "分析这个 CSV",
                "createdAt": "2026-12-05T00:00:00Z",
                "metadata": {"location": "http://localhost:8000/"},
            },
            "fileReferences": [{"id": "file-id-1"}],
        }

        chat_contexts.clear()
        emitter = ChainlitEmitter(ctx.session)
        message = await emitter.process_message(payload)

        assert len(message.elements) == 1
        element = message.elements[0]
        assert isinstance(element, File)
        assert element.name == "dropped.csv"
        assert element.mime == "text/csv"

        frozen = message.metadata[ATTACHMENT_CONTEXT_METADATA_KEY]
        assert "a,b" in frozen
        assert "1,2" in frozen
        assert message.metadata["location"] == "http://localhost:8000/"

        result = chat_context.to_openai()
        assert "分析这个 CSV" in result[0]["content"]
        assert "a,b" in result[0]["content"]

        # Let the fire-and-forget persist/send tasks finish.
        await asyncio.sleep(0.1)
        pending = [
            task
            for task in asyncio.all_tasks()
            if task is not asyncio.current_task() and not task.done()
        ]
        for task in pending:
            await asyncio.gather(task, return_exceptions=True)

        ctx.emitter.send_element.assert_awaited()
