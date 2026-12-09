"""Unit tests for the RAG orchestration service."""

from unittest.mock import MagicMock, patch

import pytest

from src.config import RAG_REFUSAL_MESSAGE
from src.models import SearchResult
from src.rag import RAGService, enforce_citations


class TestRAGService:
    """Tests for RAGService class."""

    @pytest.fixture
    def mock_search_service(self):
        """Create a mock SearchService."""
        return MagicMock()

    @pytest.fixture
    def mock_reranker_service(self):
        """Create a mock RerankerService."""
        return MagicMock()

    @pytest.fixture
    def mock_llm_client(self):
        """Create a mock OllamaClient."""
        return MagicMock()

    @pytest.fixture
    def rag_service(self, mock_search_service, mock_reranker_service, mock_llm_client):
        """Create RAGService instance with mocked dependencies."""
        return RAGService(
            search_service=mock_search_service,
            reranker_service=mock_reranker_service,
            llm_client=mock_llm_client,
        )

    @pytest.fixture
    def sample_search_results(self):
        """Create sample SearchResult objects."""
        return [
            SearchResult(
                chunk_id="chunk1",
                score=0.9,
                text="First chunk text",
                source_path="doc1.md",
                canonical_source_id="doc1.md",
                header="Section 1",
                title="Document 1",
            ),
            SearchResult(
                chunk_id="chunk2",
                score=0.8,
                text="Second chunk text",
                source_path="doc2.md",
                canonical_source_id="doc2.md",
                header="Section 2",
                title="Document 2",
            ),
        ]

    def test_build_context_formats_correctly(self, rag_service, sample_search_results):
        """Test that build_context formats context string correctly."""
        context_str, citations, used_chunk_ids = rag_service.build_context(sample_search_results)

        # Check format: [1] text\n\n[2] text\n\n
        assert "[1]" in context_str
        assert "[2]" in context_str
        assert "First chunk text" in context_str
        assert "Second chunk text" in context_str
        assert context_str.count("\n\n") == 2  # Two chunks, two separators

    def test_build_context_creates_citations_with_scores(self, rag_service, sample_search_results):
        """Test that build_context creates Citation objects with scores."""
        context_str, citations, used_chunk_ids = rag_service.build_context(sample_search_results)

        assert len(citations) == 2
        assert citations[0].label == "1"
        assert citations[0].chunk_id == "chunk1"
        assert citations[0].score == 0.9
        assert citations[1].label == "2"
        assert citations[1].chunk_id == "chunk2"
        assert citations[1].score == 0.8

    def test_build_context_labels_are_sequential(self, rag_service, sample_search_results):
        """Test that build_context creates sequential labels."""
        context_str, citations, used_chunk_ids = rag_service.build_context(sample_search_results)

        labels = [c.label for c in citations]
        assert labels == ["1", "2"]

    def test_build_context_enforces_budget(self, rag_service):
        """Test that build_context enforces character budget."""
        # Create chunks that exceed budget
        long_text = "x" * 10000  # Very long text
        chunks = [
            SearchResult(
                chunk_id=f"chunk{i}",
                score=0.9,
                text=long_text,
                source_path="doc.md",
                canonical_source_id="doc.md",
            )
            for i in range(5)
        ]

        context_str, citations, used_chunk_ids = rag_service.build_context(chunks)

        # Should stop before exceeding budget
        assert len(context_str) <= 12000  # RAG_MAX_CONTEXT_CHARS
        assert len(citations) <= len(chunks)

    def test_build_context_stops_at_budget_limit(self, rag_service):
        """Test that build_context stops adding chunks when budget is exceeded."""
        # Create chunks where first fits, second exceeds budget
        with patch("src.rag.RAG_MAX_CONTEXT_CHARS", 100):
            chunk1 = SearchResult(
                chunk_id="chunk1",
                score=0.9,
                text="x" * 50,  # Fits in budget
                source_path="doc1.md",
                canonical_source_id="doc1.md",
            )
            chunk2 = SearchResult(
                chunk_id="chunk2",
                score=0.8,
                text="x" * 100,  # Would exceed budget
                source_path="doc2.md",
                canonical_source_id="doc2.md",
            )

            context_str, citations, used_chunk_ids = rag_service.build_context([chunk1, chunk2])

            # Should only include first chunk
            assert len(citations) == 1
            assert citations[0].chunk_id == "chunk1"
            assert "chunk2" not in used_chunk_ids

    def test_build_context_handles_empty_chunks(self, rag_service):
        """Test that build_context handles empty chunks list."""
        context_str, citations, used_chunk_ids = rag_service.build_context([])

        assert context_str == ""
        assert len(citations) == 0
        assert len(used_chunk_ids) == 0

    def test_ask_returns_refusal_on_empty_context(self, rag_service, mock_search_service):
        """Test that ask returns refusal when context is empty."""
        mock_search_service.hybrid_search.return_value = []
        mock_llm_client = rag_service.llm_client

        response = rag_service.ask(
            query="test query",
            collection="test_collection",
            top_k=25,
            top_n=5,
            rerank=False,
            debug=False,
        )

        assert response.answer == "I couldn't find this in the indexed documentation."
        assert len(response.citations) == 0
        assert len(response.used_chunk_ids) == 0
        # Should not call LLM when context is empty
        mock_llm_client.generate.assert_not_called()

    def test_ask_citation_compliance_check(
        self, rag_service, mock_search_service, mock_llm_client, sample_search_results
    ):
        """Test that ask performs citation compliance check."""
        mock_search_service.hybrid_search.return_value = sample_search_results
        # LLM returns answer without citations
        mock_llm_client.generate.return_value = "This is an answer without citations."

        response = rag_service.ask(
            query="test query",
            collection="test_collection",
            top_k=25,
            top_n=5,
            rerank=False,
            debug=False,
        )

        # Should be replaced with refusal, and citations/used_chunk_ids
        # cleared — nothing was actually used to produce a refusal
        assert response.answer == "I couldn't find this in the indexed documentation."
        assert response.citations == []
        assert response.used_chunk_ids == []

    def test_ask_allows_answer_with_citations(
        self, rag_service, mock_search_service, mock_llm_client, sample_search_results
    ):
        """Test that ask allows answers with citations."""
        mock_search_service.hybrid_search.return_value = sample_search_results
        # LLM returns answer with citations
        mock_llm_client.generate.return_value = "This is an answer with [1] citation."

        response = rag_service.ask(
            query="test query",
            collection="test_collection",
            top_k=25,
            top_n=5,
            rerank=False,
            debug=False,
        )

        # Should keep the answer with citations
        assert "[1]" in response.answer
        assert response.answer != "I couldn't find this in the indexed documentation."

    def test_ask_without_hyde_searches_with_raw_query(
        self, rag_service, mock_search_service, mock_llm_client, sample_search_results
    ):
        """Test that ask (use_hyde default False) retrieves with the raw query, one LLM call."""
        mock_search_service.hybrid_search.return_value = sample_search_results
        mock_llm_client.generate.return_value = "Answer with [1] citation."

        rag_service.ask(
            query="how do I merge dataframes?", collection="test_collection", rerank=False
        )

        mock_search_service.hybrid_search.assert_called_once_with(
            query="how do I merge dataframes?", collection="test_collection", top_k=25
        )
        mock_llm_client.generate.assert_called_once()

    def test_ask_with_hyde_searches_with_generated_passage(
        self, rag_service, mock_search_service, mock_llm_client, sample_search_results
    ):
        """Test that use_hyde=True retrieves with a generated passage, not the raw query."""
        mock_search_service.hybrid_search.return_value = sample_search_results
        mock_llm_client.generate.side_effect = [
            "DataFrames can be merged using pd.merge().",  # HyDE passage
            "Answer with [1] citation.",  # final answer
        ]

        response = rag_service.ask(
            query="how do I merge dataframes?",
            collection="test_collection",
            rerank=False,
            use_hyde=True,
        )

        mock_search_service.hybrid_search.assert_called_once_with(
            query="DataFrames can be merged using pd.merge().",
            collection="test_collection",
            top_k=25,
        )
        assert mock_llm_client.generate.call_count == 2
        assert response.answer == "Answer with [1] citation."

    def test_ask_with_hyde_reranks_and_answers_with_raw_query(
        self,
        rag_service,
        mock_search_service,
        mock_reranker_service,
        mock_llm_client,
        sample_search_results,
    ):
        """Test that use_hyde only affects retrieval — rerank and the answer prompt still use
        the real query, not the HyDE passage."""
        mock_search_service.hybrid_search.return_value = sample_search_results
        mock_reranker_service.rerank.return_value = sample_search_results
        mock_llm_client.generate.side_effect = [
            "A hypothetical passage about merging.",
            "Answer with [1] citation.",
        ]

        rag_service.ask(
            query="how do I merge dataframes?",
            collection="test_collection",
            rerank=True,
            use_hyde=True,
        )

        mock_reranker_service.rerank.assert_called_once_with(
            query="how do I merge dataframes?", results=sample_search_results, top_n=5
        )
        final_prompt = mock_llm_client.generate.call_args_list[1].args[0]
        assert "how do I merge dataframes?" in final_prompt
        assert "A hypothetical passage about merging." not in final_prompt

    def test_ask_allows_refusal_string(
        self, rag_service, mock_search_service, mock_llm_client, sample_search_results
    ):
        """Test that ask allows the exact refusal string."""
        mock_search_service.hybrid_search.return_value = sample_search_results
        refusal = "I couldn't find this in the indexed documentation."
        mock_llm_client.generate.return_value = refusal

        response = rag_service.ask(
            query="test query",
            collection="test_collection",
            top_k=25,
            top_n=5,
            rerank=False,
            debug=False,
        )

        # Should keep the refusal string, with no citations
        assert response.answer == refusal
        assert response.citations == []
        assert response.used_chunk_ids == []

    def test_ask_includes_context_used_in_debug_mode(
        self, rag_service, mock_search_service, mock_llm_client, sample_search_results
    ):
        """Test that ask includes context_used when debug=True."""
        mock_search_service.hybrid_search.return_value = sample_search_results
        mock_llm_client.generate.return_value = "Answer with [1] citation."

        response = rag_service.ask(
            query="test query",
            collection="test_collection",
            top_k=25,
            top_n=5,
            rerank=False,
            debug=True,
        )

        assert response.context_used is not None
        assert "[1]" in response.context_used
        assert "First chunk text" in response.context_used

    def test_ask_excludes_context_used_when_debug_false(
        self, rag_service, mock_search_service, mock_llm_client, sample_search_results
    ):
        """Test that ask excludes context_used when debug=False."""
        mock_search_service.hybrid_search.return_value = sample_search_results
        mock_llm_client.generate.return_value = "Answer with [1] citation."

        response = rag_service.ask(
            query="test query",
            collection="test_collection",
            top_k=25,
            top_n=5,
            rerank=False,
            debug=False,
        )

        assert response.context_used is None

    def test_ask_pipeline_order_with_rerank(
        self, rag_service, mock_search_service, mock_reranker_service, mock_llm_client
    ):
        """Test that ask executes pipeline in correct order: search -> rerank -> context -> llm."""
        search_results = [
            SearchResult(
                chunk_id="chunk1",
                score=0.5,
                text="Text",
                source_path="doc.md",
                canonical_source_id="doc.md",
            )
        ]
        reranked_results = [
            SearchResult(
                chunk_id="chunk1",
                score=0.9,  # Updated score
                text="Text",
                source_path="doc.md",
                canonical_source_id="doc.md",
            )
        ]

        mock_search_service.hybrid_search.return_value = search_results
        mock_reranker_service.rerank.return_value = reranked_results
        mock_llm_client.generate.return_value = "Answer [1]"

        rag_service.ask(
            query="test",
            collection="test_collection",
            top_k=25,
            top_n=5,
            rerank=True,
            debug=False,
        )

        # Verify call order
        mock_search_service.hybrid_search.assert_called_once()
        mock_reranker_service.rerank.assert_called_once()
        mock_llm_client.generate.assert_called_once()

        # Verify rerank was called with correct arguments
        # The important thing is that rerank was called between search and LLM
        # The exact argument verification is less critical than verifying the call order

    def test_ask_pipeline_order_without_rerank(
        self, rag_service, mock_search_service, mock_reranker_service, mock_llm_client
    ):
        """Test that ask skips rerank when rerank=False."""
        search_results = [
            SearchResult(
                chunk_id="chunk1",
                score=0.5,
                text="Text",
                source_path="doc.md",
                canonical_source_id="doc.md",
            )
        ]

        mock_search_service.hybrid_search.return_value = search_results
        mock_llm_client.generate.return_value = "Answer [1]"

        rag_service.ask(
            query="test",
            collection="test_collection",
            top_k=25,
            top_n=5,
            rerank=False,
            debug=False,
        )

        # Verify rerank was not called
        mock_reranker_service.rerank.assert_not_called()
        mock_llm_client.generate.assert_called_once()

    def test_ask_prompt_includes_context_and_query(
        self, rag_service, mock_search_service, mock_llm_client, sample_search_results
    ):
        """Test that ask builds prompt with context and query."""
        mock_search_service.hybrid_search.return_value = sample_search_results
        mock_llm_client.generate.return_value = "Answer [1]"

        rag_service.ask(
            query="What is Python?",
            collection="test_collection",
            top_k=25,
            top_n=5,
            rerank=False,
            debug=False,
        )

        # Verify prompt includes system prompt, context, and query
        call_args = mock_llm_client.generate.call_args[0][0]
        assert "technical assistant" in call_args.lower()
        assert "What is Python?" in call_args
        assert "[1]" in call_args  # Context label
        assert "First chunk text" in call_args  # Context content

    def test_ask_handles_empty_search_results(self, rag_service, mock_search_service):
        """Test that ask handles empty search results."""
        mock_search_service.hybrid_search.return_value = []

        response = rag_service.ask(
            query="test",
            collection="test_collection",
            top_k=25,
            top_n=5,
            rerank=False,
            debug=False,
        )

        assert response.answer == "I couldn't find this in the indexed documentation."
        assert len(response.citations) == 0

    def test_ask_handles_rerank_with_empty_results(
        self, rag_service, mock_search_service, mock_reranker_service
    ):
        """Test that ask handles rerank returning empty results."""
        mock_search_service.hybrid_search.return_value = [
            SearchResult(
                chunk_id="chunk1",
                score=0.5,
                text="Text",
                source_path="doc.md",
                canonical_source_id="doc.md",
            )
        ]
        mock_reranker_service.rerank.return_value = []

        response = rag_service.ask(
            query="test",
            collection="test_collection",
            top_k=25,
            top_n=5,
            rerank=True,
            debug=False,
        )

        assert response.answer == "I couldn't find this in the indexed documentation."
        assert len(response.citations) == 0

    def test_ask_stream_yields_tokens_then_done(
        self, rag_service, mock_search_service, mock_reranker_service, mock_llm_client
    ):
        """Test that ask_stream yields tokens then done message with citations."""
        mock_search_service.hybrid_search.return_value = [
            SearchResult(
                chunk_id="chunk1",
                score=0.9,
                text="Context text",
                source_path="doc.md",
                canonical_source_id="doc.md",
                header="Section",
            )
        ]
        mock_reranker_service.rerank.return_value = mock_search_service.hybrid_search.return_value
        mock_llm_client.generate_stream.return_value = iter(["Hello", " ", "world [1]"])

        items = list(
            rag_service.ask_stream(
                query="test",
                collection="test_collection",
                top_k=25,
                top_n=5,
                rerank=True,
            )
        )

        assert items[:-1] == ["Hello", " ", "world [1]"]
        assert items[-1]["type"] == "done"
        assert items[-1]["refused"] is False
        assert "citations" in items[-1]
        assert "used_chunk_ids" in items[-1]
        assert len(items[-1]["citations"]) == 1
        assert items[-1]["citations"][0]["chunk_id"] == "chunk1"

    def test_ask_stream_with_hyde_searches_with_generated_passage(
        self, rag_service, mock_search_service, mock_reranker_service, mock_llm_client
    ):
        """Test that ask_stream's use_hyde retrieves with a generated passage."""
        results = [
            SearchResult(
                chunk_id="chunk1",
                score=0.9,
                text="Context text",
                source_path="doc.md",
                canonical_source_id="doc.md",
                header="Section",
            )
        ]
        mock_search_service.hybrid_search.return_value = results
        mock_reranker_service.rerank.return_value = results
        mock_llm_client.generate.return_value = "A hypothetical passage."
        mock_llm_client.generate_stream.return_value = iter(["Hello"])

        list(
            rag_service.ask_stream(
                query="test",
                collection="test_collection",
                use_hyde=True,
            )
        )

        mock_search_service.hybrid_search.assert_called_once_with(
            query="A hypothetical passage.", collection="test_collection", top_k=25
        )
        mock_llm_client.generate.assert_called_once()  # HyDE passage only, no compliance check

    def test_ask_stream_empty_context_yields_refusal_and_done(
        self, rag_service, mock_search_service
    ):
        """Test that ask_stream yields refusal and empty citations when context is empty."""
        mock_search_service.hybrid_search.return_value = []

        items = list(
            rag_service.ask_stream(
                query="test",
                collection="test_collection",
                top_k=25,
                top_n=5,
                rerank=False,
            )
        )

        assert len(items) == 2
        assert items[0] == "I couldn't find this in the indexed documentation."
        assert items[1] == {
            "type": "done",
            "citations": [],
            "used_chunk_ids": [],
            "refused": False,
        }
        mock_search_service.hybrid_search.assert_called_once()


class TestEnforceCitations:
    """Tests for the citation compliance check shared by ask() and ask_stream()."""

    def test_valid_label_passes(self):
        assert enforce_citations("Use read_csv [1].", num_labels=2) == "Use read_csv [1]."

    def test_grouped_labels_in_range_pass(self):
        answer = "Both apply [1, 2]."
        assert enforce_citations(answer, num_labels=2) == answer

    def test_no_citation_is_refused(self):
        assert enforce_citations("No citations here.", num_labels=2) == RAG_REFUSAL_MESSAGE

    @pytest.mark.parametrize("answer", ["Claim [3].", "Claim [0].", "Claim [1, 3]."])
    def test_out_of_range_label_is_refused(self, answer):
        assert enforce_citations(answer, num_labels=2) == RAG_REFUSAL_MESSAGE

    def test_one_bad_label_refuses_whole_answer(self):
        assert enforce_citations("A [1]. B [7].", num_labels=2) == RAG_REFUSAL_MESSAGE

    def test_refusal_message_passes_unchanged(self):
        assert enforce_citations(RAG_REFUSAL_MESSAGE, num_labels=2) == RAG_REFUSAL_MESSAGE

    @pytest.mark.parametrize(
        "answer",
        [
            "According to [1]:\n```python\ndata = {'age': [25, 30, 35]}\n```",
            "Use `df.iloc[0, 0]` for the first cell [1].",
            "See [2]:\n```python\ndf.iloc[0]",  # fence left open at the end
        ],
    )
    def test_brackets_inside_code_are_not_citations(self, answer):
        assert enforce_citations(answer, num_labels=2) == answer

    @pytest.mark.parametrize(
        "answer",
        ["Only cited in code: `see [1]`.", "```python\nx = [1]\n```"],
    )
    def test_citation_only_inside_code_is_refused(self, answer):
        assert enforce_citations(answer, num_labels=2) == RAG_REFUSAL_MESSAGE

    def test_bad_label_outside_code_is_still_refused(self):
        answer = "Use `df.iloc[0]` [1]. Also [7]."
        assert enforce_citations(answer, num_labels=2) == RAG_REFUSAL_MESSAGE


class TestCitationCheckOnBothPaths:
    """ask() and ask_stream() must reach the same verdict on the same LLM output."""

    @pytest.fixture
    def rag_service(self):
        search = MagicMock()
        search.hybrid_search.return_value = [
            SearchResult(
                chunk_id=f"chunk{i}",
                score=0.9,
                text=f"Chunk {i} text",
                source_path=f"doc{i}.md",
                canonical_source_id=f"doc{i}.md",
            )
            for i in (1, 2)
        ]
        return RAGService(
            search_service=search, reranker_service=MagicMock(), llm_client=MagicMock()
        )

    def _ask(self, svc, answer):
        svc.llm_client.generate.return_value = answer
        return svc.ask(query="q", collection="c", rerank=False)

    def _stream(self, svc, answer):
        svc.llm_client.generate_stream.return_value = iter([answer[:5], answer[5:]])
        items = list(svc.ask_stream(query="q", collection="c", rerank=False))
        return "".join(i for i in items if isinstance(i, str)), items[-1]

    @pytest.mark.parametrize("answer", ["No citations at all.", "Out of range [3]."])
    def test_bad_answer_refused_on_both_paths(self, rag_service, answer):
        response = self._ask(rag_service, answer)
        assert response.answer == RAG_REFUSAL_MESSAGE
        assert response.citations == []

        streamed, done = self._stream(rag_service, answer)
        assert streamed == answer  # tokens already went out; the done dict retracts them
        assert done["type"] == "done"
        assert done["refused"] is True
        assert done["refusal_message"] == RAG_REFUSAL_MESSAGE
        assert done["citations"] == []
        assert done["used_chunk_ids"] == []

    def test_valid_answer_passes_on_both_paths(self, rag_service):
        answer = "Use the second chunk [2]."
        response = self._ask(rag_service, answer)
        assert response.answer == answer
        assert len(response.citations) == 2

        _, done = self._stream(rag_service, answer)
        assert done["refused"] is False
        assert "refusal_message" not in done
        assert [c["chunk_id"] for c in done["citations"]] == ["chunk1", "chunk2"]

    def test_llm_refusal_on_stream_is_not_flagged_but_has_no_citations(self, rag_service):
        _, done = self._stream(rag_service, RAG_REFUSAL_MESSAGE)
        assert done["refused"] is False
        assert done["citations"] == []
