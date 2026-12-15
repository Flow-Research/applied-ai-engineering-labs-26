"""
Deterministic toolset for the Week 9 Research / Evidence Audit workspace.

Extends Week 3's AST-based `safe_calculate` into a four-tool registry with
strict input validation and structured `ERROR:` observations:
- list_documents()
- search_archive(query, top_k=5)
- read_document(doc_id, section=None)
- calculator(expression)
"""

from __future__ import annotations

import ast
import math
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional


DEFAULT_CORPUS_DIR = Path(__file__).resolve().parent / "corpus"

# ============================================================
# Calculator Tool (carried over and extended from Week 3)
# ============================================================

ALLOWED_OPERATORS = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.Pow: lambda a, b: a ** b,
}


def safe_calculate(expression: str) -> str:
    """
    Safely evaluate a restricted arithmetic expression using Python's AST.

    Supported:
    - ints and floats (no booleans, strings, or attribute access)
    - +, -, *, /, ** (with bounded exponent)
    - unary +/-
    - parentheses

    No Python eval() is used.
    """
    if not isinstance(expression, str):
        return "ERROR: expression must be a string."

    expression = expression.strip()
    if not expression:
        return "ERROR: expression cannot be empty."
    if len(expression) > 160:
        return "ERROR: expression is too long (max 160 chars)."

    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError:
        return "ERROR: invalid arithmetic expression."

    def evaluate(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return evaluate(node.body)

        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value

        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = evaluate(node.operand)
            return value if isinstance(node.op, ast.UAdd) else -value

        if isinstance(node, ast.BinOp) and type(node.op) in ALLOWED_OPERATORS:
            left = evaluate(node.left)
            right = evaluate(node.right)

            if isinstance(node.op, ast.Div) and right == 0:
                raise ZeroDivisionError
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise OverflowError("exponent too large")

            return ALLOWED_OPERATORS[type(node.op)](left, right)

        raise ValueError("unsupported expression")

    try:
        result = evaluate(tree)
        if not math.isfinite(result):
            return "ERROR: non-finite arithmetic result."
        if isinstance(result, float) and result.is_integer():
            return str(int(result))
        if isinstance(result, float):
            return f"{result:.6f}".rstrip("0").rstrip(".")
        return str(result)
    except ZeroDivisionError:
        return "ERROR: division by zero."
    except (ValueError, TypeError, OverflowError):
        return "ERROR: unsupported arithmetic expression."


# ============================================================
# Archive Corpus Loader & Tools
# ============================================================

TOKEN_PATTERN = re.compile(r"[a-z0-9_@.\-]+")


def _tokenise(text: str) -> List[str]:
    return TOKEN_PATTERN.findall(text.lower())


def _extract_title(content: str, fallback: str) -> str:
    for line in content.splitlines():
        stripped = line.strip()
        if stripped.startswith("# "):
            return stripped[2:].strip()
    return fallback


def _split_sections(content: str) -> Dict[str, str]:
    """Split a markdown document into {section_heading: section_body}."""
    sections: Dict[str, str] = {}
    current_heading = "Overview"
    buffer: List[str] = []

    for line in content.splitlines():
        if line.startswith("## "):
            if buffer:
                sections[current_heading] = "\n".join(buffer).strip()
            current_heading = line[3:].strip()
            buffer = []
        else:
            buffer.append(line)

    if buffer:
        sections[current_heading] = "\n".join(buffer).strip()

    return sections


class ResearchArchiveToolbox:
    """
    Deterministic tool registry backed by a local Markdown research corpus.

    Every tool validates its arguments and returns either a clean string
    observation or a structured `ERROR: ...` message so agents can recover.
    """

    def __init__(self, corpus_dir: Path | str = DEFAULT_CORPUS_DIR):
        self.corpus_dir = Path(corpus_dir)
        if not self.corpus_dir.exists():
            raise FileNotFoundError(f"Corpus directory not found: {self.corpus_dir}")

        self.documents: Dict[str, Dict[str, Any]] = {}
        self._load_corpus()

        self._handlers: Dict[str, Callable[[Dict[str, Any]], str]] = {
            "list_documents": self._handle_list_documents,
            "search_archive": self._handle_search_archive,
            "read_document": self._handle_read_document,
            "calculator": self._handle_calculator,
        }

    def _load_corpus(self) -> None:
        for path in sorted(self.corpus_dir.glob("*.md")):
            doc_id = path.stem
            text = path.read_text(encoding="utf-8")
            title = _extract_title(text, doc_id)
            sections = _split_sections(text)
            self.documents[doc_id] = {
                "doc_id": doc_id,
                "title": title,
                "text": text,
                "sections": sections,
                "tokens": _tokenise(f"{doc_id} {title} {text}"),
            }

    @property
    def tool_names(self) -> List[str]:
        return list(self._handlers.keys())

    def tool_schema_prompt(self) -> str:
        """Compact, unambiguous tool specification for agent system prompts."""
        return (
            "Available tools:\n"
            "1. list_documents()\n"
            "   - Args: {} (empty object)\n"
            "   - Returns all document IDs and titles in the research archive.\n"
            "2. search_archive(query, top_k=5)\n"
            "   - Args: {\"query\": \"<keywords>\", \"top_k\": 5}\n"
            "   - Searches the archive and returns top matching document IDs, sections, and snippets.\n"
            "3. read_document(doc_id, section=None)\n"
            "   - Args: {\"doc_id\": \"<document_id>\", \"section\": \"<optional section heading>\"}\n"
            "   - Reads the full document or a specific section.\n"
            "4. calculator(expression)\n"
            "   - Args: {\"expression\": \"<arithmetic expression>\"}\n"
            "   - Safely evaluates arithmetic (+, -, *, /, **, parentheses).\n"
        )

    def execute(self, tool_name: str, args: Optional[Dict[str, Any]] = None) -> str:
        """Validate and dispatch a tool call, returning a string observation."""
        if not isinstance(tool_name, str) or not tool_name.strip():
            return "ERROR: missing tool name."

        name = tool_name.strip()
        if name not in self._handlers:
            valid = ", ".join(self.tool_names)
            return f"ERROR: unknown tool '{name}'. Valid tools are: {valid}."

        if args is None:
            args = {}
        if not isinstance(args, dict):
            return f"ERROR: tool args for '{name}' must be a JSON object."

        return self._handlers[name](args)

    # --------------------------------------------------------
    # Individual tool implementations
    # --------------------------------------------------------

    def list_documents(self) -> str:
        lines = [f"Archive contains {len(self.documents)} documents:"]
        for doc_id, meta in self.documents.items():
            section_list = ", ".join(meta["sections"].keys())
            lines.append(f"- {doc_id}: {meta['title']} [sections: {section_list}]")
        return "\n".join(lines)

    def search_archive(self, query: str, top_k: int = 5) -> str:
        if not isinstance(query, str) or not query.strip():
            return "ERROR: 'query' must be a non-empty string."
        if not isinstance(top_k, int) or top_k < 1 or top_k > 12:
            top_k = 5

        query_terms = _tokenise(query)
        if not query_terms:
            return "ERROR: query contained no searchable terms."

        # Compute simple IDF-weighted term frequency score (deterministic, zero deps)
        num_docs = len(self.documents)
        df: Dict[str, int] = {}
        for term in set(query_terms):
            df[term] = sum(1 for meta in self.documents.values() if term in meta["tokens"])

        scored: List[tuple[float, str, str]] = []
        for doc_id, meta in self.documents.items():
            tokens = meta["tokens"]
            title_tokens = set(_tokenise(f"{doc_id} {meta['title']}"))
            score = 0.0
            for term in query_terms:
                tf = tokens.count(term)
                if tf > 0:
                    idf = math.log((num_docs + 1) / (df[term] + 1)) + 1.0
                    title_boost = 2.0 if term in title_tokens else 1.0
                    score += (1.0 + math.log(tf)) * idf * title_boost

            if score > 0:
                snippet = self._best_snippet(meta["text"], query_terms)
                scored.append((score, doc_id, snippet))

        if not scored:
            return f"No documents matched query '{query}'. Try list_documents() or broader terms."

        scored.sort(key=lambda item: (-item[0], item[1]))
        lines = [f"Top matches for '{query}':"]
        for rank, (score, doc_id, snippet) in enumerate(scored[:top_k], start=1):
            title = self.documents[doc_id]["title"]
            lines.append(f"{rank}. {doc_id} ({title}) [score={score:.2f}]\n   Snippet: {snippet}")
        return "\n".join(lines)

    @staticmethod
    def _best_snippet(text: str, query_terms: List[str], max_chars: int = 240) -> str:
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        best_line = lines[0] if lines else ""
        best_hits = -1
        term_set = set(query_terms)

        for idx, line in enumerate(lines):
            hits = sum(1 for tok in _tokenise(line) if tok in term_set)
            if hits > best_hits:
                best_hits = hits
                window = " | ".join(lines[idx : idx + 2])
                best_line = window

        if len(best_line) > max_chars:
            return best_line[: max_chars - 3] + "..."
        return best_line

    def read_document(self, doc_id: str, section: Optional[str] = None) -> str:
        if not isinstance(doc_id, str) or not doc_id.strip():
            return "ERROR: 'doc_id' must be a non-empty string."

        clean_id = doc_id.strip().removesuffix(".md")
        if clean_id not in self.documents:
            available = ", ".join(sorted(self.documents.keys()))
            return f"ERROR: document '{clean_id}' not found. Available doc_ids: {available}."

        meta = self.documents[clean_id]
        if section is None or (isinstance(section, str) and not section.strip()):
            return meta["text"]

        if not isinstance(section, str):
            return "ERROR: 'section' must be a string or null."

        target = section.strip().lower()
        for heading, body in meta["sections"].items():
            if heading.lower() == target or target in heading.lower():
                return f"[{clean_id} :: {heading}]\n{body}"

        valid_sections = ", ".join(meta["sections"].keys())
        return f"ERROR: section '{section}' not found in '{clean_id}'. Valid sections: {valid_sections}."

    # --------------------------------------------------------
    # Dispatch wrappers
    # --------------------------------------------------------

    def _handle_list_documents(self, args: Dict[str, Any]) -> str:
        return self.list_documents()

    def _handle_search_archive(self, args: Dict[str, Any]) -> str:
        if "query" not in args:
            return "ERROR: search_archive requires a 'query' string argument."
        top_k = args.get("top_k", 5)
        return self.search_archive(args["query"], top_k=top_k)

    def _handle_read_document(self, args: Dict[str, Any]) -> str:
        doc_id = args.get("doc_id")
        if not doc_id:
            return "ERROR: read_document requires a 'doc_id' string argument."
        return self.read_document(doc_id=doc_id, section=args.get("section"))

    def _handle_calculator(self, args: Dict[str, Any]) -> str:
        expression = args.get("expression")
        if expression is None:
            return "ERROR: calculator requires an 'expression' string argument."
        return safe_calculate(str(expression))
