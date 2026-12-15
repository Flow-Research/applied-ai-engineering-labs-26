"""
Week 11 deterministic toolset (Archive tools + comparison-safe Calculator + streamlined MemGPT-v2 tools).

Fixes Week 10 trace findings:
- `safe_calculate` now safely supports numeric comparisons (`<=`, `<`, `>=`, `>`, `==`, `!=`)
  in addition to arithmetic (`+`, `-`, `*`, `/`, `**`), eliminating wasted comparison errors.
- Streamlines memory tools to 2 high-leverage calls: `core_memory_update(updates)` (batch)
  and `archival_memory_search(query, top_k=3)` to reduce prompt bloat.
"""

from __future__ import annotations

import ast
import math
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from .memory import MemGPTv2MemoryManager


DEFAULT_CORPUS_DIR = Path(__file__).resolve().parent / "corpus"

ALLOWED_BIN_OPS = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.Pow: lambda a, b: a ** b,
}

ALLOWED_CMP_OPS = {
    ast.Lt: lambda a, b: a < b,
    ast.LtE: lambda a, b: a <= b,
    ast.Gt: lambda a, b: a > b,
    ast.GtE: lambda a, b: a >= b,
    ast.Eq: lambda a, b: abs(a - b) <= 1e-12,
    ast.NotEq: lambda a, b: abs(a - b) > 1e-12,
}


def safe_calculate(expression: str) -> str:
    """
    Safely evaluate restricted arithmetic, rounding, and numeric comparison expressions via AST.

    Supported:
    - Arithmetic: +, -, *, /, **, unary +/-, parentheses
    - Safe numeric helpers: round(x, ndigits), abs(x), min(...), max(...)
    - Numeric comparisons & boolean combinators: <, <=, >, >=, ==, !=, and, or
    No Python eval() is used.
    """
    if not isinstance(expression, str):
        return "ERROR: expression must be a string."
    expression = expression.strip()
    if not expression:
        return "ERROR: expression cannot be empty."
    if len(expression) > 220:
        return "ERROR: expression is too long (max 220 chars)."

    # Normalize SQL/prose uppercase boolean connectors (`AND`, `OR`) to Python keywords
    normalized = re.sub(r"\bAND\b", "and", expression)
    normalized = re.sub(r"\bOR\b", "or", normalized)

    try:
        tree = ast.parse(normalized, mode="eval")
    except SyntaxError:
        return "ERROR: invalid arithmetic expression."

    def eval_num(node: ast.AST) -> float:
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            val = eval_num(node.operand)
            return val if isinstance(node.op, ast.UAdd) else -val
        if isinstance(node, ast.BinOp) and type(node.op) in ALLOWED_BIN_OPS:
            left = eval_num(node.left)
            right = eval_num(node.right)
            if isinstance(node.op, ast.Div) and right == 0:
                raise ZeroDivisionError
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise OverflowError("exponent too large")
            return ALLOWED_BIN_OPS[type(node.op)](left, right)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            fname = node.func.id
            args = [eval_num(a) for a in node.args]
            if fname == "round" and 1 <= len(args) <= 2:
                return round(args[0], int(args[1])) if len(args) == 2 else round(args[0])
            if fname == "abs" and len(args) == 1:
                return abs(args[0])
            if fname == "min" and len(args) >= 2:
                return min(args)
            if fname == "max" and len(args) >= 2:
                return max(args)
        raise ValueError("unsupported expression")

    def evaluate(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return evaluate(node.body)
        if isinstance(node, ast.BoolOp) and isinstance(node.op, (ast.And, ast.Or)):
            vals = [bool(evaluate(v)) for v in node.values]
            return all(vals) if isinstance(node.op, ast.And) else any(vals)
        if isinstance(node, ast.Compare):
            left = eval_num(node.left)
            for op, comp in zip(node.ops, node.comparators):
                if type(op) not in ALLOWED_CMP_OPS:
                    raise ValueError("unsupported comparison")
                right = eval_num(comp)
                if not ALLOWED_CMP_OPS[type(op)](left, right):
                    return False
                left = right
            return True
        return eval_num(node)

    try:
        result = evaluate(tree)
        if isinstance(result, bool):
            return "True" if result else "False"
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


TOKEN_PATTERN = re.compile(r"[a-z0-9_@.\-]+")


def _tokenise(text: str) -> List[str]:
    return TOKEN_PATTERN.findall(text.lower())


def _extract_title(content: str, fallback: str) -> str:
    for line in content.splitlines():
        s = line.strip()
        if s.startswith("# "):
            return s[2:].strip()
    return fallback


def _split_sections(content: str) -> Dict[str, str]:
    sections: Dict[str, str] = {}
    heading = "Overview"
    buf: List[str] = []
    for line in content.splitlines():
        if line.startswith("## "):
            if buf:
                sections[heading] = "\n".join(buf).strip()
            heading = line[3:].strip()
            buf = []
        else:
            buf.append(line)
    if buf:
        sections[heading] = "\n".join(buf).strip()
    return sections


class ResearchArchiveToolbox:
    """Deterministic archive + optional MemGPT-v2 memory toolbox."""

    MEMORY_TOOLS = {"core_memory_update", "archival_memory_search"}

    def __init__(
        self,
        corpus_dir: Path | str = DEFAULT_CORPUS_DIR,
        memory_manager: Optional[MemGPTv2MemoryManager] = None,
    ):
        self.corpus_dir = Path(corpus_dir)
        if not self.corpus_dir.exists():
            raise FileNotFoundError(f"Corpus directory not found: {self.corpus_dir}")

        self.memory_manager = memory_manager
        self.documents: Dict[str, Dict[str, Any]] = {}
        self._load_corpus()

        self._handlers: Dict[str, Callable[[Dict[str, Any]], str]] = {
            "list_documents": self._handle_list_documents,
            "search_archive": self._handle_search_archive,
            "read_document": self._handle_read_document,
            "calculator": self._handle_calculator,
        }
        if self.memory_manager is not None:
            self._handlers.update(
                {
                    "core_memory_update": self._handle_core_update,
                    "archival_memory_search": self._handle_archival_search,
                }
            )

    def _load_corpus(self) -> None:
        for path in sorted(self.corpus_dir.glob("*.md")):
            doc_id = path.stem
            text = path.read_text(encoding="utf-8")
            title = _extract_title(text, doc_id)
            self.documents[doc_id] = {
                "doc_id": doc_id,
                "title": title,
                "text": text,
                "sections": _split_sections(text),
                "tokens": _tokenise(f"{doc_id} {title} {text}"),
            }

    @property
    def tool_names(self) -> List[str]:
        return list(self._handlers.keys())

    def tool_schema_prompt(self) -> str:
        base = (
            "Tools:\n"
            "1. list_documents() -> args: {}\n"
            '2. search_archive(query, top_k=5) -> args: {"query": "...", "top_k": 5}\n'
            '3. read_document(doc_id, section=None) -> args: {"doc_id": "...", "section": "<optional exact heading>"}\n'
            '4. calculator(expression) -> args: {"expression": "<arithmetic or <=/>= comparison>"}\n'
        )
        if self.memory_manager is None:
            return base
        return base + (
            '5. core_memory_update(updates) -> args: {"updates": {"k1": "v1", "k2": "v2"}} '
            "(batch-pin facts in 1 call; survives eviction)\n"
            '6. archival_memory_search(query, top_k=3) -> args: {"query": "...", "top_k": 3} '
            "(recall evicted doc details)\n"
        )

    def execute(self, tool_name: str, args: Optional[Dict[str, Any]] = None) -> str:
        if not isinstance(tool_name, str) or not tool_name.strip():
            return "ERROR: missing tool name."
        name = tool_name.strip()
        if name not in self._handlers:
            return f"ERROR: unknown tool '{name}'. Valid tools: {', '.join(self.tool_names)}."
        if args is None:
            args = {}
        if not isinstance(args, dict):
            return f"ERROR: args for '{name}' must be a JSON object."
        return self._handlers[name](args)

    def list_documents(self) -> str:
        lines = [f"Archive ({len(self.documents)} docs):"]
        for doc_id, meta in self.documents.items():
            sections = ", ".join(meta["sections"].keys())
            lines.append(f"- {doc_id}: {meta['title']} [sections: {sections}]")
        return "\n".join(lines)

    def search_archive(self, query: str, top_k: int = 5) -> str:
        if not isinstance(query, str) or not query.strip():
            return "ERROR: 'query' must be a non-empty string."
        if not isinstance(top_k, int) or top_k < 1 or top_k > 15:
            top_k = 5
        q_terms = _tokenise(query)
        if not q_terms:
            return "ERROR: query contained no searchable terms."

        n = len(self.documents)
        df = {t: sum(1 for m in self.documents.values() if t in m["tokens"]) for t in set(q_terms)}
        scored: List[tuple[float, str, str]] = []
        for doc_id, meta in self.documents.items():
            toks = meta["tokens"]
            title_toks = set(_tokenise(f"{doc_id} {meta['title']}"))
            score = 0.0
            for term in q_terms:
                tf = toks.count(term)
                if tf > 0:
                    idf = math.log((n + 1) / (df[term] + 1)) + 1.0
                    score += (1.0 + math.log(tf)) * idf * (2.0 if term in title_toks else 1.0)
            if score > 0:
                scored.append((score, doc_id, self._best_snippet(meta["text"], q_terms)))

        if not scored:
            return f"No documents matched '{query}'."
        scored.sort(key=lambda x: (-x[0], x[1]))
        lines = [f"Top matches for '{query}':"]
        for r, (sc, did, snip) in enumerate(scored[:top_k], start=1):
            lines.append(f"{r}. {did} ({self.documents[did]['title']}) [score={sc:.2f}]\n   {snip}")
        return "\n".join(lines)

    @staticmethod
    def _best_snippet(text: str, q_terms: List[str], max_chars: int = 220) -> str:
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        best_line, best_hits = (lines[0] if lines else ""), -1
        tset = set(q_terms)
        for i, ln in enumerate(lines):
            hits = sum(1 for tok in _tokenise(ln) if tok in tset)
            if hits > best_hits:
                best_hits = hits
                best_line = " | ".join(lines[i : i + 2])
        return best_line[: max_chars - 3] + "..." if len(best_line) > max_chars else best_line

    def read_document(self, doc_id: str, section: Optional[str] = None) -> str:
        if not isinstance(doc_id, str) or not doc_id.strip():
            return "ERROR: 'doc_id' must be a non-empty string."
        clean_id = doc_id.strip().removesuffix(".md")
        if clean_id not in self.documents:
            return f"ERROR: document '{clean_id}' not found. Available: {', '.join(sorted(self.documents))}."
        meta = self.documents[clean_id]
        if section is None or (isinstance(section, str) and not section.strip()):
            return meta["text"]
        if not isinstance(section, str):
            return "ERROR: 'section' must be a string or null."
        target = section.strip().lower()
        for heading, body in meta["sections"].items():
            if heading.lower() == target or target in heading.lower():
                return f"[{clean_id} :: {heading}]\n{body}"
        return f"ERROR: section '{section}' not found in '{clean_id}'. Valid sections: {', '.join(meta['sections'])}."

    def _handle_list_documents(self, args: Dict[str, Any]) -> str:
        return self.list_documents()

    def _handle_search_archive(self, args: Dict[str, Any]) -> str:
        if "query" not in args:
            return "ERROR: search_archive requires 'query'."
        return self.search_archive(args["query"], top_k=args.get("top_k", 5))

    def _handle_read_document(self, args: Dict[str, Any]) -> str:
        if not args.get("doc_id"):
            return "ERROR: read_document requires 'doc_id'."
        return self.read_document(args["doc_id"], section=args.get("section"))

    def _handle_calculator(self, args: Dict[str, Any]) -> str:
        if args.get("expression") is None:
            return "ERROR: calculator requires 'expression'."
        return safe_calculate(str(args["expression"]))

    def _handle_core_update(self, args: Dict[str, Any]) -> str:
        assert self.memory_manager is not None
        updates = args.get("updates")
        if updates is None and "key" in args and "value" in args:
            updates = {args["key"]: args["value"]}
        return self.memory_manager.core_update(updates)

    def _handle_archival_search(self, args: Dict[str, Any]) -> str:
        assert self.memory_manager is not None
        return self.memory_manager.archival_search(args.get("query", ""), top_k=args.get("top_k", 3))
