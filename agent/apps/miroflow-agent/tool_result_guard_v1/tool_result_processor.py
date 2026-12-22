"""Bound MCP result text before it becomes a main-model context message.

Raw tool results remain untouched in the existing MCP trace. The formatter may
already have truncated them; this processor operates on the *formatted* result.
"""
import ast
import hashlib
import json
import os
import re
import time
from html.parser import HTMLParser
from pathlib import Path


class _ReadableHTML(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.skip = 0
        self.parts = []
        self.links = []
        self._current_href = None

    def handle_starttag(self, tag, attrs):
        tag = tag.lower()
        if tag in ('script', 'style', 'noscript', 'svg', 'template'):
            self.skip += 1
        if self.skip:
            return
        if tag in ('p', 'div', 'li', 'br', 'tr', 'h1', 'h2', 'h3', 'h4', 'title'):
            self.parts.append('\n')
        if tag == 'a':
            href = dict(attrs).get('href')
            if href and (href.startswith(('http://', 'https://', '/'))):
                self._current_href = href
                self.links.append(href)

    def handle_endtag(self, tag):
        tag = tag.lower()
        if tag in ('script', 'style', 'noscript', 'svg', 'template'):
            self.skip = max(0, self.skip - 1)
            return
        if not self.skip and tag in ('p', 'div', 'li', 'tr', 'h1', 'h2', 'h3', 'h4', 'title'):
            self.parts.append('\n')
        if tag == 'a':
            self._current_href = None

    def handle_data(self, data):
        if not self.skip:
            self.parts.append(data)


def _extract_html_payload(text):
    """Extract stdout when text is CommandResult(...) repr; retain fallback text."""
    if '<html' not in text.lower() and '<!doctype html' not in text.lower():
        return None
    # E2B's printed result is frequently a Python repr with named fields.
    if text.lstrip().startswith('CommandResult('):
        try:
            # No eval: only parse literal keyword values.
            tree = ast.parse(text, mode='eval')
            node = tree.body
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'CommandResult':
                fields = {kw.arg: ast.literal_eval(kw.value) for kw in node.keywords if kw.arg}
                stdout = fields.get('stdout')
                if isinstance(stdout, str) and ('<html' in stdout.lower() or '<!doctype html' in stdout.lower()):
                    stderr = fields.get('stderr', '')
                    return stdout, str(stderr) if stderr else ''
        except (ValueError, SyntaxError, TypeError, RecursionError):
            pass
    # Still useful for a nonstandard repr or raw HTML, but we don't remove
    # the outer wrapper unless parsing succeeded.
    match = re.search(r'(?is)<!doctype\s+html\b|<html\b', text)
    return (text[match.start():], '') if match else None


def _html_to_text(html):
    parser = _ReadableHTML()
    parser.feed(html)
    parser.close()
    body = re.sub(r'[ \t]+', ' ', ''.join(parser.parts))
    body = re.sub(r'\n\s*\n+', '\n', body).strip()
    seen = set()
    links = []
    for link in parser.links:
        if link not in seen:
            seen.add(link)
            links.append(link)
    # Both links and content count towards the token budget.
    link_text = '\n'.join(links[:35])
    return ('Extracted page text (unverified):\n' + body +
            ('\n\nLinks present in page:\n' + link_text if link_text else ''))


def _encode(text):
    try:
        import tiktoken
        return tiktoken.get_encoding('o200k_base').encode(text)
    except ImportError:
        return None


def _limit_text(text, budget):
    tokens = _encode(text)
    if tokens is not None:
        if len(tokens) <= budget:
            return text, len(tokens), False
        import tiktoken
        enc = tiktoken.get_encoding('o200k_base')
        suffix = '\n[Tool result abbreviated. Full raw response preserved in MCP trace.]'
        reserve = len(enc.encode(suffix))
        if budget <= reserve + 10:
            raise ValueError('Token budget too small for meaningful tool result')
        clipped = enc.decode(tokens[:budget-reserve]) + suffix
        return clipped, len(enc.encode(clipped)), True
    # Conservative fallback when tiktoken isn't installed. Includes marker.
    max_chars = budget * 3
    suffix = '\n[Tool result abbreviated. Full raw response preserved in MCP trace.]'
    if len(text) <= max_chars:
        return text, (len(text)+2)//3, False
    clipped = text[:max_chars-len(suffix)] + suffix
    return clipped, (len(clipped)+2)//3, True


def _write_event(record):
    root = Path(os.environ.get('MIRO_CONTEXT_TRACE_DIR', '../../logs/context_traces'))
    target = root / 'tool_result_processing'
    target.mkdir(parents=True, exist_ok=True)
    path = target / f'tool_result_processing_{os.getpid()}.jsonl'
    data = (json.dumps(record, ensure_ascii=False, default=str) + '\n').encode('utf-8')
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        os.write(fd, data)
    finally:
        os.close(fd)


def bound_tool_result(formatted, *, task_id, turn, tool_name, call_id=None):
    """Return unchanged-compatible {'type':'text','text':str} with bounded text."""
    if os.environ.get('MIRO_TOOL_RESULT_GUARD_ENABLED', '1') != '1':
        return formatted
    if formatted.get('type') != 'text':
        return formatted
    original = formatted.get('text', '')
    if not isinstance(original, str):
        original = str(original)
    budget = int(os.environ.get('MIRO_TOOL_RESULT_MAX_TOKENS', '1500'))
    if budget < 128:
        raise ValueError('MIRO_TOOL_RESULT_MAX_TOKENS must be >= 128')
    start = time.perf_counter()
    orig_tokens = _encode(original)
    estimated_before = len(orig_tokens) if orig_tokens is not None else (len(original)+2)//3
    mode = 'passthrough'
    reduced = original
    if estimated_before > budget:
        extracted = _extract_html_payload(original)
        if extracted:
            html, stderr = extracted
            candidate = _html_to_text(html)
            reduced = (f'Stderr: {stderr}\n' if stderr else '') + candidate
            mode = 'html_text_extraction'
        else:
            mode = 'bounded_text'
    reduced, estimated_after, clipped = _limit_text(reduced, budget)
    if clipped:
        mode += '_truncated'
    record = {
        'event': 'tool_result_processed', 'timestamp': time.time(),
        'task_id': task_id, 'turn': turn, 'tool_name': tool_name,
        'call_id': call_id, 'mode': mode, 'budget_tokens': budget,
        'before_tokens_estimated': estimated_before,
        'after_tokens_estimated': estimated_after,
        'before_chars': len(original), 'after_chars': len(reduced),
        'original_sha256': hashlib.sha256(original.encode()).hexdigest(),
        'was_truncated': clipped,
        'processing_latency_ms': round((time.perf_counter()-start)*1000, 3),
        'full_raw_result_in_existing_mcp_trace': True,
    }
    try:
        _write_event(record)
    except Exception:
        import logging
        logging.getLogger(__name__).exception('Could not record tool-result processing event')
    return {**formatted, 'text': reduced}
