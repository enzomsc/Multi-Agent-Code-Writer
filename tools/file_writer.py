"""
LangChain-compatible tool that writes generated code to disk.

The Executor agent binds this tool so the LLM can call it directly
to persist its output — rather than just returning a string.
"""

import os
import re
from langchain_core.tools import tool


def _strip_fences(code: str) -> str:
    """Remove markdown code fences if the LLM accidentally included them."""
    pattern = r"^```[a-zA-Z]*\n?(.*?)\n?```$"
    match = re.match(pattern, code.strip(), re.DOTALL)
    return match.group(1).strip() if match else code.strip()


@tool
def write_code_to_file(filepath: str, code: str, description: str = "") -> str:
    """
    Write generated code to a file on disk.

    Use this tool to persist the code you have written.
    Always call this tool after generating code — do not just return the code
    as text; write it to the specified file path.

    Args:
        filepath:    Relative or absolute path where the file should be saved.
                     Example: "output/sieve.py" or "/tmp/solution.py"
        code:        The complete source code to write. Do NOT include markdown
                     fences (```python ... ```) — raw code only.
        description: One-line description of what the file contains (optional,
                     used for the confirmation message).

    Returns:
        A confirmation string with the absolute path written, or an error
        message if the write failed.
    """
    try:
        clean_code = _strip_fences(code)

        abs_path = os.path.abspath(filepath)

        os.makedirs(os.path.dirname(abs_path) or ".", exist_ok=True)

        with open(abs_path, "w", encoding="utf-8") as fh:
            fh.write(clean_code)

        lines = len(clean_code.splitlines())
        label = f" ({description})" if description else ""
        return (
            f"File written successfully{label}\n"
            f"   Path  : {abs_path}\n"
            f"   Lines : {lines}"
        )

    except Exception as exc:
        return f"Failed to write file: {exc}"
