# PostToolUse hook: black and isort on the Python file that was just edited.
[ -x .venv/bin/python ] || exit 0

file=$(.venv/bin/python -c '
import json, sys
print(json.load(sys.stdin).get("tool_input", {}).get("file_path", ""))
' 2>/dev/null)

case "$file" in
    *.py) ;;
    *) exit 0 ;;
esac
[ -f "$file" ] || exit 0

.venv/bin/isort -q "$file" >/dev/null 2>&1
.venv/bin/black -q "$file" >/dev/null 2>&1
true
