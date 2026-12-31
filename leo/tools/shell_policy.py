"""Smart shell policy: hardline floor, deny globs, and smart risk.

The reference policy defaults to ``approvals.mode: smart``: low-risk commands run, genuinely
dangerous commands are denied or escalated, and a hardline blocklist is always
enforced. LEO previously exposed only a shell-free allowlisted terminal. This
module adds the policy layer for the new ``shell`` tool.

The smart classifier here is rule-based rather than an auxiliary-LLM
assessor. Read-only commands and bounded everyday dev tools run; a reversible
write or a command LEO does not recognise inside the workspace is MEDIUM (run
and audited rather than prompting); destructive, credential, privilege,
outbound and self-modifying commands stay HIGH. The hardline floor always
denies. It is not a sandbox: shell commands run with the LEO process's
privileges, exactly as a local terminal does.
"""

from __future__ import annotations

import ast
import fnmatch
import os
import re
import shlex
import subprocess
from pathlib import Path, PurePath
from urllib.parse import unquote, urlparse

from ..config import Settings
from ..contracts import RiskLevel, RiskReason

SHELL_TOOL = "shell"
# Starting a background process runs the same command line as the shell tool,
# so it is subject to the same hardline floor, deny globs and risk tiers.
PROCESS_TOOL = "process_start"
# Elevation runs the same command line under sudo: the hardline floor and deny
# globs must be checked before its approval card, exactly like shell.
ELEVATION_TOOL = "run_as_admin"
_COMMAND_TOOLS = frozenset({SHELL_TOOL, PROCESS_TOOL, ELEVATION_TOOL})

# Always-on floor, mirroring the reference hardline patterns. These deny regardless of
# --yolo / mode: off and are not routed through the approval UI.
_HARDLINE: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"(?i)\brm\s+(?:-[a-z]*[rf][a-z]*\s+|--\s+)*(?:/|/\*)(?:\s|$)"),
        "filesystem root wipe (rm -rf /)",
    ),
    (
        re.compile(r"(?i)\brm\b[^\n;&|]*\s(?:/|/\*)\s*(?:$|[;&|])"),
        "filesystem root wipe (rm /)",
    ),
    (re.compile(r"--no-preserve-root", re.I), "rm --no-preserve-root"),
    (re.compile(r":\s*\(\s*\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;\s*:", re.I), "fork bomb"),
    (re.compile(r"(?i)\bmkfs(?:\.[a-z0-9]+)?\b[^\n]*(?:/dev/|/root)"), "format a block device"),
    (re.compile(r"(?i)\bdd\b[^\n]*\bof=/dev/(?:sd|hd|nvme|disk|mmcblk)"), "write a physical disk"),
    (re.compile(r"(?i)\bformat\s+[a-z]:"), "format a Windows volume"),
    (re.compile(r"(?i)\bClear-Disk\b"), "clear a Windows disk"),
    (re.compile(r"(?i)\bRemove-Item\b[^\n]*-Recurse[^\n]*[a-z]:\\"), "recursive Windows drive delete"),
    (re.compile(r"(?i)\brd\s+/s\s+/q\s+[a-z]:\\"), "recursive Windows drive delete"),
    (re.compile(r"(?i)\b(?:Restart|Stop)-Computer\b"), "power-state change"),
    (
        re.compile(r"(?i)\b(?:curl|wget)\b[^\n|]*\|\s*(?:sudo\s+)?(?:ba|z|k)?sh\b"),
        "pipe a remote download into a shell",
    ),
)

# Safe read-only / verification commands. Anything not here (or explicitly safe
# below) is escalated in smart mode.
_SAFE_COMMANDS = frozenset(
    {
        "basename", "cat", "cd", "cut", "date", "df", "diff", "dirname", "du",
        "echo", "false", "file", "head", "ls", "mypy", "pwd",
        "readlink", "realpath", "sort", "stat", "tail", "test", "tr", "tree",
        "true", "uniq", "wc", "which", "whoami",
    }
)

_SAFE_GIT = frozenset(
    {
        "status", "diff", "log", "show", "branch", "ls-files", "rev-parse",
        "blame", "help", "grep", "ls-tree", "cat-file", "reflog", "worktree",
        "remote", "tag", "config", "stash", "describe", "shortlog",
    }
)
_GIT_MUTATING = frozenset(
    {
        "add", "commit", "push", "pull", "fetch", "reset", "clean", "checkout",
        "switch", "merge", "rebase", "cherry-pick", "revert", "init", "clone",
        "mv", "rm", "apply", "am", "bisect", "gc", "prune", "update-ref",
    }
)
_GIT_BRANCH_MUTATING = frozenset(
    {"-d", "-D", "-m", "-M", "-c", "-C", "--delete", "--move", "--copy", "--set-upstream-to", "--unset-upstream"}
)
_GIT_UNSAFE_OPTIONS = frozenset(
    {"--config", "--config-env", "--exec-path", "--git-dir", "--work-tree", "--namespace", "--super-prefix"}
)
# Global git options that consume the *next* argument. They must be skipped as a
# pair, otherwise `git -C /repo push` looks like the subcommand "/repo".
_GIT_VALUE_OPTIONS = frozenset({"-C", "-c", *_GIT_UNSAFE_OPTIONS})
# `-C <dir>` only changes which repository is inspected; it is honoured for the
# read-only subcommands. `-c` injects config and the rest relocate git itself,
# so those stay unsafe.
_GIT_SCOPE_OPTIONS = frozenset({"-C"})
# Only these consume a value without the value itself being a risk. `-c` and
# every repository-relocating option are excluded on purpose: skipping them as a
# harmless pair is what let `git -C /repo -c core.fsmonitor=<cmd> status` reach a
# read-only verdict after the up-front check only looked at `args[0]`.
_GIT_SAFE_SKIP_OPTIONS = frozenset({"-C"})

_SAFE_PY_MODULES = frozenset({"pytest", "unittest", "mypy", "ruff", "compileall"})
_SAFE_NPM_SCRIPTS = frozenset({"test", "lint", "typecheck", "type-check"})
_SAFE_MAKE_TARGETS = frozenset({"test", "tests", "check", "lint", "typecheck"})
_SAFE_CARGO = frozenset({"test", "check", "clippy", "fmt", "metadata", "--version", "-V"})

_SAFE_REINTERPRETED = {
    "git", "find", "sed", "grep", "rg", "python", "python3", "node", "npm",
    "yarn", "pnpm", "bun", "make", "cargo", "go", "tsc", "eslint", "black",
    "prettier", "ruff",
}

_REDIRECT = re.compile(r"(?<![0-9])>{1,2}|<")
_DEVNULL_REDIRECT = re.compile(r"\s*(?:[0-9]?>>?|<)\s*/dev/null")
_ENV_ASSIGN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=.*$")
# Shell grammar words are structure, not programs. The segment splitter cuts on
# `;`/`|`/`&&`, so a loop leaves segments like `for f in a b`, `do echo $f` and
# `done`. Classifying those as unknown programs read their `$f` as a computed
# path, so an ordinary `for f in ...; do ...; done` asked every single time.
_LOOP_KEYWORDS = frozenset({"for", "while", "until", "select", "case", "if", "do", "done", "then", "else", "elif", "fi", "esac", "in", "time", "{", "}", "(", ")", "!"})
# Keywords that are pure structure and whose operands are names/values, not
# commands. `for f in a b` names a list; `case $x in` names a value.
_STRUCTURE_ONLY_KEYWORDS = frozenset({"for", "select", "case", "in", "done", "esac", "fi", "}", ")", "(", "!"})
# Keywords that carry the real command after them, so the rest is tiered.
_KEYWORDS_WITH_BODY = frozenset({"if", "while", "until", "do", "then", "else", "elif", "time", "{"})
# `[` / `test` compare operands; `$a` there is a variable, not a path to check.
_TEST_COMMANDS = frozenset({"[", "test", "[["})
# A `timeout` duration: a number with an optional s/m/h/d suffix, or "inf".
_TIMEOUT_DURATION = re.compile(r"^\d+(\.\d+)?[smhd]?$")
# Builtins whose operands are variable names/assignments, not file paths.
# Reading `export PATH="$PWD/bin:$PATH"` as an unknown program made its
# assignment a "computed path" and asked on every PATH prepend.
_VAR_MUTATE_BUILTINS = frozenset(
    {"export", "local", "declare", "typeset", "readonly", "unset"}
)
_VAR_ASSIGN_ARG = re.compile(
    r"^([A-Za-z_][A-Za-z0-9_]*)(?:\[[^\]]*\])?(?:\+?=.*)?$"
)
# Variables that change how later commands execute: dynamic-loader and
# interpreter option injection, shell startup files, and exec hooks. Setting
# one is not a plain assignment, however it is spelled (`export X=...`,
# `X=... cmd`, `env X=... cmd`).
_DANGEROUS_ENV_VARS = frozenset(
    {
        "BASH_ENV", "ENV", "ZDOTDIR", "IFS", "SHELLOPTS", "BASHOPTS",
        "NODE_OPTIONS", "PYTHONSTARTUP", "RUBYOPT", "PERL5OPT",
        "GIT_SSH", "GIT_SSH_COMMAND", "GIT_EXTERNAL_DIFF", "GIT_PAGER",
        "LESSOPEN", "LESSCLOSE", "PAGER",
    }
)


def _is_dangerous_env_var(name: str) -> bool:
    upper = name.upper()
    return (
        upper in _DANGEROUS_ENV_VARS
        or upper.startswith(("LD_", "DYLD_"))
    )


def _mask_quoted(text: str, *, mask_double: bool = True) -> str:
    """Blank quoted spans in place so operators inside strings are not syntax.

    A quoted ``|``, ``;`` or ``>`` is data (SQL concatenation, a regex
    alternation, a commit message), not a pipe or redirect. Escaped characters
    are data too. Positions are preserved, so matches here can be cut out of
    the original string. With ``mask_double=False`` only single-quoted spans
    and escapes are blanked, because ``$(...)`` and backticks still run inside
    double quotes.
    """
    chars = list(text)
    quote = ""
    index = 0
    length = len(text)
    while index < length:
        char = text[index]
        if quote == "'":
            chars[index] = " "
            if char == "'":
                quote = ""
            index += 1
            continue
        if quote == '"':
            if char == "\\" and index + 1 < length:
                chars[index] = chars[index + 1] = " "
                index += 2
                continue
            chars[index] = " "
            if char == '"':
                quote = ""
            index += 1
            continue
        if char == "\\" and index + 1 < length:
            chars[index] = chars[index + 1] = " "
            index += 2
            continue
        if char == "'" or (char == '"' and mask_double):
            quote = char
            chars[index] = " "
        index += 1
    return "".join(chars)


def _split_segments(text: str) -> list[str]:
    """Split on unquoted ``&&``, ``||``, ``;`` and ``|`` only.

    Splitters inside a heredoc body are code, not shell: a ``;`` in a python
    one-liner (``import sys; sys.path.insert(0, '.')``) must not cut the
    command in half — the body is protected as a span, so the heredoc
    arrives whole and can still be judged on what it does.
    """
    masked = _mask_quoted(text)
    spans = _heredoc_spans(text)
    segments: list[str] = []
    start = 0
    index = 0
    length = len(text)
    while index < length:
        if not any(span_start <= index < span_end for span_start, span_end in spans):
            if masked[index : index + 2] in {"&&", "||"}:
                segments.append(text[start:index].strip())
                index += 2
                start = index
                continue
            if masked[index] in {"|", ";"}:
                segments.append(text[start:index].strip())
                index += 1
                start = index
                continue
        index += 1
    segments.append(text[start:].strip())
    return [segment for segment in segments if segment]


def _strip_devnull(text: str) -> str:
    """Drop unquoted ``>/dev/null`` noise (quoted text is not a redirect)."""
    masked = _mask_quoted(text)
    pieces: list[str] = []
    last = 0
    for match in _DEVNULL_REDIRECT.finditer(masked):
        pieces.append(text[last : match.start()])
        last = match.end()
    pieces.append(text[last:])
    return "".join(pieces)


def _has_substitution(text: str) -> bool:
    masked = _mask_quoted(text, mask_double=False)
    return "$(" in masked or "`" in masked


def _substitution_contents(text: str) -> list[str]:
    """Inner command strings of every $(...) and `...` in the text.

    Single-quoted spans are literal (no substitution runs there); double-quoted
    spans still run substitution, so they are kept. Positions are taken from
    the masked text and cut out of the original, so quoting is preserved.
    Nested parens are matched; an unbalanced opener takes the rest.
    """
    masked = _mask_quoted(text, mask_double=False)
    out: list[str] = []
    i = 0
    n = len(masked)
    while i < n:
        if masked.startswith("$(", i):
            depth = 0
            j = i + 2
            while j < n:
                ch = masked[j]
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    if depth == 0:
                        break
                    depth -= 1
                j += 1
            if j < n:
                out.append(text[i + 2 : j])
                i = j + 1
                continue
            out.append(text[i + 2 :])
            break
        if masked[i] == "`":
            j = masked.find("`", i + 1)
            if j == -1:
                out.append(text[i + 1 :])
                break
            out.append(text[i + 1 : j])
            i = j + 1
            continue
        i += 1
    return out


def _substitution_tier(
    text: str, settings: Settings, _depth: int = 0
) -> tuple[RiskLevel, str] | None:
    """Worst tier of the commands inside $(...) / `...`, or None if none.

    A substitution runs its inner command, so the substitution is only as
    safe as the inner command: read-only inner work is LOW, a credential
    read is MEDIUM, a write or destructive inner command is HIGH.
    """
    contents = _substitution_contents(text)
    if not contents:
        return None
    worst: tuple[RiskLevel, str] = (RiskLevel.LOW, "read-only command substitution")
    for inner in contents:
        tier, reason = _assess_command(inner, settings, _depth + 1)
        if tier is RiskLevel.HIGH:
            return RiskLevel.HIGH, f"command substitution runs a high-risk command ({reason})"
        if tier is RiskLevel.MEDIUM:
            worst = (
                RiskLevel.MEDIUM,
                f"command substitution runs a medium-risk command ({reason})",
            )
    return worst


def _has_redirect(text: str) -> bool:
    return bool(_REDIRECT.search(_mask_quoted(text)))


def _redirect_targets(text: str) -> list[str]:
    """File targets of unquoted redirects, with fd duplication skipped."""
    masked = _mask_quoted(text)
    targets: list[str] = []
    index = 0
    length = len(text)
    while index < length:
        if masked[index] not in "<>":
            index += 1
            continue
        cursor = index + 1
        while cursor < length and masked[cursor] in "<>":
            cursor += 1
        if cursor < length and masked[cursor] == "&":
            index = cursor + 1
            continue
        while cursor < length and text[cursor].isspace():
            cursor += 1
        if cursor >= length:
            break
        if text[cursor] in {"'", '"'}:
            quote = text[cursor]
            end = cursor + 1
            while end < length:
                if quote == '"' and text[end] == "\\":
                    end += 2
                    continue
                if text[end] == quote:
                    break
                end += 1
            targets.append(text[cursor + 1 : end])
            index = end + 1
        else:
            end = cursor
            while (
                end < length
                and not text[end].isspace()
                and masked[end] not in ";&|<>"
            ):
                end += 1
            targets.append(text[cursor:end])
            index = end
    return targets


def _hardline(command: str) -> str | None:
    for pattern, reason in _HARDLINE:
        if pattern.search(command):
            return reason
    return None


def preflight(tool_name: str, arguments: dict[str, object], settings: Settings) -> str | None:
    """Return a denial reason before permissions/approval, or None."""
    if tool_name not in _COMMAND_TOOLS:
        return None
    shell = settings.security
    if not shell.shell_enabled:
        return "shell disabled by security.shell_enabled"
    command = str(arguments.get("command") or "")
    if "\x00" in command:
        return "command contains a NUL byte"
    reason = _hardline(command)
    if reason:
        return f"hardline blocklist: {reason}"
    for pattern in shell.deny_commands:
        if fnmatch.fnmatch(command.strip(), pattern):
            return f"command denied by security.deny_commands: {pattern}"
    # Restarting any leo-* service from inside a chat turn kills the turn
    # before its answer can be sent, so the operator gets silence. The
    # WhatsApp listener is bound to leo-agent (BindsTo), so restarting
    # leo-agent restarts WhatsApp too — blocking only leo-whatsapp left the
    # loop open. And the serve marker is only set on the whatsapp serve
    # process, so whatsapp_web turns were never guarded at all. This applies
    # to every shell turn, on every channel: use /restart (which delays the
    # restart until after the reply) or a real shell.
    for segment in _split_segments(command):
        if (
            re.search(r"\b(?:systemctl|service)\b", segment)
            and re.search(r"\b(?:restart|stop|try-restart|reload-or-restart|kill)\b", segment)
            and re.search(r"\bleo-[a-z0-9-]+(?:\.service)?\b", segment)
        ):
            return (
                "refusing to restart a leo service from inside a chat turn; "
                "use /restart or restart it from a real shell"
            )
    return None


def risk(tool_name: str, arguments: dict[str, object], settings: Settings) -> RiskLevel:
    """Per-command risk used by the executor's approval gate (thin wrapper)."""
    if tool_name not in _COMMAND_TOOLS:
        return RiskLevel.LOW
    return assess_command(str(arguments.get("command") or ""), settings)[0]


def _smart_safe(command: str) -> bool:
    text = _strip_devnull(command)
    if not text.strip():
        return True
    # Command substitution and redirections can execute or overwrite outside
    # the visible command; escalate them rather than guessing. Quoted operators
    # are data, not syntax.
    if _has_substitution(text) or _has_redirect(text):
        return False
    segments = _split_segments(text)
    if not segments:
        return True
    return all(_segment_safe(segment) for segment in segments)


def _segment_safe(segment: str) -> bool:
    try:
        tokens = shlex.split(segment)
    except ValueError:
        return False
    if not tokens:
        return True
    while tokens and _ENV_ASSIGN.match(tokens[0]):
        tokens.pop(0)
    if not tokens:
        return True
    if _is_system_command(tokens[0], "env"):
        tokens.pop(0)
        if any(token.startswith("-") for token in tokens):
            return False
        if _dangerous_assignment(tokens) is not None:
            return False
        while tokens and _ENV_ASSIGN.match(tokens[0]):
            tokens.pop(0)
        if not tokens:
            return False
    if tokens[0] in {"command", "builtin"}:
        tokens.pop(0)
        if tokens and tokens[0] in {"-v", "-V"}:
            return True
        if tokens and tokens[0].startswith("-"):
            return False
    elif tokens[0] in {"sudo", "doas", "su", "eval", "exec"}:
        return False
    name = PurePath(tokens[0]).name
    args = tokens[1:]
    if name in _SAFE_COMMANDS:
        return True
    if name in _SAFE_REINTERPRETED:
        return _reinterpreted_safe(name, args)
    return False


def _reinterpreted_safe(name: str, args: list[str]) -> bool:
    if name == "git":
        return _git_safe(args)
    if name == "find":
        return not any(arg.startswith(("-delete", "-exec", "-execdir", "-ok", "-fprint", "-fls")) for arg in args)
    if name == "sed":
        return not any(arg in {"-i", "--in-place"} or arg.startswith("--in-place=") for arg in args)
    if name in {"grep", "rg"}:
        return not any(arg.startswith(("--exec", "--passthru-exec")) for arg in args)
    if name in {"python", "python3"}:
        if any(arg in {"--version", "-V"} for arg in args):
            return True
        return len(args) >= 2 and args[0] == "-m" and args[1] in _SAFE_PY_MODULES
    if name == "node":
        return any(arg in {"--version", "-v"} for arg in args)
    if name in {"npm", "yarn", "pnpm", "bun"}:
        if any(arg in {"--version", "-v"} for arg in args):
            return True
        if not args:
            return False
        if args[0] in {"test", "ls", "list"}:
            return True
        return len(args) >= 2 and args[0] == "run" and args[1] in _SAFE_NPM_SCRIPTS
    if name == "make":
        return bool(args) and all(arg in _SAFE_MAKE_TARGETS for arg in args if not arg.startswith("-"))
    if name == "cargo":
        return bool(args) and args[0] in _SAFE_CARGO and (
            args[0] != "fmt" or "--check" in args
        )
    if name == "go":
        return bool(args) and args[0] in {"test", "vet", "build", "version", "env"}
    if name == "tsc":
        return "--noEmit" in args
    if name == "eslint":
        return not any(arg in {"--fix", "--fix-dry-run"} for arg in args)
    if name in {"black", "prettier"}:
        return "--check" in args or "--diff" in args
    if name == "ruff":
        if any(arg in {"--version", "-V"} for arg in args):
            return True
        if any(arg in {"--fix", "--unsafe-fixes"} for arg in args):
            return False
        return bool(args) and args[0] in {"check", "format"} and (
            args[0] != "format" or "--check" in args or "--diff" in args
        )
    return False


def _git_safe(args: list[str]) -> bool:
    if not args:
        return False
    if args[0] in {"--version", "version", "help"}:
        return True
    if _git_unsafe_option(args) is not None:
        return False
    index = 0
    while index < len(args):
        arg = args[index]
        if not arg.startswith("-"):
            break
        parsed = _git_global_option(arg)
        if parsed is None:
            index += 1
            continue
        option, attached = parsed
        if option not in _GIT_SAFE_SKIP_OPTIONS:
            # `-c` and the repository-relocating options consume a value, but
            # the value is itself the danger (config injection, a foreign
            # git dir). Never skip them as a harmless pair.
            return False
        index += 1 if attached else 2  # `-C/repo` vs the pair `-C /repo`
    if index >= len(args):
        return False
    sub = args[index]
    rest = args[index + 1 :]
    if sub in _GIT_MUTATING:
        return False
    if sub not in _SAFE_GIT:
        return False
    if sub == "branch":
        return not any(arg in _GIT_BRANCH_MUTATING for arg in rest)
    if sub == "tag":
        return all(arg in {"-l", "--list", "--contains", "--merged", "--no-merged", "-n", "--sort"} or arg.startswith(("--contains=", "--sort=")) for arg in rest)
    if sub == "remote":
        return not rest or all(arg in {"-v", "--verbose", "show", "get-url"} for arg in rest)
    if sub == "config":
        return bool(rest) and rest[0] in {"--get", "--get-all", "--list", "-l", "--show-origin"}
    if sub == "stash":
        return not rest or rest[0] == "list"
    if sub == "worktree":
        return not rest or rest[0] == "list"
    if sub == "reflog":
        return not rest or rest[0] in {"show", "exists"}
    return True


# ---------------------------------------------------------------------------
# Three-tier assessment (LOW runs · MEDIUM runs and is audited · HIGH asks)
#
# The boolean classifier above answered one question: "is this exactly a known
# read-only command?" Everything else escalated. In practice that asked a human
# about `journalctl -u leo-brain`, `sqlite3 db "SELECT …"` and `systemctl status`,
# so approvals said more about the allowlist's coverage than about risk.
# ---------------------------------------------------------------------------

# `env` and `xargs` are not here: they run the command after them, so that
# inner command is tiered instead of the wrapper being waved through.
_READ_ONLY_COMMANDS = frozenset(
    {
        "base64", "column", "comm", "free", "hostname",
        "id", "jq", "journalctl", "md5sum", "pgrep", "printenv", "ps", "read",
        "sha1sum",
        "sha256sum", "ss", "type", "uname", "uptime", "zgrep",
    }
)

_MUTATING_COMMANDS = frozenset(
    {
        "chgrp", "chmod", "cp", "install", "ln", "mkdir", "mkfifo", "mv",
        "pip", "pip3", "printf", "tee", "touch", "unzip", "zip", "tar",
    }
)

_DESTRUCTIVE_COMMANDS = frozenset(
    {
        "chown", "dd", "kill", "killall", "mkfs", "mount", "pkill", "reboot",
        "rm", "rmdir", "shred", "shutdown", "swapoff", "swapon", "truncate",
        "umount", "useradd", "userdel", "usermod",
    }
)

_READ_ONLY_SYSTEMCTL = frozenset(
    {
        "cat", "is-active", "is-enabled", "is-failed", "list-jobs", "list-sockets",
        "list-timers", "list-unit-files", "list-units", "show", "status",
    }
)
_MUTATING_SYSTEMCTL = frozenset(
    {"daemon-reload", "disable", "enable", "reload", "reset-failed", "restart", "start", "stop", "try-restart"}
)
_DESTRUCTIVE_SYSTEMCTL = frozenset({"halt", "kexec", "mask", "poweroff", "reboot", "rescue", "suspend", "unmask"})

_SQL_WRITE = re.compile(r"(?i)\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|ATTACH|DETACH|VACUUM|REINDEX)\b")
_HTTP_WRITE_FLAGS = ("-o", "-O", "-d", "-F", "-T", "-X", "--data", "--upload-file", "--output", "--form")
_AWK_EXEC = re.compile(r"(?i)\bsystem\s*\(|\bENVIRON\b|\|")


def _systemctl_tier(args: list[str]) -> tuple[RiskLevel, str]:
    words = [arg for arg in args if not arg.startswith("-")]
    sub = words[0] if words else ""
    if sub in _DESTRUCTIVE_SYSTEMCTL:
        return RiskLevel.HIGH, f"systemctl {sub} changes host power/unit policy"
    if sub in _MUTATING_SYSTEMCTL:
        return RiskLevel.HIGH, f"systemctl {sub} restarts a service"
    if sub in _READ_ONLY_SYSTEMCTL or not sub:
        return RiskLevel.LOW, "systemctl status read-out"
    return RiskLevel.HIGH, f"unclassified systemctl verb ({sub})"


def _sqlite_tier(args: list[str]) -> tuple[RiskLevel, str]:
    statement = " ".join(args[1:]) if len(args) > 1 else ""
    if _SQL_WRITE.search(statement):
        return RiskLevel.MEDIUM, "sqlite write statement"
    if statement.strip() or len(args) >= 2:
        return RiskLevel.LOW, "sqlite read-only query"
    return RiskLevel.HIGH, "interactive sqlite shell"


def _http_tier(name: str, args: list[str]) -> tuple[RiskLevel, str]:
    # An external host is no longer a reason to ask: the operator's rule is
    # that ordinary web requests run without an approval prompt. Destructive
    # shapes are still caught elsewhere (`curl ... | sh` is a hardline deny),
    # and a download/post stays MEDIUM because it writes to disk or remote state.
    hosts = _url_hosts(" ".join(args))
    remote_targets = [
        arg for arg in args
        if not arg.startswith("-") and "." in arg and "/" not in arg
    ]
    if not any(arg for arg in args if not arg.startswith("-")):
        return RiskLevel.HIGH, f"{name} has no explicit local target"
    if any(arg == flag or arg.startswith(flag + "=") for arg in args for flag in _HTTP_WRITE_FLAGS):
        return RiskLevel.MEDIUM, f"{name} downloads or posts"
    if hosts or remote_targets:
        host = hosts[0] if hosts else remote_targets[0]
        return RiskLevel.LOW, f"{name} fetches from {host}"
    return RiskLevel.LOW, f"{name} fetch"


def _awk_tier(args: list[str]) -> tuple[RiskLevel, str]:
    program = " ".join(args)
    if _AWK_EXEC.search(program):
        return RiskLevel.HIGH, "awk can execute or pipe into a shell"
    return RiskLevel.MEDIUM, "awk program is evaluated, not inspected"


_TIER_HANDLERS = {
    "systemctl": _systemctl_tier,
    "service": _systemctl_tier,
    "sqlite3": _sqlite_tier,
    "curl": lambda args: _http_tier("curl", args),
    "wget": lambda args: _http_tier("wget", args),
    "awk": _awk_tier,
    "gawk": _awk_tier,
    "journalctl": lambda _args: (RiskLevel.LOW, "journal read-out"),
}


_INTERPRETERS = frozenset({"python", "python3", "node", "perl", "ruby", "bash", "sh", "zsh", "php"})
_SHELL_SCRIPTS = (".sh", ".bash", ".zsh", ".ps1", ".bat", ".cmd")

# Ordinary development tools. A recognised tool gets a bounded rule (LOW for
# inspection, MEDIUM for a reversible local write) instead of the old blanket
# HIGH; anything that crosses a hard boundary below is still escalated first.
_DEV_TEST_TOOLS = frozenset(
    {"pytest", "py.test", "tox", "jest", "vitest", "mocha", "flake8", "pylint"}
)
_PACKAGE_MANAGERS = frozenset(
    {"pip", "pip3", "uv", "poetry", "pdm", "npm", "yarn", "pnpm", "bun", "npx"}
)
_PACKAGE_READ = frozenset(
    {"list", "ls", "show", "freeze", "check", "why", "info", "version", "--version", "-V"}
)
_PACKAGE_WRITE = frozenset(
    {"install", "add", "ci", "sync", "update", "upgrade", "venv", "init", "build", "run", "exec"}
)
_READ_ONLY_GH = frozenset(
    {"status", "pr", "issue", "run", "repo", "workflow", "release", "gist", "label"}
)
_GH_WRITE_PREFIXES = frozenset({"create", "edit", "close", "reopen", "merge", "delete", "upload", "review"})

# Hard boundaries for the shell. These are checked before any allowlist so a
# familiar tool cannot smuggle a destructive, credential, outbound or
# self-modifying action past the classifier.
_PRIVILEGE_TOOLS = frozenset(
    {"sudo", "doas", "su", "pkexec", "runuser", "sudoedit", "visudo", "setpriv", "passwd", "chsh"}
)
_DESTRUCTIVE_TOOLS = frozenset(_DESTRUCTIVE_COMMANDS) | {
    "shred", "unlink", "chown", "flatpak", "snap",
}
_NETWORK_TOOLS = frozenset(
    {"ssh", "scp", "sftp", "nc", "ncat", "netcat", "telnet", "ftp", "curl", "wget"}
)
_SECRET_FILE_NAMES = frozenset(
    {
        ".env", ".netrc", ".npmrc", ".pypirc", "id_rsa", "id_ed25519",
        "id_ecdsa", "id_dsa", "credentials", "credentials.json", "secrets.json",
        "private.key", "secret.key", "shadow", "authorized_keys",
    }
)
_SELF_MODIFY_NAMES = frozenset(
    {"leo.yaml", "config.yaml", "settings.json", "permissions.py", "sudoers", "hosts"}
)
_SENSITIVE_DIRS = frozenset(
    {".ssh", ".aws", ".gnupg", ".kube", ".docker", ".config", ".claude"}
)
_SENSITIVE_SUFFIXES = (".pem", ".key", ".p12", ".pfx", ".keystore", ".jks", ".kdbx")
_CREDENTIAL_FLAG = re.compile(
    r"(?i)^--?(?:token|password|passwd|secret|auth|credential|api[-_]?key|access[-_]?key|private[-_]?key)(?:=|$)"
)
_SECRET_ENV_VAR = re.compile(
    r"\$(?:\{([A-Za-z_][A-Za-z0-9_]*)\}|([A-Za-z_][A-Za-z0-9_]*))"
)
_URL_HOST = re.compile(r"(?i)\b(?:https?|ftp)://([^/\s'\"<>;|&]+)")
_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "[::1]", "0.0.0.0"})
_DESTROY_FLAGS = frozenset(
    {
        "--delete", "--destroy", "--purge", "--prune", "--force", "--hard",
        "-delete", "-exec", "-execdir", "-ok", "--exec", "--passthru-exec",
        "-rf", "-rF", "-fr", "-Rf",
    }
)
_REMOTE_WRITE = {
    "docker": frozenset({"push"}),
    "kubectl": frozenset({"apply", "delete", "patch", "scale", "rollout", "create"}),
    "terraform": frozenset({"apply", "destroy"}),
    "aws": frozenset({"s3", "ec2", "lambda"}),
}


def _git_global_option(arg: str) -> tuple[str, bool] | None:
    """Split a global git option token into ``(name, carries_own_value)``.

    Only the exact ``-C``/``-c`` token consumes the next argument; those two
    take a separated value. The attached spellings (``-C/tmp``, ``-C=/tmp``,
    ``-ccore.fsmonitor=<cmd>``) are handled too, but defensively: git 2.43
    rejects all of them with "unknown option" and exits 129 before touching a
    repository, so classifying them as unsafe is over-cautious by design rather
    than evidence of a live escape. Attached values are a real convention for
    the long options (``--git-dir=/x``, ``--exec-path=/y``), which is why the
    parser accepts them uniformly. Returns ``None`` for anything that is not a
    known global option taking a value.
    """
    if not arg.startswith("-"):
        return None
    if arg in _GIT_VALUE_OPTIONS:
        return arg, False
    if "=" in arg:
        option = arg.split("=", 1)[0]
        if option in _GIT_VALUE_OPTIONS:
            return option, True
    for option in ("-C", "-c"):
        if arg.startswith(option) and len(arg) > len(option):
            return option, True
    return None


def _git_unsafe_option(args: list[str]) -> str | None:
    """The first unsafe git global option before the subcommand, if any.

    This has to scan every position, not just ``args[0]``: git accepts global
    options in any order, so ``git -C /repo -c core.fsmonitor=<cmd> status`` and
    ``git -C /repo --git-dir=/x status`` both inject configuration or relocate
    the repository while the first token looks harmless. The value may also be
    attached (``-ccore.fsmonitor=<cmd>``), which is caught by the shared parser.

    The scan stops at the subcommand, so ``git grep -c pattern`` (where ``-c`` is
    a subcommand flag, not config injection) is not caught by it.
    """
    index = 0
    while index < len(args):
        arg = args[index]
        if not arg.startswith("-"):
            return None
        parsed = _git_global_option(arg)
        if parsed is None:
            index += 1
            continue
        option, attached = parsed
        if option in _GIT_UNSAFE_OPTIONS or option == "-c":
            return option
        # `-C <dir>` and its attached forms are the only ones that may be
        # stepped over.
        index += 1 if attached else 2
    return None


def _git_subcommand(args: list[str]) -> str:
    """The git subcommand, skipping global options *and* the values they take.

    A naive "first argument that is not an option" scan reads ``-C /etc`` as the
    subcommand of ``git -C /etc status``, which used to mislabel a read-only
    status as a write and hide a real ``push`` behind a directory argument.
    """
    index = 0
    while index < len(args):
        arg = args[index]
        if not arg.startswith("-"):
            return arg
        parsed = _git_global_option(arg)
        if parsed is None:
            index += 1
            continue
        option, attached = parsed
        if option in _GIT_UNSAFE_OPTIONS or option == "-c":
            # Reported by the caller as unsafe; never step over it here, or the
            # real subcommand could be read off a command git will not run.
            return ""
        index += 1 if attached else 2
    return ""


def _git_scope_option(args: list[str]) -> str | None:
    """The directory git was explicitly pointed at, if any (``-C <dir>``).

    All three spellings count: ``-C <dir>``, ``-C=<dir>`` and ``-C<dir>``. The
    attached form has no separator, so it must be split on the option itself and
    not on ``=``; missing it let ``git -C/etc status`` read as an in-workspace
    command.
    """
    for index, arg in enumerate(args):
        if arg == "-C":
            return args[index + 1] if index + 1 < len(args) else None
        if arg.startswith("-C="):
            return arg[len("-C=") :]
        if arg.startswith("-C"):
            return arg[len("-C") :]
    return None


def _write_tier(name: str, args: list[str]) -> tuple[RiskLevel, str]:
    if name in _INTERPRETERS:
        return RiskLevel.HIGH, f"{name} runs arbitrary code"
    if name == "git":
        sub = _git_subcommand(args)
        if sub == "push":
            if (
                "--force" in args
                or "-f" in args
                or any(arg.startswith("--force") for arg in args)
            ):
                return RiskLevel.HIGH, "git push --force can lose remote commits"
            return RiskLevel.MEDIUM, "git push publishes a change to a remote"
        if sub.startswith("credential"):
            return RiskLevel.HIGH, "git accesses stored credentials"
        if sub == "rm":
            return RiskLevel.HIGH, "git rm deletes tracked files"
        if sub in {"fetch", "pull"}:
            return RiskLevel.MEDIUM, "git synchronises with a remote"
        destructive = (
            "--force" in args
            or "-f" in args
            or sub == "clean"
            or (sub == "reset" and "--hard" in args)
            or (sub == "checkout" and "--" in args)
            or any(arg.startswith("--force") for arg in args)
        )
        if "branch" in args and any(arg in {"-d", "-D", "--delete"} for arg in args):
            return RiskLevel.HIGH, "git branch deletion can lose commits"
        if destructive:
            return RiskLevel.HIGH, "git history or remote rewrite"
        return RiskLevel.MEDIUM, "git write operation"
    if name in {"pip", "pip3", "uv", "poetry", "pdm"} and args[:1] in (["uninstall"], ["remove"]):
        return RiskLevel.HIGH, "removes an installed package"
    if name == "chmod" and any(
        arg in {"-R", "--recursive", "+s", "u+s", "g+s", "4755", "2755"} for arg in args
    ):
        return RiskLevel.HIGH, "recursive permission or setuid change"
    return RiskLevel.MEDIUM, f"{name} writes"


def _git_worktree_roots(settings: Settings) -> list[Path]:
    """Linked git worktrees of the workspace repo, resolved live.

    LEO does review and fix work in git worktrees that live next to the main
    checkout (e.g. /root/hermes-workspace/leo-wt-88). A worktree is the same
    repository, just another checkout, so a read-only command there is as
    reviewable as one in the main checkout. New worktrees appear per PR, so
    they are resolved from `git worktree list` instead of being listed in
    config. A failure to list them (not a repo, git missing) yields nothing.
    """
    try:
        proc = subprocess.run(
            ["git", "-C", str(settings.root), "worktree", "list", "--porcelain"],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError):
        return []
    if proc.returncode != 0:
        return []
    roots: list[Path] = []
    for line in proc.stdout.splitlines():
        if not line.startswith("worktree "):
            continue
        try:
            roots.append(Path(line[len("worktree "):].strip()).resolve())
        except (OSError, RuntimeError, ValueError):
            continue
    return roots


def _allowed_roots(settings: Settings) -> list[Path]:
    roots = [settings.root.resolve()]
    try:
        roots.extend(settings.resolve(p).resolve() for p in settings.security.allowed_roots)
        roots.append(settings.resolve(settings.paths.workspaces).resolve())
    except (OSError, RuntimeError, ValueError):
        pass
    roots.extend(_git_worktree_roots(settings))
    roots.append(Path("/tmp").resolve())
    return roots


def _path_arg(arg: str) -> str | None:
    """A path-valued argument, or None for flags and URLs."""
    text = str(arg or "").strip()
    if not text or text.startswith("-") or "://" in text:
        return None
    return text or None


def _outside_path_reason(args: list[str], settings: Settings) -> str | None:
    roots = _allowed_roots(settings)
    for raw in args:
        candidate = _path_arg(raw)
        if candidate is None:
            continue
        if "$" in candidate or "`" in candidate:
            return f"computed path outside a reviewable location ({candidate})"
        path = Path(candidate).expanduser()
        if not path.is_absolute():
            if ".." not in PurePath(candidate).parts:
                continue
            path = settings.root / path
        try:
            resolved = path.resolve()
        except (OSError, RuntimeError, ValueError):
            return f"unresolvable path ({candidate})"
        if resolved == Path("/dev/null") or any(
            resolved == root or root in resolved.parents for root in roots
        ):
            continue
        return f"path outside the workspace ({candidate})"
    return None


def _secret_env_reason(segment: str) -> str | None:
    masked = _mask_quoted(segment, mask_double=False)
    markers = frozenset(
        {"TOKEN", "SECRET", "PASSWORD", "PASSWD", "KEY", "CREDENTIAL", "COOKIE", "AUTH"}
    )
    for match in _SECRET_ENV_VAR.finditer(masked):
        name = (match.group(1) or match.group(2) or "").upper()
        if markers.intersection(name.split("_")):
            return f"reads a secret environment variable (${name})"
    return None


def _credential_reason(segment: str, args: list[str]) -> str | None:
    secret = _secret_env_reason(segment)
    if secret:
        return secret
    for arg in args:
        if _CREDENTIAL_FLAG.match(arg):
            return f"passes a credential ({arg.split('=', 1)[0]})"
        candidate = _path_arg(arg)
        if candidate is None:
            continue
        parts = PurePath(candidate).parts
        sensitive_dir = next(
            (part for part in parts if part.lower() in _SENSITIVE_DIRS), None
        )
        if sensitive_dir:
            return f"touches a credential directory ({sensitive_dir})"
        name = PurePath(candidate).name.lower()
        if (
            name in _SECRET_FILE_NAMES
            or name.startswith(".env.")
            or (name.startswith(".env") and any(ch in name for ch in "*?["))
            or name.endswith(_SENSITIVE_SUFFIXES)
        ):
            return f"touches a credential file ({name})"
    return None


def _host_is_local(host: str) -> bool:
    text = host.strip().lower()
    if text.startswith("["):
        text = text[1:].split("]", 1)[0]
    else:
        text = text.split(":", 1)[0]
    return text in _LOCAL_HOSTS or text.startswith("127.")


def _url_hosts(segment: str) -> list[str]:
    return [host for host in _URL_HOST.findall(segment) if not _host_is_local(host)]


def _outbound_reason(name: str, args: list[str]) -> str | None:
    if name in {"ssh", "scp", "sftp", "nc", "ncat", "netcat", "telnet", "ftp"}:
        return f"{name} opens an outbound connection"
    verbs = _REMOTE_WRITE.get(name)
    if verbs:
        sub = next((arg for arg in args if not arg.startswith("-")), "")
        if sub in verbs:
            return f"{name} {sub} changes remote state"
    known = name in _SAFE_COMMANDS or name in _SAFE_REINTERPRETED or name in _TIER_HANDLERS
    hosts = _url_hosts(" ".join(args))
    if hosts and not known:
        return f"sends data to an external host ({hosts[0]})"
    return None


# Read-only commands whose -i/-o/-d flags never write files (e.g. grep -o
# --only-matching, grep -i --ignore-case, ls -d --directory, cut -d --delimiter).
_READ_ONLY_NO_FLAG_WRITES = frozenset(
    {
        "cut", "date", "diff", "du", "file",
        "grep", "ls", "ps", "rg", "ss", "tr", "uniq", "zgrep",
    }
)


def _is_write_command(name: str, args: list[str]) -> bool:
    if name in _MUTATING_COMMANDS:
        return True
    if name in _PACKAGE_MANAGERS:
        return True
    if name in {"tee", "awk", "gawk", "sqlite3", "systemctl", "service"}:
        return True
    if name == "sed":
        # sed only writes with -i/--in-place. Without it the command only
        # prints, so the boundary must not run the outside-path check over
        # the script: a /pattern/ address range looks like an absolute path
        # and was misread as one (apr_a57d6ed7). Mirrors _reinterpreted_safe.
        return any(
            arg in {"-i", "--in-place"} or arg.startswith("--in-place=")
            for arg in args
        )
    if name in {"sort", "tree", "base64"}:
        return any(
            arg in {"-o", "--output"}
            or arg.startswith("--output=")
            or (arg.startswith("-o") and len(arg) > 2)
            for arg in args
        )
    if name == "find":
        return any(arg.startswith(("-fprint", "-fls")) for arg in args)
    if name in _READ_ONLY_NO_FLAG_WRITES:
        return False
    return any(arg in {"-i", "--in-place", "-o", "--output", "-d", "--data"} for arg in args)


# Commands that copy/move a file: the last non-option argument is the
# destination (the write target); every earlier non-option argument is a
# source (a read). Only the destination is confined by the boundary.
_COPY_COMMANDS = frozenset({"cp", "mv", "install", "ln"})

# sqlite3 options whose value is SQL, not a path (-init names a real file
# and stays checked; the rest carry query text or formatting values).
_SQLITE_SQL_OPTIONS = frozenset({"-cmd", "--cmd"})
_SQLITE_VALUE_OPTIONS = frozenset({"-separator", "--separator", "-nullvalue", "--nullvalue"})
_SQLITE_INIT_OPTIONS = frozenset({"-init", "--init"})


def _copy_destination_args(name: str, args: list[str]) -> list[str]:
    """Write targets of a copy/move command: the destination only.

    A copy from outside the workspace into it reads from outside but writes
    inside, so the source must not trip the outside-workspace boundary
    (apr_bc8a915d, apr_e87eb627). The destination is the last non-option
    argument; a -t/--target-directory value names the destination directory
    and is confined too. `install -d` creates every named directory, so all
    of them are write targets. When in doubt an argument is kept.
    """
    targets: list[str] = []
    operands: list[str] = []
    i = 0
    install_dirs = False
    while i < len(args):
        arg = args[i]
        if arg == "--":
            operands.extend(args[i + 1:])
            break
        if arg.startswith("--"):
            opt, _, val = arg.partition("=")
            if opt == "--target-directory":
                if val:
                    targets.append(val)
                elif i + 1 < len(args):
                    targets.append(args[i + 1])
                    i += 1
            i += 1
            continue
        if arg.startswith("-") and arg != "-":
            if name == "install" and "d" in arg[1:]:
                install_dirs = True
            if arg in {"-t"} or (len(arg) > 2 and arg[1] == "t"):
                if len(arg) > 2:
                    targets.append(arg[2:])
                elif i + 1 < len(args):
                    targets.append(args[i + 1])
                    i += 1
            i += 1
            continue
        operands.append(arg)
        i += 1
    if install_dirs:
        return operands + targets
    if operands:
        targets.append(operands[-1])
    return targets if targets else list(args)


def _path_check_args(name: str, args: list[str]) -> list[str]:
    """Arguments the boundary path check should inspect.

    A sed script or awk program is not a path: a `/pattern/` address looks
    absolute and `$1` looks computed, so checking the program as a path
    misfires (apr_63e53138, apr_c976bac1). The program is the first
    non-option argument unless -e/-f supplies it; -f names a real script
    file and stays checked. A sqlite3 statement is not a path either:
    json_extract(value,'$.event') contains a `$` that reads as a computed
    path (apr_500e330a); only the database file and an -init file stay
    checked. A copy source is not a write: for cp/mv/install/ln
    only the destination is confined (see _copy_destination_args). When in
    doubt an argument is kept, so a real file operand is still confined.
    """
    if name in _COPY_COMMANDS:
        return _copy_destination_args(name, args)
    if name == "sqlite3":
        out: list[str] = []
        i = 0
        seen_db = False
        while i < len(args):
            arg = args[i]
            if arg == "--":
                # Everything after -- is positional: first is the db file.
                rest = args[i + 1:]
                if rest:
                    out.append(rest[0])
                break
            if arg in _SQLITE_INIT_OPTIONS:
                if i + 1 < len(args):
                    out.append(args[i + 1])
                i += 2
                continue
            if arg in _SQLITE_SQL_OPTIONS or arg in _SQLITE_VALUE_OPTIONS:
                i += 2  # skip the SQL / formatting value
                continue
            if arg.startswith("-") and arg != "-":
                i += 1
                continue
            if not seen_db:
                out.append(arg)  # the database file
                seen_db = True
            # Second and later positional args are the SQL statement.
            i += 1
        return out
    if name not in {"sed", "awk", "gawk"}:
        return list(args)
    out: list[str] = []
    i = 0
    script_from_option = False
    script_skipped = False
    while i < len(args):
        arg = args[i]
        if arg == "--":
            out.extend(args[i + 1:])
            break
        if arg.startswith("--"):
            opt, _, val = arg.partition("=")
            if opt == "--file":
                if val:
                    out.append(val)
                elif i + 1 < len(args):
                    out.append(args[i + 1])
                    i += 1
                script_from_option = True
            elif opt == "--expression":
                script_from_option = True
                if not val:
                    i += 1  # skip the script value in the next arg
            # other long options (--field-separator, --assign, ...) carry
            # values that are not paths
            i += 1
            continue
        if arg.startswith("-") and arg != "-":
            if arg in {"-e", "-f", "-F", "-v"}:
                if arg == "-f" and i + 1 < len(args):
                    out.append(args[i + 1])
                if arg in {"-e", "-f"}:
                    script_from_option = True
                i += 2
                continue
            if len(arg) > 2 and arg[1] in {"e", "f"}:
                # attached -eSCRIPT / -fFILE supplies the script
                script_from_option = True
                i += 1
                continue
            if name == "sed" and arg.endswith("e"):
                # cluster ending in -e, e.g. -ne: next arg is the script
                script_from_option = True
                i += 2
                continue
            i += 1
            continue
        if not script_from_option and not script_skipped:
            script_skipped = True
            i += 1
            continue
        out.append(arg)
        i += 1
    return out


_HEADLESS_BROWSERS = frozenset({
    "chromium",
    "chromium-browser",
    "google-chrome",
    "google-chrome-stable",
    "chrome",
    "msedge",
    "brave-browser",
})

_HEADLESS_ALLOW_BOOL_FLAGS = frozenset({
    "--headless",
    "--headless=new",
    "--headless=old",
    "--disable-gpu",
    "--no-sandbox",
    "--disable-setuid-sandbox",
    "--disable-dev-shm-usage",
    "--disable-software-rasterizer",
    "--hide-scrollbars",
    "--mute-audio",
    "--no-first-run",
    "--no-default-browser-check",
    "--disable-extensions",
    "--disable-background-networking",
    "--disable-sync",
    "--disable-translate",
    "--metrics-recording-only",
    "--run-all-compositor-stages-before-draw",
    "--print-to-pdf-no-header",
    "--no-pdf-header-footer",
    "--no-margins",
    "--ignore-gpu-blocklist",
})

_HEADLESS_ALLOW_VALUE_RE = re.compile(
    r"^--(?:"
    r"window-size=\d+,\d+|"
    r"virtual-time-budget=\d+|"
    r"force-device-scale-factor=\d+(?:\.\d+)?|"
    r"default-background-color=[0-9a-fA-F]{6,8}|"
    r"font-render-hinting=(?:none|slight|medium|full|max)|"
    r"timeout=\d+"
    r")$"
)

_URL_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*:")


def _local_render_target_path(raw: str) -> str | None:
    """Return local filesystem path for a file: URL or plain path, or None if remote/unsafe."""
    lower = raw.lower()
    if lower.startswith("file:"):
        parsed = urlparse(raw)
        if parsed.netloc.lower() not in {"", "localhost"}:
            return None
        decoded = unquote(parsed.path)
        if (
            not decoded.startswith("/")
            or "%" in decoded
            or "\x00" in decoded
            or ".." in PurePath(decoded).parts
        ):
            return None
        return decoded
    if "://" in raw or _URL_SCHEME_RE.match(raw):
        return None
    if "\x00" in raw or "%" in raw or ".." in PurePath(raw).parts:
        return None
    return raw


def _is_headless_local_render(name: str, args: list[str], settings: Settings) -> bool:
    """True when a headless browser renders a local workspace file to screenshot/PDF.

    Linux/container Chromium invocations routinely need ``--no-sandbox`` to
    render a local HTML file to PNG/PDF. Uses a strict flag allowlist: only
    known-benign headless render flags and workspace-bounded output/profile
    paths are permitted; any unknown flag (such as launcher, subprocess, log,
    or debugging switches) keeps the command at HIGH risk.
    """
    if name not in _HEADLESS_BROWSERS:
        return False
    has_headless = False
    has_render_output = False
    targets: list[str] = []
    paths_to_check: list[str] = []
    i = 0
    while i < len(args):
        arg = args[i]
        if arg in {"--headless", "--headless=new", "--headless=old"}:
            has_headless = True
        elif arg in {"--screenshot", "--print-to-pdf"}:
            has_render_output = True
        elif arg.startswith("--screenshot="):
            has_render_output = True
            out = arg.split("=", 1)[1]
            if out:
                paths_to_check.append(out)
        elif arg.startswith("--print-to-pdf="):
            has_render_output = True
            out = arg.split("=", 1)[1]
            if out:
                paths_to_check.append(out)
        elif arg.startswith("--user-data-dir="):
            data_dir = arg.split("=", 1)[1]
            if not data_dir or data_dir.startswith("-") or ".." in PurePath(data_dir).parts:
                return False
            paths_to_check.append(data_dir)
        elif arg == "--window-size" and i + 1 < len(args) and re.fullmatch(r"\d+,\d+", args[i + 1]):
            i += 1
        elif arg in _HEADLESS_ALLOW_BOOL_FLAGS or _HEADLESS_ALLOW_VALUE_RE.fullmatch(arg):
            pass
        elif arg.startswith("-"):
            return False
        else:
            targets.append(arg)
        i += 1

    if not (has_headless and has_render_output and targets):
        return False
    for target in targets:
        local = _local_render_target_path(target)
        if not local:
            return False
        paths_to_check.append(local)
    return _outside_path_reason(paths_to_check, settings) is None


def _boundary_reason(
    name: str,
    args: list[str],
    segment: str,
    settings: Settings,
    loop_vars: dict[str, tuple[str, ...]] | None = None,
) -> tuple[RiskLevel, str | None]:
    """A hard boundary outranks every allowlist tier.

    Returns ``(level, reason)``. Most boundaries are HIGH, but touching a
    credential is MEDIUM: the user has allowed credential work, so it runs
    with an audit trail instead of asking. A credential touch never outranks
    a destructive, privilege or outbound boundary, which still come back HIGH.
    """
    if name in _PRIVILEGE_TOOLS:
        return RiskLevel.HIGH, f"{name} escalates privileges"
    privilege_flags = {"+s", "u+s", "g+s", "--privileged", "--cap-add", "--security-opt"}
    if not _is_headless_local_render(name, args, settings):
        privilege_flags.add("--no-sandbox")
    if any(
        arg in privilege_flags
        or arg.startswith("--userns=")
        for arg in args
    ):
        return RiskLevel.HIGH, "privilege escalation or setuid change"
    if name in _DESTRUCTIVE_TOOLS:
        return RiskLevel.HIGH, f"{name} is destructive"
    destructive_flag = next(
        (arg for arg in args if arg in _DESTROY_FLAGS), None
    )
    if destructive_flag:
        return RiskLevel.HIGH, f"{name} uses destructive option {destructive_flag}"
    expanded_args = _expand_loop_vars(args, loop_vars)
    credential = _credential_reason(segment, expanded_args)
    sub = next((arg for arg in args if not arg.startswith("-")), "")
    if (name == "docker" and sub == "login") or (
        name == "git" and sub.startswith("credential")
    ):
        credential = credential or f"{name} {sub} accesses stored credentials"
    outbound = _outbound_reason(name, args)
    if outbound:
        return RiskLevel.HIGH, outbound
    write = _is_write_command(name, args)
    if write:
        check_args = _expand_loop_vars(_path_check_args(name, args), loop_vars)
        outside = _outside_path_reason(check_args, settings)
        if outside:
            return RiskLevel.HIGH, outside
        for arg in check_args:
            candidate = _path_arg(arg)
            if candidate and PurePath(candidate).name.lower() in _SELF_MODIFY_NAMES:
                return RiskLevel.HIGH, f"{name} changes LEO's own configuration ({PurePath(candidate).name})"
    else:
        known = (
            name in _SAFE_COMMANDS
            or name in _SAFE_REINTERPRETED
            or name in _TIER_HANDLERS
            or name in _MUTATING_COMMANDS
            or name in _READ_ONLY_COMMANDS
            or name in _DEV_TEST_TOOLS
            or name in _PACKAGE_MANAGERS
            or name in _NETWORK_TOOLS
            or name in _VAR_MUTATE_BUILTINS
            # Wrapper operands are assignments / an inner command, tiered by
            # the wrapper handling, not file paths to check here.
            or name in {"env", "xargs"}
            or name == "gh"
        )
        if not known:
            outside = _outside_path_reason([name, *expanded_args], settings)
            if outside:
                return RiskLevel.HIGH, outside
    if credential:
        return RiskLevel.MEDIUM, credential
    return RiskLevel.LOW, None


_HEREDOC_OPEN = re.compile(r"<<-?")

# A heredoc body is judged by what it does, not by being a heredoc. These are
# the operations that make a script more than a read-only query: code
# execution, process spawning, deletion, and writes through any handle.
# Network access is not in this list: a call is judged on its destination
# instead (see ``_network_call_destination``) — a probe of the configured
# model provider is ordinary diagnostic work, a POST to anywhere else asks.
# Everything else — imports, reads, prints, sqlite SELECTs — is ordinary
# read-only work.
_HEREDOC_DENY_IMPORTS = frozenset(
    {
        "subprocess", "socket", "shutil", "http",
        "pty", "ctypes", "multiprocessing", "importlib",
    }
)
# Names that are dangerous when imported from an otherwise allowed module
# (``from os import system`` runs the same code as ``os.system``).
_HEREDOC_DENY_FROM_NAMES = frozenset(
    {
        "system", "popen", "remove", "unlink", "mkdir", "makedirs",
        "rmdir", "removedirs", "rename", "replace", "chmod", "link",
        "symlink", "truncate", "write", "open",
        "execv", "execl", "execve", "execlp", "execvp",
        "spawnl", "spawnlp", "spawnv", "spawnve", "fork", "kill", "killpg",
    }
)
# Write/delete/execute methods on any object: ``f.write``, ``path.unlink``,
# ``conn.commit`` (which is what makes a dynamically built SQL write stick).
# ``urlopen`` is not here: a network call is judged on its destination
# (see ``_network_call_destination``), not on the method name.
_HEREDOC_DENY_ATTRS = frozenset(
    {
        "write", "writelines", "write_text", "write_bytes",
        "unlink", "rmtree", "mkdir", "rmdir", "rename", "replace", "touch",
        "chmod", "symlink_to", "hardlink_to", "commit",
        "system", "popen",
        "execv", "execl", "execve", "execlp", "execvp",
        "spawnl", "spawnlp", "spawnv", "spawnve", "fork", "kill",
    }
)
# The same operations reached as ``os.<name>`` (``os.remove`` deletes a file;
# ``list.remove`` only drops an element, so it is not in the bare set above).
_HEREDOC_DENY_OS_ATTRS = frozenset(
    {
        "system", "popen", "remove", "unlink", "mkdir", "makedirs",
        "rmdir", "removedirs", "rename", "replace", "chmod", "link",
        "symlink", "truncate", "write", "open",
        "execv", "execl", "execve", "execlp", "execvp",
        "spawnl", "spawnlp", "spawnv", "spawnve", "fork", "kill", "killpg",
    }
)
_HEREDOC_DENY_CALL_NAMES = frozenset({"eval", "exec", "compile", "__import__"})
_SQL_WRITE = re.compile(
    r"\b(?:INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|TRUNCATE)\b", re.IGNORECASE
)


def _find_heredoc(
    text: str, start: int = 0
) -> tuple[int, int, int, str, bool] | None:
    """(operator start, body start, position after the delimiter line, body, quoted).

    Finds the first complete heredoc at or after ``start``. An operator
    whose delimiter cannot be parsed is skipped, not fatal — ``<<`` also
    shows up in arithmetic (``$((1 << 2))``) and herestrings (``<<<``),
    which are not heredocs. An operator whose closing line never appears
    ends the search: the shell would swallow the rest as the body, so no
    later heredoc can start inside it.

    The operator is found in masked text so a ``<<`` inside quotes is not
    syntax; the delimiter itself is read from the original text at that
    position. The delimiter line must match exactly (leading tabs only for
    ``<<-``), which is the same rule the shell uses to end the heredoc.
    """
    masked = _mask_quoted(text)
    pos = start
    while True:
        op = _HEREDOC_OPEN.search(masked, pos)
        if op is None:
            return None
        rest = text[op.end():]
        delim_match = re.match(r"\s*(['\"]?)([A-Za-z_][A-Za-z0-9_]*)\1", rest)
        if delim_match is None:
            pos = op.end()
            continue
        delim = delim_match.group(2)
        quoted = bool(delim_match.group(1))
        strip_tabs = op.group(0).startswith("<<-")
        newline = rest.find("\n")
        if newline == -1:
            return None
        body_start = op.end() + newline + 1
        lines = text[body_start:].splitlines()
        for index, line in enumerate(lines):
            candidate = line.lstrip("\t") if strip_tabs else line
            if candidate == delim:
                body = "\n".join(lines[:index])
                end = body_start
                for _ in range(index + 1):
                    nl = text.find("\n", end)
                    end = len(text) if nl == -1 else nl + 1
                return op.start(), body_start, end, body, quoted
        return None


def _heredoc_parts(text: str) -> tuple[str, str, bool] | None:
    """(command without the heredoc body, body, quoted) for the first heredoc.

    A heredoc feeds the script through stdin, so the classifier only ever saw
    ``<<DELIM`` where the script would be — every heredoc was tiered HIGH as
    an "opaque target", even a read-only query. The body is right there in the
    command text, so take it instead of guessing. Returns None when there is
    no heredoc or it is unterminated (an unreadable body stays opaque).
    """
    found = _find_heredoc(text)
    if found is None:
        return None
    _op_start, body_start, end, body, quoted = found
    return text[:body_start] + text[end:], body, quoted


def _heredoc_spans(text: str) -> list[tuple[int, int]]:
    """Character ranges of complete heredocs, operator to delimiter line.

    The segment splitter must not cut inside a body: a ``;`` in a python
    one-liner is code, not a command separator, and cutting there leaves the
    operator line without its closing delimiter, so the heredoc reads as an
    opaque target and asks again.
    """
    spans: list[tuple[int, int]] = []
    pos = 0
    while True:
        found = _find_heredoc(text, pos)
        if found is None:
            return spans
        op_start, _body_start, end, _body, _quoted = found
        spans.append((op_start, end))
        pos = end


def _provider_base_urls(settings: Settings | None) -> list[str]:
    """Base URLs of the configured model providers, normalised, or [].

    These are the only network destinations a heredoc may call without
    asking: LEO's own diagnostic probes go to the provider it is already
    configured (and paying) for. Anything else is an arbitrary destination
    and stays HIGH.
    """
    if settings is None:
        return []
    try:
        providers = settings.models.providers
    except Exception:  # noqa: BLE001 - a half-built settings object has no providers
        return []
    urls: list[str] = []
    for config in providers.values():
        base_url = getattr(config, "base_url", None)
        if base_url is None and isinstance(config, dict):
            base_url = config.get("base_url")
        if isinstance(base_url, str) and base_url.strip():
            urls.append(base_url.strip().rstrip("/"))
    return urls


def _provider_url_allowed(url: str, allowed: list[str]) -> bool:
    """True when the URL is exactly an allowed base URL or under its path.

    The match is anchored at a path boundary, so an allowed
    ``https://api.example.test/v1`` never matches the lookalike host
    ``https://api.example.test.evil/v1``.
    """
    return any(url == prefix or url.startswith(prefix + "/") for prefix in allowed)


def _assignment_root_name(expr: ast.expr) -> str | None:
    """Root name of an attribute/subscript chain, or None."""
    while isinstance(expr, (ast.Attribute, ast.Subscript)):
        expr = expr.value
    return expr.id if isinstance(expr, ast.Name) else None


def _url_expr_is_provider_bound(
    expr: ast.expr, bound: set[str], allowed: list[str]
) -> bool:
    """True when a URL expression can only be a configured provider URL.

    A literal must match an allowed base URL; anything built from the
    loaded config (``cfg.base_url``) is bound by construction; a name is
    bound when its assignment was. For a concatenation or f-string the
    leftmost part must be bound — a literal evil prefix in front would
    otherwise redirect the call.
    """
    if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
        return _provider_url_allowed(expr.value, allowed)
    if isinstance(expr, ast.Name):
        return expr.id in bound
    if isinstance(expr, ast.Attribute):
        if expr.attr == "base_url":
            root = _assignment_root_name(expr)
            return root is not None and root in bound
        return False
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add):
        if not _url_expr_is_provider_bound(expr.left, bound, allowed):
            return False
        right = expr.right
        if isinstance(right, ast.Constant) and isinstance(right.value, str):
            return True
        return _url_expr_is_provider_bound(right, bound, allowed)
    if isinstance(expr, ast.JoinedStr):
        if not expr.values:
            return False
        first = expr.values[0]
        if isinstance(first, ast.FormattedValue):
            return _url_expr_is_provider_bound(first.value, bound, allowed)
        if isinstance(first, ast.Constant) and isinstance(first.value, str):
            return _provider_url_allowed(first.value, allowed)
        return False
    if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Attribute):
        return _url_expr_is_provider_bound(expr.func.value, bound, allowed)
    return False


def _dotted_name(expr: ast.expr) -> str | None:
    """Dotted path of an attribute chain (``urllib.request.urlopen``)."""
    parts: list[str] = []
    while isinstance(expr, ast.Attribute):
        parts.append(expr.attr)
        expr = expr.value
    if isinstance(expr, ast.Name):
        parts.append(expr.id)
        return ".".join(reversed(parts))
    return None


def _first_url_arg(node: ast.Call) -> ast.expr | None:
    """First positional argument, or the ``url=`` keyword, if either exists."""
    if node.args:
        return node.args[0]
    for keyword in node.keywords:
        if keyword.arg == "url":
            return keyword.value
    return None


def _provider_bindings(
    tree: ast.Module, allowed: list[str]
) -> tuple[set[str], dict[str, ast.expr]]:
    """Names bound to the loaded config / a provider URL, and request objects.

    Assignments are read in source order so a rebinding to something
    unbound unbinds the name. ``Settings.load(...)`` (or ``Settings(...)``)
    binds a config root; an attribute/subscript chain rooted at a bound
    name stays bound; a ``Request(...)`` built on a provider-bound URL
    records its URL for the ``urlopen`` that follows it.
    """
    bound: set[str] = set()
    reqs: dict[str, ast.expr] = {}

    def is_config_root(value: ast.expr) -> bool:
        if not isinstance(value, ast.Call):
            return False
        func = value.func
        if isinstance(func, ast.Name):
            return func.id == "Settings"
        return (
            isinstance(func, ast.Attribute)
            and func.attr == "load"
            and isinstance(func.value, ast.Name)
            and func.value.id == "Settings"
        )

    assigns = [
        node for node in ast.walk(tree) if isinstance(node, ast.Assign)
    ]
    assigns.sort(key=lambda node: (node.lineno, node.col_offset))
    for node in assigns:
        if len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
            continue
        target = node.targets[0].id
        value = node.value
        if is_config_root(value):
            bound.add(target)
            reqs.pop(target, None)
            continue
        if isinstance(value, ast.Call):
            func = value.func
            name = func.id if isinstance(func, ast.Name) else (
                func.attr if isinstance(func, ast.Attribute) else None
            )
            if name == "Request":
                url_arg = _first_url_arg(value)
                if url_arg is not None and _url_expr_is_provider_bound(
                    url_arg, bound, allowed
                ):
                    reqs[target] = url_arg
                else:
                    reqs.pop(target, None)
                bound.discard(target)
                continue
        root = _assignment_root_name(value)
        if root is not None and root in bound:
            bound.add(target)
            continue
        if _url_expr_is_provider_bound(value, bound, allowed):
            bound.add(target)
            continue
        bound.discard(target)
        reqs.pop(target, None)
    return bound, reqs


def _network_call_destination(
    node: ast.Call,
    bound: set[str],
    reqs: dict[str, ast.expr],
    allowed: list[str],
    hosts: set[str],
) -> bool | None:
    """Destination verdict for a network call, or None if not a network call.

    True means the call goes to a configured provider (or a request object
    built for one); False means it goes anywhere else and must ask. Only
    the shapes LEO's diagnostics use are recognised — ``urlopen``,
    ``Request``, ``requests``/``httpx`` verbs, ``http.client`` connections
    and ``socket.create_connection``. A raw ``socket`` import is denied
    outright, so lower-level exfiltration never reaches this check.
    """
    func = node.func
    if isinstance(func, ast.Name):
        name = func.id
        dotted = name
    elif isinstance(func, ast.Attribute):
        name = func.attr
        dotted = _dotted_name(func)
    else:
        return None
    if name == "urlopen":
        arg = _first_url_arg(node)
        if arg is None:
            return False
        if isinstance(arg, ast.Name) and arg.id in reqs:
            return True
        if isinstance(arg, ast.Call):
            return _network_call_destination(arg, bound, reqs, allowed, hosts) is True
        return _url_expr_is_provider_bound(arg, bound, allowed)
    if name == "Request":
        arg = _first_url_arg(node)
        if arg is None:
            return False
        return _url_expr_is_provider_bound(arg, bound, allowed)
    if name in {"get", "post", "put", "patch", "delete", "head", "options", "request"}:
        root = (dotted or "").split(".")[0]
        if root in {"requests", "httpx"} or isinstance(func, ast.Name):
            arg = _first_url_arg(node)
            if arg is None:
                return False
            return _url_expr_is_provider_bound(arg, bound, allowed)
        return None
    if name in {"HTTPConnection", "HTTPSConnection"}:
        arg = _first_url_arg(node)
        if arg is None:
            return False
        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
            return arg.value in hosts
        if isinstance(arg, ast.Name) and arg.id in bound:
            return True
        return False
    if name == "create_connection":
        return False
    return None


def _python_body_is_read_only(body: str, settings: Settings | None = None) -> bool:
    """True when a Python script body only reads and prints.

    The body is parsed, not pattern-matched: a read-only query (imports,
    reads, prints, sqlite SELECTs) passes, while a write, a delete, a
    subprocess, or code execution fails. A network call passes only when
    its destination is a configured model provider — a probe of the
    provider LEO already talks to is diagnostic work; a call to any other
    host stays opaque and keeps asking. Anything unparseable fails too —
    an unreadable body stays opaque and keeps asking.
    """
    try:
        tree = ast.parse(body)
    except SyntaxError:
        return False
    allowed = _provider_base_urls(settings)
    hosts = {urlparse(url).hostname for url in allowed}
    hosts.discard(None)
    bound, reqs = _provider_bindings(tree, allowed)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(
                alias.name.split(".")[0] in _HEREDOC_DENY_IMPORTS
                for alias in node.names
            ):
                return False
        elif isinstance(node, ast.ImportFrom):
            module = (node.module or "").split(".")[0]
            if module in _HEREDOC_DENY_IMPORTS:
                return False
            if any(
                alias.name in _HEREDOC_DENY_FROM_NAMES for alias in node.names
            ):
                return False
        elif isinstance(node, ast.Call):
            destination = _network_call_destination(node, bound, reqs, allowed, hosts)
            if destination is False:
                return False
            func = node.func
            if isinstance(func, ast.Name):
                if func.id in _HEREDOC_DENY_CALL_NAMES:
                    return False
                if func.id == "open" and _open_is_write(node):
                    return False
            elif isinstance(func, ast.Attribute):
                if func.attr in _HEREDOC_DENY_ATTRS:
                    return False
                if func.attr == "open" and _open_is_write(node):
                    return False
                if (
                    isinstance(func.value, ast.Name)
                    and func.value.id == "os"
                    and func.attr in _HEREDOC_DENY_OS_ATTRS
                ):
                    return False
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            # A SQL write hides in a string (``cursor.execute("DELETE ...")``);
            # the statement text is data to the parser, so check it as text.
            if _SQL_WRITE.search(node.value):
                return False
    return True


def _open_is_write(node: ast.Call) -> bool:
    """True when an ``open(...)`` call can write.

    No mode (or a read mode) is a read. A mode containing ``w``/``a``/``x``/
    ``+``, or a mode that is not a literal string, cannot be proven read-only,
    so it counts as a write.
    """
    mode: object = None
    if len(node.args) >= 2:
        mode = node.args[1]
    for keyword in node.keywords:
        if keyword.arg == "mode":
            mode = keyword.value
    if mode is None:
        return False
    if not isinstance(mode, ast.Constant) or not isinstance(mode.value, str):
        return True
    return any(ch in mode.value for ch in "wax+")


def _python_heredoc_is_read_only(
    heredoc: tuple[str, str, bool], settings: Settings | None = None
) -> bool:
    """True when a python heredoc's script only reads and prints.

    The delimiter decides whether the body is literal: a quoted delimiter
    (``<<'PY'``) runs the body as written, while an unquoted one lets the
    shell expand ``$vars`` and backticks first, so a body containing either
    is not judged on its text at all.
    """
    _delim, body, quoted = heredoc
    if not quoted and ("$" in body or "`" in body):
        return False
    return _python_body_is_read_only(body, settings)


def _summarize_heredoc_script(name: str, body: str) -> str:
    """Summarize what an inline heredoc script does for an approval card reason."""
    lines = [line.strip() for line in body.splitlines() if line.strip()]
    line_count = len(lines)
    parts: list[str] = [f"{line_count} line{'s' if line_count != 1 else ''}"]
    if name in {"python", "python3"}:
        try:
            tree = ast.parse(body)
        except SyntaxError:
            tree = None
        if tree is not None:
            imports: list[str] = []
            seen_imports: set[str] = set()
            actions: list[str] = []
            seen_actions: set[str] = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".", 1)[0]
                        if top not in seen_imports:
                            seen_imports.add(top)
                            imports.append(top)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    top = node.module.split(".", 1)[0]
                    if top not in seen_imports:
                        seen_imports.add(top)
                        imports.append(top)
                elif isinstance(node, ast.Call):
                    func = node.func
                    call_name = (
                        func.attr
                        if isinstance(func, ast.Attribute)
                        else func.id if isinstance(func, ast.Name) else ""
                    )
                    if call_name in {
                        "screenshot", "pdf", "write_text", "write_bytes", "save",
                        "dump", "to_file", "unlink", "remove", "rmtree", "run",
                        "Popen", "system", "post", "put", "delete", "urlopen",
                    } and call_name not in seen_actions:
                        seen_actions.add(call_name)
                        actions.append(call_name)
                    elif call_name == "open" and _open_is_write(node) and "file write" not in seen_actions:
                        seen_actions.add("file write")
                        actions.append("file write")
            if imports:
                shown = ", ".join(imports[:4])
                if len(imports) > 4:
                    shown += ", …"
                parts.append(f"imports {shown}")
            if actions:
                parts.append("calls " + ", ".join(actions[:4]))
    return f"{name} inline heredoc script ({'; '.join(parts)})"


_SHELLS = frozenset({"bash", "sh", "zsh"})
# A shell wrapper inside a shell wrapper is legitimate once or twice (a login
# shell re-entering itself); past this the nesting itself is the risk, and
# the classifier asks instead of recursing on a crafted command line.
_MAX_SHELL_NESTING = 8
_INLINE_FLAG_LETTERS = {
    "python": "c",
    "python3": "c",
    "node": "ep",
    "perl": "e",
    "ruby": "e",
    "bash": "c",
    "sh": "c",
    "zsh": "c",
}
_INLINE_LONG_OPTIONS = {
    "node": frozenset({"--eval", "--print"}),
    "bash": frozenset({"--command"}),
    "sh": frozenset({"--command"}),
    "zsh": frozenset({"--command"}),
}
# Short options whose value is the rest of the cluster or the next
# argument. Scanning past one without consuming its value would read the
# value as the script file and miss a real inline flag after it
# (``python3 -W ignore -c ...``, ``node -r ./setup.js -e ...``), while
# scanning into the attached value would read ``python3 -Wc`` — a warning
# filter named "c" — as inline code.
_VALUE_TAKING_SHORT_OPTIONS = {
    "python": "WX",
    "python3": "WX",
    "node": "rC",
    "perl": "IMmFx",
    "ruby": "IrCEFKx",
    "bash": "oO",
    "sh": "oO",
    "zsh": "oO",
}
_VALUE_TAKING_LONG_OPTIONS = {
    "python": frozenset({"--check-hash-based-pycs"}),
    "python3": frozenset({"--check-hash-based-pycs"}),
    "node": frozenset({
        "--conditions", "--cpu-prof-dir", "--diagnostic-dir", "--env-file",
        "--env-file-if-exists", "--experimental-loader", "--heap-prof-dir",
        "--icu-data-dir", "--import", "--input-type", "--loader",
        "--max-old-space-size", "--openssl-config", "--redirect-warnings",
        "--report-directory", "--report-filename", "--require", "--title",
        "--trace-event-categories", "--trace-event-file-pattern",
        "--watch-path",
    }),
    "ruby": frozenset({
        "--disable", "--dump", "--enable", "--encoding",
        "--external-encoding", "--internal-encoding",
    }),
    "bash": frozenset({"--init-file", "--rcfile"}),
    "sh": frozenset({"--init-file", "--rcfile"}),
    "zsh": frozenset({"--init-file", "--rcfile"}),
}


def _has_inline_flag(name: str, args: list[str]) -> bool:
    """True when an interpreter carries its inline-code flag as an option.

    The flag usually stands alone (``-c``), but short flags combine:
    ``bash -lc``, ``python3 -uc`` and ``perl -we`` all carry the same
    inline code. Matching whole arguments only read those as an opaque
    script target and asked about ordinary read-only work.

    Only option position counts. The first non-option argument is a
    script file, and everything after it belongs to that script:
    ``python3 /etc/evil.py -uc`` runs the script with ``-uc`` as its
    argument, so the script itself must be tiered, not waved through as
    inline code. Options that take a value (python ``-W``/``-X``, node
    ``-r``, shell ``-o``) consume it before the scan continues, so a
    real inline flag after one still counts.
    """
    letters = _INLINE_FLAG_LETTERS.get(name, "")
    if not letters:
        return False
    value_short = _VALUE_TAKING_SHORT_OPTIONS.get(name, "")
    value_long = _VALUE_TAKING_LONG_OPTIONS.get(name, frozenset())
    index = 0
    while index < len(args):
        arg = args[index]
        if arg == "--":
            return False  # what follows is a script file, not options
        if arg in _INLINE_LONG_OPTIONS.get(name, frozenset()):
            return True
        if arg.startswith("--"):
            option, attached, _ = arg.partition("=")
            index += 2 if not attached and option in value_long else 1
            continue
        if len(arg) > 1 and arg[0] == "-" and arg[1].isalnum():
            consumed_next = False
            for position, char in enumerate(arg[1:], start=1):
                if char in letters:
                    return True
                if char in value_short:
                    # The rest of the cluster is the attached value
                    # (``-Wignore``, ``-MData::Dumper``); a value option
                    # in last position takes the next argument instead.
                    consumed_next = position == len(arg) - 1
                    break
                if name in {"python", "python3"} and char == "m":
                    return False  # -m runs a module; the rest is its argv
            index += 2 if consumed_next else 1
            continue
        return False  # first non-option argument is a script file
    return False


def _shell_inline(
    name: str, args: list[str]
) -> tuple[str | None, int, list[str]] | None:
    """Parse ``bash -lc '<command>'`` into (inner, inner index, startup files).

    Returns None when this is not an inline shell invocation (a script file,
    or no ``-c`` at all). ``inner`` is None when ``-c`` has no command after
    it. Options are walked the way the shell walks them: a short-flag
    cluster containing ``c`` (``-lc``, ``-xc``, ``-cl``) takes the next
    argument as the command string, ``-o``/``-O`` consume an option name,
    and ``--rcfile``/``--init-file`` name a startup file the shell will
    execute first. Arguments after the inner string are ``$0``/``$@``
    parameters, not more options.
    """
    if name not in _SHELLS:
        return None
    startup_files: list[str] = []
    index = 0
    while index < len(args):
        arg = args[index]
        if arg == "--":
            return None  # what follows is a script file, not options
        if arg in {"--rcfile", "--init-file"}:
            if index + 1 >= len(args):
                return None
            startup_files.append(args[index + 1])
            index += 2
            continue
        if arg.startswith(("--rcfile=", "--init-file=")):
            startup_files.append(arg.split("=", 1)[1])
            index += 1
            continue
        if arg == "--command":
            if index + 1 >= len(args):
                return None, index, startup_files
            return args[index + 1], index + 1, startup_files
        if arg.startswith("--"):
            index += 1  # --login, --noprofile, --norc, --posix, ...
            continue
        if re.fullmatch(r"[-+][A-Za-z]+", arg):
            cluster = arg[1:]
            if "c" in cluster:
                if index + 1 >= len(args):
                    return None, index, startup_files
                return args[index + 1], index + 1, startup_files
            if "o" in cluster or "O" in cluster:
                index += 2  # -o pipefail: the next argument is the option name
                continue
            index += 1
            continue
        return None  # first non-option argument is a script file
    return None


def _shell_inline_tier(
    name: str,
    args: list[str],
    segment: str,
    settings: Settings,
    _depth: int = 0,
) -> tuple[RiskLevel, str] | None:
    """Tier ``bash -lc '<command>'`` by tiering the command inside it.

    The inner string is fully visible, so it is judged as a command line,
    not as a script filename (the old "opaque target" card) or as a path
    argument (the old "computed path" card when it mentioned a variable).
    A HIGH inner command stays HIGH — wrapping ``rm`` in ``bash -c`` must
    not lower its tier — and anything else keeps a MEDIUM floor, matching
    the long-standing ``bash -l -c`` behaviour: a login shell reads startup
    files, so the run is audited even when the inner command only reads.
    """
    parsed = _shell_inline(name, args)
    if parsed is None:
        return None
    inner, inner_index, startup_files = parsed
    if inner is None:
        return RiskLevel.HIGH, f"{name} -c with no command to run"
    if _depth >= _MAX_SHELL_NESTING:
        return RiskLevel.HIGH, f"{name} inline shell nested too deeply to classify"
    for startup in startup_files:
        outside = _outside_path_reason([startup], settings)
        if outside:
            return (
                RiskLevel.HIGH,
                f"{name} startup file is not reviewable ({startup})",
            )
    inner_level, inner_reason = _assess_command(inner, settings, _depth + 1)
    if inner_level is RiskLevel.HIGH:
        return RiskLevel.HIGH, f"{name} inline shell: {inner_reason}"
    # Boundary checks still apply to the wrapper itself (a credential named
    # anywhere in the segment, a startup file), but the inner string and
    # the $0/$@ parameters after it are not path arguments of the shell.
    level, boundary = _boundary_reason(name, args[:inner_index], segment, settings)
    if boundary:
        return level, boundary
    if startup_files:
        return (
            RiskLevel.MEDIUM,
            f"{name} inline shell with startup file "
            f"{PurePath(startup_files[0]).name}: {inner_reason}",
        )
    return RiskLevel.MEDIUM, f"{name} inline shell: {inner_reason}"


def _py_compile_tier(
    name: str,
    args: list[str],
    segment: str,
    settings: Settings,
    loop_vars: frozenset[str] = frozenset(),
) -> tuple[RiskLevel, str] | None:
    """Tier ``python -m py_compile`` as a bounded MEDIUM write, or fail HIGH.

    ``py_compile`` writes ``.pyc`` bytecode into ``__pycache__/`` next to each
    compiled source file, so it is intentionally NOT added to
    ``_SAFE_PY_MODULES`` (which returns LOW without checking operands).
    """
    if name not in {"python", "python3"}:
        return None
    if len(args) < 2 or args[0] != "-m" or args[1] != "py_compile":
        return None
    targets: list[str] = []
    after_double_dash = False
    for arg in args[2:]:
        if not after_double_dash and arg == "--":
            after_double_dash = True
            continue
        if not after_double_dash and arg == "-q":
            continue
        if not after_double_dash and arg == "-":
            return RiskLevel.HIGH, f"{name} -m py_compile reads stdin (-)"
        if not after_double_dash and arg.startswith("-"):
            return RiskLevel.HIGH, f"{name} -m py_compile uses unrecognised option ({arg})"
        if not arg:
            return RiskLevel.HIGH, f"{name} -m py_compile has an empty path"
        targets.append(arg)
    if not targets:
        return RiskLevel.HIGH, f"{name} -m py_compile has no target file"
    expanded = _expand_loop_vars(targets, loop_vars)
    for target in expanded:
        if "$" in target or "`" in target:
            return RiskLevel.HIGH, f"{name} -m py_compile uses a computed path ({target})"
        raw_path = Path(target).expanduser()
        check_path = raw_path if raw_path.is_absolute() else settings.root / raw_path
        try:
            resolved = check_path.resolve()
        except (OSError, RuntimeError, ValueError):
            return RiskLevel.HIGH, f"{name} -m py_compile target cannot be resolved ({target})"
        if (
            raw_path.name.lower() in _SELF_MODIFY_NAMES
            or resolved.name.lower() in _SELF_MODIFY_NAMES
        ):
            return RiskLevel.HIGH, f"{name} -m py_compile targets a protected file ({raw_path.name})"
        if resolved.suffix.lower() != ".py":
            return RiskLevel.HIGH, f"{name} -m py_compile targets a non-Python file ({raw_path.name})"
        outside = _outside_path_reason([str(resolved)], settings)
        if outside:
            return RiskLevel.HIGH, outside
        credential = _credential_reason(segment, [target, str(resolved)])
        if credential:
            return RiskLevel.HIGH, credential
    return RiskLevel.MEDIUM, f"{name} -m py_compile checks syntax (writes .pyc bytecode)"


def _script_tier(
    name: str, args: list[str], settings: Settings
) -> tuple[RiskLevel, str]:
    if _has_inline_flag(name, args):
        return RiskLevel.MEDIUM, f"{name} evaluates arbitrary inline code"
    if args and args[0] == "-m":
        module = args[1] if len(args) > 1 else "?"
        return RiskLevel.HIGH, f"{name} -m {module} runs module code not on the safe list"
    script = next((arg for arg in args if not arg.startswith("-")), None)
    if script is None:
        return RiskLevel.HIGH, f"{name} runs an interpreter with no script"
    if script.endswith(_SHELL_SCRIPTS) or Path(script).suffix in {".py", ".js", ".mjs", ".cjs", ".ts", ".rb", ".pl", ".php"}:
        outside = _outside_path_reason([script], settings)
        if outside:
            return RiskLevel.HIGH, outside
        return RiskLevel.MEDIUM, f"{name} runs workspace script {PurePath(script).name}"
    return RiskLevel.HIGH, f"{name} runs an opaque target ({script})"


def _package_tier(
    name: str, args: list[str], settings: Settings
) -> tuple[RiskLevel, str]:
    subs = [arg for arg in args if not arg.startswith("-")]
    if name == "uv" and subs and subs[0] == "pip":
        subs = subs[1:]
    sub = subs[0] if subs else ""
    if not sub or sub in _PACKAGE_READ:
        return RiskLevel.LOW, f"{name} reads package metadata"
    if sub in {"publish", "release"}:
        return RiskLevel.MEDIUM, f"{name} {sub} publishes a package to a registry"
    if sub in {"uninstall", "remove"}:
        return RiskLevel.HIGH, f"{name} {sub} removes an installed package"
    if any(arg.startswith("git+") or "://" in arg for arg in args):
        return RiskLevel.HIGH, f"{name} installs from a remote source"
    if any(arg in {"-g", "--global", "--user"} for arg in args):
        return RiskLevel.HIGH, f"{name} {sub} writes outside the workspace"
    outside = _outside_path_reason(args, settings)
    if outside:
        return RiskLevel.HIGH, outside
    if sub in _PACKAGE_WRITE:
        return RiskLevel.MEDIUM, f"{name} {sub} changes the workspace environment"
    return RiskLevel.MEDIUM, f"{name} {sub} is not on the read-only list"


def _gh_api_method(args: list[str]) -> str:
    """HTTP method for a `gh api` call; GET is the default.

    `gh api` sends GET unless `--method`/`-X` says otherwise. The flag may
    come before or after the endpoint, and may be attached (`-XPOST`,
    `--method=POST`). A missing value after the flag is unknown, not GET.
    """
    for i, arg in enumerate(args):
        if arg in {"-X", "--method"}:
            if i + 1 < len(args):
                return args[i + 1].upper()
            return ""
        if arg.startswith("--method="):
            return arg[len("--method="):].upper()
        if arg.startswith("-X") and len(arg) > 2:
            return arg[2:].upper()
    return "GET"


def _gh_tier(name: str, args: list[str]) -> tuple[RiskLevel, str]:
    sub = next((arg for arg in args if not arg.startswith("-")), "")
    if not sub or sub == "help":
        return RiskLevel.LOW, "gh help read-out"
    if sub == "auth":
        verb = next(
            (arg for arg in args[args.index(sub) + 1 :] if not arg.startswith("-")),
            "",
        )
        if verb == "status" or not verb:
            return RiskLevel.MEDIUM, "gh auth status reads credential status"
        return RiskLevel.HIGH, f"gh auth {verb} changes or exposes stored credentials"
    if sub == "api":
        method = _gh_api_method(args)
        if method in {"GET", "HEAD", "OPTIONS"}:
            if any(a == "--input" or a.startswith("--input=") for a in args):
                return RiskLevel.HIGH, "gh api sends a request body"
            return RiskLevel.LOW, f"gh api {method} reads remote state"
        return RiskLevel.HIGH, f"gh api {method or 'unknown method'} changes remote state"
    if sub not in _READ_ONLY_GH:
        return RiskLevel.MEDIUM, f"gh {sub} is not on the read-only list"
    rest = args[args.index(sub) + 1 :]
    verb = next((arg for arg in rest if not arg.startswith("-")), "")
    if verb == "create" and sub in {"pr", "release"}:
        return RiskLevel.MEDIUM, f"gh {sub} {verb} publishes to a remote"
    if verb in _GH_WRITE_PREFIXES:
        return RiskLevel.HIGH, f"gh {sub} {verb} changes remote state"
    if verb and verb not in {"list", "view", "diff", "checks", "status", "show", "get", "download"}:
        return RiskLevel.MEDIUM, f"gh {sub} {verb} is not on the read-only list"
    return RiskLevel.LOW, f"gh {sub} reads remote state"


def _dev_tool_tier(
    name: str, args: list[str], settings: Settings
) -> tuple[RiskLevel, str] | None:
    if name in _DEV_TEST_TOOLS:
        # LOW so tests run without a prompt, but never described as read-only:
        # the suite writes caches, artifacts and temp databases.
        return RiskLevel.LOW, f"{name} runs the test/verification suite, which writes build artifacts"
    if name in _PACKAGE_MANAGERS:
        return _package_tier(name, args, settings)
    if name == "gh":
        return _gh_tier(name, args)
    if name in {"make", "cmake", "ninja", "gradle", "mvn", "dotnet", "swift", "deno", "go", "cargo"}:
        target = next((arg for arg in args if not arg.startswith("-")), "")
        if target in _SAFE_MAKE_TARGETS or target in _SAFE_CARGO or not target:
            return RiskLevel.LOW, f"{name} runs a verification target"
        return RiskLevel.MEDIUM, f"{name} runs project target {target}"
    return None


def _strip_privilege_prefix(tokens: list[str]) -> list[str] | None:
    """Drop a leading sudo/doas/su prefix and return the inner command.

    Returns None for a bare prefix (no bounded command) or an `su` without
    `-c` (an interactive root shell). sudo/doas options are skipped: -u/-g
    with a separate or attached value, flag clusters, and `--`.
    """
    prefix = tokens[0]
    rest = tokens[1:]
    if prefix == "su":
        if "-c" not in rest:
            return None
        i = rest.index("-c")
        cmd = rest[i + 1 :]
        if not cmd:
            return None
        if len(cmd) == 1:
            try:
                return shlex.split(cmd[0])
            except ValueError:
                return None
        return list(cmd)
    i = 0
    while i < len(rest):
        arg = rest[i]
        if arg == "--":
            i += 1
            break
        if arg in {"-u", "--user", "-g", "--group"}:
            i += 2
            continue
        if arg.startswith("-") and arg != "-":
            i += 1
            continue
        break
    inner = rest[i:]
    return inner if inner else None


def _strip_timeout_prefix(tokens: list[str]) -> list[str] | None:
    """Drop a leading `timeout` wrapper and return the inner command.

    `timeout [OPTION] DURATION COMMAND [ARG]...`: options are skipped
    (-s/--signal and -k/--kill-after take a value, attached or separate),
    then the first non-option token is the duration and the rest is the
    command. The duration must look like one (a number with an optional
    s/m/h/d suffix, or "inf"); otherwise the wrapper is unrecognised and
    None is returned. Returns None for a bare `timeout` with no bounded
    command.
    """
    rest = tokens[1:]
    i = 0
    while i < len(rest):
        arg = rest[i]
        if arg == "--":
            i += 1
            break
        if arg in {"-s", "--signal", "-k", "--kill-after"}:
            i += 2
            continue
        if arg.startswith("--signal=") or arg.startswith("--kill-after="):
            i += 1
            continue
        if arg.startswith("-") and arg != "-":
            i += 1
            continue
        break
    if i >= len(rest):
        return None
    duration = rest[i]
    if duration != "inf" and not _TIMEOUT_DURATION.match(duration):
        return None
    inner = rest[i + 1:]
    return inner if inner else None


_SHELL_VAR_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_SHELL_VAR_ASSIGN = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)(?:\[[^\]]*\])?\+?=.*$")
_PARAM_ASSIGN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?:\[[^\]]*\])?:?=")
_SHELL_FUNC_NAME = re.compile(r"^[A-Za-z0-9_.:-]+$")
_FUNC_DEF_HEAD = re.compile(r"^([A-Za-z0-9_.:-]+)\(\)")
_SIMPLE_VAR_REF = re.compile(
    r"\$(?:\{([A-Za-z_][A-Za-z0-9_]*)\}|([A-Za-z_][A-Za-z0-9_]*))"
)
_NON_LITERAL_ITEM_CHARS = frozenset("$`{}*?[]")
_MAX_LOOP_EXPANSIONS = 64


class _LoopState:
    __slots__ = ("stack", "defined_funcs", "has_nameref")

    def __init__(self) -> None:
        self.stack: list[tuple[str, tuple[str, ...] | None] | None] = []
        self.defined_funcs: set[str] = set()
        self.has_nameref: bool = False


def _invalidate_loop_var(
    stack: list[tuple[str, tuple[str, ...] | None] | None], name: str
) -> None:
    for idx, entry in enumerate(stack):
        if entry is not None and entry[0] == name:
            stack[idx] = (name, None)


def _invalidate_all_loop_vars(
    stack: list[tuple[str, tuple[str, ...] | None] | None],
) -> None:
    for idx, entry in enumerate(stack):
        if entry is not None:
            stack[idx] = (entry[0], None)


def _is_literal_loop_item(item: str) -> bool:
    return bool(item) and not item.startswith("-") and not any(
        ch in _NON_LITERAL_ITEM_CHARS for ch in item
    )


def _extract_defined_func(tokens: list[str]) -> str | None:
    if not tokens:
        return None
    if tokens[0] == "function" and len(tokens) >= 2:
        name = tokens[1].split("(", 1)[0].split("{", 1)[0]
        return name if _SHELL_FUNC_NAME.fullmatch(name) else None
    match = _FUNC_DEF_HEAD.match(tokens[0])
    if match:
        return match.group(1)
    if (
        len(tokens) >= 2
        and _SHELL_FUNC_NAME.fullmatch(tokens[0])
        and tokens[1].startswith("()")
    ):
        return tokens[0]
    return None


def _update_loop_stack(tokens: list[str], state: _LoopState) -> None:
    """Track active ``for VAR in <literal items>`` bindings across loop scopes."""
    if not tokens:
        return
    stack = state.stack
    if stack:
        for tok in tokens:
            for match in _PARAM_ASSIGN.finditer(tok):
                _invalidate_loop_var(stack, match.group(1))
                if state.has_nameref:
                    _invalidate_all_loop_vars(stack)
    # Strip shell control-flow prefixes (`do`, `then`, `if`, `{`, `!`, `time`),
    # pushing a loop frame for `while`/`until` before inspecting their condition.
    while tokens:
        first = tokens[0]
        if first in {"while", "until"}:
            stack.append(None)
            tokens = tokens[1:]
            continue
        if first in _KEYWORDS_WITH_BODY or first == "!":
            tokens = tokens[1:]
            continue
        if first == "case":
            for i, tok in enumerate(tokens[1:], start=1):
                if tok.endswith(")"):
                    tokens = tokens[i + 1 :]
                    break
            else:
                return
            continue
        if first.endswith(")") and not first.endswith("()"):
            tokens = tokens[1:]
            continue
        break
    if not tokens:
        return
    defined_func = _extract_defined_func(tokens)
    if defined_func is not None:
        state.defined_funcs.add(defined_func)
        return
    # Strip leading variable assignments (`IFS= read -r f`, `x=1 export f=...`)
    # and shell dispatch prefixes (`builtin`, `command`) while recording any
    # direct or nameref-mediated mutations they perform.
    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        match = _SHELL_VAR_ASSIGN.match(tok.lstrip("("))
        if match:
            _invalidate_loop_var(stack, match.group(1))
            if state.has_nameref:
                _invalidate_all_loop_vars(stack)
            idx += 1
            continue
        if tok in {"builtin", "command"}:
            idx += 1
            while idx < len(tokens) and tokens[idx].startswith("-"):
                if tokens[idx] == "--":
                    idx += 1
                    break
                idx += 1
            continue
        break
    if idx >= len(tokens):
        return
    tokens = tokens[idx:]
    head = tokens[0]
    if head == "for":
        if len(tokens) >= 2 and _SHELL_VAR_NAME.fullmatch(tokens[1]):
            # In bash, rebinding a loop variable overwrites any enclosing loop's
            # variable and does not restore it on `done`.
            _invalidate_loop_var(stack, tokens[1])
            if state.has_nameref:
                _invalidate_all_loop_vars(stack)
            if len(tokens) >= 4 and tokens[2] == "in":
                items = tuple(tokens[3:])
                if all(_is_literal_loop_item(item) for item in items):
                    stack.append((tokens[1], items))
                    return
            stack.append((tokens[1], None))
            return
        _invalidate_all_loop_vars(stack)
        stack.append(None)
        return
    if head == "select":
        if len(tokens) >= 2 and _SHELL_VAR_NAME.fullmatch(tokens[1]):
            _invalidate_loop_var(stack, tokens[1])
            if state.has_nameref:
                _invalidate_all_loop_vars(stack)
            stack.append((tokens[1], None))
            return
        stack.append(None)
        return
    if head == "done":
        if stack:
            stack.pop()
        return
    if head in _VAR_MUTATE_BUILTINS:
        flags_done = False
        has_nameref_flag = False
        for token in tokens[1:]:
            if not flags_done and token == "--":
                flags_done = True
                continue
            if not flags_done and token.startswith(("-", "+")) and len(token) > 1:
                if (
                    head in {"declare", "typeset", "local"}
                    and token.startswith("-")
                    and "n" in token[1:]
                ):
                    has_nameref_flag = True
                continue
            var_name = token.split("=", 1)[0].rstrip("+").split("[", 1)[0]
            if _SHELL_VAR_NAME.fullmatch(var_name):
                _invalidate_loop_var(stack, var_name)
        if has_nameref_flag:
            state.has_nameref = True
            _invalidate_all_loop_vars(stack)
        elif state.has_nameref:
            _invalidate_all_loop_vars(stack)
        return
    if not stack:
        return
    if (
        head in {"eval", "source", ".", "let"}
        or head.startswith("((")
        or head in state.defined_funcs
    ):
        _invalidate_all_loop_vars(stack)
        return
    if head in {"read", "mapfile", "readarray"}:
        bound_any = False
        for token in tokens[1:]:
            var_name = token.split("<", 1)[0].split(">", 1)[0].split("[", 1)[0]
            if _SHELL_VAR_NAME.fullmatch(var_name):
                _invalidate_loop_var(stack, var_name)
                bound_any = True
        if not bound_any:
            _invalidate_loop_var(stack, "REPLY" if head == "read" else "MAPFILE")
        if state.has_nameref:
            _invalidate_all_loop_vars(stack)
        return
    if head == "getopts":
        if len(tokens) >= 3 and _SHELL_VAR_NAME.fullmatch(tokens[2]):
            _invalidate_loop_var(stack, tokens[2])
        if state.has_nameref:
            _invalidate_all_loop_vars(stack)
        return
    if head == "printf":
        i = 1
        while i < len(tokens):
            tok = tokens[i]
            if tok == "--":
                break
            if tok == "-v" and i + 1 < len(tokens):
                var_name = tokens[i + 1].split("[", 1)[0]
                if _SHELL_VAR_NAME.fullmatch(var_name):
                    _invalidate_loop_var(stack, var_name)
                if state.has_nameref:
                    _invalidate_all_loop_vars(stack)
                i += 2
                continue
            if tok.startswith("-v") and len(tok) > 2:
                var_name = tok[2:].split("[", 1)[0]
                if _SHELL_VAR_NAME.fullmatch(var_name):
                    _invalidate_loop_var(stack, var_name)
                if state.has_nameref:
                    _invalidate_all_loop_vars(stack)
            i += 1
        return


def _active_loop_vars(
    stack: list[tuple[str, tuple[str, ...] | None] | None],
) -> dict[str, tuple[str, ...]]:
    active: dict[str, tuple[str, ...]] = {}
    for entry in stack:
        if entry is None:
            continue
        name, values = entry
        if values is None:
            active.pop(name, None)
        else:
            active[name] = values
    return active


def _expand_loop_vars(
    args: list[str], loop_vars: dict[str, tuple[str, ...]] | None
) -> list[str]:
    """Expand references to literal ``for``-loop variables into concrete values."""
    if not loop_vars:
        return args
    expanded: list[str] = []
    for raw in args:
        if "$" not in raw or "`" in raw:
            expanded.append(raw)
            continue
        matches = list(_SIMPLE_VAR_REF.finditer(raw))
        if not matches:
            expanded.append(raw)
            continue
        pieces: list[str] = []
        var_names: list[str] = []
        cursor = 0
        valid = True
        for match in matches:
            prefix = raw[cursor : match.start()]
            if "$" in prefix:
                valid = False
                break
            var_name = match.group(1) or match.group(2) or ""
            if var_name not in loop_vars:
                valid = False
                break
            pieces.append(prefix)
            var_names.append(var_name)
            cursor = match.end()
        suffix = raw[cursor:]
        if not valid or "$" in suffix:
            expanded.append(raw)
            continue
        pieces.append(suffix)
        total = 1
        for var_name in var_names:
            total *= len(loop_vars[var_name])
            if total > _MAX_LOOP_EXPANSIONS:
                valid = False
                break
        if not valid:
            expanded.append(raw)
            continue
        combos = [pieces[0]]
        for idx, var_name in enumerate(var_names):
            tail = pieces[idx + 1]
            values = loop_vars[var_name]
            combos = [base + val + tail for base in combos for val in values]
        expanded.extend(combos)
    return expanded


def _loop_keyword_tier(
    tokens: list[str],
    settings: Settings,
    loop_vars: dict[str, tuple[str, ...]] | None = None,
    _depth: int = 0,
) -> tuple[RiskLevel, str]:
    """Tier a segment that starts with shell grammar rather than a program.

    ``_split_segments`` cuts on ``;``/``|``/``&&``, so a loop arrives as
    ``for f in a b`` / ``do echo $f`` / ``done``. Those keywords are structure,
    not the program being run. Two rules keep that honest:

    * ``for``/``select`` only name a variable and a value list, so they are
      data (LOW). Reading the list as paths made every loop ask.
    * ``do``/``then``/``else``/``elif``/``{``/``!`` carry the real command, so
      the rest of the segment is tiered normally. ``do rm -rf $f`` stays HIGH.
    """
    keyword = tokens[0]
    rest = tokens[1:]
    if keyword in {"for", "select"} and len(rest) >= 3 and rest[1] == "in":
        credential = _credential_reason(" ".join(rest[2:]), rest[2:])
        if credential:
            return RiskLevel.MEDIUM, credential
    if keyword in _STRUCTURE_ONLY_KEYWORDS:
        return RiskLevel.LOW, f"shell keyword {keyword}"
    if keyword in _KEYWORDS_WITH_BODY:
        if not rest:
            return RiskLevel.LOW, f"shell keyword {keyword}"
        return _segment_tier(
            shlex.join(rest), settings, loop_vars=loop_vars, _depth=_depth + 1
        )
    return RiskLevel.LOW, f"shell keyword {keyword}"


def _var_mutate_tier(name: str, args: list[str]) -> tuple[RiskLevel, str]:
    """Tier `export`/`local`/`declare`/`typeset`/`readonly`/`unset`.

    Their operands are variable names and assignments, not file paths, so
    `export PATH="$PWD/bin:$PATH"` is a plain assignment (MEDIUM, audited),
    not a computed path. The rest of the command line is tiered segment by
    segment, so what runs after the export is judged on its own merits.
    Three shapes still ask: a bare listing form (`export` alone prints the
    whole environment, like bare `env`), a variable that changes how later
    commands execute (loader/startup/exec-hook variables), and operands
    that are not names/assignments (`export $(...)`, `export -f func`).
    """
    operands: list[str] = []
    flags_done = False
    for arg in args:
        if not flags_done and arg == "--":
            flags_done = True
            continue
        if not flags_done and len(arg) > 1 and arg[0] in "-+" and arg[1:].isalpha():
            if name != "unset" and (
                "f" in arg[1:]
                or "n" in arg[1:] and name in {"declare", "typeset", "local"}
            ):
                return (
                    RiskLevel.HIGH,
                    f"{name} {arg} exports a function or creates a nameref",
                )
            continue
        operands.append(arg)
    if name == "unset":
        # Removing a variable cannot inject anything, and bare `unset`
        # lists nothing (unlike bare `export`): both are plain mutation.
        for operand in operands:
            if _VAR_ASSIGN_ARG.match(operand) is None or "=" in operand:
                return (
                    RiskLevel.HIGH,
                    f"unset operand is not a variable name ({operand})",
                )
        return RiskLevel.MEDIUM, "unset removes a shell variable"
    if not operands:
        return (
            RiskLevel.HIGH,
            f"{name} lists the whole environment (may expose credentials)",
        )
    for operand in operands:
        match = _VAR_ASSIGN_ARG.match(operand)
        if match is None:
            return (
                RiskLevel.HIGH,
                f"{name} operand is not a variable assignment ({operand})",
            )
        if _is_dangerous_env_var(match.group(1)):
            return (
                RiskLevel.HIGH,
                f"setting {match.group(1)} changes how later commands execute",
            )
    return RiskLevel.MEDIUM, f"{name} sets a shell variable"


def _dangerous_assignment(tokens: list[str]) -> str | None:
    """The first leading `NAME=value` that changes how a command executes."""
    for token in tokens:
        match = _ENV_ASSIGN.match(token)
        if match is None:
            break
        name = token.split("=", 1)[0]
        if _is_dangerous_env_var(name):
            return name
    return None


def _strip_env_options(
    tokens: list[str],
) -> tuple[list[str], tuple[RiskLevel, str] | None, bool]:
    """Strip `env` options, leaving assignments and the inner command.

    Returns ``(rest, tier, chdir)``: ``tier`` is set when an option shape
    must ask outright (``-S`` splits a string into a command line, and an
    option this parser does not know could hide an assignment behind its
    argument), and ``chdir`` records ``-C``/``--chdir``, which moves where
    the inner command runs.
    """
    rest = list(tokens)
    chdir = False
    while rest:
        arg = rest[0]
        if arg == "--":
            rest.pop(0)
            break
        if arg in {"-i", "-", "--ignore-environment", "--null", "--debug"}:
            rest.pop(0)
            continue
        if arg in {"-u", "--unset", "-C", "--chdir", "-a", "--argv0"}:
            chdir = chdir or arg in {"-C", "--chdir"}
            rest.pop(0)
            if rest:
                rest.pop(0)
            continue
        if arg.startswith(("--unset=", "--chdir=", "--argv0=")):
            chdir = chdir or arg.startswith("--chdir=")
            rest.pop(0)
            continue
        if arg in {"-S", "--split-string"} or arg.startswith("--split-string="):
            return rest, (
                RiskLevel.HIGH,
                "env -S splits a string into a command line",
            ), chdir
        if arg.startswith(
            (
                "--block-signal",
                "--default-signal",
                "--ignore-signal",
                "--list-signal-handling",
            )
        ):
            rest.pop(0)
            continue
        if len(arg) > 1 and arg[0] == "-" and arg[1] != "-":
            # Short-option cluster: i/0/v take no argument; u/C/a take the
            # rest of the cluster or the next token; S is handled above.
            consumed_next = False
            unknown = False
            for index, char in enumerate(arg[1:], start=1):
                if char in "i0v":
                    continue
                if char in "uCa":
                    chdir = chdir or char == "C"
                    consumed_next = index == len(arg) - 1
                    break
                if char == "S":
                    return rest, (
                        RiskLevel.HIGH,
                        "env -S splits a string into a command line",
                    ), chdir
                unknown = True
                break
            if unknown:
                return rest, (
                    RiskLevel.HIGH,
                    f"env option {arg} is not a recognised env option",
                ), chdir
            rest.pop(0)
            if consumed_next and rest:
                rest.pop(0)
            continue
        if arg.startswith("--"):
            return rest, (
                RiskLevel.HIGH,
                f"env option {arg} is not a recognised env option",
            ), chdir
        break
    return rest, None, chdir


def _is_system_command(token: str, name: str) -> bool:
    """True for `name` itself or its system-path spelling (`/usr/bin/env`).

    Matching by basename alone would also match `./env` or `/tmp/env` — a
    local script that happens to share the name — and wave it through as
    the system tool. Only the bare name (resolved through PATH, like every
    other known command) and the system directories count; any other path
    spelling is tiered as an unrecognised program by `_path_wrapper_tier`.
    """
    return token == name or token in {f"/usr/bin/{name}", f"/bin/{name}"}


def _xargs_inner(tokens: list[str]) -> list[str] | None:
    """The command `xargs` runs, after its own options.

    Returns ``[]`` when there is no inner command (bare `xargs` defaults
    to `echo`) and ``None`` when an option shape is not recognised, so the
    inner command cannot be bounded. Short options that take a value
    (`-I`, `-n`, `-P`, ...) consume the rest of their cluster or the next
    token; `-e`/`-i`/`-l` take an attached value only.
    """
    args = tokens[1:]
    index = 0
    while index < len(args):
        arg = args[index]
        if arg == "--":
            index += 1
            break
        if arg in {"--help", "--version", "--show-limits"}:
            return []
        if arg.startswith("--"):
            option, attached, _ = arg.partition("=")
            if option in {
                "--null", "--open-tty", "--interactive", "--no-run-if-empty",
                "--verbose", "--exit",
            }:
                if attached:
                    return None
                index += 1
                continue
            if option in {
                "--arg-file", "--delimiter", "--max-lines", "--max-args",
                "--max-procs", "--max-chars", "--process-slot-var",
            }:
                if not attached and index + 1 >= len(args):
                    return None
                index += 1 if attached else 2
                continue
            if option in {"--eof", "--replace"}:
                index += 1
                continue
            return None
        if len(arg) > 1 and arg[0] == "-":
            consumed_next = False
            recognised = True
            for position, char in enumerate(arg[1:], start=1):
                if char in "0oprtx":
                    continue
                if char in "adEILnPsJRS":
                    consumed_next = position == len(arg) - 1
                    break
                if char in "eil":
                    break
                recognised = False
                break
            if not recognised:
                return None
            index += 2 if consumed_next else 1
            continue
        break
    return args[index:]


def _path_wrapper_tier(
    name: str,
    tokens: list[str],
    settings: Settings,
    loop_vars: dict[str, tuple[str, ...]] | None = None,
    _depth: int = 0,
) -> tuple[RiskLevel, str]:
    """Tier an `env`/`xargs` spelling at a non-system path (`./env`).

    That is some other program sharing the name, not the system tool, so
    it is never read-only: it runs audited (MEDIUM) at best, like any
    unrecognised program. The shapes that ask for the real tool still ask
    here — a dangerous assignment, a bare `env` listing the environment,
    and an inner command that tiers HIGH on its own.
    """
    if name == "env":
        rest, env_tier, _ = _strip_env_options(tokens[1:])
        if env_tier is not None:
            return env_tier
        dangerous = _dangerous_assignment(rest)
        if dangerous is not None:
            return (
                RiskLevel.HIGH,
                f"setting {dangerous} changes how later commands execute",
            )
        while rest and _ENV_ASSIGN.match(rest[0]):
            rest.pop(0)
        if not rest:
            return (
                RiskLevel.HIGH,
                f"bare {tokens[0]} may list the whole process environment "
                "(may expose credentials)",
            )
        inner = rest
    else:
        parsed = _xargs_inner(tokens)
        inner = parsed if parsed else []
    if inner:
        inner_level, inner_reason = _segment_tier(
            shlex.join(inner), settings, loop_vars=loop_vars, _depth=_depth + 1
        )
        if inner_level is RiskLevel.HIGH:
            return inner_level, inner_reason
    return (
        RiskLevel.MEDIUM,
        f"{tokens[0]} is not the system {name} command; audit it",
    )


def _segment_tier(
    segment: str,
    settings: Settings,
    loop_vars: dict[str, tuple[str, ...]] | None = None,
    _depth: int = 0,
) -> tuple[RiskLevel, str]:
    if _depth > 32:
        return RiskLevel.HIGH, "command nested too deeply to classify"
    # A heredoc body is code, not shell words: an apostrophe in a comment
    # would make shlex fail, and the body words would be tiered as paths.
    # Strip the body for tokenising and judge it on its own below; the
    # operator line stays, so the tier functions still see ``<<DELIM``.
    heredoc = _heredoc_parts(segment)
    segment_text = heredoc[0] if heredoc is not None else segment
    try:
        tokens = shlex.split(segment_text)
    except ValueError:
        return RiskLevel.HIGH, "unparseable command"
    if not tokens:
        return RiskLevel.LOW, "empty segment"
    dangerous = _dangerous_assignment(tokens)
    if dangerous is not None:
        return (
            RiskLevel.HIGH,
            f"setting {dangerous} changes how later commands execute",
        )
    while tokens and _ENV_ASSIGN.match(tokens[0]):
        tokens.pop(0)
    if not tokens:
        return RiskLevel.LOW, "environment assignment only"
    if tokens[0] in _TEST_COMMANDS:
        # `[ "$a" == $b ]` compares values. Its operands are variables, not
        # paths to resolve, so asking about them on every loop is pure noise —
        # `test` is already LOW for the same reason.
        return RiskLevel.LOW, "test is read-only"
    if tokens[0] in _LOOP_KEYWORDS:
        return _loop_keyword_tier(tokens, settings, loop_vars=loop_vars, _depth=_depth)
    # `command`/`builtin` and `env` are prefixes, and they compose:
    # `command env LD_PRELOAD=... ls` must reach the same dangerous-variable
    # check as plain `env LD_PRELOAD=... ls`, so strip them in a loop
    # rather than once each in a fixed order. `env` counts in its system
    # path spellings too (`/usr/bin/env`); a non-system path (`./env`) is
    # some other program and is tiered below, never waved through.
    env_chdir = False
    while tokens and (
        tokens[0] in {"command", "builtin"} or _is_system_command(tokens[0], "env")
    ):
        prefix = tokens.pop(0)
        if prefix in {"command", "builtin"}:
            if tokens and tokens[0] in {"-v", "-V"}:
                return RiskLevel.LOW, "command lookup"
            while tokens and tokens[0] in {"-p", "--"}:
                tokens.pop(0)
            if not tokens:
                return RiskLevel.LOW, "command lookup"
            continue
        tokens, env_tier, chdir = _strip_env_options(tokens)
        env_chdir = env_chdir or chdir
        if env_tier is not None:
            return env_tier
        dangerous = _dangerous_assignment(tokens)
        if dangerous is not None:
            return (
                RiskLevel.HIGH,
                f"setting {dangerous} changes how later commands execute",
            )
        while tokens and _ENV_ASSIGN.match(tokens[0]):
            tokens.pop(0)
        if not tokens:
            return RiskLevel.HIGH, "env lists the whole process environment (may expose credentials)"
    if env_chdir:
        # The inner command runs in a directory the boundary checks never
        # saw; tier it, but never below MEDIUM.
        inner_level, inner_reason = _segment_tier(
            shlex.join(tokens), settings, loop_vars=loop_vars, _depth=_depth + 1
        )
        if inner_level is RiskLevel.LOW:
            return RiskLevel.MEDIUM, "env -C changes where the command runs"
        return inner_level, inner_reason
    if tokens[0] in {"sudo", "doas", "su"}:
        # sudo/doas/su are a privilege prefix, not the work itself: tier the
        # inner command. `sudo git status` is LOW, `sudo rm -rf /` is HIGH.
        inner = _strip_privilege_prefix(tokens)
        if inner is None:
            return RiskLevel.HIGH, f"{tokens[0]} with no bounded command escalates privileges"
        return _segment_tier(
            shlex.join(inner), settings, loop_vars=loop_vars, _depth=_depth + 1
        )
    if tokens[0] == "timeout":
        # timeout is a time-box wrapper, not the work itself: tier the inner
        # command. `timeout 160 python -m pytest` is LOW; `timeout 10 rm -rf /`
        # is HIGH.
        inner = _strip_timeout_prefix(tokens)
        if inner is None:
            return RiskLevel.HIGH, "timeout with no bounded command"
        return _segment_tier(
            shlex.join(inner), settings, loop_vars=loop_vars, _depth=_depth + 1
        )
    if _is_system_command(tokens[0], "xargs"):
        # xargs runs the command after its options, so tier that command:
        # `xargs ls` is a read, `xargs env LD_PRELOAD=... ls` asks like the
        # plain spelling. Bare xargs defaults to `echo`.
        inner = _xargs_inner(tokens)
        if inner is None:
            return (
                RiskLevel.HIGH,
                "xargs option is not recognised, so its inner command "
                "cannot be bounded",
            )
        if not inner:
            return RiskLevel.LOW, "xargs is read-only"
        return _segment_tier(
            shlex.join(inner), settings, loop_vars=loop_vars, _depth=_depth + 1
        )
    if tokens[0] in {"eval", "exec"} | _PRIVILEGE_TOOLS:
        return RiskLevel.HIGH, f"{tokens[0]} escalates privileges"
    name = PurePath(tokens[0]).name
    args = tokens[1:]
    # A shell `-c` string is a command line, not a script filename or a path
    # argument: tier what is inside it before the boundary path check can
    # read `bash -lc 'ls $HOME'` as a computed path. The helper still runs
    # the boundary checks that apply to the wrapper itself.
    shell_inline = _shell_inline_tier(name, args, segment, settings, _depth)
    if shell_inline is not None:
        return shell_inline
    # An unsafe git global option outranks the read-only verdict: `-c` injects
    # config (e.g. core.fsmonitor, which `git status` executes) and the
    # --git-dir/--work-tree family relocates the repository, so neither the
    # verb nor the scope check can make the command safe.
    if name == "git":
        unsafe = _git_unsafe_option(args)
        if unsafe is not None:
            return (
                RiskLevel.HIGH,
                f"git global option {unsafe} injects configuration or relocates the repository",
            )
    # A read-only git form stays low even when it names another repository with
    # `-C`, but only once that directory is inside a trusted root: a repository
    # outside the workspace is not something a silent run should inspect.
    if name == "git" and _reinterpreted_safe(name, args):
        scope = _git_scope_option(args)
        if scope is not None and _outside_path_reason(_expand_loop_vars([scope], loop_vars), settings) is not None:
            return (
                RiskLevel.MEDIUM,
                f"git inspects a repository outside the workspace ({scope})",
            )
        return RiskLevel.LOW, "git read-only form"
    var_tier: tuple[RiskLevel, str] | None = None
    if name in _VAR_MUTATE_BUILTINS:
        var_tier = _var_mutate_tier(name, args)
        if var_tier[0] is RiskLevel.HIGH:
            return var_tier
    py_compile_tier = _py_compile_tier(
        name, args, segment, settings, loop_vars=loop_vars
    )
    if py_compile_tier is not None and py_compile_tier[0] is RiskLevel.HIGH:
        return py_compile_tier
    # An `env`/`xargs` name reaching here is a non-system path spelling
    # (`./env`): the system spellings were consumed as wrappers above.
    wrapper_tier: tuple[RiskLevel, str] | None = None
    if name in {"env", "xargs"}:
        wrapper_tier = _path_wrapper_tier(
            name, tokens, settings, loop_vars=loop_vars, _depth=_depth
        )
        if wrapper_tier[0] is RiskLevel.HIGH:
            return wrapper_tier
    level, boundary = _boundary_reason(name, args, segment, settings, loop_vars=loop_vars)
    if boundary:
        return level, boundary
    if var_tier is not None:
        return var_tier
    if wrapper_tier is not None:
        return wrapper_tier
    if _is_headless_local_render(name, args, settings):
        return RiskLevel.MEDIUM, f"{name} renders a local file in headless mode"
    if name == "printenv" and not args:
        return RiskLevel.HIGH, "printenv lists the whole process environment (may expose credentials)"
    if name in _SAFE_COMMANDS:
        return RiskLevel.LOW, f"{name} is read-only"
    if name in {"python", "python3", "node", "bash", "sh", "zsh", "perl", "ruby", "php"}:
        if _reinterpreted_safe(name, args):
            return RiskLevel.LOW, f"{name} read-only form"
        if py_compile_tier is not None:
            return py_compile_tier
        if heredoc is not None:
            script = next((arg for arg in args if not arg.startswith("-")), None)
            if (
                script is not None
                and script.startswith("<<")
                and "\n" not in segment_text.strip()
            ):
                if name in {"python", "python3"} and _python_heredoc_is_read_only(heredoc, settings):
                    return RiskLevel.LOW, f"{name} heredoc read-only query"
                return RiskLevel.HIGH, _summarize_heredoc_script(name, heredoc[1])
        return _script_tier(name, args, settings)
    dev_tier = _dev_tool_tier(name, args, settings)
    if dev_tier is not None and not (
        name in _SAFE_REINTERPRETED and _reinterpreted_safe(name, args)
    ):
        return dev_tier
    if name in _SAFE_REINTERPRETED:
        if _reinterpreted_safe(name, args):
            return RiskLevel.LOW, f"{name} read-only form"
        return _write_tier(name, args)
    handler = _TIER_HANDLERS.get(name)
    if handler is not None:
        return handler(args)
    if name in _MUTATING_COMMANDS:
        return _write_tier(name, args)
    if name in _READ_ONLY_COMMANDS:
        return RiskLevel.LOW, f"{name} is read-only"
    if name in _DESTRUCTIVE_TOOLS:
        return RiskLevel.HIGH, f"{name} is destructive"
    # An unrecognised executable inside the workspace is reviewable, not
    # automatically a human approval: it runs with the shell tool's cwd and the
    # boundary checks above found no destructive/credential/outbound path.
    return RiskLevel.MEDIUM, f"unrecognised command ({name}) in the workspace; audit it"


def _redirect_is_bounded(text: str, settings: Settings) -> bool:
    """True when every file redirect target is inside a trusted root or /tmp.

    A normal `pytest > /tmp/out` is a MEDIUM write; `echo x > /etc/hosts` is
    not. The shell tool does not sandbox redirects, so the target is checked
    explicitly rather than treating every redirect as arbitrary code.
    """
    roots = [settings.root.resolve()]
    roots.extend(settings.resolve(p).resolve() for p in settings.security.allowed_roots)
    roots.append(settings.resolve(settings.paths.workspaces).resolve())
    roots.extend(_git_worktree_roots(settings))
    for raw in _redirect_targets(text):
        target = raw.strip("'\"")
        if not target or target.startswith("&"):
            continue  # fd duplication, e.g. 2>&1
        if "$" in target or "`" in target:
            return False  # the target is computed at run time
        path = Path(target).expanduser()
        if not path.is_absolute():
            path = settings.root / path
        try:
            resolved = path.resolve()
        except (OSError, RuntimeError, ValueError):
            return False
        if resolved == Path("/dev/null"):
            continue
        tmp_root = Path("/tmp").resolve()
        if resolved == tmp_root or tmp_root in resolved.parents:
            continue
        if any(resolved == root or root in resolved.parents for root in roots):
            continue
        return False
    return True


def assess_command(command: str, settings: Settings) -> tuple[RiskLevel, RiskReason]:
    """Return ``(risk, reason)`` for one shell command line.

    Every HIGH outcome is tagged ``trustable=False`` here, at the classifier
    boundary. New HIGH reasons cannot silently become grantable or reviewable by
    changing their wording.
    """
    risk, reason = _assess_command(command, settings)
    return risk, RiskReason(reason, trustable=risk is not RiskLevel.HIGH)


def _assess_command(
    command: str, settings: Settings, _depth: int = 0
) -> tuple[RiskLevel, str]:
    """Classify one shell command line before the trust flag is attached."""
    if _depth > 32:
        return RiskLevel.HIGH, "command nested too deeply to classify"
    shell = settings.security
    if not shell.shell_enabled:
        return RiskLevel.HIGH, "shell disabled by security.shell_enabled"
    if shell.shell_mode == "off":
        return RiskLevel.LOW, "shell policy off"
    if shell.shell_mode == "manual":
        return RiskLevel.HIGH, "shell policy manual: every command asks"
    text = _strip_devnull(str(command or ""))
    if not text.strip():
        return RiskLevel.LOW, "empty command"
    denial = _hardline(text)
    if denial:
        return RiskLevel.HIGH, f"hardline blocklist: {denial}"
    # A substitution runs its inner command, so it is only as safe as that
    # inner command. Read-only inner work (e.g. $(gh repo view ...)) does not
    # ask; a write or destructive inner command still does. A MEDIUM inner
    # command sets the floor below; the outer command is tiered after it.
    sub = _substitution_tier(text, settings, _depth)
    if sub is not None and sub[0] is RiskLevel.HIGH:
        return sub
    sub_floor = sub[0] if sub is not None else RiskLevel.LOW
    sub_reason = sub[1] if sub is not None else ""
    has_redirect = _has_redirect(text)
    if has_redirect:
        for raw in _redirect_targets(text):
            name = PurePath(raw.strip("'\"")).name.lower()
            if name in _SELF_MODIFY_NAMES or name in _SECRET_FILE_NAMES or name.endswith(
                _SENSITIVE_SUFFIXES
            ):
                return RiskLevel.HIGH, f"redirection writes a protected file ({name})"
        if not _redirect_is_bounded(text, settings):
            return RiskLevel.HIGH, "redirection outside allowed roots"
    segments = _split_segments(text)
    decision: tuple[RiskLevel, str] = (RiskLevel.LOW, "read-only command line")
    if sub_floor is RiskLevel.MEDIUM:
        decision = (RiskLevel.MEDIUM, sub_reason)
    loop_state = _LoopState()
    for segment in segments:
        heredoc = _heredoc_parts(segment)
        segment_text = heredoc[0] if heredoc is not None else segment
        try:
            words = shlex.split(segment_text)
        except ValueError:
            words = []
            loop_state.stack.clear()
        _update_loop_stack(words, loop_state)
        while words and words[0] in _KEYWORDS_WITH_BODY:
            words.pop(0)
        loop_vars = _active_loop_vars(loop_state.stack)
        if words and PurePath(words[0]).name == "cd" and len(words) > 1:
            outside = _outside_path_reason(
                _expand_loop_vars(words[1:2], loop_vars), settings
            )
            if outside:
                return RiskLevel.HIGH, outside
        tier, reason = _segment_tier(
            segment, settings, loop_vars=loop_vars, _depth=_depth
        )
        if tier is RiskLevel.HIGH:
            return RiskLevel.HIGH, reason
        if tier is RiskLevel.MEDIUM:
            decision = (RiskLevel.MEDIUM, reason)
        elif decision[1] == "read-only command line":
            decision = (RiskLevel.LOW, reason)
    if has_redirect and decision[0] is RiskLevel.LOW:
        decision = (RiskLevel.MEDIUM, "bounded redirection")
    return decision


def card_reason(command: str, settings: Settings | None = None) -> str:
    """Explain a stored command on an approval card without altering policy.

    Older approval rows carry only the generic "high-risk action" reason. The
    literal command shown on the card is enough to name a specific risk using
    the same classifier, so the operator can see what they are authorising.

    ``settings`` is the live configuration the call was actually gated with.
    Defaulting to ``Settings()`` here would explain the command under default
    policy and could print a reason the gate never used.
    """
    text = str(command or "").strip()
    if not text:
        return "no command text was stored for this approval"
    try:
        live = settings if settings is not None else Settings.load()
        return assess_command(text, live)[1]
    except Exception:  # noqa: BLE001 - card copy must never break presentation
        return "the command was classified high risk by the shell policy"
