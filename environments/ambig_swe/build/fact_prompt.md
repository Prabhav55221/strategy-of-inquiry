You are building a test case for an agent that gathers information before fixing a GitHub issue.

The agent sees only the SHORT SUMMARY below. It can (a) ask the issue author, who knows everything in the ORIGINAL ISSUE, and (b) read the repository's code. List the facts it needs, split by who can give them.

## SHORT SUMMARY (what the agent sees)
{{SUMMARY}}

## ORIGINAL ISSUE (what the author knows)
{{ISSUE}}

## ANNOTATED MISSING INFORMATION (noisy hints, may be incomplete or irrelevant)
{{MISSING}}

## THE FIX (hidden from the agent; use it only to judge what matters)
```diff
{{PATCH}}
```

## CODE BEFORE THE FIX: `{{FILE}}` (numbered lines; the agent can read this file)
```
{{CODE}}
```

## What to return

**user_facts**: facts stated in the ORIGINAL ISSUE but not in the SHORT SUMMARY that would change the code someone writes (expected behavior, the exact failing input, the error message, the desired API, version or config). Skip background, motivation, and anything the code itself shows.
- `text`: one self-contained sentence.
- `quote`: a short verbatim span copied exactly from the ORIGINAL ISSUE that states it.

**code_facts**: facts visible in the code above (before the fix) that someone needs to write the fix, and that neither the SHORT SUMMARY nor the ORIGINAL ISSUE states (e.g. what a function currently does, a default value, which argument is ignored, where a value is computed).
- `text`: one self-contained sentence.
- `start`, `end`: the line numbers (inclusive, at most 30 lines apart) where the fact is visible.
- `quote`: a short verbatim span copied exactly from those lines.

Rules:
- At most 6 of each. Fewer is fine. Prefer facts the fix depends on.
- Never state what the fix does; describe the situation before it.
- A fact belongs to exactly one list.

Return JSON only: {"user_facts": [{"text": ..., "quote": ...}], "code_facts": [{"text": ..., "start": ..., "end": ..., "quote": ...}]}
