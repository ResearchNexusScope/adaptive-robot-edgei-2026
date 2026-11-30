# Heap snapshot archive (metadata only)

These files are Chrome DevTools heap snapshots from the user's browser session.
They are **not** conversation transcripts and were **not** used to reconstruct chat.

## Files

| File | Size | Modified |
|---|---:|---|
| `Heap-20261130T220244.heapsnapshot` | 127,285,857 bytes | 2026-11-30 22:02:50 |
| `Heap-20261130T220410.heapsnapshot` | not measured here | 2026-11-30 22:04:10 |
| `HeapSnapshot-strings-20261130T215916.json` | 10,012,020 bytes | 2026-11-30 21:59:20 |

## What the strings snapshot contains

`HeapSnapshot-strings-20261130T215916.json` is a JSON array of 63,647 strings.
It is mostly browser/UI/SDK identifiers and assets: DOM class names, SVG paths,
CSS, fetch URLs, internal message keys, and other browser-memory strings.

Keyword counts (case-insensitive substring matches):
- `assistant`: 629
- `user`: 460
- `beetle`: 284
- `liquid`: 6
- `mpc`: 21
- `conversation`: 23
- `govind`: 2

These are **not evidence of a conversation transcript**. The matching strings are
DOM keys, SDK strings, commit messages, and UI labels, not ordered chat messages.
No attempt was made to reconstruct a conversation or "banter" from them.

## What is NOT in this archive

- No full heap snapshot JSON (127 MB) is stored.
- No conversation text, user prompt, or assistant reply was reconstructed.
- No heap-snapshot-derived claim is treated as verified hardware or software
  behaviour.

## If you want memory analysis

Open the `.heapsnapshot` in Chrome DevTools -> Memory -> Load snapshot. Compare
retained size, detached nodes, constructor counts, and allocation stacks. Export a
small summary if you want it turned into Markdown.
