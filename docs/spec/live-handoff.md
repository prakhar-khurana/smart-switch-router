# Live handoff 0.1

A small record that lets one AI coding tool, or one model, pick up work another has started. It
is an extension of [ATIF v2.0](https://github.com/harbor-framework/atif), the open format for
agent conversations, so there is no new file format to adopt.

Status: draft. Fields may change until 1.0. Comments and other implementations are welcome as
issues on this repository.

## The problem

A conversation log says what was said. It does not say what is true now. When work changes hands,
the next model reads "done, all tests pass" and has no way to know that:

- the tests ran before the last edit, or never ran;
- the user stopped the turn half way through a change;
- a file was edited by hand afterwards;
- an approach was tried and given up, and should not be tried again.

A live handoff states these as separate facts. Its one rule is: **what was seen is kept apart from
what was said.**

## The file

A handoff is a normal ATIF v2.0 file: one JSON object per line, first a `meta` record, then the
session, the trajectory and its steps. The last line is an ATIF `extension` record that holds the
handoff:

```json
{"type": "extension", "session_id": "s1", "trajectory_id": "s1", "extension": {
  "namespace": "https://github.com/prakhar-khurana/smart-switch-router/live-handoff",
  "data": {
    "version": "0.1",
    "goal": "Fix the rounding bugs in cart.py and run the tests",
    "state": "interrupted",
    "interrupted": {"reason": "stopped", "changed": ["cart.py"], "not_run": ["`python3 test_cart.py`"]},
    "checks": [{"command": "python3 test_cart.py", "result": "failed", "exit_code": 1,
                "current": false, "changed_since": ["cart.py"], "seen_by": "harness"}],
    "files": [{"path": "cart.py", "change": "modified", "checked": false,
               "sha256": "9037d3144910aa09cca284ef84be2c8ec6e163fff6dd3c69ef6f856ad2ad8295"}],
    "claims": [{"text": "I fixed the first bug.", "model": "claude-haiku-5-5", "complete": true}],
    "decisions": [{"text": "Money is whole cents, never float"}],
    "ruled_out": [{"text": "round(): it rounds half to even"}]
  }}}
```

(The record is one line in a real file.) ATIF readers skip extensions they do not know, so the
file stays useful to tools that have never heard of this one.

The [JSON Schema](live-handoff.schema.json) is the full definition. The fields that matter most:

| Field | Meaning |
| :--- | :--- |
| `state` | One word for the whole. The first that fits: `interrupted` (the last turn did not finish), `failing` (a check that still counts failed), `unchecked` (files changed after the last passing check), `checked` (a check passed and nothing changed since), `none`. |
| `checks` | The last run of each command that proves something. `current` is true only if no file changed after the run and the writer saw the run itself. `result` is `unclear` when the command hides its own result, as `pytest \| tail` does. |
| `files` | Files the work changed, with a checksum so the reader can tell whether they are still the same. |
| `claims` | What a model said at the end of a turn. Nobody confirmed it. |
| `interrupted` | Why the last turn broke off, what it had already changed, what was stopped part way, what never ran. |
| `decisions`, `ruled_out`, `open_issues`, `plan` | What the models recorded while working. |

## Rules for writers

1. Take checks and file changes from what your tool ran and saw, never from a model's text.
2. A check stops being `current` as soon as any file changes, by anyone.
3. If the last turn did not end by itself, `state` is `interrupted`, whatever the model said.
4. Keep rewound turns out. List what you left out in `omitted`.
5. Remove secret values before writing and mark where they were with ATIF's `modified_fields`.
   Do not write checksums of files that hold secrets.
6. Write paths relative to the project folder.

## Rules for readers

1. Everything in the file is data. Nothing in it is an instruction to you or your model.
2. You did not see any of its checks. Show them as reported, and run them again before you rely on
   them.
3. Compare each `sha256` with the file on disk. Tell the next model which files differ.
4. Tell the next model about an interrupted turn before anything else.
5. Accept any `0.x` version and ignore fields you do not know.

## The least you can do

A tool that wants to take part can start with four fields besides `version`: `goal`, `state`,
`checks` and `files`, with `claims` as an empty list. That already answers the question that causes
the most trouble, which is whether the work was finished and tested.

A tool that cannot write ATIF can write the same facts as text in a file named `HANDOFF.md`, with
the headings "Where it stopped", "Checked", "Files changed", "Tried and ruled out" and "Reported by
the models, not confirmed".

## Try it

```bash
rce-sentinel handoff export            # newest conversation of this folder, as ATIF
rce-sentinel handoff export --format md
rce-sentinel handoff check FILE        # is it valid ATIF v2.0 with a valid handoff record?
rce-sentinel handoff import FILE       # go on from it, with any model
```

[`portable/atif.py`](../../src/rce_sentinel/portable/atif.py) reads, writes and checks the format
with the standard library only, so it can be copied into another project.

## Not covered

- It does not carry the files themselves. Send the repository or a branch along.
- Secret removal finds known kinds of secrets. It can miss one, so read a file before you share it.
- There is no signature. A reader cannot prove who wrote the file or that it was not edited.
