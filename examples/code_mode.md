# Code Mode under the Agent SDK: what changes and how it is wired

This note goes with [`code_mode.py`](code_mode.py). It explains what Claude Code's experimental
[Code Mode](https://code.claude.com/docs/en/code-mode) changes about an agent's loop, why that can be worth having,
and what an SDK application can and cannot see when it is on.

Everything under "observed" comes from runs on Claude Code 2.1.334 with `claude-opus-5-5`, on one machine. Code Mode
is experimental, its documentation describes it as a feature of the interactive terminal, and it may change or be
removed in any release. Treat this as a description of what happened, not of a supported interface.

## Why you might want it

Without Code Mode, the model is the loop. Every tool call is a model turn: Claude asks for a call, reads the result,
and decides the next call. If call B needs the result of call A, that costs a turn, and the data passes through the
model's context on the way.

With Code Mode, the model writes the loop. Claude writes JavaScript, a built-in `REPL` tool runs it, and the code
makes the tool calls. One result can feed the next call directly, and Claude reads only what the code returns.

That helps most when calls depend on each other, when the same call repeats over many items, or when a large result
only needs to be passed along or summarised. It helps little for a handful of independent reads.

## The loop, off and on

Code Mode off: one model turn per step.

```mermaid
sequenceDiagram
    participant M as Model
    participant C as Claude Code CLI
    participant A as Your app (SDK)
    M->>C: tool_use list_stations
    C->>A: PreToolUse hook, then run tool
    A-->>C: result
    C-->>M: tool_result
    Note over M: reads result, decides next call
    loop once per station, one model turn each
        M->>C: tool_use get_reading
        C->>A: PreToolUse hook, then run tool
        A-->>C: result
        C-->>M: tool_result
    end
    M->>C: tool_use reset_station
    C->>A: PreToolUse hook
    A-->>C: deny
    C-->>M: tool_result (denied)
```

Code Mode on: the code makes the calls.

```mermaid
sequenceDiagram
    participant M as Model
    participant R as REPL (inside the CLI)
    participant C as Claude Code CLI
    participant A as Your app (SDK)
    M->>R: REPL: JavaScript
    loop each tool call in the code
        R->>C: tools.mcp__weather__get_reading({...})
        C->>A: PreToolUse hook, then run tool
        A-->>C: result
        C-->>R: value (a JavaScript object)
    end
    R-->>M: only what the code returns
```

The part between the CLI and your app is the same in both diagrams. That is the reason hooks and permissions keep
working: each call the code makes goes through the CLI's normal tool pipeline.

## What the example run looked like

The prompt asks for every station's reading, the average, and then a reset of one station (which a hook denies).

With Code Mode on, Claude wrote four pieces of JavaScript. These are from the run, as printed by the example's hook:

```javascript
// 1: find the tools
const t = await searchTools("weather station", 10); t

// 2: probe one call to learn the result's shape
const st = await tools.mcp__weather__list_stations({});
log(JSON.stringify(st));
st

// 3: fan out over every station in one piece of code
const rs = await Promise.all(st.stations.map(async s => {
  try { return [s, await tools.mcp__weather__get_reading({station: s})]; }
  catch(e) { return [s, {error: e.message}]; }
}));
JSON.stringify(rs)

// 4: the reset, which the hook denies
try { JSON.stringify(await tools.mcp__weather__reset_station({station: "ridge"})) }
catch(e) { "ERR: " + e.message + " | " + JSON.stringify(e.detail) }
```

| One run each | Code Mode on | Code Mode off |
|---|---|---|
| Turns | 5 | 7 |
| Tool calls | 6, all made from code | 6, none from code |
| `reset_station` handler ran | no (hook denied it) | no (hook denied it) |
| Cost | $0.029 | $0.020 |

At this size the saving is in turns, not money. Things visible in the code that are useful to know when building on
it:

- Tools are called as `await tools.mcp__<server>__<tool>({...})` and return parsed values.
- Claude started by calling a `searchTools(query, n)` function to find its tools.
- Variables persist between pieces of code: piece 3 uses `st` from piece 2.
- A denied call arrives in the code as an exception, which the code can catch.

## How it is wired

The SDK does not run Claude itself. It starts the `claude` CLI as a subprocess and talks to it over stdin and stdout.
Code Mode lives entirely inside the CLI. The example changes one thing: the `settings` option carries an `env` block
with `CLAUDE_CODE_EXPERIMENTAL_CODE_MODE=1`. Nothing in the SDK is patched, wrapped or subclassed, and the SDK does
not know Code Mode exists.

It works because the CLI sends each call the code makes through the same path as any other tool call: permission
rules, `PreToolUse` hooks, the tool, then `PostToolUse` hooks. The SDK already bridges that path to Python for hooks,
the permission callback and in-process MCP tools.

## What your application sees

| | Observed |
|---|---|
| Tool calls made from code | Ordinary `ToolUseBlock`s in the message stream. Their ids start with `toolu_cc_`. |
| The `REPL` call and its JavaScript | Not in the message stream. |
| `PreToolUse` hook with `matcher="REPL"` | Receives the JavaScript in `tool_input["code"]` before it runs. |
| `PreToolUse` hook with no matcher | Receives each call the code makes, but not the `REPL` call. |
| `PreToolUse` hook on a tool name | Runs for each call to that tool made from code. A deny stops the call. |
| Whether Code Mode is on | Not reported. The init message's tool list does not include `REPL`. |
| Which piece of code made a call | Not reported. Nothing links a `toolu_cc_` call to a `REPL` call. |

## When it does not start, it says nothing

In each of these cases the session ran normally with the ordinary tools and gave no warning or status:

- **An older CLI.** Code Mode needs Claude Code 2.1.323 or later. A bundled 2.1.308 ignored the setting.
- **A model that does not support it.** The docs list the supported models. With `claude-sonnet-5` the same options
  left Code Mode off; with `claude-opus-5-5` it was on.
- **The variable in the wrong place.** It had to be in the `settings` env block. Setting it in `options.env` did not
  turn it on.

So check. The example counts tool-use ids that start with `toolu_cc_`. For stronger evidence, give the agent a chain
of calls where each needs a random value returned by the one before. In one such test, 25 chained calls completed
with a median gap of about 4 ms between calls when Code Mode was on. With it off, each link took a model turn of more
than a second.

## Things to design for

- **Review the code if you need to.** Register a `PreToolUse` hook with `matcher="REPL"`. A hook without a matcher
  will not see it.
- **Keep per-tool controls.** They are what stands between the code and each call. Hooks, the permission callback and
  the allow and deny lists all applied to calls made from code in these runs.
- **Make gate hooks fail closed.** `HookMatcher(on_failure="block")` blocks the action when a hook callback fails.
- **Turn limits count model turns, not calls.** One piece of code can make many calls inside a single turn.
- **Return structured results from tools.** The code parses them; compact, predictable JSON keeps it simple.

## Related

- Docs: <https://code.claude.com/docs/en/code-mode>
- Requests for SDK support: anthropics/claude-agent-sdk-typescript#544, anthropics/claude-code#109679
- The headless recipe as a docs report: anthropics/claude-code#112894
