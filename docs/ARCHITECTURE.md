# Agentic Diagramming System — Architecture

This is the document `diagram_agent`'s own docstrings cite as "the architecture
doc" (`§2/§3/§4/§5/§9`, `D1`–`D4`, `Fig. 2/3/4`) but which, until now, did not
exist in the repository. Section numbers below were chosen to match those
existing citations exactly, so every dangling reference in the code now
resolves here.

This describes the system **as the code currently behaves**, not as intended.
Where a stated guarantee doesn't fully hold, that's noted inline rather than
repeated as fact. Known gaps and improvement ideas live in §10, kept separate
so this document stays a map of the logic, not a bug tracker.

## §1 Overview

`diagram_agent` is a Google ADK multi-agent system that turns a user's request
— text, or text plus an attached diagram image — into Mermaid or Draw.io
diagram source, backed by a company "knowledge agent" reached over A2A for
architecture facts it doesn't already have.

The governing design principle, stated repeatedly across the codebase's own
docstrings: **AI classifies and generates; code enforces guarantees.** An
earlier design had one coordinator `LlmAgent` holding every capability as a
tool, steered by prose instructions — and the prose recipes kept getting
violated under multi-turn pressure. The current design narrows every LLM call
to either (a) a typed classification/generation the model is good at, or (b)
free-text content that gets judged/sanitized in plain Python immediately
after. Nothing downstream trusts an LLM to have followed an instruction it
could instead be prevented from violating.

```mermaid
flowchart TB
    subgraph adk["diagram_agent (App, agent.py)"]
        router["RecipeRouter\n(orchestrator.py)"]
        router --> classifiers["route_classifier / plan_classifier"]
        router --> pipelines["inline / grounded / transcriber\npipelines (AgentTool)"]
        router --> advisor["advisor (plan mode)"]
        router --> responder["respond"]
    end
    pipelines -->|A2A| knowledge["remote knowledge agent\n(mock_knowledge_agent, separate process)"]
    advisor -->|A2A| knowledge
    user(("User turn\ntext + optional image")) --> router
    router --> user
```

### Agent inventory

| Agent | Builder | Model constant | Temp | Output schema | `output_key` |
|---|---|---|---|---|---|
| `route_classifier` | `orchestrator.py:209` | `CLASSIFIER_MODEL` (`orchestrator.py:40`) | 0 | `RouteDecision` | `ROUTE_DECISION` |
| `plan_classifier` | `orchestrator.py:272` | `CLASSIFIER_MODEL` | 0 | `PlanTurnDecision` | `PLAN_DECISION` |
| `respond` | `orchestrator.py:304` | `RESPONDER_MODEL` (`orchestrator.py:41`) | 0 | — | — |
| `advisor` | `advisor.py:97` | `ADVISOR_MODEL` (`advisor.py:21`) | **0.4** (`advisor.py:30`) | `AdvisorTurn` | `ADVISOR_OUTCOME` |
| `generate` | `generate.py:287` | `GENERATE_MODEL` (`generate.py:17`) | 0, escalates to 0.2/0.4 on repair retry | — | `GENERATED_CANDIDATE` |
| `validate` | `validate.py:314` | `VALIDATE_MODEL` (`validate.py:25`) | 0 | `ValidationResult` | `VALIDATION_RESULT` |
| `ground` | `grounded_generation.py:47` | `GROUND_MODEL` (`grounded_generation.py:19`) | 0 | — | `GROUNDING_CONTEXT` |
| `image_transcriber` | `image_transcriber.py:63` | `IMAGE_TRANSCRIBE_MODEL` (`image_transcriber.py:23`, env-overridable) | 0 | — | — |

All eight are `LiteLlm(model="ollama_chat/gemma3:12b")` today except
`image_transcriber`, which defaults to `ollama_chat/gemma3` (no `:12b` tag) —
a different local pull despite its own docstring's claim of matching
everything else (`image_transcriber.py:13`).

Code-only agents (no LLM call of their own): `RecipeRouter`
(`orchestrator.py:320`, the root agent), `LoopExitGate` (`validate.py:400`),
`RepairLoop` / `SequentialPipeline` (`workflow_agents.py`), and the external
`remote_knowledge_agent` — a `RemoteA2aAgent` (`knowledge_connector.py:26`)
pointing at whatever process serves `KNOWLEDGE_AGENT_A2A_URL`
(`mock_knowledge_agent` locally).

## §2 Orchestration & routing

The root agent is `RecipeRouter` (`orchestrator.py:320`), a custom `BaseAgent`
— not a stock `LlmAgent` — because the previous coordinator-with-tools design
let the model silently ignore its routing instructions. `RecipeRouter` runs a
small classifier to get a *typed* decision, then dispatches that decision with
plain `if`/`match` code. The model can misclassify; it cannot mis-route once
classified, because routing is no longer its job.

`_run_async_impl` (`orchestrator.py:339-359`) is a two-branch entry point,
checked on every turn:

```mermaid
flowchart TD
    start(["Turn starts"]) --> check{"state.mode == 'plan'?"}
    check -- yes --> planclf["plan_classifier\n(PlanTurnDecision)"]
    planclf --> dispatchplan["_dispatch_plan\n(§7)"]
    check -- no --> routeclf["route_classifier\n(RouteDecision)"]
    routeclf --> dispatchmain["_dispatch_main\n(§4)"]
```

While `MODE == "plan"`, the route classifier is **structurally unreachable** —
not by convention, by code path. This is the system's answer to the same
"model ignores the instruction" failure the whole redesign was built to
avoid, applied to mode-switching specifically.

## §3 Session state

Every key `diagram_agent` reads or writes lives in `state_keys.py:1-29`:

| Key | Constant | Written by | Read by | Lifecycle |
|---|---|---|---|---|
| `current_format` | `CURRENT_FORMAT` | `_dispatch_main` (`orchestrator.py:395`) | `generate.py`, `validate.py`, `advisor.py`, responder | per-conversation (sticky until changed) |
| `current_diagram` | `CURRENT_DIAGRAM` | `_after_agent_commit_and_cache` (`diagram_pipeline.py:80`), cache hit (`diagram_pipeline.py:50`) | `generate.py:174` (edit-in-place), `advisor.py:34`, `_strip_diagram_source` | per-conversation, last valid diagram |
| `generated_candidate` | `GENERATED_CANDIDATE` | `generate` agent's `output_key` | `_after_agent_commit_and_cache`, `_apply_edge_count_gate` | per-repair-iteration |
| `validation_result` | `VALIDATION_RESULT` | `validate` agent's `output_key`; overwritten by `LoopExitGate` after the edge gate (`validate.py:415`) | `LoopExitGate`, `_after_agent_commit_and_cache`, `generate._build_instruction` | per-repair-iteration |
| `repair_attempts` | `REPAIR_ATTEMPTS` | reset to 0 in `_before_agent_check_cache` (`diagram_pipeline.py:32`), incremented in `LoopExitGate` (`validate.py:419`) | `_escalate_temperature_on_retry` (`generate.py:280`) | per-invocation |
| `mode` | `MODE` | `_dispatch_main` (architecture_discussion → `"plan"`), `_dispatch_plan` (approve/decline → `"idle"`), `_after_agent_commit_and_cache` (success → `"idle"`) | `RecipeRouter._run_async_impl` | per-conversation |
| `pending_change` | `PENDING_CHANGE` | `_run_advisor` (`orchestrator.py:570`), cleared on approve/decline/success | `_dispatch_plan` | per-conversation |
| `grounding_context` | `GROUNDING_CONTEXT` | `ground` agent's `output_key` | `generate._build_instruction` (`generate.py:172`) | **never cleared** — see §10 |
| `image_inventory` | `IMAGE_INVENTORY` | `_run_pipeline` (`orchestrator.py:510`) — set to the transcription, or explicitly `None` when no image | `_apply_edge_count_gate`, `validate._build_instruction` | per-turn (explicitly reset every turn) |
| `diagram_cache` | `DIAGRAM_CACHE` | `_after_agent_commit_and_cache` (`diagram_pipeline.py:84-86`) | `_before_agent_check_cache` | per-conversation, **unbounded** — see §10 |
| `route_decision`, `plan_decision`, `advisor_outcome`, `routed_request` | — | each agent's own `output_key`, or the Router directly | dispatch logic | per-turn |
| `_cache_key`, `_drilldown_count` | `CACHE_KEY`, `DRILLDOWN_COUNT` | `_before_agent_check_cache`, `_limit_drilldown_calls` | same-invocation only | Documented as "invocation-local" (`state_keys.py:27-28`), but a leading underscore has no special meaning to ADK's `State` — only `app:`/`user:`/`temp:` prefixes do. These are persisted like any other key; the "invocation-local" behavior holds only because both are explicitly reset at the start of every invocation, not because of the naming. |

## §4 Recipes & dispatch

`route_classifier`'s output is a `RouteDecision` (`schemas.py:23-46`): one of
four recipes, a self-contained `request` (pronouns already resolved against
conversation history — the classifier does this because the recipe handler
never sees the conversation, only the string it's handed), and an optional
`format`.

| Recipe | Trigger | Handler | Code |
|---|---|---|---|
| `knowledge_question` | factual question, not a diagram ask | calls `knowledge_tool` directly, relays the answer | `orchestrator.py:371-378` |
| `diagram_from_knowledge` | names an external system without describing it inline | `grounded_tool` → §5 | `orchestrator.py:398-400` |
| `diagram_inline` | describes components inline, or edits the existing diagram | `inline_tool` → §8 (Fig. 2) | `orchestrator.py:398-400` |
| `architecture_discussion` | invites discussion/improvement ideas, not a direct edit | sets `MODE=plan`, runs the advisor → §7 | `orchestrator.py:380-388` |

```mermaid
flowchart TD
    decision["RouteDecision.recipe"] -->|knowledge_question| kq["knowledge_tool.run_async\n(direct A2A call)"]
    decision -->|architecture_discussion| plan["state.mode = 'plan'\nrun advisor (§7)"]
    decision -->|diagram_from_knowledge| fmt["normalize_format\n(code, orchestrator.py:47)"]
    decision -->|diagram_inline| fmt
    fmt --> pipe["_run_pipeline\n(transcriber if image, then Generate/Validate loop)"]
    pipe -->|valid| resp["_run_responder\n(sanitized summary)"]
    pipe -->|invalid| fail["relay pipeline's honest\nfailure message"]
```

Format is never a model decision at the point it matters: whatever the
classifier said (or the sticky prior `CURRENT_FORMAT`) is passed through
`normalize_format` (`orchestrator.py:47-52`), which maps aliases
(`"draw.io"`/`"xml"` → `"drawio"`) and defaults anything unrecognized to
`"drawio"` — code-enforced so a model's format string can never propagate an
invalid value downstream.

## §5 Grounded generation (diagram_from_knowledge)

`build_grounded_diagram_pipeline` (`grounded_generation.py:68-80`) is a
`SequentialPipeline[ground, RepairLoop]`. Two independent grounding
mechanisms exist, per the module's own docstring (`grounded_generation.py:1-8`):

1. **Ground** (`build_ground_step`, `grounded_generation.py:47-65`) — one
   broad up-front query to the knowledge agent ("what is the architecture of
   X"), summarized into `GROUNDING_CONTEXT`.
2. **Generate's own live drill-down** — the same repair loop as §8, but
   `generate_tools=[generate_kc_tool]` (`grounded_generation.py:69`) hands
   `generate` its own Knowledge Connector tool, so it can ask follow-up
   questions mid-generation rather than working only from Ground's one-shot
   summary.

The drill-down is capped by `_limit_drilldown_calls`
(`grounded_generation.py:23-44`), a `before_tool_callback` attached to the
`generate` sub-agent by name (`grounded_generation.py:73-75`). It matches on
`tool.name == "remote_knowledge_agent"`, tracks calls in `DRILLDOWN_COUNT`
(reset per-generation by `_before_agent_check_cache`), and once
`MAX_GROUNDING_DRILLDOWNS = 3` is reached, returns a string telling the model
to proceed with what it has — a non-`None` return from a
`before_tool_callback` short-circuits the real tool call entirely, so the cap
is a hard code guarantee, not a request in the prompt.

```mermaid
flowchart TD
    req["diagram_from_knowledge request"] --> ground["ground agent\n(1 broad query)"]
    ground --> loop["RepairLoop: generate ⇄ validate ⇄ gate\n(§8)"]
    loop -->|generate calls knowledge tool| capcheck{"drilldown_count\n>= 3?"}
    capcheck -- no --> realcall["real A2A call\ncount += 1"]
    capcheck -- yes --> budget["'budget exhausted' string\n(no real call)"]
```

## §6 Image transcription path

Perception is deliberately split from serialization. An earlier single-pass
design — asking `generate` to both read an attached image and emit strict
diagram syntax — was observed to yield labels without edges or groups: OCR
is easy, line-tracing is hard, and serialization competes with perception for
the same forward pass (`image_transcriber.py:1-14`).

`image_transcriber` (`image_transcriber.py:63-73`) does perception only,
producing a plain-text inventory with four sections — COMPONENTS, EDGES,
GROUPS, NOTES (`TRANSCRIBE_INSTRUCTION`, `image_transcriber.py:27-60`). Its
EDGES instructions explicitly guard against inferring a connection from
proximity rather than a drawn line, and against guessing an endpoint when
lines cross (`image_transcriber.py:40-47`) — added after a live failure where
the pipeline produced edges between nodes with no line between them in the
source image.

`_run_pipeline` (`orchestrator.py:465-515`) assembles the turn when an
attachment is present:

```mermaid
flowchart TD
    img(["User turn with image"]) --> transcribe["transcriber_tool\n(image_transcriber)"]
    transcribe --> inventory["plain-text inventory\nCOMPONENTS/EDGES/GROUPS/NOTES"]
    inventory --> embed["request text = original request\n+ full inventory text"]
    embed --> stash["state.image_inventory = inventory\n(orchestrator.py:510)"]
    embed --> pipeline["diagram pipeline (§8)\nreceives request text AND raw image"]
    stash --> gate["edge-count fidelity gate\n(§8, Fig. 3)"]
```

The raw image is forwarded to the pipeline *alongside* the inventory text (via
`MultimodalAgentTool`, §9), so `generate` can cross-check the transcription
against the actual pixels rather than trusting the transcription blindly.
`IMAGE_INVENTORY` is explicitly reset to `None` on any turn without an
attachment (`orchestrator.py:510`), so a stale inventory from an earlier turn
is never checked against an unrelated text-only edit.

## §7 Plan mode (D4)

Plan mode is the discussion/proposal flow, entered via the
`architecture_discussion` recipe and exited via the plan classifier's verdict.

```mermaid
stateDiagram-v2
    [*] --> idle
    idle --> plan: architecture_discussion\n(orchestrator.py:380-388)
    plan --> plan: refine\n(runs advisor again)
    plan --> idle: decline\n(orchestrator.py:444-455)
    plan --> idle: approve + pipeline succeeds\n(orchestrator.py:420-431,\nalso diagram_pipeline.py:93-95)
    plan --> plan: approve + pipeline fails\n(proposal stays pending, orchestrator.py:432-441)
```

`plan_classifier` emits a `PlanTurnDecision` (`schemas.py:49-59`) — one of
`approve` / `decline` / `refine`, where **"ANYTHING else" maps to `refine`**
(`orchestrator.py:241-242`) — dispatched by `_dispatch_plan`
(`orchestrator.py:414-461`):

- **`approve`** with a pending proposal: runs the proposal text through the
  inline pipeline (§8) as if it were a direct edit request. On success, clears
  `MODE`/`PENDING_CHANGE` and runs the responder. **On failure, the proposal
  is deliberately kept pending** — a failed apply must not destroy an approved
  proposal the user can still retry, refine, or decline.
- **`decline`**: clears `MODE`/`PENDING_CHANGE` without touching the diagram.
- **`refine`** (or `approve` with nothing pending): runs the advisor again.

The advisor (`advisor.py:97-110`) is structurally read-only: it has no
Generate tool and no way to write `CURRENT_DIAGRAM`, so it cannot mutate the
diagram regardless of what it concludes mid-discussion — the only channel out
of a discussion is the `proposal` field of its typed `AdvisorTurn` output
(`schemas.py:62-80`), which `_run_advisor` (`orchestrator.py:551-578`) copies
into `PENDING_CHANGE` in code. It does hold the knowledge connector as a tool
(`advisor.py:106`) for read-only lookups during discussion.

Note: once `MODE == "plan"`, §2's routing override means the *only* way back
to the main router is the plan classifier itself choosing `approve` or
`decline`. There is no turn budget or other code-level escape — see §10.

## §8 The repair loop (Fig. 2/3/4)

This is the core generate → validate → gate cycle behind both `diagram_inline`
and `diagram_from_knowledge`, built by `build_diagram_generation_loop`
(`diagram_pipeline.py:104-119`).

### Fig. 2 — the loop shape

```mermaid
flowchart TD
    start(["RepairLoop invocation"]) --> before["before_agent_callback:\n_before_agent_check_cache\n(diagram_pipeline.py:24-52)"]
    before -->|cache hit| shortcircuit["short-circuit: return cached\ncandidate as CURRENT_DIAGRAM\n(after-callback does NOT run)"]
    before -->|cache miss| gen["generate\n(temp escalates on retry)"]
    gen --> val["validate\n(AI judgment)"]
    val --> gate["LoopExitGate\n(Fig. 3)"]
    gate -->|escalate=True| after["after_agent_callback:\n_after_agent_commit_and_cache\n(Fig. 4)"]
    gate -->|escalate=False,\nattempts < 3| gen
    gate -->|escalate=False,\nattempts == 3| after
```

`RepairLoop` (`workflow_agents.py:35-58`) is a from-scratch reimplementation
of ADK's now-deprecated `LoopAgent` (upstream's replacement, the Workflow
graph engine, cannot yet be used as an `LlmAgent` sub-agent or wrapped by
`AgentTool` — exactly how this app exposes pipelines to the orchestrator).
`MAX_REPAIR_ITERATIONS = 3` (`diagram_pipeline.py:21`) means **3 total
`generate` calls** — 1 initial attempt + 2 repairs, not 3 repairs.

`_before_agent_check_cache` (`diagram_pipeline.py:24-52`) resets every
loop-local key on every fresh invocation (so a previous run's exhausted
repair state never leaks into the next request), then checks
`DIAGRAM_CACHE` via `compute_cache_key` (`cache.py:34-47` — hashes the
request text, `CURRENT_DIAGRAM`, `GROUNDING_CONTEXT`, and any attachment
digests). A hit short-circuits the whole loop by returning `Content`
directly from the `before_agent_callback` — which means `generate` and
`validate` never run, **and neither does the after-callback**, since ADK ends
the invocation right there.

### Fig. 3 — the validation decision

Two independent layers judge each candidate:

1. **AI judgment** — `validate` (`validate.py:314-323`), reasoning against
   per-format calibration examples (`MERMAID_CALIBRATION` /
   `DRAWIO_CALIBRATION`, `validate.py:27-223`) since no real parser runs
   anywhere in this loop. It also receives `IMAGE_INVENTORY` when present, and
   is instructed to flag both missing items *and* invented ones not in the
   transcription (`validate.py:267-296`).
2. **Code-enforced edge-count gate** — `_apply_edge_count_gate`
   (`validate.py:362-397`), applied by `LoopExitGate` before it reads the
   verdict (`validate.py:413-415`). Counts edges in the transcription
   (`_count_inventory_edges`, `validate.py:339-353`) against edges in the
   candidate (`_count_candidate_edges`, `validate.py:356-359`) and fails the
   result on **any** mismatch — too few means something was dropped, too many
   means something was invented. Deliberately count-based, not
   identity-matching: matching transcribed labels against generated node
   ids/aliases isn't reliable enough to gate on, but a count mismatch in
   either direction is unambiguous evidence something is wrong.

`is_validation_failure` (`validate.py:231-246`) is severity-aware: only
`fatal` errors fail the pipeline. `valid=false` with only `warning`-severity
errors still passes — observed live that the validator rejected otherwise-good
diagrams over stylistic opinions, and with the last-known-good fallback
already in place, a false failure costs more than a false pass.

`LoopExitGate` (`validate.py:400-434`) reads the (gate-adjusted) verdict,
increments `REPAIR_ATTEMPTS`, logs `validation attempt=%d format=%s valid=%s
errors=%d` (`validate.py:425-428` — this is the one place repair-convergence
is observable, though nothing in the repo configures logging output; see
§10), and yields `escalate=is_valid` to end the loop early on success.

### Fig. 4 — commit vs. fallback

`_after_agent_commit_and_cache` (`diagram_pipeline.py:55-101`):

- **Failure** (repair exhausted without success): `CURRENT_DIAGRAM` is left
  untouched — the last-known-good diagram survives — and the tool's return
  text is overridden with an honest failure message including the last
  reported error, rather than Validate's raw structured judgment.
- **Success**: extracts pure diagram source via `extract_diagram_source`
  (`extract.py:77-85` — belt-and-braces, since `generate`'s own
  `after_model_callback` already does this), commits it to `CURRENT_DIAGRAM`,
  writes it into `DIAGRAM_CACHE` under the stashed `CACHE_KEY`, and — as
  defense in depth alongside the Router's own approve-path clearing (§7) —
  auto-resolves plan mode if one was active.

## §9 Determinism levers (D2) & open questions

Generate (`generate.py:1-6`) names the levers explicitly: **temperature 0**,
fixed few-shot syntax examples (`MERMAID_SYNTAX_GUIDE` /
`DRAWIO_SYNTAX_GUIDE`, `generate.py:19-153`), **edit-in-place** (the current
diagram is fed back through state rather than regenerating from a blank
prompt, `generate.py:174-210`), and **repair-on-error** (the validator's
stated errors plus the failed candidate are fed back on retry,
`generate.py:212-223`), plus **input-hash caching** (§8, Fig. 2) for exact
reproducibility on a repeated request.

Every agent in the system runs at temperature 0 **except**:

- **`advisor` — 0.4** (`advisor.py:23-30`). Unlike every other agent, the
  advisor's job is genuinely generative — proposing architecture trade-offs,
  not extracting or classifying a ground truth. At temperature 0 it was
  observed to default to the single highest-probability "textbook" swap every
  time (RabbitMQ → SQS, Postgres → Aurora) regardless of context.
  `AdvisorTurn`'s `output_schema` already constrains structure independent of
  temperature, so this only affects idea diversity.
- **`generate` on repair retries** — `_escalate_temperature_on_retry`
  (`generate.py:265-284`), a `before_model_callback` that reads
  `REPAIR_ATTEMPTS` and leaves the first attempt at 0 (deterministic,
  matching every other agent) but escalates to `min(0.2 * attempts, 0.4)` on
  retries. Rationale: a retry's prompt differs from the first attempt only by
  the appended error message, and at temperature 0 a small local model can
  reproduce close to the same mistake instead of exploring a fix, silently
  burning the bounded repair budget without progress.

**Open question** (`advisor.py:21`): the advisor may warrant a
stronger-reasoning model than `generate`, since architecture trade-off
judgment is a harder task than syntax-strict serialization — currently both
run the same `gemma3:12b`. Not yet resolved; would need to be measured against
real sessions before changing.

## Decisions D1–D4 (quick index)

| Decision | Module | Section |
|---|---|---|
| **D1** — Knowledge Connector (A2A) | `knowledge_connector.py` | §5, §7 |
| **D2** — Determinism levers | `generate.py`, `cache.py` | §8, §9 |
| **D3** — Validator | `validate.py` | §8 (Fig. 3) |
| **D4** — Plan mode | `advisor.py`, `orchestrator.py` | §7 |

## Supporting machinery

**`MultimodalAgentTool`** (`multimodal_tool.py:30-99`) — an `AgentTool`
subclass that forwards image attachments alongside request text. Stock
`AgentTool.run_async` builds text-only `Content`, which is exactly where a
user-attached image was observed to die on its way to the diagram pipeline.
With no attachments it defers entirely to the stock implementation
(`multimodal_tool.py:35-36`); with attachments, it mirrors the stock
implementation's isolated-sub-runner and state-delta-forwarding pattern but
constructs a multimodal message. Each pipeline invocation spins up a fresh
`InMemorySessionService`-backed child `Runner` (`multimodal_tool.py:58-68`);
the parent's non-`_adk`-prefixed state is copied in
(`multimodal_tool.py:70-79`) and state deltas are forwarded back
(`multimodal_tool.py:88-89`).

**`TokenUsagePlugin`** (`usage_plugin.py:18-38`) — a `BasePlugin` registered
in `App(plugins=[...])` (`agent.py:6-10`). Exists because `adk web`'s own
token counter only sums events in the session it displays, but every
sub-pipeline runs through `AgentTool`/`MultimodalAgentTool` in a throwaway
child session that's discarded after the call. Plugins are forwarded into
those child runners by default, so `after_model_callback` fires for every
nested LLM call and gives an accurate running total, logged per call.

## §10 Known gaps

This document is about how the system currently works, not a bug list — but a
few places where the code's own stated guarantee doesn't fully hold are worth
flagging so they aren't mistaken for intended behavior:

- **The edge-count gate's verdict can be lost across the `AgentTool`
  boundary.** `LoopExitGate` writes the gate-adjusted result directly to
  `ctx.session.state` (`validate.py:415`), which produces no
  `EventActions.state_delta` — and `AgentTool`/`MultimodalAgentTool` only
  forward parent-visible state via deltas. The orchestrator's own
  `valid` check (`orchestrator.py:512-514`) can therefore see the AI
  validator's un-gated verdict rather than the gate's correction.
- **`GROUNDING_CONTEXT` is never cleared.** A `diagram_from_knowledge` turn's
  grounding can leak into a later, unrelated `diagram_inline` edit in the
  same conversation (`generate.py:170-172`).
- **`DIAGRAM_CACHE` is unbounded** (`diagram_pipeline.py:84-86`) and its key
  omits `CURRENT_FORMAT` (`cache.py:34-47`), so two requests differing only
  in requested format can collide.
- **No `try`/`except` guards the classifier/tool call seams** in
  `orchestrator.py` — a malformed LLM JSON response, an unreachable knowledge
  agent, or Ollama being down surfaces as an unhandled exception rather than
  a user-facing message.
- **Logging is not configured anywhere** — the `validate.py:425-428` and
  `usage_plugin.py:30-37` log calls are the system's only runtime visibility,
  and neither is guaranteed to be visible without `logging.basicConfig`/
  `dictConfig` somewhere in the entrypoint.
- **No code-level escape from plan mode** beyond the plan classifier itself
  choosing `approve`/`decline` (§7) — the same "model must follow the
  instruction" risk the rest of the redesign was built to eliminate.

None of the above were changed while writing this document — it's a map of
what exists today, not a changelog.
