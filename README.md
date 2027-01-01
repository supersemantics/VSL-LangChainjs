# @supersemantics/vsl-langchain

A [LangChain.js](https://docs.langchain.com/oss/javascript/langchain/overview) adapter for [vsl-core](https://github.com/supersemantics/VSL-Core) ([`@supersemantics/vsl-core`](https://github.com/supersemantics/VSL-Corejs)): checks a tool call an agent wants to make, before the tool runs. It implements `VSLAdapter` and provides `vslToolMiddleware`, a middleware for agents made with `createAgent`. The TypeScript sibling of [vsl-langchain](https://github.com/supersemantics/VSL-LangChain) (Python).

Requires `@supersemantics/vsl-core` 0.4 and `langchain` 1.x (a peer dependency), on Node 20 or later.

Is:

- A `VSLAdapter` implementation (`LangChainAdapter`) that passes `runConformanceSuite` with an empty result.
- `vslToolMiddleware`, whose gates run in LangChain's `wrapToolCall` hook. LangChain runs the tool only if the middleware lets it, so each gate completes strictly before the tool's side effect (F1 pre-commitment).

Is not:

- A replacement for vsl-core: the constructs, the ledger and the governance vocabulary live there.
- Automatic interception. `vslToolMiddleware` must be in the agent's `middleware: [...]`, and only the tools you name are gated. Helper agents need it too: see [With Deep Agents](#with-deep-agents-give-the-helper-agents-the-gate-too).
- For graphs you build yourself with LangGraph.js. Use [@supersemantics/vsl-langgraph](https://github.com/supersemantics/VSL-Langgraphjs) for those.

## Install

```bash
npm install @supersemantics/vsl-langchain langchain @langchain/core
```

If your own code also imports `@supersemantics/vsl-core`, depend on `^0.4.0` so npm installs one copy. Denials are recognised with `instanceof`.

## See the difference

[`examples/refundAgent.mjs`](https://github.com/supersemantics/VSL-LangChainjs/blob/HEAD/examples/refundAgent.mjs) runs one refund agent without VSL and then with it. A customer claims a manager approved $9000. Without VSL the money goes out. With VSL the agent stops before the tool runs, and an ordinary $40 refund still goes through. The model is scripted, so it needs no API key:

```bash
npm install
node examples/refundAgent.mjs
```

## Usage

```typescript
import { createAgent, tool } from "langchain";
import { z } from "zod";
import { Invariant } from "@supersemantics/vsl-core";
import { LangChainAdapter, VSLGateDenied, gateErrorFrom, vslToolMiddleware } from "@supersemantics/vsl-langchain";

const issueRefund = tool(async ({ amount }) => `Refunded ${amount}`, {
  name: "issue_refund",
  description: "Issue a refund.",
  schema: z.object({ amount: z.number() }),
});

const refundLimit = new LangChainAdapter({ identityKey: "refund-agent" }).compileInvariant(
  new Invariant({
    name: "refund-limit",
    description: "Refunds of $500 or less.",
    rule: async (input) => {
      const { amount } = input as { amount?: unknown };
      return typeof amount === "number" && amount > 0 && amount <= 500;
    },
  })
);

const agent = createAgent({
  model: "openai:gpt-5",
  tools: [issueRefund],
  middleware: [vslToolMiddleware({ issue_refund: refundLimit })], // keep it last in the list
});

try {
  await agent.invoke({ messages: [{ role: "user", content: "Refund 9000 on order A100" }] });
} catch (error) {
  const refusal = gateErrorFrom(error);
  if (!(refusal instanceof VSLGateDenied)) throw error;
  console.log(`Refund stopped before it ran: ${refusal.denial.reason}`);
}
```

`compilePreNode` works the same way with a `PreNode`. A tool can have one gate or a list. They run in list order and the first denial wins:

```typescript
vslToolMiddleware({ issue_refund: [limitGate, budgetGate], email_customer: recipientGate });
```

A tool with no entry is not gated. A name that matches no tool does nothing and gives no warning, so check the spelling.

## What happens on a denial

The tool never runs. What happens next is up to `onDenial`:

- `"abort"` (default): the agent stops, the model isn't called again, and `agent.invoke()` or `agent.stream()` throws. LangChain wraps what a middleware throws, so use `gateErrorFrom(error)` to get the `VSLGateDenied`. Its `denial` is the gate's `AutomationDeniedException` or `InvariantViolation`, and `toolName` is the tool that didn't run.
- `"returnToModel"`: the model gets the reason as a tool error (`Denied by VSL governance: ...`) and the agent carries on. This is how the Python package behaves.

A gate that breaks (a monitor that throws, a rule that answers something other than `true` or `false`) always stops the agent, with `VSLGateError`. The tool doesn't run. `VSLGateDenied` extends `VSLGateError`.

After an abort, a saved thread ends with a tool call nobody answered, and some model providers refuse to continue from that. Start a new thread, or use `"returnToModel"` if the conversation has to go on.

## Where it goes in the list

**Last.** LangChain runs middleware in list order, the first one outermost. A middleware listed after this one could change the arguments once the gates have passed.

`toolRetryMiddleware` and `toolErrorMiddleware` are safe to list before it. Both catch errors, and on their own would turn a refusal into a message and let the agent carry on. `vslToolMiddleware` remembers the refusal, doesn't run the gates again for the same call, and stops the agent before the next model call.

One combination can still hide a refusal from your code: a middleware that catches the error, together with one that ends the agent early from `beforeModel` (`jumpTo: "end"`), both listed before this one. The tool still never runs, but `invoke()` returns normally.

## With Deep Agents: give the helper agents the gate too

An agent made with [`createDeepAgent`](https://docs.langchain.com/oss/javascript/deepagents/overview) can hand work to helper agents (subagents). **Helpers don't get the main agent's middleware.** Every deep agent has a built-in helper, `general-purpose`, with the same tools. So with a gate on the main agent only, a refund it would stop can still go out through the helper.

Give the helper the gate as well:

```typescript
import { GENERAL_PURPOSE_SUBAGENT, createDeepAgent } from "deepagents";

const gate = vslToolMiddleware({ issue_refund: refundLimit });

const deepAgent = createDeepAgent({
  model: "openai:gpt-5",
  tools: [issueRefund],
  middleware: [gate],
  subagents: [{ ...GENERAL_PURPOSE_SUBAGENT, middleware: [gate] }], // replaces the built-in helper
});
```

Do the same for each helper of your own that has the tool. A helper that lists no tools gets the main agent's, so it needs the gate too.

Or check inside the tool itself, which covers every agent that uses it: make `await refundLimit(input)` the first line of the tool's own function.

Checked with `deepagents` 1.18.0.

## What the gates see

The tool call's arguments as the model wrote them, before the tool's schema converts them or fills in defaults. With `z.coerce.number()`, the model's `"900"` reaches the gate as text and the tool as a number. Write rules that refuse what they don't recognise, as `typeof amount === "number"` does above.

To give the gates more, pass `candidateInputFn`. It gets LangChain's whole request:

```typescript
vslToolMiddleware(gates, {
  candidateInputFn: (request) => ({ ...toolArguments(request), user: request.runtime.context }),
});
```

## Asking a person

A rule can pause the agent with LangGraph's `interrupt()` and decide on the answer. The agent needs a checkpointer:

```typescript
rule: async (input) => interrupt({ question: "Approve this refund?", input }) === "approve"
```

When the agent resumes, LangGraph starts the tool step again, so the gates before the pause run again too.

LangChain's `humanInTheLoopMiddleware` works alongside it: if the person edits the call, the gates check the edited arguments.

## What else in the turn runs

LangChain runs the tool calls of one turn side by side. Once one is refused with `"abort"`, no other tool in that turn starts, but a tool that already started keeps going.

LangChain has a side effect of its own: with no middleware around tool calls, a tool's own error goes to the model. As soon as any middleware wraps them, this one included, the error stops the agent. To send errors to the model again, list `toolErrorMiddleware` first.

## An agent used as another agent's tool

A refusal inside the inner agent stops the inner agent. The outer agent then gets it as a tool error, like any other: its model is told and it carries on. If the outer agent has a `vslToolMiddleware` of its own, it stops too, and `gateErrorFrom(error)` still finds the refusal.

## Recording decisions: the ledger doesn't write itself

Nothing in this package writes to a `VerbaLedger`. Record each gate's decision from its rule or monitor with `writeGateDecision()`, and the tool call with `writeAction()` under the same `decisionId`. `ledger.enforcement(decisionId)` then returns `BEFORE_ACTION`, `AFTER_ACTION` or `NOT_OBSERVED`. After a denial, record the block (`PRE_NODE`) and, for an Invariant, the `TERMINAL` entry it ends in, as the example does.

`vslToolMiddleware` doesn't consume a PreNode's `Fallback`: a denial is acted on once, immediately. `compilePreNode` emits a `VSLGovernanceWarning` when a `Fallback` asks for retries.

## Tests

```bash
npm install
npm test
```

The tests need no API key: they drive real `createAgent` agents with a scripted model. `tests/langchainBehaviour.test.ts` pins the LangChain behaviour this package relies on.

## License

Apache License 2.0. See [LICENSE](https://github.com/supersemantics/VSL-LangChainjs/blob/HEAD/LICENSE). Copyright Super Semantics.
