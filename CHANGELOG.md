# Changelog

What changed in each release, and why. Newest first.

## 0.1.1 (2027-01-01): the guide covers Deep Agents

**Before:** the guide didn't say that a deep agent's helper agents don't get the main agent's middleware. With `vslToolMiddleware` on the main agent only, a tool call it would refuse can still run through the built-in `general-purpose` helper, which has the same tools.

**After:** a "With Deep Agents" section shows how to give the helpers the gate too. The code is unchanged.

**If you use `createDeepAgent`:** add the gate to each helper that has the tool.

## 0.1.0 (2026-12-31): first version

**Added:** `LangChainAdapter`, a vsl-core `VSLAdapter` that passes `runConformanceSuite`, and `vslToolMiddleware`, a LangChain.js middleware that runs compiled gates before named tools, with `onDenial: "abort" | "returnToModel"`. `gateErrorFrom()` finds the refusal inside the error LangChain throws.

**Different from the Python vsl-langchain, and why:**

- A denial stops the agent by default, as in the newer VSL adapters. The Python package always hands it to the model; `onDenial: "returnToModel"` does the same here.
- Gates get the tool call's arguments, not the whole tool call. `candidateInputFn` changes that.

**A refusal can't be swallowed:** `toolRetryMiddleware` and `toolErrorMiddleware`, listed earlier, catch what a middleware throws and let the agent carry on. So the refusal is remembered for the turn and thrown again before the next model call. LangGraph's own `GraphBubbleUp` isn't used: the run would end without telling the caller. `tests/langchainBehaviour.test.ts` pins this.

Tested against `langchain` 1.6.16, and tried with 1.0.1 and 1.4.0, with `@supersemantics/vsl-core` 0.4.0.
