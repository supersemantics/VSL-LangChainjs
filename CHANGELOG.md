# Changelog

What changed in each release, and why. Newest first.

## 0.1.0 (2026-12-31): first version

**Added:** `LangChainAdapter`, a vsl-core `VSLAdapter` that passes `runConformanceSuite`, and `vslToolMiddleware`, a LangChain.js middleware that runs compiled gates before named tools, with `onDenial: "abort" | "returnToModel"`. `gateErrorFrom()` finds the refusal inside the error LangChain throws.

**Different from the Python vsl-langchain, and why:**

- A denial stops the agent by default, as in the newer VSL adapters. The Python package always hands it to the model; `onDenial: "returnToModel"` does the same here.
- Gates get the tool call's arguments, not the whole tool call. `candidateInputFn` changes that.

**A refusal can't be swallowed:** `toolRetryMiddleware` and `toolErrorMiddleware`, listed earlier, catch what a middleware throws and let the agent carry on. So the refusal is remembered for the turn and thrown again before the next model call. LangGraph's own `GraphBubbleUp` isn't used: the run would end without telling the caller. `tests/langchainBehaviour.test.ts` pins this.

Tested against `langchain` 1.6.16, and tried with 1.0.1 and 1.4.0, with `@supersemantics/vsl-core` 0.4.0.
