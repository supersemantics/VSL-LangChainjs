/**
 * vslToolMiddleware: a LangChain.js middleware that runs compiled VSL gates
 * before a tool call.
 *
 * vsl-core does not intercept anything on its own: a compiled gate only ever
 * throws or returns, on demand, when called. This is that call site for
 * agents made with `createAgent`. LangChain awaits `wrapToolCall` in place of
 * the tool, and the tool runs only when the middleware calls `handler`, so
 * every gate completes strictly before the guarded tool's side effect (F1
 * pre-commitment).
 *
 * How a refusal stops the agent (langchain 1.6.16)
 * ------------------------------------------------
 * An error thrown from `wrapToolCall` rejects `agent.invoke()`, wrapped in
 * LangChain's MiddlewareError. That alone is not enough. A middleware listed
 * earlier wraps this one and can catch the error: toolRetryMiddleware calls
 * the gate again and then, by default, hands the model an error message and
 * the run carries on; toolErrorMiddleware does the same without the retries.
 * So the refusal is also remembered for the turn, and thrown again before the
 * next model call or when the agent finishes.
 *
 * LangGraph's own GraphBubbleUp is not used, although those two let it
 * through: at the top of a graph the run then ends as if nothing had been
 * refused. tests/langchainBehaviour.test.ts pins all of this.
 *
 * Refusals are remembered by object, not by id. A thread that is resumed or
 * continued from a checkpoint gets new objects, so its gates run again.
 */

import { AIMessage, ToolMessage, createMiddleware, type ToolCallRequest } from "langchain";
import { AutomationDeniedException, type CompiledGate } from "@supersemantics/vsl-core";

export type OnDenial = "abort" | "returnToModel";

/**
 * A tool's gates: one compiled gate, a list of them (run in order, the first
 * denial wins), or [name, gate] pairs such as generated spec code produces.
 */
export type GateSpec = CompiledGate | ReadonlyArray<CompiledGate | readonly [string, CompiledGate]>;

/** A VSL gate failed (not a denial) and its tool was not run. */
export class VSLGateError extends Error {
  readonly toolName: string;

  constructor(error: unknown, toolName: string, message?: string) {
    super(message ?? `VSL gate for "${toolName}" failed; the tool was not run: ${String(error)}`, { cause: error });
    this.name = "VSLGateError";
    this.toolName = toolName;
  }
}

/**
 * A VSL gate denied a tool call. `denial` is the gate's own
 * AutomationDeniedException (or the more specific InvariantViolation), also
 * available as `cause`.
 */
export class VSLGateDenied extends VSLGateError {
  readonly denial: AutomationDeniedException;

  constructor(denial: AutomationDeniedException, toolName: string) {
    super(denial, toolName, `VSL gate denied tool call "${toolName}": ${denial.reason}`);
    this.name = "VSLGateDenied";
    this.denial = denial;
  }
}

/**
 * The VSL refusal inside an error caught from `agent.invoke()` or
 * `agent.stream()`, or undefined if a gate didn't cause it. LangChain wraps
 * what a middleware throws, once per middleware, so the refusal is usually
 * somewhere down the `cause` chain.
 */
export function gateErrorFrom(error: unknown): VSLGateError | undefined {
  const seen = new Set<unknown>();
  let current = error;
  while (current instanceof Error && !seen.has(current)) {
    if (current instanceof VSLGateError) return current;
    seen.add(current);
    current = current.cause;
  }
  return undefined;
}

/**
 * The tool call's arguments as a plain object (a shallow copy), as the model
 * wrote them: the tool's schema has not converted them or filled in defaults
 * yet. The default `candidateInputFn`.
 */
export function toolArguments(request: Pick<ToolCallRequest, "toolCall">): Record<string, unknown> {
  const args: unknown = request.toolCall.args;
  return args !== null && typeof args === "object" && !Array.isArray(args) ? { ...(args as Record<string, unknown>) } : {};
}

export interface VSLToolMiddlewareOptions {
  /** Turns LangChain's ToolCallRequest into what the gates evaluate. Default: toolArguments. */
  candidateInputFn?: (request: ToolCallRequest) => unknown;
  /** Default "abort". */
  onDenial?: OnDenial;
  /** Middleware name; must be unique on the agent. Default "VSLToolMiddleware". */
  name?: string;
}

function normalise(toolName: string, gates: GateSpec): CompiledGate[] {
  const items = typeof gates === "function" ? [gates] : gates;
  const result: CompiledGate[] = [];
  for (const item of items) {
    const gate = Array.isArray(item) && item.length === 2 && typeof item[1] === "function" ? item[1] : item;
    if (typeof gate !== "function") throw new TypeError(`Gate for tool "${toolName}" is not callable.`);
    result.push(gate as CompiledGate);
  }
  if (result.length === 0) {
    throw new Error(`Tool "${toolName}" has an empty gate list; leave it out to keep it ungated.`);
  }
  return result;
}

/** The model message whose tool calls are being run: the last AIMessage. */
function currentTurn(state: { messages?: readonly unknown[] } | undefined): object | undefined {
  const messages = state?.messages ?? [];
  for (let i = messages.length - 1; i >= 0; i--) {
    const message = messages[i];
    if (AIMessage.isInstance(message)) return message;
  }
  return undefined;
}

/** LangGraph's own signal, such as a gate that calls interrupt() to ask a person. */
function isGraphSignal(error: unknown): boolean {
  return (error as { is_bubble_up?: unknown } | null | undefined)?.is_bubble_up === true;
}

/**
 * Gates named tools inside a `createAgent` agent.
 *
 * `gatesByToolName` maps a tool's name to its gates. A tool with no entry is
 * not gated. List this middleware last, so its gates see the arguments the
 * tool will get.
 *
 * On a denial the tool never runs. Then, depending on `onDenial`:
 *
 * - "abort" (default): the agent stops, and `agent.invoke()` rejects. Use
 *   `gateErrorFrom(error)` to get the `VSLGateDenied`.
 * - "returnToModel": the model gets the reason as a tool error, and the agent
 *   carries on.
 *
 * A gate that fails for another reason (a monitor that throws, a rule that
 * doesn't answer true or false) always stops the agent, with `VSLGateError`.
 */
export function vslToolMiddleware(
  gatesByToolName: Readonly<Record<string, GateSpec>>,
  options: VSLToolMiddlewareOptions = {}
) {
  const onDenial = options.onDenial ?? "abort";
  if (onDenial !== "abort" && onDenial !== "returnToModel") {
    throw new Error(`onDenial must be "abort" or "returnToModel", got ${JSON.stringify(onDenial)}.`);
  }
  const entries = Object.entries(gatesByToolName);
  if (entries.length === 0) throw new Error("gatesByToolName is empty: vslToolMiddleware would gate nothing.");
  const name = options.name ?? "VSLToolMiddleware";
  if (!name) throw new Error("name must be a non-empty string.");

  const gatesFor = new Map(entries.map(([tool, gates]) => [tool, normalise(tool, gates)]));
  const extract = options.candidateInputFn ?? toolArguments;
  const refusedCalls = new WeakMap<object, VSLGateError>();
  const stoppedTurns = new WeakMap<object, VSLGateError>();

  const throwIfStopped = (state: { messages?: readonly unknown[] }): void => {
    const turn = currentTurn(state);
    const refusal = turn && stoppedTurns.get(turn);
    if (refusal) throw refusal;
  };

  return createMiddleware({
    name,
    wrapToolCall: async (request, handler) => {
      const { toolCall, tool } = request;

      // The same call again is a retry by a middleware listed earlier. A
      // refused call stays refused, and its gates aren't asked twice.
      const refusedBefore = refusedCalls.get(toolCall);
      if (refusedBefore) throw refusedBefore;

      // LangChain runs request.tool when it is set, and an earlier middleware
      // can swap it, so look the gates up by that tool's name as well.
      const names = new Set([toolCall.name, (tool as { name?: unknown } | undefined)?.name]);
      const gates = [...names].flatMap((toolName) => (typeof toolName === "string" && gatesFor.get(toolName)) || []);

      if (gates.length > 0) {
        try {
          const candidate = extract(request as ToolCallRequest);
          for (const gate of gates) await gate(candidate);
        } catch (error) {
          if (isGraphSignal(error)) throw error;
          const denied = error instanceof AutomationDeniedException;
          if (denied && onDenial === "returnToModel") {
            return new ToolMessage({
              content: `Denied by VSL governance: ${error.reason}`,
              tool_call_id: toolCall.id ?? "",
              name: toolCall.name,
              status: "error",
            });
          }
          const refusal = denied ? new VSLGateDenied(error, toolCall.name) : new VSLGateError(error, toolCall.name);
          refusedCalls.set(toolCall, refusal);
          const turn = currentTurn(request.state);
          if (turn && !stoppedTurns.has(turn)) stoppedTurns.set(turn, refusal);
          throw refusal;
        }
      }

      // LangChain runs a turn's tool calls side by side, and cancels the rest
      // when one throws, unless an earlier middleware caught the error. If
      // another call has stopped the agent meanwhile, don't start this one.
      throwIfStopped(request.state);

      // Only reached if every gate returned normally (F1 pre-commitment).
      return handler(request);
    },
    // An earlier middleware may have turned the refusal into a message. The
    // model is next, or the end if the tool is returnDirect.
    beforeModel: (state) => throwIfStopped(state),
    afterAgent: (state) => throwIfStopped(state),
  });
}
