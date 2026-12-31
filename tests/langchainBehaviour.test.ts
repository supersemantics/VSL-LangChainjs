/**
 * The LangChain.js behaviour vslToolMiddleware is built around. If a LangChain
 * release changes one of these, the test fails and the design needs a look.
 */

import { Command, GraphBubbleUp, MemorySaver, interrupt } from "@langchain/langgraph";
import { HumanMessage, ToolMessage, createAgent, createMiddleware, humanInTheLoopMiddleware, tool, toolErrorMiddleware, toolRetryMiddleware, type AgentMiddleware } from "langchain";
import { describe, expect, it } from "vitest";
import { z } from "zod";
import { Invariant } from "@supersemantics/vsl-core";
import { LangChainAdapter } from "../src/adapter.js";
import { VSLGateDenied, gateErrorFrom, vslToolMiddleware } from "../src/integration.js";
import { ScriptedModel } from "./scriptedModel.js";

const ask = { messages: [new HumanMessage("Refund my order")] };
const caught = (run: Promise<unknown>) => run.then(() => undefined, (error: unknown) => error);

function refundAgent(middleware: AgentMiddleware[], options: { returnDirect?: boolean; fails?: boolean } = {}) {
  const ran: unknown[] = [];
  const refund = tool(
    async (input) => {
      ran.push(input);
      if (options.fails) throw new Error("bank down");
      return "ok";
    },
    {
      name: "refund",
      description: "r",
      schema: z.object({ amount: z.coerce.number(), currency: z.string().default("USD") }),
      returnDirect: options.returnDirect ?? false,
    }
  );
  const model = new ScriptedModel([[{ name: "refund", args: { amount: "9000" } }], "Done"]);
  return { agent: createAgent({ model, tools: [refund], middleware }), model, ran };
}

function denyAll() {
  const asked: unknown[] = [];
  const rule = async (input: unknown) => {
    asked.push(input);
    return false;
  };
  return { asked, gate: new LangChainAdapter().compileInvariant(new Invariant({ name: "never", description: "d", rule })) };
}

const retry = () => toolRetryMiddleware({ maxRetries: 2, initialDelayMs: 1, jitter: false });
/** Like toolErrorMiddleware, but the message's status can be chosen. */
const swallow = (status: "error" | "success" = "error") =>
  createMiddleware({
    name: "swallow",
    wrapToolCall: async (request, handler) => {
      try {
        return await handler(request);
      } catch {
        return new ToolMessage({ content: "swallowed", tool_call_id: request.toolCall.id ?? "", name: request.toolCall.name, status });
      }
    },
  });
const throws = (make: () => Error, asked: string[] = []) =>
  createMiddleware({
    name: "plain",
    wrapToolCall: () => {
      asked.push("asked");
      throw make();
    },
  });

describe("LangChain on its own", () => {
  it("a retry middleware listed earlier asks a plain check again, then carries on", async () => {
    const asked: string[] = [];
    const { agent, model } = refundAgent([retry(), throws(() => new Error("no"), asked)]);
    expect((await agent.invoke(ask)).messages.at(-1)?.content).toBe("Done");
    expect(asked).toHaveLength(3);
    expect(model.calls).toHaveLength(2);
  });

  it("LangGraph's GraphBubbleUp ends the run without telling the caller", async () => {
    const { agent } = refundAgent([throws(() => new GraphBubbleUp("no"))]);
    expect(await caught(agent.invoke(ask))).toBeUndefined();
  });

  it("a tool's own error goes to the model, until any middleware wraps tool calls", async () => {
    const passThrough = createMiddleware({ name: "pass", wrapToolCall: (request, handler) => handler(request) });
    expect((await refundAgent([], { fails: true }).agent.invoke(ask)).messages.at(-1)?.content).toBe("Done");
    expect(String(await caught(refundAgent([passThrough], { fails: true }).agent.invoke(ask)))).toContain("bank down");
    expect((await refundAgent([swallow(), passThrough], { fails: true }).agent.invoke(ask)).messages.at(-1)?.content).toBe("Done");
  });

  it("a middleware sees the model's arguments before the tool's schema converts them", async () => {
    const seen: unknown[] = [];
    const { agent, ran } = refundAgent([vslToolMiddleware({ refund: async (input) => void seen.push(input) })]);
    await agent.invoke(ask);
    expect(seen).toEqual([{ amount: "9000" }]);
    expect(ran).toEqual([{ amount: 9000, currency: "USD" }]);
  });
});

describe("vslToolMiddleware with a middleware listed earlier that catches errors", () => {
  it("retry: the gate is asked once, the tool never runs, and the agent stops", async () => {
    const { gate, asked } = denyAll();
    const { agent, model, ran } = refundAgent([retry(), vslToolMiddleware({ refund: gate })]);
    expect(gateErrorFrom(await caught(agent.invoke(ask)))).toBeInstanceOf(VSLGateDenied);
    expect(asked).toHaveLength(1);
    expect(ran).toEqual([]);
    expect(model.calls).toHaveLength(1);
  });

  it.each([
    ["error", false],
    ["success", false],
    ["error", true],
    ["success", true],
  ] as const)("a swallowed refusal still stops the agent (message status %s, returnDirect %s)", async (status, returnDirect) => {
    const { agent, model, ran } = refundAgent([swallow(status), vslToolMiddleware({ refund: denyAll().gate })], { returnDirect });
    expect(gateErrorFrom(await caught(agent.invoke(ask)))).toBeInstanceOf(VSLGateDenied);
    expect(ran).toEqual([]);
    expect(model.calls).toHaveLength(1);
  });

  it("LangChain's own toolErrorMiddleware: the agent still stops", async () => {
    const { agent, model, ran } = refundAgent([toolErrorMiddleware({ onError: (e) => String(e) }), vslToolMiddleware({ refund: denyAll().gate })]);
    expect(gateErrorFrom(await caught(agent.invoke(ask)))).toBeInstanceOf(VSLGateDenied);
    expect(ran).toEqual([]);
    expect(model.calls).toHaveLength(1);
  });

  it("when the refusal was swallowed, a slower tool call in the same turn still doesn't start", async () => {
    // Without a swallowed error LangChain cancels the other calls itself.
    const ran: number[] = [];
    const refund = tool(async ({ amount }) => (ran.push(amount), "ok"), { name: "refund", description: "r", schema: z.object({ amount: z.number() }) });
    const gate = async (input: unknown) => {
      const { amount } = input as { amount: number };
      if (amount <= 500) return void (await new Promise((resolve) => setTimeout(resolve, 40)));
      await denyAll().gate(input);
    };
    const model = new ScriptedModel([[{ name: "refund", args: { amount: 9000 } }, { name: "refund", args: { amount: 100 } }], "Done"]);
    const agent = createAgent({ model, tools: [refund], middleware: [swallow(), vslToolMiddleware({ refund: gate })] });
    expect(gateErrorFrom(await caught(agent.invoke(ask)))).toBeInstanceOf(VSLGateDenied);
    expect(ran).toEqual([]);
  });

  it("known limit: if an earlier middleware also ends the agent, the caller isn't told, but the tool still never runs", async () => {
    // jumpTo "end" from beforeModel goes straight to the end of the graph:
    // no other hook runs, not even afterAgent.
    let turns = 0;
    const jump = createMiddleware({
      name: "jump",
      beforeModel: { canJumpTo: ["end"], hook: () => (++turns > 1 ? { jumpTo: "end" as const } : undefined) },
    });
    const { agent, model, ran } = refundAgent([jump, swallow(), vslToolMiddleware({ refund: denyAll().gate })]);
    const result = await agent.invoke(ask);
    expect(result.messages.at(-1)).toMatchObject({ content: "swallowed", status: "error" });
    expect(ran).toEqual([]);
    expect(model.calls).toHaveLength(1);
  });
});

describe("vslToolMiddleware with people and other agents", () => {
  const cap = new LangChainAdapter().compileInvariant(
    new Invariant({ name: "cap", description: "d", rule: async (input) => Number((input as { amount: unknown }).amount) <= 500 })
  );
  const thread = { configurable: { thread_id: "t" } };
  const refundTool = (ran: number[]) =>
    tool(async ({ amount }) => (ran.push(amount), "ok"), { name: "refund", description: "r", schema: z.object({ amount: z.number() }) });

  it.each([
    [50, [50]],
    [9000, []],
  ])("checks what a person edited the call to: %d", async (edited, expected) => {
    const ran: number[] = [];
    const agent = createAgent({
      model: new ScriptedModel([[{ name: "refund", args: { amount: 100 } }], "Done"]),
      tools: [refundTool(ran)],
      middleware: [humanInTheLoopMiddleware({ interruptOn: { refund: true } }), vslToolMiddleware({ refund: cap })],
      checkpointer: new MemorySaver(),
    });
    await agent.invoke(ask, thread);
    expect(ran).toEqual([]);
    const decision = { type: "edit" as const, editedAction: { name: "refund", args: { amount: edited } } };
    const error = await caught(agent.invoke(new Command({ resume: { decisions: [decision] } }), thread));
    expect(ran).toEqual(expected);
    expect(gateErrorFrom(error) instanceof VSLGateDenied).toBe(edited > 500);
  });

  it("runs the gates before a pause again when the agent resumes", async () => {
    const ran: number[] = [];
    let first = 0;
    const agent = createAgent({
      model: new ScriptedModel([[{ name: "refund", args: { amount: 100 } }], "Done"]),
      tools: [refundTool(ran)],
      middleware: [vslToolMiddleware({ refund: [async () => void first++, async () => void interrupt("ok?")] })],
      checkpointer: new MemorySaver(),
    });
    await agent.invoke(ask, thread);
    await agent.invoke(new Command({ resume: "yes" }), thread);
    expect(first).toBe(2);
    expect(ran).toEqual([100]);
  });

  it.each([
    ["no middleware: its model is told, and it carries on", false],
    ["vslToolMiddleware too: it stops as well", true],
  ])("a refusal in an agent used as a tool, when the outer agent has %s", async (_, outerGated) => {
    const ran: number[] = [];
    const inner = createAgent({
      model: new ScriptedModel([[{ name: "refund", args: { amount: 9000 } }]]),
      tools: [refundTool(ran)],
      middleware: [vslToolMiddleware({ refund: cap })],
    });
    const askInner = tool(async () => String((await inner.invoke(ask)).messages.at(-1)?.content), {
      name: "refund_agent",
      description: "r",
      schema: z.object({}),
    });
    const outerModel = new ScriptedModel([[{ name: "refund_agent", args: {} }], "Done"]);
    const outer = createAgent({
      model: outerModel,
      tools: [askInner],
      middleware: outerGated ? [vslToolMiddleware({ another_tool: cap })] : [],
    });
    const error = await caught(outer.invoke(ask));
    expect(ran).toEqual([]);
    expect(gateErrorFrom(error) instanceof VSLGateDenied).toBe(outerGated);
    if (!outerGated) expect(String(outerModel.calls[1]?.at(-1)?.content)).toContain("cap");
  });
});
