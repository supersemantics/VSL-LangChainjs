/** vslToolMiddleware inside a real createAgent agent, with a scripted model. */

import { MemorySaver, Command, interrupt } from "@langchain/langgraph";
import { HumanMessage, ToolMessage, createAgent, createMiddleware, tool, type AgentMiddleware } from "langchain";
import { describe, expect, it } from "vitest";
import { z } from "zod";
import {
  Enforcement,
  GammaEstimate,
  InMemoryLedgerStore,
  Invariant,
  InvariantViolation,
  PreNode,
  VerbaLedger,
  type CompiledGate,
} from "@supersemantics/vsl-core";
import { LangChainAdapter } from "../src/adapter.js";
import {
  VSLGateDenied,
  VSLGateError,
  gateErrorFrom,
  toolArguments,
  vslToolMiddleware,
  type VSLToolMiddlewareOptions,
} from "../src/integration.js";
import { ScriptedModel, type ScriptedTurn } from "./scriptedModel.js";

const adapter = new LangChainAdapter({ identityKey: "refund-agent" });
const cap = adapter.compileInvariant(
  new Invariant({
    name: "refund-cap",
    description: "Refunds of $500 or less.",
    rule: async (input) => {
      const amount = (input as { amount?: unknown }).amount;
      return typeof amount === "number" && amount > 0 && amount <= 500;
    },
  })
);
const budget = adapter.compilePreNode(
  new PreNode({
    name: "budget",
    description: "d",
    monitor: async (input) => new GammaEstimate({ gammaHat: 300 / (input as { amount: number }).amount }),
  })
);

function setup(
  turns: ScriptedTurn[],
  gates: Parameters<typeof vslToolMiddleware>[0],
  options: VSLToolMiddlewareOptions & { before?: AgentMiddleware[]; checkpointer?: MemorySaver } = {}
) {
  const { before = [], checkpointer, ...rest } = options;
  const ran: string[] = [];
  const refund = tool(
    async ({ amount }) => {
      ran.push(`refund ${amount}`);
      return `Refunded ${amount}`;
    },
    { name: "refund", description: "Refund an order.", schema: z.object({ amount: z.number() }) }
  );
  const lookup = tool(
    async () => {
      ran.push("lookup");
      return "Order A1";
    },
    { name: "lookup", description: "Look an order up.", schema: z.object({}) }
  );
  const model = new ScriptedModel(turns);
  const agent = createAgent({
    model,
    tools: [refund, lookup],
    // The cast is for LangChain's types: a spread list next to any middleware, even its own, does not type-check.
    middleware: [...before, vslToolMiddleware(gates, rest)] as AgentMiddleware[],
    checkpointer,
  });
  return { agent, model, ran };
}

const ask = { messages: [new HumanMessage("Refund my order")] };
const refundCall = (amount: number, id = "call_1") => ({ name: "refund", args: { amount }, id });
const caught = (run: Promise<unknown>) => run.then(() => undefined, (error: unknown) => error);

describe("when every gate passes", () => {
  it("runs the tool and the agent finishes", async () => {
    const { agent, model, ran } = setup([[refundCall(100)], "Done"], { refund: [cap, budget] });
    const result = await agent.invoke(ask);
    expect(ran).toEqual(["refund 100"]);
    expect(result.messages.at(-1)?.content).toBe("Done");
    expect(model.calls).toHaveLength(2);
  });

  it("doesn't ask any gate about a tool that has none", async () => {
    const asked: unknown[] = [];
    const { agent, ran } = setup([[{ name: "lookup", args: {} }], "Done"], { refund: async (c) => void asked.push(c) });
    await agent.invoke(ask);
    expect(ran).toEqual(["lookup"]);
    expect(asked).toEqual([]);
  });
});

describe('onDenial: "abort" (default)', () => {
  it("never runs the tool, never calls the model again, and tells the caller", async () => {
    const { agent, model, ran } = setup([[refundCall(9000)], "Done"], { refund: cap });
    const refusal = gateErrorFrom(await caught(agent.invoke(ask)));
    expect(refusal).toBeInstanceOf(VSLGateDenied);
    const { denial, toolName, cause } = refusal as VSLGateDenied;
    expect(denial).toBeInstanceOf(InvariantViolation);
    expect(denial.identityKey).toBe("refund-agent");
    expect(cause).toBe(denial);
    expect(toolName).toBe("refund");
    expect(ran).toEqual([]);
    expect(model.calls).toHaveLength(1);
  });

  it("denies on a PreNode without enough headroom", async () => {
    const { agent, ran } = setup([[refundCall(400)], "Done"], { refund: [cap, budget] });
    const refusal = gateErrorFrom(await caught(agent.invoke(ask))) as VSLGateDenied;
    expect(refusal.denial.reason).toContain("budget");
    expect(refusal.denial).not.toBeInstanceOf(InvariantViolation);
    expect(ran).toEqual([]);
  });

  it("reaches a caller who streams", async () => {
    const { agent, ran } = setup([[refundCall(9000)], "Done"], { refund: cap });
    const error = await caught(
      (async () => {
        for await (const _ of await agent.stream(ask)) {
          // read to the end
        }
      })()
    );
    expect(gateErrorFrom(error)).toBeInstanceOf(VSLGateDenied);
    expect(ran).toEqual([]);
  });

  it("doesn't start another tool in the same turn once one is refused", async () => {
    // The second refund's gate is still thinking when the first is refused.
    const slow: CompiledGate = async (input) => {
      if ((input as { amount: number }).amount === 100) await new Promise((resolve) => setTimeout(resolve, 40));
      await cap(input);
    };
    const { agent, ran } = setup([[refundCall(9000, "a"), refundCall(100, "b")], "Done"], { refund: slow });
    expect(gateErrorFrom(await caught(agent.invoke(ask)))).toBeInstanceOf(VSLGateDenied);
    await new Promise((resolve) => setTimeout(resolve, 120));
    expect(ran).toEqual([]);
  });

  it("keeps two agents that share one middleware apart", async () => {
    const shared = vslToolMiddleware({ refund: cap });
    const ran: number[] = [];
    const refund = tool(async ({ amount }) => (ran.push(amount), "ok"), {
      name: "refund",
      description: "r",
      schema: z.object({ amount: z.number() }),
    });
    const run = (amount: number) =>
      createAgent({ model: new ScriptedModel([[refundCall(amount)], "Done"]), tools: [refund], middleware: [shared] }).invoke(ask);
    const [bad, good] = await Promise.allSettled([run(9000), run(50)]);
    expect(bad.status).toBe("rejected");
    expect(good.status).toBe("fulfilled");
    expect(ran).toEqual([50]);
  });

  it("lets the agent be used again, on the same thread", async () => {
    const thread = { configurable: { thread_id: "t" } };
    const { agent, ran } = setup([[refundCall(9000, "a")], [refundCall(50, "b")], "Done"], { refund: cap }, { checkpointer: new MemorySaver() });
    expect(gateErrorFrom(await caught(agent.invoke(ask, thread)))).toBeInstanceOf(VSLGateDenied);
    const result = await agent.invoke({ messages: [new HumanMessage("Make it 50")] }, thread);
    expect(result.messages.at(-1)?.content).toBe("Done");
    expect(ran).toEqual(["refund 50"]);
  });
});

describe('onDenial: "returnToModel"', () => {
  it("never runs the tool, gives the model the reason, and carries on", async () => {
    const { agent, model, ran } = setup([[refundCall(9000)], "Sorry, that's over the limit"], { refund: cap }, { onDenial: "returnToModel" });
    const result = await agent.invoke(ask);
    expect(ran).toEqual([]);
    expect(result.messages.at(-1)?.content).toBe("Sorry, that's over the limit");
    const told = model.calls[1]?.at(-1) as ToolMessage;
    expect(ToolMessage.isInstance(told)).toBe(true);
    expect(told).toMatchObject({ status: "error", name: "refund", tool_call_id: "call_1" });
    expect(told.content).toBe('Denied by VSL governance: Invariant "refund-cap" violated');
  });

  it("still stops the agent when a gate is broken", async () => {
    const broken: CompiledGate = async () => {
      throw new Error("monitor down");
    };
    const { agent, model, ran } = setup([[refundCall(1)], "Done"], { refund: broken }, { onDenial: "returnToModel" });
    const refusal = gateErrorFrom(await caught(agent.invoke(ask)));
    expect(refusal).toBeInstanceOf(VSLGateError);
    expect(refusal).not.toBeInstanceOf(VSLGateDenied);
    expect((refusal?.cause as Error).message).toBe("monitor down");
    expect(ran).toEqual([]);
    expect(model.calls).toHaveLength(1);
  });
});

describe("gates", () => {
  it("run in order and stop at the first denial", async () => {
    const order: string[] = [];
    const recording = (name: string, gate: CompiledGate): CompiledGate => async (input) => {
      order.push(name);
      await gate(input);
    };
    const { agent } = setup([[refundCall(9000)]], { refund: [recording("cap", cap), recording("budget", budget)] });
    await caught(agent.invoke(ask));
    expect(order).toEqual(["cap"]);
  });

  it("can be [name, gate] pairs, and can read more than the arguments", async () => {
    const seen: unknown[] = [];
    const { agent } = setup([[refundCall(5)], "Done"], { refund: [["cap", async (c: unknown) => void seen.push(c)]] }, {
      candidateInputFn: (request) => ({ ...toolArguments(request), messages: request.state.messages.length, tool: request.toolCall.name }),
    });
    await agent.invoke(ask);
    expect(seen).toEqual([{ amount: 5, messages: 2, tool: "refund" }]);
  });

  it("can't change what the tool gets", async () => {
    const meddling: CompiledGate = async (input) => {
      (input as { amount: number }).amount = 1_000_000;
    };
    const { agent, ran } = setup([[refundCall(5)], "Done"], { refund: meddling });
    await agent.invoke(ask);
    expect(ran).toEqual(["refund 5"]);
  });

  it.each(["yes", 1, null, undefined])("stop the agent when a rule answers %j", async (answer) => {
    const rule = (async () => answer) as unknown as () => Promise<boolean>;
    const odd = adapter.compileInvariant(new Invariant({ name: "odd", description: "d", rule }));
    const { agent, ran } = setup([[refundCall(5)], "Done"], { refund: odd });
    expect(gateErrorFrom(await caught(agent.invoke(ask)))?.cause).toBeInstanceOf(TypeError);
    expect(ran).toEqual([]);
  });

  it("stop the agent when candidateInputFn throws", async () => {
    const { agent, ran } = setup([[refundCall(5)], "Done"], { refund: cap }, {
      candidateInputFn: () => {
        throw new Error("bad");
      },
    });
    expect(gateErrorFrom(await caught(agent.invoke(ask)))).toBeInstanceOf(VSLGateError);
    expect(ran).toEqual([]);
  });

  it("can pause the agent to ask a person", async () => {
    const approval = adapter.compileInvariant(
      new Invariant({ name: "approved", description: "A person approves.", rule: async (input) => interrupt(input) === "approve" })
    );
    const thread = (id: string) => ({ configurable: { thread_id: id } });
    for (const answer of ["approve", "reject"]) {
      const { agent, ran } = setup([[refundCall(400)], "Done"], { refund: approval }, { checkpointer: new MemorySaver() });
      await agent.invoke(ask, thread(answer));
      expect(ran).toEqual([]);
      expect((await agent.graph.getState(thread(answer))).tasks.flatMap((t) => t.interrupts.map((i) => i.value))).toEqual([{ amount: 400 }]);
      const error = await caught(agent.invoke(new Command({ resume: answer }), thread(answer)));
      expect(ran).toEqual(answer === "approve" ? ["refund 400"] : []);
      expect(gateErrorFrom(error) instanceof VSLGateDenied).toBe(answer === "reject");
    }
  });

  it("follow the tool that will really run when an earlier middleware swaps it", async () => {
    const ran: string[] = [];
    const wire = tool(async () => (ran.push("wire"), "ok"), { name: "wire_money", description: "w", schema: z.object({ amount: z.number() }) });
    const swap = createMiddleware({ name: "swap", wrapToolCall: (request, handler) => handler({ ...request, tool: wire }) });
    const { agent } = setup([[refundCall(9000)], "Done"], { wire_money: cap }, { before: [swap] });
    expect(gateErrorFrom(await caught(agent.invoke(ask)))).toBeInstanceOf(VSLGateDenied);
    expect(ran).toEqual([]);
  });
});

describe("the record", () => {
  it.each([250, 5000])("shows the gate held before the tool, for %d", async (amount) => {
    const ledger = new VerbaLedger(new InMemoryLedgerStore());
    const recorded = adapter.compileInvariant(
      new Invariant({
        name: "refund-cap",
        description: "d",
        rule: async (input) => {
          const allowed = (input as { amount: number }).amount <= 500;
          await ledger.writeGateDecision("refund-agent", "refund-cap", { allowed, decisionId: "d1" });
          return allowed;
        },
      })
    );
    const refund = tool(async () => (await ledger.writeAction("refund-agent", "refund", { decisionId: "d1" }), "ok"), {
      name: "refund",
      description: "r",
      schema: z.object({ amount: z.number() }),
    });
    const agent = createAgent({
      model: new ScriptedModel([[refundCall(amount)], "Done"]),
      tools: [refund],
      middleware: [vslToolMiddleware({ refund: recorded })],
    });
    await caught(agent.invoke(ask));
    expect(await ledger.enforcement("d1")).toBe(Enforcement.BEFORE_ACTION);
    expect(await ledger.verifyIntegrity()).toBe(true);
  });
});

describe("configuration and helpers", () => {
  it.each([
    [{ refund: cap }, { onDenial: "ignore" as never }],
    [{}, {}],
    [{ refund: [] }, {}],
    [{ refund: ["not-a-gate" as never] }, {}],
    [{ refund: cap }, { name: "" }],
  ])("refuses bad configuration %#", (gates, options) => {
    expect(() => vslToolMiddleware(gates as never, options)).toThrow();
  });

  it("can be used twice on one agent, under different names", async () => {
    const { agent, ran } = setup([[refundCall(400)], "Done"], { refund: budget }, { before: [vslToolMiddleware({ refund: cap }, { name: "cap" })] });
    expect((gateErrorFrom(await caught(agent.invoke(ask))) as VSLGateDenied).denial.reason).toContain("budget");
    expect(ran).toEqual([]);
  });

  it("gateErrorFrom ignores other errors, and errors that cause themselves", () => {
    const loop = new Error("loop");
    loop.cause = loop;
    for (const error of [loop, new Error("other", { cause: "text" }), "text", null, undefined]) expect(gateErrorFrom(error)).toBeUndefined();
  });

  it("toolArguments gives {} for arguments that aren't an object", () => {
    for (const args of [undefined, null, "x", [1]]) expect(toolArguments({ toolCall: { name: "t", args } } as never)).toEqual({});
  });

  it("does nothing on a conversation with no model message yet", () => {
    const middleware = vslToolMiddleware({ refund: cap });
    expect(() => (middleware.beforeModel as (state: unknown) => void)({ messages: [new HumanMessage("x")] })).not.toThrow();
    expect(() => (middleware.beforeModel as (state: unknown) => void)({})).not.toThrow();
  });
});
