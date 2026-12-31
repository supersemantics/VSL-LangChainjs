/** A chat model that plays back a script, so tests run a real agent offline. */

import { BaseChatModel } from "@langchain/core/language_models/chat_models";
import { AIMessage, type BaseMessage } from "@langchain/core/messages";

export interface ScriptedCall {
  name: string;
  args: Record<string, unknown>;
  id?: string;
}

/** Each turn is a list of tool calls, or the text of a final answer. */
export type ScriptedTurn = ScriptedCall[] | string;

export class ScriptedModel extends BaseChatModel {
  /** What the model was given, one entry per call. */
  readonly calls: BaseMessage[][] = [];

  constructor(private readonly turns: ScriptedTurn[]) {
    super({});
  }

  _llmType(): string {
    return "scripted";
  }

  override bindTools(): this {
    return this;
  }

  async _generate(messages: BaseMessage[]) {
    const turn = this.turns[this.calls.length];
    this.calls.push([...messages]);
    if (turn === undefined) throw new Error("The script has run out: the model was called more often than expected.");
    const message =
      typeof turn === "string"
        ? new AIMessage(turn)
        : new AIMessage({
            content: "",
            tool_calls: turn.map((call, i) => ({ type: "tool_call" as const, id: call.id ?? `call_${i + 1}`, name: call.name, args: call.args })),
          });
    return { generations: [{ text: typeof turn === "string" ? turn : "", message }] };
  }
}
