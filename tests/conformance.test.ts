import { describe, expect, it } from "vitest";
import { runConformanceSuite } from "@supersemantics/vsl-core";
import { LangChainAdapter } from "../src/adapter.js";

describe("LangChainAdapter", () => {
  it("is fully conformant -- runConformanceSuite returns no failures", async () => {
    const failures = await runConformanceSuite(new LangChainAdapter());
    expect(failures).toEqual([]);
  });
});
