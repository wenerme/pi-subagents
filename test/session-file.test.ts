import { existsSync, linkSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fauxAssistantMessage, fauxText } from "@earendil-works/pi-ai";
import { type AgentSession, initTheme, parseSessionEntries, SessionManager } from "@earendil-works/pi-coding-agent";
import { afterEach, describe, expect, it, vi } from "vitest";
import { AgentManager } from "../src/agent-manager.js";
import { AGENT_RECORD_ENTRY_TYPE, type AgentRecordEntryData, agentRecordEntryData, reopenTarget } from "../src/agent-record-entry.js";
import { type RunOptions, resumeAgent, runAgent } from "../src/agent-runner.js";
import { registerAgents } from "../src/agent-types.js";
import subagentsExtension from "../src/index.js";
import { SubagentScheduler } from "../src/schedule.js";
import { ScheduleStore } from "../src/schedule-store.js";
import { acquireLane, acquireSessionFileLock } from "../src/session-file-lock.js";
import { type AgentConfig } from "../src/types.js";
import { AgentWidget } from "../src/ui/agent-widget.js";
import { ctx as extensionContext, hermeticDir, makePi, textOf } from "./helpers/boot-extension.js";
import { fauxModelBackend } from "./helpers/faux-model-backend.js";
import { registerFauxProvider } from "./helpers/pi-ai.js";

function makeConfig(overrides: Partial<AgentConfig> = {}): AgentConfig {
  return {
    name: "lane-agent", description: "Lane agent", builtinToolNames: [], extensions: false,
    skills: false, systemPrompt: "Reply exactly as instructed.", promptMode: "replace", ...overrides,
  };
}

function makeContext(cwd: string, model: ReturnType<ReturnType<typeof registerFauxProvider>["getModel"]>, backend: ReturnType<typeof fauxModelBackend>, parentSessionFile?: string) {
  return {
    cwd, model, modelRegistry: { ...backend.modelRegistry, runtime: backend.modelRuntime },
    getSystemPrompt: () => "parent prompt", isProjectTrusted: () => true,
    sessionManager: { getSessionFile: () => parentSessionFile, getBranch: () => [] },
  } as unknown as Parameters<typeof runAgent>[0];
}

const dirs: string[] = [];
afterEach(() => {
  registerAgents(new Map());
  for (const dir of dirs.splice(0)) rmSync(dir, { recursive: true, force: true });
});

function tempDir(): string {
  const dir = mkdtempSync(join(tmpdir(), "pi-session-file-integration-"));
  dirs.push(dir);
  return dir;
}

describe("explicit session_file persistence", () => {
  it("creates then appends the same real session without changing its history prefix", async () => {
    const cwd = tempDir();
    const file = join(cwd, "nested", "lane.jsonl");
    initTheme(undefined, false);
    registerAgents(new Map([["lane-agent", makeConfig()]]));
    const faux = registerFauxProvider({ provider: "faux", models: [{ id: "faux-1", contextWindow: 200_000 }] });
    try {
      faux.setResponses([fauxAssistantMessage([fauxText("FIRST")]), fauxAssistantMessage([fauxText("SECOND")]), fauxAssistantMessage([fauxText("THIRD")])]);
      const model = faux.getModel();
      const backend = fauxModelBackend(model);
      const ctx = makeContext(cwd, model, backend);
      const first = await runAgent(ctx, "lane-agent", "first prompt", { pi: {} as RunOptions["pi"], sessionFile: file });
      const id = first.session.sessionId;
      const prefix = readFileSync(file, "utf8");
      first.session.dispose();
      const secondCwd = tempDir();
      const second = await runAgent(makeContext(secondCwd, model, backend, join(cwd, "different-parent.jsonl")), "lane-agent", "second prompt", {
        pi: {} as RunOptions["pi"], resumeSessionFile: file, sessionFileExplicit: true,
      });
      expect(second.session.sessionId).toBe(id);
      expect(readFileSync(file, "utf8").startsWith(prefix)).toBe(true);
      const entries = parseSessionEntries(readFileSync(file, "utf8"));
      expect(entries.filter(entry => entry.type === "session")).toHaveLength(1);
      expect(second.session.sessionManager?.getCwd()).toBe(secondCwd);
      let beginPrompt!: () => void;
      let finishPrompt!: () => void;
      const promptStarted = new Promise<void>(resolve => { beginPrompt = resolve; });
      second.session.prompt = async () => {
        beginPrompt();
        await new Promise<void>(resolve => { finishPrompt = resolve; });
      };
      const reload = vi.spyOn(second.session.sessionManager, "setSessionFile");
      const resuming = resumeAgent(second.session, "resume prompt", { type: "lane-agent" });
      await promptStarted;
      expect(reload).not.toHaveBeenCalled();
      expect(existsSync(`${file}.lock`)).toBe(true);
      await expect(runAgent(ctx, "lane-agent", "overlap", { pi: {} as RunOptions["pi"], sessionFile: file }))
        .rejects.toThrow(/already in use/);
      finishPrompt();
      await resuming;
      const release = await acquireSessionFileLock(file);
      await release();
      second.session.dispose();
    } finally {
      faux.unregister();
    }
  });


  it("resumes a retained session from the latest lane branch and holds the lock through drain", async () => {
    const cwd = tempDir();
    const file = join(cwd, "shared-lane.jsonl");
    registerAgents(new Map([["lane-agent", makeConfig()]]));
    const faux = registerFauxProvider({ provider: "faux", models: [{ id: "faux-1", contextWindow: 200_000 }] });
    const manager = new AgentManager();
    const draining = Promise.withResolvers<void>();
    const finishDrain = Promise.withResolvers<boolean>();
    let retained: AgentSession | undefined;
    try {
      const requestHistory = vi.fn();
      faux.setResponses([
        fauxAssistantMessage([fauxText("A-REPLY")]),
        fauxAssistantMessage([fauxText("B-REPLY")]),
        request => {
          requestHistory(request.messages, existsSync(`${file}.lock`));
          return fauxAssistantMessage([fauxText("A-RESUMED")]);
        },
      ]);
      const model = faux.getModel();
      const backend = fauxModelBackend(model);
      const opts = { pi: {} as RunOptions["pi"], sessionFile: file };
      const { session } = await runAgent(makeContext(cwd, model, backend), "lane-agent", "A prompt", opts);
      retained = session;
      const id = session.sessionId;
      const second = await runAgent(makeContext(tempDir(), model, backend), "lane-agent", "B prompt", opts);
      const projectedLen = second.session.messages.length;
      second.session.dispose();
      const prefix = readFileSync(file, "utf8");
      expect(prefix).toContain("B-REPLY");

      vi.spyOn(manager, "waitForChild").mockImplementationOnce(() => {
        draining.resolve();
        return finishDrain.promise;
      });
      const refresh = vi.spyOn(session, "refreshContext");
      const onStarted = vi.fn((startLen: number) => ({
        startLen, last: session.messages.at(-1), refreshed: refresh.mock.calls.length,
      }));
      const resuming = resumeAgent(session, "A resume prompt", { type: "lane-agent", onStarted, children: { manager, parentAgentId: "a" } });
      try {
        await Promise.race([draining.promise, resuming]);
        expect(existsSync(`${file}.lock`)).toBe(true);
        await expect(acquireLane(file, cwd)).rejects.toThrow(/already in use/);
      } finally {
        finishDrain.resolve(false);
        await resuming;
      }
      expect(await resuming).toMatchObject({ text: "A-RESUMED" });
      expect.soft(requestHistory).toHaveBeenCalledExactlyOnceWith(
        expect.arrayContaining([expect.objectContaining({ role: "assistant", content: expect.arrayContaining([expect.objectContaining({ text: "B-REPLY" })]) })]),
        true,
      );
      const bytes = readFileSync(file, "utf8");
      expect(bytes.startsWith(prefix)).toBe(true);
      expect(parseSessionEntries(bytes).filter(entry => entry.type === "session")).toHaveLength(1);
      const reopened = SessionManager.open(file);
      const branchMessages = reopened.getBranch().filter(entry => entry.type === "message").map(entry => entry.message);
      expect.soft(branchMessages.filter(message => message.role === "user").map(message => message.content))
        .toEqual(["A prompt", "B prompt", "A resume prompt"].map(text => [{ type: "text", text }]));
      expect.soft(branchMessages.filter(message => message.role === "assistant").map(message => message.content))
        .toEqual(["A-REPLY", "B-REPLY", "A-RESUMED"].map(text => [{ type: "text", text }]));
      expect(onStarted).toHaveReturnedWith({
        startLen: projectedLen,
        last: expect.objectContaining({ role: "assistant", content: [{ type: "text", text: "B-REPLY" }] }),
        refreshed: 1,
      });
      expect(session.sessionId).toBe(id);
      expect(session.sessionManager.getCwd()).toBe(cwd);
      expect(existsSync(`${file}.lock`)).toBe(false);
    } finally {
      retained?.dispose();
      await manager.dispose();
      faux.unregister();
    }
  });

  it.each([
    { surface: "Agent resume", outcome: "completed" },
    { surface: "@handle", outcome: "completed" },
    { surface: "@handle", outcome: "stopped" },
  ])("retries a locked saved explicit lane by $surface and preserves its $outcome outcome", async ({ surface, outcome }) => {
    const sandbox = hermeticDir({
      settings: { schedulingEnabled: false, outputTranscript: false },
      agentFiles: { "lane-agent": "---\ndescription: Lane agent\nextensions: false\nskills: false\n---\nReply as instructed.\n" },
    });
    const file = join(sandbox.dir, "saved-lane.jsonl");
    const faux = registerFauxProvider({ provider: "faux", models: [{ id: "faux-1", contextWindow: 200_000 }] });
    const { pi, tools, lifecycle } = makePi();
    const spawn = vi.spyOn(AgentManager.prototype, "spawn");
    const providerStarted = Promise.withResolvers<void>();
    const releaseProvider = Promise.withResolvers<void>();
    let retryRun: Promise<string> | undefined;
    try {
      initTheme(undefined, false);
      registerAgents(new Map([["lane-agent", makeConfig()]]));
      const retryResponse = vi.fn(async () => {
        providerStarted.resolve();
        if (surface === "@handle") await releaseProvider.promise;
        return fauxAssistantMessage([fauxText("RETRY-REPLY")]);
      });
      faux.setResponses([fauxAssistantMessage([fauxText("SAVED-REPLY")]), retryResponse]);
      const model = faux.getModel();
      const backend = fauxModelBackend(model);
      const seed = await runAgent(makeContext(sandbox.dir, model, backend), "lane-agent", "original prompt", { pi, sessionFile: file });
      const sessionId = seed.session.sessionId;
      seed.session.dispose();
      const bytes = readFileSync(file, "utf8");
      const saved: AgentRecordEntryData = {
        id: "saved-id", type: "lane-agent", description: "Lane agent", handle: "lane-agent-2", alias: "lane-review",
        status: "completed", startedAt: 0, sessionFile: file, sessionFileExplicit: true,
      };
      const branch = [{ type: "custom", customType: AGENT_RECORD_ENTRY_TYPE, data: saved }];
      pi.appendEntry.mockImplementation((customType: string, data: AgentRecordEntryData) => branch.push({ type: "custom", customType, data }));
      subagentsExtension(pi);
      const ctx = extensionContext({
        cwd: sandbox.dir, model, modelRegistry: { ...backend.modelRegistry, runtime: backend.modelRuntime },
        isProjectTrusted: () => true, sessionManager: { getSessionId: () => "parent", getBranch: () => branch },
      });
      await lifecycle.get("session_start")!({ type: "session_start" }, ctx);
      const foreground = (prompt: string) => tools.get("Agent").execute("tc", {
        resume: saved.id, prompt, description: "Continue lane", subagent_type: saved.type, run_in_background: false,
      }, undefined, undefined, ctx);
      const invoke = (prompt: string) => surface === "Agent resume"
        ? foreground(prompt)
        : lifecycle.get("input")!({ source: "interactive", text: `@${saved.handle} ${prompt}` }, ctx);
      // Cover the in-process guard and the on-disk wx collision separately.
      const busy = surface === "Agent resume" ? /already in use/ : /lock exists at/;
      const release = surface === "Agent resume" ? await acquireLane(file, sandbox.dir) : undefined;
      if (!release) writeFileSync(`${file}.lock`, "{}", { flag: "wx" });
      try {
        const first = await invoke("blocked prompt");
        if (surface === "Agent resume") expect(textOf(first)).toMatch(busy);
        else expect(first).toEqual({ action: "handled" });
        const failed = spawn.mock.contexts.at(-1)!.getRecord(saved.id)!;
        await failed.promise;
        expect(failed).toMatchObject({ status: "error", sessionFile: file, handle: saved.handle, alias: saved.alias });
        expect(failed.session).toBeUndefined();
        expect(retryResponse).not.toHaveBeenCalled();
        expect(readFileSync(file, "utf8")).toBe(bytes);
        const result = await tools.get("get_subagent_result").execute("result", { agent_id: saved.handle }, undefined, undefined, ctx);
        expect(textOf(result)).toMatch(busy);
      } finally {
        if (release) await release();
        else rmSync(`${file}.lock`);
      }
      const retry = await invoke("retry prompt");
      const manager = spawn.mock.contexts.at(-1)!;
      const running = manager.getRecord(saved.id)!;
      retryRun = running.promise;
      expect(retryRun).toBeDefined();
      if (surface === "Agent resume") {
        expect(textOf(retry)).toContain("RETRY-REPLY");
      } else {
        await Promise.race([providerStarted.promise, retryRun]);
        expect(running).toMatchObject({ status: "running", isBackground: true });
        expect(running.session?.sessionId).toBe(sessionId);
        expect(existsSync(`${file}.lock`)).toBe(true);
        const controller = running.abortController;
        const markRunning = vi.spyOn(AgentWidget.prototype, "markRunning");
        const markFinished = vi.spyOn(AgentWidget.prototype, "markFinished");
        const resume = vi.spyOn(manager, "resume");
        const rejectForeground = async (reason: "running" | "settling") => {
          const status = running.status;
          const rejected = await foreground("must not reach the runner");
          expect.soft(textOf(rejected)).toContain(`is still ${reason}`);
          expect.soft(resume).not.toHaveBeenCalled();
          expect.soft(markRunning).not.toHaveBeenCalled();
          expect.soft(markFinished).not.toHaveBeenCalled();
          expect.soft(await manager.resume(saved.id, "must not reach the runner either")).toBeUndefined();
          resume.mockClear();
          expect.soft(manager.getRecord(saved.id)).toBe(running);
          expect.soft(running.abortController).toBe(controller);
          expect.soft(running.promise).toBe(retryRun);
          expect.soft(running).toMatchObject({ status, isBackground: true });
          expect.soft(existsSync(`${file}.lock`)).toBe(true);
        };
        try {
          await rejectForeground("running");
          if (outcome === "stopped") {
            expect(manager.abort(saved.id)).toBe(true);
            expect.soft(controller?.signal.aborted).toBe(true);
            expect.soft(manager.isSettling(saved.id)).toBe(true);
            await rejectForeground("settling");
          }
        } finally {
          resume.mockRestore();
          markRunning.mockRestore();
          markFinished.mockRestore();
        }
      }
      releaseProvider.resolve();
      await retryRun;
      expect.soft(manager.getRecord(saved.id)).toMatchObject({ status: outcome, handle: saved.handle, alias: saved.alias, sessionFile: file });
      expect(manager.getRecord(saved.id)?.session?.sessionId).toBe(sessionId);
      expect(retryResponse).toHaveBeenCalledTimes(1);
      expect(existsSync(`${file}.lock`)).toBe(false);
      const finishedBytes = readFileSync(file, "utf8");
      expect(finishedBytes).not.toContain("must not reach the runner");
      if (outcome === "completed") expect(finishedBytes).toContain("RETRY-REPLY");
      if (surface === "@handle") {
        lifecycle.get("turn_end")!({ message: { role: "assistant", stopReason: "stop" } });
        expect(pi.sendMessage).toHaveBeenCalledExactlyOnceWith(expect.objectContaining({
          customType: "subagent-notification",
          details: expect.objectContaining({ id: saved.id, status: outcome }),
        }), { deliverAs: "steer", triggerTurn: true });
      }
    } finally {
      releaseProvider.resolve();
      await retryRun;
      spawn.mockRestore();
      await lifecycle.get("session_shutdown")?.({ reason: "quit" });
      faux.unregister();
      sandbox.restore();
    }
  });

  it("rejects an explicit lane that aliases the calling session", async () => {
    const cwd = tempDir();
    const file = join(cwd, "main.jsonl");
    initTheme(undefined, false);
    registerAgents(new Map([["lane-agent", makeConfig()]]));
    const faux = registerFauxProvider({ provider: "faux", models: [{ id: "faux-1", contextWindow: 200_000 }] });
    try {
      faux.setResponses([fauxAssistantMessage([fauxText("MAIN")]), fauxAssistantMessage([fauxText("SHOULD-NOT-APPEND")])]);
      const model = faux.getModel();
      const backend = fauxModelBackend(model);
      const seed = await runAgent(makeContext(cwd, model, backend), "lane-agent", "main", {
        pi: {} as RunOptions["pi"], sessionFile: file,
      });
      const bytes = readFileSync(file, "utf8");
      seed.session.dispose();
      await expect(runAgent(makeContext(cwd, model, backend, file), "lane-agent", "alias", {
        pi: {} as RunOptions["pi"], sessionFile: "./main.jsonl",
      })).rejects.toThrow(/session file of the calling agent or one of its parents/);
      expect(existsSync(`${file}.lock`)).toBe(false);
      expect(readFileSync(file, "utf8")).toBe(bytes);
    } finally {
      faux.unregister();
    }
  });

  it("rejects an explicit lane that hard-links the calling session", async () => {
    const cwd = tempDir();
    const file = join(cwd, "main.jsonl");
    const alias = join(cwd, "main-alias.jsonl");
    initTheme(undefined, false);
    registerAgents(new Map([["lane-agent", makeConfig()]]));
    const faux = registerFauxProvider({ provider: "faux", models: [{ id: "faux-1", contextWindow: 200_000 }] });
    try {
      faux.setResponses([fauxAssistantMessage([fauxText("MAIN")])]);
      const model = faux.getModel();
      const backend = fauxModelBackend(model);
      const seed = await runAgent(makeContext(cwd, model, backend), "lane-agent", "main", {
        pi: {} as RunOptions["pi"], sessionFile: file,
      });
      seed.session.dispose();
      linkSync(file, alias);
      await expect(runAgent(makeContext(cwd, model, backend, file), "lane-agent", "hard-link alias", {
        pi: {} as RunOptions["pi"], sessionFile: alias,
      })).rejects.toThrow(/hard links/);
      expect(existsSync(`${file}.lock`)).toBe(false);
      expect(existsSync(`${alias}.lock`)).toBe(false);
    } finally {
      faux.unregister();
    }
  });

  it("rejects case-folded aliases of absent caller and ancestor sessions", async () => {
    const cwd = tempDir();
    const callerFile = join(cwd, "caller-session.jsonl");
    const callerAlias = join(cwd, "Caller-Session.jsonl");
    const ancestorFile = join(cwd, "ancestor-session.jsonl");
    const ancestorAlias = join(cwd, "Ancestor-Session.jsonl");
    initTheme(undefined, false);
    registerAgents(new Map([["lane-agent", makeConfig()]]));
    const faux = registerFauxProvider({ provider: "faux", models: [{ id: "faux-1", contextWindow: 200_000 }] });
    try {
      const model = faux.getModel();
      const backend = fauxModelBackend(model);
      const ctx = makeContext(cwd, model, backend, callerFile);
      await expect(runAgent(ctx, "lane-agent", "caller alias", {
        pi: {} as RunOptions["pi"], sessionFile: callerAlias,
      })).rejects.toThrow(/session file of the calling agent or one of its parents/);
      await expect(runAgent(makeContext(cwd, model, backend), "lane-agent", "ancestor alias", {
        pi: {} as RunOptions["pi"], sessionFile: ancestorAlias, reservedSessionFiles: [ancestorFile],
      })).rejects.toThrow(/session file of the calling agent or one of its parents/);
      for (const file of [callerFile, callerAlias, ancestorFile, ancestorAlias]) {
        expect(existsSync(file)).toBe(false);
        expect(existsSync(`${file}.lock`)).toBe(false);
      }
    } finally {
      faux.unregister();
    }
  });

  it("rejects an explicit lane reserved by an ancestor agent", async () => {
    const cwd = tempDir();
    const file = join(cwd, "ancestor.jsonl");
    initTheme(undefined, false);
    registerAgents(new Map([["lane-agent", makeConfig()]]));
    const faux = registerFauxProvider({ provider: "faux", models: [{ id: "faux-1", contextWindow: 200_000 }] });
    try {
      faux.setResponses([fauxAssistantMessage([fauxText("ANCESTOR")]), fauxAssistantMessage([fauxText("SHOULD-NOT-APPEND")])]);
      const model = faux.getModel();
      const backend = fauxModelBackend(model);
      const seed = await runAgent(makeContext(cwd, model, backend), "lane-agent", "ancestor", {
        pi: {} as RunOptions["pi"], sessionFile: file,
      });
      const bytes = readFileSync(file, "utf8");
      seed.session.dispose();
      await expect(runAgent(makeContext(cwd, model, backend), "lane-agent", "alias ancestor", {
        pi: {} as RunOptions["pi"], sessionFile: file, reservedSessionFiles: [file],
      })).rejects.toThrow(/session file of the calling agent or one of its parents/);
      expect(existsSync(`${file}.lock`)).toBe(false);
      expect(readFileSync(file, "utf8")).toBe(bytes);
    } finally {
      faux.unregister();
    }
  });


  it("does not lock or use a frontmatter lane for an explicit-false legacy reopen", async () => {
    const cwd = tempDir();
    const frontmatterLane = join(cwd, "configured-lane.jsonl");
    initTheme(undefined, false);
    registerAgents(new Map([["lane-agent", makeConfig()]]));
    const faux = registerFauxProvider({ provider: "faux", models: [{ id: "faux-1", contextWindow: 200_000 }] });
    try {
      faux.setResponses([fauxAssistantMessage([fauxText("LEGACY")]), fauxAssistantMessage([fauxText("REOPENED")])]);
      const model = faux.getModel();
      const backend = fauxModelBackend(model);
      const first = await runAgent(makeContext(cwd, model, backend), "lane-agent", "seed", { pi: {} as RunOptions["pi"] });
      const sessionFile = first.session.sessionManager?.getSessionFile();
      if (!sessionFile) throw new Error("initial session was not persisted");
      first.session.dispose();
      registerAgents(new Map([[
        "lane-agent", makeConfig({ sessionFile: frontmatterLane }),
      ]]));
      const reopened = await runAgent(makeContext(cwd, model, backend), "lane-agent", "reopen", {
        pi: {} as RunOptions["pi"], resumeSessionFile: sessionFile, sessionFileExplicit: false,
      });
      expect(reopened.session.sessionManager?.getSessionFile()).toBe(sessionFile);
      expect(existsSync(`${sessionFile}.lock`)).toBe(false);
      expect(existsSync(frontmatterLane)).toBe(false);
      expect(existsSync(`${frontmatterLane}.lock`)).toBe(false);
      reopened.session.dispose();
    } finally {
      faux.unregister();
    }
  });


  it("reopens a saved explicit record through its persisted entry marker", async () => {
    const cwd = tempDir();
    const file = join(cwd, "saved-lane.jsonl");
    registerAgents(new Map([["lane-agent", makeConfig()]]));
    const faux = registerFauxProvider({ provider: "faux", models: [{ id: "faux-1", contextWindow: 200_000 }] });
    try {
      faux.setResponses([fauxAssistantMessage([fauxText("SAVED")]), fauxAssistantMessage([fauxText("REOPENED")])]);
      const model = faux.getModel();
      const backend = fauxModelBackend(model);
      const ctx = makeContext(cwd, model, backend);
      const first = await runAgent(ctx, "lane-agent", "first", { pi: {} as RunOptions["pi"], sessionFile: file });
      const data = agentRecordEntryData({
        id: first.session.sessionId, type: "lane-agent", description: "lane", status: "completed", startedAt: Date.now(),
        sessionFile: file, sessionFileExplicit: true,
      } as any);
      const reopen = reopenTarget(data.type, data.sessionFile, data.worktreeLost);
      expect(reopen.ok).toBe(true);
      if (!reopen.ok) throw new Error(reopen.reason);
      const continued = await runAgent(ctx, reopen.type, "continue", {
        pi: {} as RunOptions["pi"], resumeSessionFile: reopen.sessionFile, sessionFileExplicit: data.sessionFileExplicit,
      });
      expect(continued.session.sessionId).toBe(first.session.sessionId);
      first.session.dispose();
      continued.session.dispose();
    } finally {
      faux.unregister();
    }
  });

  it("runs a scheduled session through eviction and saved-entry reopen with the real runner", async () => {
    const cwd = tempDir();
    const file = join(cwd, "scheduled-lane.jsonl");
    initTheme(undefined, false);
    registerAgents(new Map([["lane-agent", makeConfig()]]));
    const faux = registerFauxProvider({ provider: "faux", models: [{ id: "faux-1", contextWindow: 200_000 }] });
    const entries: ReturnType<typeof agentRecordEntryData>[] = [];
    const manager = new AgentManager(record => entries.push(agentRecordEntryData(record)));
    const scheduler = new SubagentScheduler();
    const store = new ScheduleStore(join(cwd, "schedule.json"));
    try {
      faux.setResponses([fauxAssistantMessage([fauxText("SCHEDULED")]), fauxAssistantMessage([fauxText("REOPENED")])]);
      const model = faux.getModel();
      const backend = fauxModelBackend(model);
      const context = makeContext(cwd, model, backend);
      scheduler.start({ events: { emit: () => {} } } as any, context, manager, store);
      const job = scheduler.addJob({
        name: "lane", description: "lane", schedule: "1h", subagent_type: "lane-agent", prompt: "first",
        session_file: file,
      });
      await (scheduler as any).executeJob(job.id);
      await vi.waitFor(() => expect(entries).toHaveLength(1));
      const saved = entries.at(-1)!;
      const reopen = reopenTarget(saved.type, saved.sessionFile, saved.worktreeLost);
      expect(reopen.ok).toBe(true);
      if (!reopen.ok) throw new Error(reopen.reason);
      const originalId = saved.id;
      const completed = manager.getRecord(originalId)!;
      const originalSessionId = completed.session?.sessionId;
      completed.completedAt = Date.now() - 11 * 60_000;
      (manager as any).cleanup();
      expect(manager.getRecord(originalId)).toBeUndefined();
      const observed: { id?: string; locked?: boolean } = {};
      const continued = await manager.spawnAndWait({} as any, context, reopen.type, "continue", {
        description: saved.description,
        resumeSessionFile: reopen.sessionFile,
        sessionFileExplicit: saved.sessionFileExplicit === true,
        reclaim: { id: originalId },
        onSessionCreated: session => {
          observed.id = session.sessionId;
          observed.locked = existsSync(`${file}.lock`);
        },
      });
      expect(observed).toEqual({ id: originalSessionId, locked: true });
      expect(readFileSync(file, "utf8")).toContain("SCHEDULED");
      expect(continued.record.session?.sessionId).toBe(originalSessionId);
      expect(existsSync(`${file}.lock`)).toBe(false);
    } finally {
      scheduler.stop();
      manager.dispose();
      faux.unregister();
    }
  });

  it("initializes an empty lane file and prefers session_file over a different resume target", async () => {
    const cwd = tempDir();
    const emptyFile = join(cwd, "empty.jsonl");
    const otherFile = join(cwd, "other.jsonl");
    writeFileSync(emptyFile, "");
    registerAgents(new Map([["lane-agent", makeConfig()]]));
    const faux = registerFauxProvider({ provider: "faux", models: [{ id: "faux-1", contextWindow: 200_000 }] });
    try {
      faux.setResponses([
        fauxAssistantMessage([fauxText("EMPTY-LANE")]),
        fauxAssistantMessage([fauxText("OTHER-LANE")]),
        fauxAssistantMessage([fauxText("PREFERRED-LANE")]),
      ]);
      const model = faux.getModel();
      const backend = fauxModelBackend(model);
      const ctx = makeContext(cwd, model, backend);
      const first = await runAgent(ctx, "lane-agent", "empty", { pi: {} as RunOptions["pi"], sessionFile: emptyFile });
      const other = await runAgent(ctx, "lane-agent", "other", { pi: {} as RunOptions["pi"], sessionFile: otherFile });
      const preferred = await runAgent(ctx, "lane-agent", "prefer explicit", {
        pi: {} as RunOptions["pi"], sessionFile: emptyFile, resumeSessionFile: otherFile, sessionFileExplicit: true,
      });
      expect(preferred.session.sessionId).toBe(first.session.sessionId);
      expect(preferred.session.sessionId).not.toBe(other.session.sessionId);
      expect(parseSessionEntries(readFileSync(emptyFile, "utf8"))[0]).toMatchObject({ type: "session", cwd });
      first.session.dispose();
      other.session.dispose();
      preferred.session.dispose();
    } finally {
      faux.unregister();
    }
  });

  it("releases the lane if session-created setup throws", async () => {
    const cwd = tempDir();
    const file = join(cwd, "setup.jsonl");
    registerAgents(new Map([["lane-agent", makeConfig()]]));
    const faux = registerFauxProvider({ provider: "faux", models: [{ id: "faux-1", contextWindow: 200_000 }] });
    try {
      const model = faux.getModel();
      const backend = fauxModelBackend(model);
      await expect(runAgent(makeContext(cwd, model, backend), "lane-agent", "go", {
        pi: {} as RunOptions["pi"], sessionFile: file,
        onSessionCreated: () => { throw new Error("setup failed"); },
      })).rejects.toThrow("setup failed");
      const release = await acquireSessionFileLock(file);
      await release();
    } finally {
      faux.unregister();
    }
  });

  it("rejects non-session bytes without modifying them and releases its lane lock", async () => {
    const cwd = tempDir();
    const file = join(cwd, "not-session.jsonl");
    const bytes = "not a session\n{\"untouched\":true}\n";
    writeFileSync(file, bytes);
    initTheme(undefined, false);
    registerAgents(new Map([["lane-agent", makeConfig()]]));
    const faux = registerFauxProvider({ provider: "faux", models: [{ id: "faux-1", contextWindow: 200_000 }] });
    try {
      const model = faux.getModel();
      const backend = fauxModelBackend(model);
      await expect(runAgent(makeContext(cwd, model, backend), "lane-agent", "go", {
        pi: {} as RunOptions["pi"], sessionFile: file,
      })).rejects.toThrow(/not a valid/);
      expect(readFileSync(file, "utf8")).toBe(bytes);
      expect(existsSync(`${file}.lock`)).toBe(false);
    } finally {
      faux.unregister();
    }
  });
});
