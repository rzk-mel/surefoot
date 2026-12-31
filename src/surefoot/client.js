// Talk to the agents behind `surefoot serve`, from a website or from Node 18 and newer. No packages needed.
//
//   import { Surefoot } from "./surefoot.js";
//   const server = new Surefoot("https://agents.example.com", () => loginToken);
//   const answer = await server.run("shop", "Where is order 7?", { chat: "1", onText: (text) => show(text) });
//   for await (const event of server.stream("shop", "And order 8?", { chat: "1" })) console.log(event);
//
// If an answer gets lost, it is asked for again by itself, with a key that keeps the server from doing it twice.
//
// Whoever opens a website can read what is in it. Give it the key or login token of that person, never one of a service.

const SILENT = 45_000; // the server says something every 15 seconds
const FALLS = 5; // so often a connection may end in the middle of an answer
const STATUS = { busy: 503, restart: 503, unsure: 409, limit: 429, model: 502, stopped: 503, file: 400 };
const LATER = ["busy", "restart"]; // the server itself says that it can be sent again

export class ServerError extends Error {
  constructor(status, type, message) {
    super(message);
    this.name = "ServerError";
    this.status = status;
    this.type = type; // the reason in one word, such as "limit" or "not_allowed"
  }
}

class Lost extends Error {
  constructor(message, { wait = 0, begun = true, alive = false } = {}) {
    super(message);
    Object.assign(this, { wait, begun, alive });
  }
}

const newKey = () => Array.from(crypto.getRandomValues(new Uint8Array(16)), (b) => b.toString(16).padStart(2, "0")).join("");

export class Surefoot {
  /** key: a text, or a function that returns one. user: for whom it asks, only for keys of services. */
  constructor(url, key = "", { user = "", patience = 120_000 } = {}) {
    Object.assign(this, { url: url.replace(/\/+$/, ""), key, user, patience });
  }

  /** Ask, and wait for the answer: { text, output, files, sources }. onText gets the whole text so far. */
  async run(agent, input, { onText, ...options } = {}) {
    let text = "";
    for await (const event of this.stream(agent, input, options)) {
      if (event.type === "again") text = "";
      if (event.type === "text") text += event.text;
      if (onText && (event.type === "text" || event.type === "again")) onText(text);
      if (event.type === "done") return event;
    }
  }

  /** Events while it happens: text, tool, step, approval, and done last. After "again", the text begins anew. */
  async *stream(agent, input, { chat = "", files = [], key = "", signal } = {}) {
    const body = { ...(await this.#body(input, files)), stream: true, key: key || newKey(), ...(chat && { chat }) };
    const tries = this.#tries(true, signal);
    for (;;) {
      let seen = false;
      let told = false;
      try {
        for await (const event of this.#events(`/agents/${encodeURIComponent(agent)}/runs`, body, signal)) {
          seen = true;
          told ||= event.type === "text";
          yield event;
          if (event.type === "done") return;
        }
        throw new Lost("The connection ended before the answer.");
      } catch (error) {
        await tries.wait(error, seen);
      }
      if (told) yield { type: "again" };
    }
  }

  /** Let it be done later. Returns the job at once. delay: seconds or "2h". at: "2027-01-31 08:00". */
  async later(agent, input, { delay, at, files = [], key = "" } = {}) {
    const body = { ...(await this.#body(input, files)), key: key || newKey(), delay, at };
    return this.#ask("POST", `/agents/${encodeURIComponent(agent)}/jobs`, body);
  }

  job(id) {
    return this.#ask("GET", `/jobs/${encodeURIComponent(id)}`);
  }

  cancel(id) {
    return this.#ask("DELETE", `/jobs/${encodeURIComponent(id)}`);
  }

  async messages(agent, chat) {
    return (await this.#ask("GET", `/agents/${encodeURIComponent(agent)}/chats/${encodeURIComponent(chat)}`)).messages;
  }

  async forget(agent, chat) {
    return (await this.#ask("DELETE", `/agents/${encodeURIComponent(agent)}/chats/${encodeURIComponent(chat)}`)).deleted;
  }

  /** What waits for the approval of the person with this key. */
  async waiting() {
    return (await this.#ask("GET", "/approvals")).approvals;
  }

  decide(id, yes, { reason = "", args } = {}) {
    return this.#ask("POST", `/approvals/${encodeURIComponent(id)}`, { yes, reason, arguments: args }, false);
  }

  /** What waits because a server has died in the middle of it, for API(deciders=[...]). */
  async doubts() {
    return (await this.#ask("GET", "/doubts")).doubts;
  }

  /** answer: "done", "again" or "stop". result: what it returned, if it was done. */
  answer(doubt, answer, result) {
    const body = { answer, key: doubt.key, ...(result !== undefined && { result }) };
    return this.#ask("POST", `/doubts/${encodeURIComponent(doubt.id)}`, body, false);
  }

  // files: File or Blob objects of a browser, or { name, data } with bytes
  async #body(input, files) {
    const packed = [];
    for (const file of files) {
      const bytes = new Uint8Array(file.arrayBuffer ? await file.arrayBuffer() : file.data);
      let text = "";
      for (let i = 0; i < bytes.length; i += 32768) text += String.fromCharCode(...bytes.subarray(i, i + 32768));
      packed.push({ name: file.name ?? "", data: btoa(text) });
    }
    return { input, ...(this.user && { user: this.user }), ...(packed.length && { files: packed }) };
  }

  async #fetch(method, path, body, signal) {
    const key = typeof this.key === "function" ? await this.key() : this.key;
    const headers = { ...(key && { Authorization: `Bearer ${key}` }), ...(body && { "Content-Type": "application/json" }) };
    let answer;
    try {
      answer = await fetch(this.url + path, { method, headers, body: body && JSON.stringify(body), signal });
    } catch (error) {
      if (error.name === "AbortError") throw error;
      throw new Lost(String(error.cause ?? error));
    }
    if (answer.ok) return answer;
    const text = await answer.text().catch(() => "");
    throw wrong(answer.status, text, Number(answer.headers.get("Retry-After")) * 1000 || 0);
  }

  async #ask(method, path, body, again = true) {
    const tries = this.#tries(again);
    const query = !body && this.user ? `?user=${encodeURIComponent(this.user)}` : "";
    for (;;) {
      try {
        const answer = await this.#fetch(method, path + query, body);
        return await answer.json().catch(() => {
          throw new Lost("The answer broke off.");
        });
      } catch (error) {
        await tries.wait(error);
      }
    }
  }

  async *#events(path, body, signal) {
    const answer = await this.#fetch("POST", path, body, signal);
    const reader = answer.body.getReader();
    const decoder = new TextDecoder();
    let rest = "";
    try {
      for (;;) {
        let timer;
        const silent = new Promise((_, no) => (timer = setTimeout(() => no(new Lost("The server is silent.")), SILENT)));
        const part = await Promise.race([reader.read(), silent]).finally(() => clearTimeout(timer));
        if (part.done) return;
        const blocks = (rest + decoder.decode(part.value, { stream: true })).split("\n\n");
        rest = blocks.pop();
        for (const block of blocks) {
          const [, type, text] = /^event: (.*)\ndata: (.*)$/s.exec(block) ?? [];
          if (!type) continue;
          const data = JSON.parse(text);
          if (type === "error") throw wrong(STATUS[data.type] ?? 500, JSON.stringify({ error: data }), 0);
          yield { type, ...data };
        }
      }
    } catch (error) {
      if (error instanceof Lost || error instanceof ServerError || error.name === "AbortError") throw error;
      throw new Lost(String(error));
    } finally {
      reader.cancel().catch(() => {});
    }
  }

  #tries(safe, signal) {
    const { patience } = this;
    let [first, last, pause, falls] = [0, 0, 300, 0];
    return {
      async wait(error, seen = false) {
        if (!(error instanceof Lost) || signal?.aborted) throw error;
        if (!safe && error.begun) {
          throw new Error(`The answer got lost (${error.message}), and nobody knows what was done. Look before you do it again.`);
        }
        const now = Date.now();
        if (!first || (seen && now - last > patience)) [first, pause] = [now, 300]; // all was well for a long time
        last = now;
        falls += seen;
        // While the server is still at work on it, there is more reason to wait. But what ends it each time ends it again.
        if (now - first > patience * (error.alive ? 10 : 1) || falls > FALLS) {
          throw new Error(`The server gives no answer: ${error.message}`);
        }
        await new Promise((go) => setTimeout(go, Math.min(Math.max(error.wait, pause * (0.7 + Math.random() * 0.6)), 5000)));
        pause *= 1.7;
      },
    };
  }
}

function wrong(status, text, wait) {
  let found;
  try {
    found = JSON.parse(text).error;
  } catch {
    found = undefined;
  }
  if (!found?.type) {
    if ([502, 503, 504].includes(status)) return new Lost(`${status}: ${text.slice(0, 200)}`); // from a proxy
    return new ServerError(status, "unknown", `The server answered ${status}: ${text.slice(0, 200)}`);
  }
  if (LATER.includes(found.type)) return new Lost(found.message, { wait, begun: found.type === "restart", alive: status === 409 });
  return new ServerError(status, found.type, found.message);
}
