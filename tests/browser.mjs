// Drives Chrome through its own protocol: node browser.mjs CHROME STEPS, with the steps as JSON on standard input.
import { spawn } from "node:child_process";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const [chrome, ...more] = process.argv.slice(2);
let text = "";
for await (const part of process.stdin) text += part;
const { url, code, width = 1000, height = 800, dark = false } = JSON.parse(text);
const folder = mkdtempSync(join(tmpdir(), "chrome-"));
const program = spawn(chrome, ["--headless=new", "--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream", "--no-sandbox", "--disable-gpu", "--no-first-run", "--no-proxy-server",
  "--remote-debugging-port=0", `--user-data-dir=${folder}`, ...more, "about:blank"], { stdio: ["ignore", "ignore", "pipe"] });
const address = await new Promise((done, fail) => {
  let said = "";
  program.stderr.on("data", (part) => {
    said += part;
    const found = /ws:\/\/\S+/.exec(said);
    if (found) done(found[0]);
  });
  program.on("exit", () => fail(new Error(said)));
  setTimeout(() => fail(new Error(`Chrome does not start: ${said}`)), 60000);
});
const socket = new WebSocket(address);
await new Promise((done) => { socket.onopen = done; });
let count = 0;
const waiting = new Map();
const problems = [];
socket.onmessage = ({ data }) => {
  const message = JSON.parse(data);
  if (message.id) {
    const [done, fail] = waiting.get(message.id);
    message.error ? fail(new Error(message.error.message)) : done(message.result);
  }
  if (message.method === "Runtime.exceptionThrown") problems.push(message.params.exceptionDetails.exception?.description);
  if (message.method === "Log.entryAdded" && message.params.entry.level === "error") problems.push(message.params.entry.text);
};
const call = (method, params = {}, sessionId) => new Promise((done, fail) => {
  waiting.set(++count, [done, fail]);
  socket.send(JSON.stringify({ id: count, method, params, sessionId }));
});

async function tab(start) {
  const { targetId } = await call("Target.createTarget", { url: "about:blank" });
  const { sessionId } = await call("Target.attachToTarget", { targetId, flatten: true });
  const here = (method, params) => call(method, params, sessionId);
  for (const part of ["Page", "Runtime", "Log"]) await here(`${part}.enable`);
  await here("Emulation.setDeviceMetricsOverride", { width, height, deviceScaleFactor: 1, mobile: width < 500 });
  if (dark) await here("Emulation.setEmulatedMedia", { features: [{ name: "prefers-color-scheme", value: "dark" }] });
  const page = {
    go: (to) => here("Page.navigate", { url: to }),
    async run(expression) {
      const made = await here("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true, userGesture: true });
      if (made.exceptionDetails) throw new Error(made.exceptionDetails.exception?.description || made.exceptionDetails.text);
      return made.result.value;
    },
    async until(expression) {
      for (const end = Date.now() + 40000; Date.now() < end;) {
        const found = await page.run(expression).catch(() => null);
        if (found) return found;
        await new Promise((done) => setTimeout(done, 50));
      }
      throw new Error(`It did not come to this: ${expression}\n${await page.run("document.body.innerText").catch(String)}`);
    },
    front: () => here("Page.bringToFront"),
    type: (words) => here("Input.insertText", { text: words }),
    async key(key) {
      const about = { key, code: key, windowsVirtualKeyCode: { Enter: 13, Escape: 27, Tab: 9 }[key], ...(key === "Enter" && { text: "\r" }) };
      await here("Input.dispatchKeyEvent", { type: "keyDown", ...about });
      await here("Input.dispatchKeyEvent", { type: "keyUp", ...about });
    },
    async picture(file) {
      writeFileSync(file, Buffer.from((await here("Page.captureScreenshot")).data, "base64"));
    },
  };
  await page.go(start);
  return page;
}

try {
  const work = new (Object.getPrototypeOf(async () => {}).constructor)("tab", "url", "problems", code);
  console.log(JSON.stringify(await work(tab, url, problems)));
} finally {
  program.removeAllListeners("exit");
  const gone = new Promise((done) => program.once("exit", done));
  program.kill();
  await gone;
  try {
    rmSync(folder, { recursive: true, force: true, maxRetries: 10, retryDelay: 200 });
  } catch { /* a part of Chrome still ends */ }
}
process.exit(0);
