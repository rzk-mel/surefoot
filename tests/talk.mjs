// For test_client.py: node talk.mjs CLIENT URL KEY
const [, , client, url, key] = process.argv;
const { Surefoot, ServerError } = await import(client);
const server = new Surefoot(url + "/", () => key);
const said = {};
const texts = [];
const first = await server.run("helper", "a", { chat: "1", onText: (t) => texts.push(t) });
said.first = first.text;
said.shown = texts.at(-1);
said.lost = (await server.run("helper", "lost", { chat: "1" })).text;
said.files = (await server.run("helper", "files", { files: [{ name: "é.txt", data: new Uint8Array([104, 105]) }] })).text;
said.messages = (await server.messages("helper", "1")).length;
try {
  await server.run("helper", "lost");
} catch (error) {
  said.unsafe = error.message;
}
try {
  await new Surefoot(url, "wrong").run("helper", "a");
} catch (error) {
  said.wrong = [error instanceof ServerError, error.status, error.type];
}
const job = await server.later("helper", "b", { delay: "2h" });
said.job = [job.status, (await server.job(job.id)).status, (await server.cancel(job.id)).status];
said.waiting = await server.waiting();
said.forgotten = await server.forget("helper", "1");
try {
  await new Surefoot("http://127.0.0.1:9", key, { patience: 500 }).job("x");
} catch (error) {
  said.away = error.message;
}
console.log(JSON.stringify(said));
