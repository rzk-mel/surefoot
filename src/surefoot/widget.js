// The chat of an agent for a website. One line in the page is enough:
//   <script src="https://agents.example.com/widget.js" data-agent="shop" async></script>
//
// For people who are logged in on your website: window.surefoot = { token: async () => "the token of this person" };
(() => {
  "use strict";
  const script = document.currentScript;
  if (!script || !script.dataset.agent) return;
  const agent = script.dataset.agent;
  const base = `${new URL(script.src).href.replace(/\/widget\.js.*$/, "")}/widget/${encodeURIComponent(agent)}`;

  const TEXTS = {
    en: {
      title: "Chat", hello: "Hi! What can I do for you?", placeholder: "Write a message", send: "Send", open: "Open the chat",
      close: "Close the chat", new: "Start again", person: "Talk to a person", waiting: "A person will answer here soon.",
      taken: "{} is here now.", failed: "That did not work.", limit: "That was a lot at once. Please wait a minute.",
      note: "Answers are written by an AI and can be wrong.", again: "Try again",
      attach: "Add a photo or file", large: "Up to 3 files with 5 MB each are possible.", kind: "This kind of file is not possible.",
      remove: "Remove {}", speak: "Record a voice message", stop: "Send", discard: "Discard",
      microphone: "The microphone cannot be used.", unheard: "That could not be understood. Please try again, or write it.",
    },
    id: {
      title: "Obrolan", hello: "Halo! Ada yang bisa dibantu?", placeholder: "Tulis pesan", send: "Kirim",
      open: "Buka obrolan", close: "Tutup obrolan", new: "Mulai dari awal", person: "Bicara dengan petugas",
      waiting: "Petugas kami akan segera membalas di sini.", taken: "{} sudah di sini.", failed: "Belum berhasil.",
      limit: "Pesannya terlalu banyak sekaligus. Tunggu satu menit, ya.",
      note: "Jawaban ditulis oleh AI dan bisa saja salah.", again: "Coba lagi",
      attach: "Tambah foto atau file", large: "Paling banyak 3 file, masing-masing 5 MB.", kind: "Jenis file ini tidak bisa dikirim.",
      remove: "Hapus {}", speak: "Rekam pesan suara", stop: "Kirim", discard: "Buang",
      microphone: "Mikrofon tidak bisa dipakai.", unheard: "Suaranya belum bisa dipahami. Coba lagi atau tulis saja, ya.",
    },
  };
  const language = script.dataset.lang || document.documentElement.lang || navigator.language || "en";
  let texts = TEXTS[language.slice(0, 2).toLowerCase()] || TEXTS.en;

  const STYLE = `
    :host { all: initial; --mine: #1f6feb; --on: #fff; --back: #fff; --text: #1c2128; --soft: #f0f2f5; --line: #d8dde3;
      --quiet: #59636e; --wrong: #b3261e; color-scheme: light dark; }
    @media (prefers-color-scheme: dark) { :host { --back: #1c2128; --text: #e6edf3; --soft: #2d333b; --line: #444c56;
      --quiet: #a3adb8; --wrong: #ff9a92; } }
    * { box-sizing: border-box; font-family: system-ui, sans-serif; }
    button { font: inherit; cursor: pointer; border: 0; background: none; color: inherit; }
    button:focus-visible, textarea:focus-visible, a:focus-visible { outline: 2px solid var(--mine); outline-offset: 2px; }
    [hidden] { display: none !important; }
    .open { position: fixed; right: 20px; bottom: calc(20px + env(safe-area-inset-bottom)); width: 56px; height: 56px;
      border-radius: 50%; background: var(--mine); color: var(--on); box-shadow: 0 4px 16px #0004; z-index: 2147483000; }
    .open svg { width: 26px; height: 26px; vertical-align: middle; }
    .open.new::after { content: ""; position: absolute; top: 2px; right: 2px; width: 12px; height: 12px;
      border-radius: 50%; background: #e5484d; border: 2px solid var(--back); }
    .panel { position: fixed; right: 20px; bottom: calc(88px + env(safe-area-inset-bottom)); width: 380px;
      height: min(600px, calc(100dvh - 110px)); display: flex; flex-direction: column; background: var(--back);
      color: var(--text); border: 1px solid var(--line); border-radius: 14px; box-shadow: 0 8px 32px #0003;
      overflow: hidden; z-index: 2147483000; font-size: 15px; line-height: 1.45; }
    header { display: flex; align-items: center; gap: 4px; padding: 10px 8px 10px 16px; border-bottom: 1px solid var(--line); }
    header b { flex: 1; font-weight: 600; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
    header button { width: 40px; height: 40px; border-radius: 8px; } header button:hover { background: var(--soft); }
    header svg { width: 18px; height: 18px; vertical-align: middle; }
    .said { flex: 1; overflow-y: auto; padding: 16px; display: flex; flex-direction: column; gap: 10px;
      overscroll-behavior: contain; }
    .one { max-width: 85%; padding: 8px 12px; border-radius: 12px; background: var(--soft); align-self: flex-start;
      white-space: pre-wrap; overflow-wrap: anywhere; }
    .one.user { align-self: flex-end; background: var(--mine); color: var(--on); }
    .one a { color: inherit; } .one code { font-family: ui-monospace, monospace; font-size: .92em; }
    .one pre { margin: 6px 0; padding: 8px; overflow-x: auto; white-space: pre; background: var(--back); border-radius: 6px; }
    .name { display: block; font-size: 12px; color: var(--quiet); }
    .note { align-self: center; text-align: center; font-size: 13px; color: var(--quiet); }
    .note.wrong { color: var(--wrong); } .note button { text-decoration: underline; padding: 4px; }
    .busy span { display: inline-block; width: 6px; height: 6px; margin-right: 4px; border-radius: 50%;
      background: var(--quiet); animation: blink 1.2s infinite; }
    .busy span:nth-child(2) { animation-delay: .2s; } .busy span:nth-child(3) { animation-delay: .4s; margin: 0; }
    @keyframes blink { 0%, 60%, 100% { opacity: .25; } 30% { opacity: 1; } }
    @media (prefers-reduced-motion: reduce) { .busy span { animation: none; opacity: .6; } }
    form { display: flex; align-items: flex-end; gap: 8px; padding: 10px 12px; border-top: 1px solid var(--line); }
    textarea { flex: 1; min-height: 40px; max-height: 120px; padding: 9px 12px; resize: none; font-size: 16px; line-height: 1.3;
      color: var(--text); background: var(--back); border: 1px solid var(--line); border-radius: 10px; }
    form button { height: 40px; padding: 0 14px; border-radius: 10px; background: var(--mine); color: var(--on);
      font-weight: 600; font-size: 15px; } button:disabled { opacity: .5; cursor: default; }
    .clip { background: none !important; color: var(--quiet) !important; padding: 0 !important; width: 36px; }
    .clip svg { width: 20px; height: 20px; vertical-align: middle; }
    .record { display: flex; align-items: center; gap: 10px; padding: 10px 12px; border-top: 1px solid var(--line); }
    .record span { flex: 1; font-variant-numeric: tabular-nums; } .record span::before { content: ""; display: inline-block;
      width: 10px; height: 10px; margin-right: 8px; border-radius: 50%; background: #e5484d; }
    .record button { height: 40px; padding: 0 14px; border-radius: 10px; font-weight: 600; background: var(--soft); }
    .record .main { background: var(--mine); color: var(--on); }
    .one audio { display: block; width: 240px; max-width: 100%; height: 40px; margin: 4px 0; }
    .one .spoken { width: 14px; height: 14px; margin-right: 6px; vertical-align: -2px; opacity: .8; }
    .files { display: flex; flex-wrap: wrap; gap: 6px; padding: 10px 12px 0; }
    .files button { max-width: 100%; padding: 4px 10px; font-size: 13px; background: var(--soft); border-radius: 8px;
      overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
    .one img { display: block; max-width: 100%; max-height: 260px; margin: 4px 0; border-radius: 8px; }
    .one .file { display: block; font-size: 13px; opacity: .85; }
    footer { display: flex; justify-content: space-between; gap: 12px; padding: 0 16px 10px; font-size: 12px;
      color: var(--quiet); } footer button { text-decoration: underline; white-space: nowrap; }
    @media (max-width: 480px) { .panel { inset: 0; width: auto; height: auto; border: 0; border-radius: 0;
      padding-bottom: env(safe-area-inset-bottom); } .panel:not([hidden]) ~ .open { display: none; } }`;
  const ICONS = {
    chat: "M4 5h16v11H9l-5 4z", close: "M6 6l12 12M18 6L6 18", clip: "M20 11l-8.5 8.5a5 5 0 0 1-7-7L13 4a3.3 3.3 0 0 1 4.7 4.7L9.2 17a1.6 1.6 0 0 1-2.3-2.3L14.5 7",
    mic: "M12 4a2.5 2.5 0 0 1 2.5 2.5v5a2.5 2.5 0 0 1-5 0v-5A2.5 2.5 0 0 1 12 4zM6 11.5a6 6 0 0 0 12 0M12 17.5V21",
    again: "M4 12a8 8 0 1 0 3-6.2M4 4v5h5",
  };

  // -- small helpers ---------------------------------------------------------

  const make = (tag, props = {}, ...inside) => {
    const made = Object.assign(document.createElement(tag), props);
    made.append(...inside);
    return made;
  };
  const icon = (name) => {
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
    for (const [k, v] of Object.entries({ viewBox: "0 0 24 24", "aria-hidden": "true" })) svg.setAttribute(k, v);
    const look = { d: ICONS[name], fill: "none", stroke: "currentColor", "stroke-width": 2, "stroke-linecap": "round",
      "stroke-linejoin": "round" };
    for (const [k, v] of Object.entries(look)) path.setAttribute(k, v);
    svg.append(path);
    return svg;
  };
  const random = () => Array.from(crypto.getRandomValues(new Uint8Array(24)), (b) => b.toString(16).padStart(2, "0")).join("");
  const wait = (ms) => new Promise((done) => setTimeout(done, ms));

  // The browser of the visitor keeps the token. Without it, nobody gets to the conversation.
  const place = `surefoot ${base}`;
  let token = "";
  const remember = (value) => {
    token = value;
    try { localStorage.setItem(place, value); } catch { /* a private window: the chat lives as long as the page */ }
  };
  try { token = localStorage.getItem(place) || ""; } catch { /* the same */ }

  async function headers(json) {
    const login = window.surefoot && window.surefoot.token ? await window.surefoot.token() : "";
    return {
      ...(json && { "Content-Type": "application/json" }),
      ...(login ? { Authorization: `Bearer ${login}` } : { "X-Visitor": token }),
    };
  }
  async function call(method, rest, body) {
    const answer = await fetch(base + rest, {
      method, headers: await headers(body), ...(body && { body: JSON.stringify(body) }), credentials: "omit",
      signal: AbortSignal.timeout(20000),
    });
    if (!answer.ok) throw Object.assign(new Error(`${answer.status}`), { status: answer.status });
    return answer.json();
  }

  /** Text as it is, with links, bold words and code. Nothing in it can become a part of the page. */
  function write(into, text) {
    into.replaceChildren();
    text.split(/```[^\n]*\n([\s\S]*?)(?:\n```|$)/).forEach((part, n) => {
      if (n % 2) return into.append(make("pre", {}, make("code", { textContent: part })));
      let end = 0;
      for (const found of part.matchAll(/\*\*([^*\n]+)\*\*|`([^`\n]+)`|\[([^\]\n]+)\]\((https?:\/\/[^\s)]+)\)|https?:\/\/[^\s<>()"']+[^\s<>()"'.,;:!?]/g)) {
        into.append(part.slice(end, found.index));
        end = found.index + found[0].length;
        if (found[1]) into.append(make("b", { textContent: found[1] }));
        else if (found[2]) into.append(make("code", { textContent: found[2] }));
        else into.append(make("a", { href: found[4] || found[0], textContent: found[3] || found[0], target: "_blank",
          rel: "noopener noreferrer nofollow" }));
      }
      into.append(part.slice(end));
    });
  }

  // -- the page --------------------------------------------------------------

  const host = make("div");
  const root = host.attachShadow({ mode: "open" });
  const said = make("div", { className: "said", role: "log", tabIndex: 0 });
  const title = make("b", { id: "title" });
  const input = make("textarea", { rows: 1 });
  const send = make("button", { type: "submit" });
  const picker = make("input", { type: "file", multiple: true, hidden: true });
  const clip = make("button", { type: "button", className: "clip", hidden: true }, icon("clip"));
  const chosen = make("div", { className: "files", hidden: true });
  const mic = make("button", { type: "button", className: "clip", hidden: true }, icon("mic"));
  const form = make("form", {}, clip, picker, input, mic, send);
  const clock = make("span", { role: "timer" });
  const discard = make("button", { type: "button" });
  const finish = make("button", { type: "button", className: "main" });
  const record = make("div", { className: "record", hidden: true }, clock, discard, finish);
  const again = make("button", { type: "button" }, icon("again"));
  const close = make("button", { type: "button" }, icon("close"));
  const person = make("button", { type: "button", hidden: true });
  const note = make("span");
  const panel = make("section", { className: "panel", hidden: true }, make("header", {}, title, again, close), said, chosen, form, record,
    make("footer", {}, note, person));
  const open = make("button", { className: "open", type: "button" }, icon("chat"));
  panel.setAttribute("role", "dialog");
  panel.setAttribute("aria-labelledby", "title");

  function style() { // a style sheet of its own also works on pages that forbid styles in the page
    const sheet = new CSSStyleSheet();
    sheet.replaceSync(STYLE);
    root.adoptedStyleSheets = [sheet];
  }
  function name() {
    title.textContent = texts.title;
    input.placeholder = texts.placeholder;
    send.textContent = texts.send;
    discard.textContent = texts.discard;
    finish.textContent = texts.stop;
    person.textContent = texts.person;
    note.textContent = texts.note;
    for (const [one, text] of [[input, texts.placeholder], [again, texts.new], [close, texts.close], [open, texts.open],
      [clip, texts.attach], [mic, texts.speak]]) {
      one.setAttribute("aria-label", text);
      if (one !== input) one.title = text;
    }
  }

  let settings = { people: false, files: [] };
  let loaded = null;
  let busy = false;
  let status = "agent"; // who answers
  let last = 0; // the newest message of a person that is shown

  // -- files -----------------------------------------------------------------

  let files = []; // that go with the next message: { name, data, blob }

  /** Photos of phones are much larger than a model needs. */
  async function smaller(file) {
    if (!/^image\/(jpeg|png|webp)$/.test(file.type) || file.size < 1000000) return file;
    try {
      const picture = await createImageBitmap(file, { imageOrientation: "from-image" });
      const scale = Math.min(1, 2000 / Math.max(picture.width, picture.height));
      const canvas = make("canvas", { width: Math.round(picture.width * scale), height: Math.round(picture.height * scale) });
      canvas.getContext("2d").drawImage(picture, 0, 0, canvas.width, canvas.height);
      const made = await new Promise((done) => canvas.toBlob(done, "image/jpeg", 0.85));
      return made && made.size < file.size ? new File([made], file.name.replace(/\.\w+$/, "") + ".jpg", { type: made.type }) : file;
    } catch { return file; }
  }
  const encoded = (blob) => new Promise((done, fail) => {
    const reader = new FileReader();
    reader.onload = () => done(reader.result.slice(reader.result.indexOf(",") + 1));
    reader.onerror = () => fail(reader.error);
    reader.readAsDataURL(blob);
  });
  async function add(given) {
    for (const one of given) {
      if (!settings.files.some((kind) => one.name.toLowerCase().endsWith(kind))) { tell(texts.kind, true); continue; }
      const blob = await smaller(one);
      if (files.length >= 3 || blob.size > 5000000) { tell(texts.large, true); break; }
      files.push({ name: blob.name, blob, data: await encoded(blob) });
    }
    listFiles();
  }
  function listFiles() {
    chosen.hidden = !files.length;
    chosen.replaceChildren(...files.map((f) => {
      const one = make("button", { type: "button", textContent: `${f.name} \u00d7` });
      one.setAttribute("aria-label", texts.remove.replace("{}", f.name));
      one.onclick = () => { files = files.filter((other) => other !== f); listFiles(); input.focus(); };
      return one;
    }));
  }
  /** A file that the server has. It needs the token, so an address alone is not enough. */
  async function fetched(place, f) {
    try {
      const answer = await fetch(`${base}/files/${f.at}`, { headers: await headers(), credentials: "omit" });
      if (!answer.ok) return;
      const blob = new Blob([await answer.arrayBuffer()], { type: f.type });
      const inside = document.createDocumentFragment();
      showFiles(inside, [{ name: f.name, blob, answer: true }]);
      place.replaceWith(inside);
    } catch { /* its name stays */ }
  }
  function showFiles(into, given) {
    for (const f of given) {
      if (f.at) {
        const place = make("span", { className: "file", textContent: f.name });
        into.append(place);
        fetched(place, f);
      } else if (f.blob && /^image\/(png|jpeg|webp|gif)$/.test(f.blob.type)) {
        into.append(make("img", { src: URL.createObjectURL(f.blob), alt: f.name, onload: down }));
      } else if (f.blob && /^audio\//.test(f.blob.type)) {
        into.append(make("audio", { controls: true, src: URL.createObjectURL(f.blob), title: f.name }));
      } else if (f.blob && f.answer) {
        into.append(make("a", { className: "file", href: URL.createObjectURL(f.blob), download: f.name, textContent: f.name }));
      } else into.append(make("span", { className: "file", textContent: f.name || f }));
    }
  }

  const down = () => { said.scrollTop = said.scrollHeight; };
  function show(message) {
    const one = make("div", { className: `one ${message.role}` });
    const text = make("span");
    if (message.name) one.append(make("span", { className: "name", textContent: message.name }));
    write(text, message.text);
    if (message.spoken && message.text) {
      const spoken = icon("mic");
      spoken.setAttribute("class", "spoken");
      one.append(spoken);
    }
    if (message.text || !message.files) one.append(text);
    const saved = message.saved || [];
    showFiles(one, [...saved, ...(message.files || []).filter((f) => !saved.some((s) => s.name === f))]);
    said.append(one);
    down();
    return text;
  }
  function tell(text, wrong, ...more) {
    const one = make("div", { className: `note${wrong ? " wrong" : ""}` }, text, ...more);
    said.append(one);
    down();
    return one;
  }
  function now(next, who) {
    if (next === status) return;
    status = next;
    if (status === "waiting") tell(texts.waiting);
    if (status === "person") tell(texts.taken.replace("{}", who));
    person.hidden = !settings.people || status !== "agent";
    note.hidden = status === "person";
  }

  async function load() {
    settings = await call("GET", "");
    texts = { ...texts, ...settings.texts };
    host.style.setProperty("--mine", settings.color);
    const [r, g, b] = [1, 3, 5].map((n) => parseInt(settings.color.slice(n, n + 2), 16));
    host.style.setProperty("--on", r * 0.299 + g * 0.587 + b * 0.114 > 160 ? "#1c2128" : "#fff"); // so that it can be read
    input.maxLength = settings.longest;
    name();
    person.hidden = !settings.people;
    clip.hidden = !settings.files.length;
    mic.hidden = !settings.voice || !navigator.mediaDevices || !window.MediaRecorder; // browsers want HTTPS for it
    picker.accept = settings.files.join(",");
    said.replaceChildren();
    show({ role: "assistant", text: texts.hello });
    if (!token) return remember(random());
    const before = await call("GET", "/messages");
    before.messages.forEach(show);
    last = before.last;
    now(before.status, before.name);
  }
  const ready = () => (loaded ||= load().catch((error) => { loaded = null; throw error; }));

  /** What people have written meanwhile. */
  async function look() {
    if (!token || !settings.people || busy) return;
    const found = await call("GET", `/messages?after=${last}`);
    if (busy) return; // it has begun meanwhile, and shows them later
    now(found.status, found.name);
    found.messages.filter((m) => m.n > last).forEach(show);
    if (found.last > last && panel.hidden) open.classList.add("new");
    last = Math.max(last, found.last);
  }
  async function watch() {
    for (;;) {
      await wait(status === "agent" ? 20000 : panel.hidden || document.hidden ? 15000 : 4000);
      if (!loaded || (status === "agent" && (panel.hidden || document.hidden))) continue;
      await look().catch(() => {});
    }
  }

  async function* events(answer) {
    const reader = answer.body.getReader();
    const decoder = new TextDecoder();
    let rest = "";
    for (;;) {
      const timer = setTimeout(() => reader.cancel(), 45000); // the server says something every 15 seconds
      const { value, done } = await reader.read().finally(() => clearTimeout(timer));
      if (done) return;
      const blocks = (rest + decoder.decode(value, { stream: true })).split("\n\n");
      rest = blocks.pop();
      for (const block of blocks) {
        const found = /^event: (.*)\ndata: (.*)$/s.exec(block);
        if (!found) continue;
        const data = JSON.parse(found[2]);
        yield { ...data, kind: data.type, type: found[1] };
      }
    }
  }

  async function ask(text, key, sent) {
    const bubble = make("div", { className: "one busy" }, make("span"), make("span"), make("span"));
    bubble.setAttribute("aria-hidden", "true");
    said.append(bubble);
    down();
    let into = null;
    try {
      for (let tries = 0; ; tries++) { // the same key: it is not done twice
        try {
          const answer = await fetch(`${base}/messages`, { method: "POST", headers: await headers(true), credentials: "omit",
            body: JSON.stringify({ text, key, files: sent.map(({ name, data, spoken }) => ({ name, data, ...(spoken && { spoken }) })) }) });
          if (!answer.ok) {
            const about = await answer.json().catch(() => ({}));
            const wrong = Object.assign(new Error(), { status: answer.status, kind: about.error && about.error.type });
            wrong.final = ![408, 409, 502, 503, 504].includes(answer.status);
            throw wrong;
          }
          let whole = "";
          for await (const event of events(answer)) {
            if (event.type === "text") {
              whole += event.text;
              bubble.remove();
              into ||= show({ role: "assistant", text: "" });
              const below = said.scrollHeight - said.scrollTop - said.clientHeight < 60;
              write(into, whole);
              if (below) down();
            }
            if (event.type === "error") throw Object.assign(new Error(), { kind: event.kind, final: !["busy", "restart"].includes(event.kind) });
            if (event.type === "done") {
              const made = (event.files || []).map((f) => ({ name: f.name, answer: true,
                blob: new Blob([Uint8Array.from(atob(f.data), (c) => c.charCodeAt(0))], { type: f.type }) }));
              if (made.length) show({ role: "assistant", text: "", files: made });
              return;
            }
          }
          throw new Error("it has ended too early");
        } catch (error) {
          if (error.final || tries >= 5) throw error;
          if (into) write(into, "");
          await wait(1000 * 2 ** Math.min(tries, 3));
        }
      }
    } catch (error) {
      if (into && !into.textContent) into.parentNode.remove();
      if (error.kind === "file" && sent.some((f) => f.spoken)) return void tell(texts.unheard, true);
      const retry = make("button", { type: "button", textContent: texts.again });
      const line = tell(error.status === 429 ? texts.limit : texts.failed, true, " ", retry);
      // After an error that is an answer, only a new key begins a new try.
      retry.onclick = () => { line.remove(); start(text, error.final && error.status !== 429 ? random() : key, true, sent); };
    } finally {
      bubble.remove();
    }
  }
  async function start(text, key, shown, sent = []) {
    if (busy) return;
    busy = send.disabled = again.disabled = true;
    try {
      if (!shown) show({ role: "user", text, ...(sent.length && { files: sent }) });
      await ask(text, key, sent);
    } finally {
      busy = send.disabled = again.disabled = false;
    }
    await look().catch(() => {});
  }

  form.onsubmit = async (event) => {
    event.preventDefault();
    const text = input.value.trim();
    if (!(text || files.length) || busy) return;
    try { await ready(); } catch { return void tell(texts.failed, true); }
    input.value = "";
    input.style.height = "";
    const sent = files;
    files = [];
    listFiles();
    await start(text, random(), false, sent);
  };

  // -- speaking --------------------------------------------------------------

  let recorder = null;
  const LONGEST = 120; // seconds
  async function speak() {
    if (recorder || busy) return;
    let sound;
    try {
      await ready();
      sound = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true } });
    } catch { return void tell(texts.microphone, true); }
    const kind = ["audio/webm;codecs=opus", "audio/mp4", "audio/ogg;codecs=opus"].find((k) => MediaRecorder.isTypeSupported(k));
    const pieces = [];
    const one = recorder = new MediaRecorder(sound, { ...(kind && { mimeType: kind }), audioBitsPerSecond: 32000 });
    const began = Date.now();
    const tick = () => {
      const now = Math.floor((Date.now() - began) / 1000);
      clock.textContent = `${Math.floor(now / 60)}:${String(now % 60).padStart(2, "0")}`;
      if (now >= LONGEST && one.state !== "inactive") one.stop();
    };
    const timer = setInterval(tick, 250);
    tick();
    one.ondataavailable = (event) => pieces.push(event.data);
    one.onstop = async () => {
      clearInterval(timer);
      sound.getTracks().forEach((track) => track.stop());
      recorder = null;
      record.hidden = true;
      form.hidden = false;
      input.focus();
      if (one.unwanted) return;
      const type = (one.mimeType || "audio/webm").split(";")[0];
      const name = `voice${{ "audio/mp4": ".m4a", "audio/ogg": ".ogg" }[type] || ".webm"}`;
      const blob = new Blob(pieces, { type });
      await start("", random(), false, [{ name, blob, data: await encoded(blob), spoken: true }]);
    };
    form.hidden = true;
    record.hidden = false;
    finish.focus();
    one.start();
  }
  mic.onclick = speak;
  finish.onclick = () => recorder && recorder.stop();
  discard.onclick = () => { if (recorder) { recorder.unwanted = true; recorder.stop(); } };
  clip.onclick = () => picker.click();
  picker.onchange = async () => { await add([...picker.files]); picker.value = ""; input.focus(); };
  input.onpaste = (event) => {
    if (!settings.files.length || !event.clipboardData.files.length) return;
    event.preventDefault();
    add([...event.clipboardData.files]);
  };
  panel.ondragover = (event) => { if (settings.files.length) event.preventDefault(); };
  panel.ondrop = (event) => { if (settings.files.length) { event.preventDefault(); add([...event.dataTransfer.files]); } };
  input.onkeydown = (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      form.requestSubmit();
    }
  };
  input.oninput = () => {
    input.style.height = "auto";
    input.style.height = `${input.scrollHeight + 2}px`;
  };
  const shut = () => { discard.onclick(); panel.hidden = true; open.setAttribute("aria-expanded", "false"); open.focus(); };
  open.onclick = async () => {
    if (!panel.hidden) return shut();
    panel.hidden = false;
    open.classList.remove("new");
    open.setAttribute("aria-expanded", "true");
    input.focus();
    try { await ready(); down(); await look(); } catch { tell(texts.failed, true); }
  };
  close.onclick = shut;
  panel.onkeydown = (event) => { if (event.key === "Escape") shut(); };
  again.onclick = async () => {
    if (busy || status !== "agent") return;
    try {
      if (token) await call("DELETE", "/messages");
      remember(random());
      last = 0;
      said.replaceChildren();
      show({ role: "assistant", text: texts.hello });
    } catch { tell(texts.failed, true); }
    input.focus();
  };
  person.onclick = async () => {
    if (busy) return;
    if (!said.querySelector(".user")) await start(texts.person, random()); // so that there is a conversation
    if (status !== "agent") return; // the agent has understood it
    try { now((await call("POST", "/person", {})).status, ""); } catch { tell(texts.failed, true); }
  };

  function begin() {
    style();
    name();
    open.setAttribute("aria-expanded", "false");
    root.append(panel, open);
    document.body.append(host);
    document.addEventListener("visibilitychange", () => { if (!document.hidden && loaded) look().catch(() => {}); });
    if (token) ready().then(look, () => {}); // somebody was here before, and there may be an answer
    watch();
  }
  if (document.body) begin();
  else document.addEventListener("DOMContentLoaded", begin);
})();
