// The page only talks to our own API. Text from the API is always added as text, never as HTML.
const $ = (id) => document.getElementById(id);

function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [name, value] of Object.entries(props)) {
    if (name in node) node[name] = value; else node.setAttribute(name, value);
  }
  node.append(...children);
  return node;
}

const title = (id) => { const t = id.replaceAll("-", " "); return t[0].toUpperCase() + t.slice(1); };
const oneLine = (text) => text.replace(/\s+/g, " ").trim();
const MOCK = "[MOCK MODEL] ";

// ---- Status and documents ----
async function loadStatus() {
  const dot = document.querySelector("#status .dot");
  try {
    const health = await (await fetch("/health")).json();
    dot.classList.add(health.is_mock ? "mock" : "on");
    $("status-text").textContent = health.is_mock
      ? "Demo mode: copies sentences, no AI model connected"
      : "Answering with " + health.model.split("/").pop();
    $("docs").replaceChildren(...health.documents.map((id) =>
      el("a", { className: "doc", href: `/pdfs/${id}.pdf`, target: "_blank", rel: "noopener" },
        el("div", { className: "thumb" }, el("img", { src: `/page/${id}/1.png`, alt: "", loading: "lazy" })),
        el("b", {}, title(id)))));
  } catch {
    dot.classList.add("off");
    $("status-text").textContent = "The app is not answering. Reload in a few seconds.";
  }
}

// ---- Asking ----
let timer;

function show(...nodes) {
  clearInterval(timer);
  $("result").hidden = false;
  $("result").replaceChildren(...nodes);
}

function showWaiting() {
  const text = el("span", {}, "Reading the policies");
  show(el("div", { className: "wait" }, el("i"), text));
  const start = Date.now();
  timer = setInterval(() => {
    const seconds = Math.round((Date.now() - start) / 1000);
    if (seconds > 2) text.textContent = `Reading the policies, ${seconds} seconds`;
  }, 1000);
  $("result").scrollIntoView({ block: "start" });
}

function passages(reply) {
  return el("details", {}, el("summary", {}, `See the ${reply.retrieved.length} passages it searched`),
    el("div", { className: "passages" }, ...reply.retrieved.map((p) =>
      el("div", { className: "passage" }, el("b", {}, `${title(p.doc_id)}, page ${p.page}`), el("p", { tabIndex: 0 }, p.text)))));
}

function meta(reply) {
  const { input_tokens: read, output_tokens: wrote } = reply.usage;
  const tokens = read ? ` ${read.toLocaleString()} tokens read, ${wrote.toLocaleString()} written.` : "";
  return el("p", { className: "meta" }, `Took ${(reply.latency_ms / 1000).toFixed(1)} seconds.${tokens}`);
}

function showAnswer(question, reply) {
  const asked = el("p", { className: "asked" }, question);
  if (!reply.found) {
    show(el("div", { className: "none" }, asked, el("h2", {}, "Not found ", el("em", {}, "in the documents.")),
      el("p", {}, "Either the policies do not cover this, or no answer passed the checks. Naming the exact topic or rule can help.")),
      passages(reply), meta(reply));
    return;
  }
  const isMock = reply.answer.startsWith(MOCK);
  const answer = isMock ? reply.answer.slice(MOCK.length) : reply.answer;
  const image = el("img");
  const where = el("span");
  const open = el("a", { className: "btn ghost", target: "_blank", rel: "noopener" }, "Open PDF");

  const buttons = reply.citations.map((c) => {
    const button = el("button", { type: "button", className: "cite" },
      el("b", {}, `${title(c.doc_id)}, page ${c.page}`), el("q", {}, el("mark", {}, oneLine(c.quote))));
    button.onclick = () => {
      buttons.forEach((b) => b.setAttribute("aria-pressed", b === button));
      image.src = `/page/${c.doc_id}/${c.page}.png?quote=${encodeURIComponent(c.quote)}`;
      image.alt = `${title(c.doc_id)}, page ${c.page}, with the quote highlighted`;
      where.textContent = `${title(c.doc_id)}, page ${c.page}`;
      open.href = `/pdfs/${c.doc_id}.pdf#page=${c.page}`;
    };
    return button;
  });

  show(el("div", { className: "answer" },
    el("div", {}, asked, ...(isMock ? [el("span", { className: "lime" }, "Demo mode: copied sentence")] : []),
      el("p", { className: answer.length > 170 ? "text long" : "text" }, answer),
      el("ul", { className: "cites" }, ...buttons.map((b) => el("li", {}, b)))),
    el("div", { className: "sheet" }, el("div", { className: "bar" }, where, open), image)),
    passages(reply), meta(reply));
  buttons[0].click();
}

$("form").onsubmit = async (event) => {
  event.preventDefault();
  const question = $("question").value.trim();
  if (!question || $("send").disabled) return;
  $("send").disabled = true;
  showWaiting();
  try {
    const config = new FormData($("form")).get("config");
    const reply = await fetch("/ask", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ question, config }),
    });
    if (!reply.ok) throw new Error(reply.status);
    showAnswer(question, await reply.json());
  } catch {
    show(el("div", { className: "none", role: "alert" }, el("h2", {}, "That did not ", el("em", {}, "go through.")),
      el("p", {}, "The language model or the app did not respond. Your question is still in the box, so you can ask again.")));
  }
  $("send").disabled = false;
  $("result").focus({ preventScroll: true });
};

$("question").onkeydown = (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) { event.preventDefault(); $("form").requestSubmit(); }
};
$("examples").onclick = (event) => {
  if (event.target.tagName !== "BUTTON") return;
  $("question").value = event.target.textContent;
  $("form").requestSubmit();
};

// ---- How it works ----
const box = (label, ...content) => el("div", {}, el("small", {}, label), ...content);
const STEPS = [
  { name: "Find", text: "It searches by keyword and by meaning, then keeps the eight passages that fit best. Each one belongs to exactly one page.",
    head: ["Eight passages. ", "One has it."], demo: () => [el("div", { className: "bars" }, ...Array.from({ length: 8 }, () => el("i")))] },
  { name: "Answer", text: "The model reads only those passages. It must back every fact with words copied from them.",
    head: ["No quote, ", "no answer."], demo: () => [box("Answer", "Keep receipts for 3 years."), box("Quote", el("mark", {}, "retain original receipts for compliance and audit purposes for 3 years"))] },
  { name: "Check the quote", text: "Plain code looks for those words in the documents. The page number comes from where they are found, not from the model.",
    head: ["The words are there, ", "or it stops."], demo: () => [box("On expenses page 3", el("mark", {}, "for 3 years")), el("div", { className: "no" }, el("small", {}, "Not on any page"), el("s", {}, "for 7 years"))] },
  { name: "Check the answer", text: "A second look asks if the quotes really support the answer. If not, the model gets one more try, then you see “not found”.",
    head: ["A real quote can still ", "miss the point."], demo: () => [box("Backed by its quote", "Keep receipts for 3 years."), el("div", { className: "no" }, el("small", {}, "Not backed by its quote"), el("s", {}, "Receipts are optional."))] },
];

function openStep(index) {
  $("steps").replaceChildren(...STEPS.map((step, i) => {
    const button = el("button", { type: "button", "aria-expanded": i === index }, step.name);
    button.onclick = () => { openStep(i); $("steps").children[i].firstChild.focus(); };
    return el("div", { className: "step" }, button, ...(i === index ? [el("p", {}, step.text)] : []));
  }));
  const step = STEPS[index];
  $("step-card").replaceChildren(el("span", { className: "lime" }, step.name),
    el("h3", {}, step.head[0], el("em", {}, step.head[1])), el("div", { className: "demo" }, ...step.demo()));
}

openStep(0);
loadStatus();
