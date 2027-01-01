import { Viewer } from "/viewer.js";
import { openEditor, editorOpen } from "/editor.js";

export const find = (selector, root = document) => root.querySelector(selector);
const findAll = (selector, root = document) => [...root.querySelectorAll(selector)];

export function make(tag, settings = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(settings)) {
    if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else if (key === "class") node.className = value;
    else if (key in node && key !== "list") node[key] = value;
    else node.setAttribute(key, value);
  }
  node.append(...children.filter((child) => child !== null && child !== undefined));
  return node;
}

export async function ask(path, body) {
  const options = body === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
  let reply, data;
  try {
    reply = await fetch(path, options);
    data = await reply.json();
  } catch {
    throw new Error("The tool does not answer. Is it still running?");
  }
  if (!reply.ok) throw new Error((data.problems || ["The tool does not answer"]).join("\n"));
  return data;
}

export const VIEWS = { front: { yaw: 28, part: "all" }, back: { yaw: 205, part: "all" }, face: { yaw: 24, part: "head" } };
const ENDINGS = { front: "", back: "-back", face: "-face" };
const CLIPS = ["pose", "idle", "walk", "run", "wave", "hold", "sit", "sneak"];
const ANGLES = { Front: { yaw: 0, part: "all" }, "Three quarter": VIEWS.front,
  Side: { yaw: 90, part: "all" }, Back: { yaw: 180, part: "all" }, Face: VIEWS.face };

const state = { board: null, feedback: null, place: 0, picture: "front", comparing: null, current: null, large: null, cards: new Map(), warned: false };

/* Renders: at most four requests at a time, what is on screen goes first. */

const renders = new Map(), jobs = new Map();
let running = 0;

export function renderOf(variant) {
  if (renders.has(variant.id)) return Promise.resolve(renders.get(variant.id));
  if (!jobs.has(variant.id)) {
    const job = { started: false };
    job.promise = new Promise((resolve) => { job.resolve = resolve; });
    jobs.set(variant.id, job);
    queueMicrotask(pump);
  }
  return jobs.get(variant.id).promise;
}

function pump() {
  const first = [...(state.large?.ids || []), ...state.cards.keys()];
  const waiting = [...jobs.keys()].filter((id) => !jobs.get(id).started);
  const ordered = [...first.filter((id) => waiting.includes(id)), ...waiting.filter((id) => !first.includes(id))];
  for (const id of ordered) {
    if (running >= 4) return;
    if (!jobs.get(id)?.started) load(id);
  }
}

async function load(id) {
  const job = jobs.get(id);
  job.started = true;
  running++;
  let facts;
  try {
    facts = await ask(`/api/render?id=${encodeURIComponent(id)}`);
    renders.set(id, facts);
  } catch (error) {
    facts = { problems: error.message.split("\n") };
  }
  running--;
  jobs.delete(id);
  job.resolve(facts);
  pump();
}

export const fileOf = (facts, ending = "") => `/file/${facts.key}${ending}.png`;
export const modelOf = (facts) => ({ url: `/file/${facts.key}.glb`, heads: facts.heads });

/* Board and feedback */

const decisions = () => state.board.decisions;
const decision = () => decisions()[state.place];
const decisionOf = (id) => decisions().find((item) => item.variants.some((variant) => variant.id === id));
const variantOf = (id) => decisionOf(id)?.variants.find((variant) => variant.id === id);
const numberOf = (id) => decisionOf(id).variants.findIndex((variant) => variant.id === id) + 1;
const answerOf = (item = decision()) => state.feedback.decisions[item.id] ??= { chosen: [], note: "", more: false, variants: {} };
const entryOf = (id) => answerOf(decisionOf(id)).variants[id] ??= { note: "", rating: 0 };
const peek = (id) => state.feedback.decisions[decisionOf(id).id]?.variants?.[id] || {};
const isChosen = (id) => Boolean(state.feedback.decisions[decisionOf(id).id]?.chosen?.includes(id));

let saving;
function save() {
  clearTimeout(saving);
  find("#saved").textContent = "Saving";
  saving = setTimeout(async () => {
    try {
      await ask("/api/feedback", state.feedback);
      find("#saved").textContent = "All notes saved";
    } catch {
      find("#saved").textContent = "Not saved. Is the tool still running?";
    }
  }, 300);
}

function choose(id) {
  if (state.board.gallery) return;
  const item = decisionOf(id), answer = answerOf(item);
  if (answer.chosen.includes(id)) answer.chosen = answer.chosen.filter((other) => other !== id);
  else answer.chosen = [...answer.chosen, id].slice(-Math.max(1, item.pick));
  if (answer.chosen.length) answer.more = false;
  find("#more").checked = Boolean(answerOf().more);
  refresh();
  save();
}

function rate(id, value) {
  const entry = entryOf(id);
  entry.rating = entry.rating === value ? 0 : value;
  refresh();
  save();
}

/* Choose, like, dislike, note, edit: the same controls under a picture and in the large view. */

function judge(variant) {
  const id = variant.id;
  const note = make("textarea", { class: "note", rows: 2, value: peek(id).note || "", hidden: !peek(id).note, placeholder: "What should be different?",
    "aria-label": `Note for ${variant.name}`, oninput: () => {
      entryOf(id).note = note.value;
      findAll("textarea.note").forEach((other) => { if (other !== note && other.dataset.id === id) other.value = note.value; });
      refresh();
      save();
    } });
  note.dataset.id = id;
  const actions = make("div", { class: "actions" },
    state.board.gallery ? null : make("button", { class: "choose", onclick: () => choose(id) }, "Choose"),
    make("button", { class: "icon like", title: "Like (L)", "aria-label": "Like", onclick: () => rate(id, 1) }, "👍"),
    make("button", { class: "icon dislike", title: "Dislike (D)", "aria-label": "Dislike", onclick: () => rate(id, -1) }, "👎"),
    make("button", { class: "quiet note-button", title: "Note (N)", onclick: () => {
      note.hidden = !note.hidden && !note.value; if (!note.hidden) note.focus(); } }, "Note"),
    make("button", { class: "quiet", title: "Edit (E)", onclick: () => edit(id) }, "Edit"));
  actions.dataset.id = id;
  return [actions, note];
}

function refresh() {
  for (const actions of findAll(".actions")) {
    const id = actions.dataset.id;
    if (!decisionOf(id)) continue;
    const chosen = isChosen(id), entry = peek(id), button = find(".choose", actions);
    if (button) {
      button.textContent = chosen ? "✓ Chosen" : "Choose";
      button.setAttribute("aria-pressed", chosen);
    }
    find(".like", actions).setAttribute("aria-pressed", entry.rating === 1);
    find(".dislike", actions).setAttribute("aria-pressed", entry.rating === -1);
    find(".note-button", actions).classList.toggle("filled", Boolean(entry.note));
  }
  for (const [id, card] of state.cards) card.node.classList.toggle("chosen", isChosen(id));
  drawRail();
}

/* Rail */

const counted = (count) => `${count} ${count === 1 ? "character" : "characters"}`;

function drawRail() {
  const gallery = state.board.gallery, nav = find("#decisions");
  const scroll = nav.scrollTop, focused = nav.contains(document.activeElement) ? document.activeElement.dataset.place : null;
  nav.replaceChildren();
  let group = null, decided = 0;
  decisions().forEach((item, index) => {
    if (item.group !== group && item.group) nav.append(make("h3", {}, item.group));
    group = item.group;
    const answer = state.feedback.decisions[item.id] || {};
    const names = item.variants.filter((variant) => (answer.chosen || []).includes(variant.id)).map((variant) => variant.name);
    decided += names.length || answer.more ? 1 : 0;
    const below = gallery ? counted(item.variants.length) : answer.more ? "New variants wanted" : names.join(", ") || "Open";
    const button = make("button", { "aria-current": String(index === state.place && !find("#search").value),
      onclick: () => { find("#search").value = ""; show(index); } },
      item.title, make("small", {}, below),
        make("span", { class: "mark", "aria-hidden": "true" }, gallery ? "" : names.length ? "✓" : answer.more ? "↻" : ""));
    button.dataset.place = index;
    nav.append(button);
  });
  nav.scrollTop = scroll;
  if (focused !== null && focused !== undefined) find(`button[data-place="${focused}"]`, nav)?.focus({ preventScroll: true });
  const all = decisions().reduce((sum, item) => sum + item.variants.length, 0);
  find("#progress").textContent = gallery ? counted(all) : `${decided} of ${decisions().length} decided`;
}

/* Grid with one live viewer that moves to the picture under the mouse */

const hover = { canvas: make("canvas", { class: "live", "aria-hidden": "true" }), viewer: null, card: null, timer: 0, turned: false };

function gridViewer() {
  hover.viewer ??= new Viewer(hover.canvas, {
    wheel: false, ontap: () => hover.card && activate(hover.card.variant.id), onturn: () => { hover.turned = true; },
  });
  return hover.viewer;
}

async function live(card) {
  const viewer = gridViewer();
  if (!viewer.ok || !card.facts?.key || !card.node.isConnected || editorOpen() || state.large) return;
  if (hover.card === card) return viewer.play("idle");
  detach();
  Object.assign(hover, { card, turned: false });
  viewer.play("pose", false);
  viewer.view(VIEWS[state.picture]);
  hover.canvas.classList.remove("ready");
  card.shot.append(hover.canvas);
  try {
    if (!await viewer.show([modelOf(card.facts)]) || hover.card !== card) return;
  } catch {
    return detach();
  }
  hover.canvas.classList.add("ready");
  viewer.play("idle");
}

function detach() {
  clearTimeout(hover.timer);
  if (!hover.card) return;
  hover.card = null;
  hover.canvas.remove();
  hover.viewer.play("pose", false);
}

function enter(card) {
  state.current = card.variant.id;
  clearTimeout(hover.timer);
  hover.timer = setTimeout(() => live(card), 120);
}

function leave(card) {
  clearTimeout(hover.timer);
  if (hover.card !== card || card.node.contains(document.activeElement)) return;
  if (hover.turned) hover.viewer.play("pose");
  else detach();
}

/* Cards */

function makeCard(variant) {
  const card = { variant, facts: renders.get(variant.id) };
  const [actions, note] = judge(variant);
  const picture = make("img", { alt: "", draggable: false, hidden: true });
  const open = make("button", { class: "picture", "aria-label": `Open ${variant.name}`, onclick: () => activate(variant.id) }, picture);
  const waiting = make("p", { class: "state" }, "Building");
  const warn = make("button", { class: "warn", hidden: true, "aria-expanded": "false", "aria-label": "Warnings" }, "!");
  const warnings = make("p", { class: "warnings", hidden: true });
  warn.addEventListener("click", () => {
    warnings.hidden = !warnings.hidden;
    warn.setAttribute("aria-expanded", !warnings.hidden);
  });
  const tick = make("span", { class: "tick", "aria-hidden": "true" }, "✓");
  card.shot = make("div", { class: "shot" }, open, waiting, tick, warn, warnings);
  card.shot.addEventListener("pointerenter", () => enter(card));
  card.shot.addEventListener("pointerleave", () => leave(card));

  const tag = variant.editedFrom ? "Edited" : variant.fresh ? "New" : "";
  const source = variant.editedFrom || variant.basedOn;
  const origin = source ? `Based on ${source.split("/").pop().replace(".character.yaml", "")}` : "";
  const folder = find("#search").value ? decisionOf(variant.id).title : "";
  card.node = make("li", { class: "card" }, card.shot,
    make("h3", {}, make("span", { class: "number" }, String(numberOf(variant.id))), variant.name, tag ? make("span", { class: "tag" }, tag) : null),
    make("p", { class: "text" }, [folder, variant.description || origin].filter(Boolean).join(" · ")),
    actions, note);
  card.node.addEventListener("focusin", () => { state.current = variant.id; });
  open.addEventListener("focus", () => { if (open.matches(":focus-visible")) enter(card); });
  open.addEventListener("blur", () => leave(card));

  card.update = () => {
    const facts = card.facts, problems = variant.problems || facts?.problems;
    waiting.hidden = Boolean(facts?.key && !problems);
    waiting.classList.toggle("bad", Boolean(problems));
    waiting.textContent = problems ? problems.join("\n") : "Building";
    picture.hidden = !facts?.key || Boolean(problems);
    if (facts?.key) {
      picture.src = fileOf(facts, ENDINGS[state.picture]);
      picture.alt = `${variant.name}, ${state.picture}`;
    }
    warn.hidden = !facts?.warnings?.length;
    warnings.textContent = facts?.warnings?.join("\n") || "";
  };
  card.update();
  if (!variant.problems) renderOf(variant).then((facts) => { card.facts = facts; card.update(); });
  return card;
}

function shown() {
  const words = find("#search").value.trim().toLowerCase();
  if (!words) return decision().variants;
  return decisions().flatMap((item) => item.variants).filter((variant) => variant.name.toLowerCase().includes(words));
}

function drawGrid() {
  detach();
  state.cards.clear();
  const list = shown();
  for (const variant of list) state.cards.set(variant.id, makeCard(variant));
  find("#variants").replaceChildren(...[...state.cards.values()].map((card) => card.node));
  find("#variants").classList.toggle("face", state.picture === "face");
  find("#nothing").hidden = list.length > 0;
  markCompared();
  refresh();
  pump();
}

function show(index, stay = false) {
  state.place = Math.max(0, Math.min(index, decisions().length - 1));
  const item = decision(), answer = state.feedback.decisions[item.id] || {}, gallery = state.board.gallery, searching = Boolean(find("#search").value);
  if (!stay) {
    state.current = null;
    state.comparing = state.comparing && new Set();
    find("#main").scrollTop = 0;
  }

  find("#group").textContent = searching ? "" : item.group;
  find("#title").textContent = searching ? "Search" : item.title;
  const pick = !gallery && item.pick > 1 ? `Pick up to ${item.pick}.` : "";
  find("#context").textContent = searching ? "" : [item.context, pick].filter(Boolean).join("\n");
  find("#message").textContent = searching ? "" : item.message || state.board.message;
  find("#images").replaceChildren(...(searching ? [] : item.images).map((source) => make("img", { src: source, alt: item.title })));
  find("#answer").hidden = searching;
  find("#decision-note").value = answer.note || "";
  find("#more").checked = Boolean(answer.more);
  drawGrid();
}

function setPicture(picture) {
  state.picture = picture;
  findAll("#pictures button").forEach((button) => button.setAttribute("aria-pressed", button.dataset.picture === picture));
  detach();
  find("#variants").classList.toggle("face", picture === "face");
  state.cards.forEach((card) => card.update());
}

/* Compare */

function setComparing(on) {
  state.comparing = on ? new Set() : null;
  markCompared();
}

function markCompared() {
  const chosen = state.comparing;
  find("#compare").setAttribute("aria-pressed", Boolean(chosen));
  find("#compare").textContent = chosen ? "Cancel compare" : "Compare";
  find("#compare-show").hidden = !chosen;
  find("#compare-show").disabled = !chosen || chosen.size < 2;
  find("#compare-show").textContent = chosen?.size >= 2 ? `Show ${chosen.size} side by side` : "Tick 2 to 4 pictures";
  find("#variants").classList.toggle("comparing", Boolean(chosen));
  state.cards.forEach((card, id) => {
    card.node.classList.toggle("ticked", Boolean(chosen?.has(id)));
    const open = find(".picture", card.shot);
    if (chosen) open.setAttribute("aria-pressed", chosen.has(id));
    else open.removeAttribute("aria-pressed");
  });
}

function activate(id) {
  if (!state.comparing) return openLarge([id]);
  if (!renders.get(id)?.key) return;
  if (state.comparing.has(id)) state.comparing.delete(id);
  else if (state.comparing.size < 4) state.comparing.add(id);
  markCompared();
}

/* Large view, one or several side by side. Its canvas is also used by the editor. */

export const big = { canvas: null, viewer: null };

export function bigViewer() {
  big.viewer ??= new Viewer(big.canvas);
  return big.viewer;
}

/** Without WebGL there are only the three pictures. */
function pictureBar(onview) {
  return make("div", { class: "switch", role: "group", "aria-label": "View" }, ...Object.entries(VIEWS).map(([name, view]) =>
    make("button", { onclick: () => onview(view) }, name[0].toUpperCase() + name.slice(1))));
}

/** Buttons for animations, angles and wireframe, used by the large view and the editor. */
export function controlBar({ onview = () => {} } = {}) {
  const viewer = bigViewer();
  if (!viewer.ok) return [pictureBar(onview)];
  const clips = make("div", { class: "switch", role: "group", "aria-label": "Animation" }, ...CLIPS.map((name) => make("button", {
    "aria-pressed": String(viewer.clip === name), onclick: () => {
      viewer.play(name);
      findAll("button", clips).forEach((button) => button.setAttribute("aria-pressed", button.textContent.toLowerCase() === name));
    } }, name[0].toUpperCase() + name.slice(1))));
  const angles = make("div", { class: "switch", role: "group", "aria-label": "View" }, ...Object.entries(ANGLES).map(([name, view]) =>
    make("button", { onclick: () => { viewer.view(view); onview(view); } }, name)));
  const toggle = (label, key) => make("button", { "aria-pressed": String(viewer[key]), onclick: (event) => {
    viewer.set(key, !viewer[key]);
    event.target.setAttribute("aria-pressed", viewer[key]);
  } }, label);
  return [clips, angles, toggle("Turntable", "spin"), toggle("Wireframe", "wire")];
}

function factsOf(facts) {
  if (!facts?.key) return "";
  return `${facts.height} m · ${facts.heads} heads · ${facts.triangles.toLocaleString("en")} triangles · ${facts.bones} bones`;
}

function column(id, single) {
  const variant = variantOf(id), [actions, note] = judge(variant), facts = renders.get(id);
  const source = variant.editedFrom || variant.basedOn;
  return make("div", { class: "column" },
    make("h3", {}, make("span", { class: "number" }, String(numberOf(id))), variant.name),
    single && variant.description ? make("p", {}, variant.description) : null,
    single && source ? make("p", { class: "soft" },
      `${variant.editedFrom ? "Your edit of" : "Based on"} ${source.split("/").pop().replace(".character.yaml", "")}`) : null,
    actions, note,
    make("p", { class: "soft facts" }, factsOf(facts)),
    single && facts?.warnings?.length ? make("ul", { class: "soft" }, ...facts.warnings.map((text) => make("li", {}, text))) : null);
}

export async function openLarge(ids, keep = false) {
  detach();
  const panel = find("#large"), single = ids.length === 1;
  state.large = { ids };
  state.current = ids[0];
  panel.hidden = false;
  find("#main").inert = true;
  panel.classList.toggle("compare", !single);

  find("#large-title").textContent = single ? `${numberOf(ids[0])} of ${decisionOf(ids[0]).variants.length} in ${decisionOf(ids[0]).title}` : "Side by side";
  find("#large-previous").hidden = find("#large-next").hidden = !single;
  find("#large-side").style.setProperty("--columns", ids.length);
  find("#large-side").replaceChildren(...ids.map((id) => column(id, single)));
  refresh();

  const viewer = bigViewer();
  find("#large-slot").append(big.canvas);
  findAll("#large-slot > :not(canvas)").forEach((node) => node.remove());
  if (!keep) viewer.view(VIEWS[state.picture]);
  find("#large-bar").replaceChildren(...controlBar({ onview: (view) => { state.large.view = view; fallback(); } }));
  if (!keep) find("#large-close").focus();

  const variant = variantOf(ids[0]);
  if (variant.problems) return largeState(variant.problems.join("\n"), true);
  if (!ids.every((id) => renders.has(id))) largeState("Building");
  const all = await Promise.all(ids.map((id) => renderOf(variantOf(id))));
  if (state.large?.ids !== ids) return;
  findAll("#large-slot > :not(canvas)").forEach((node) => node.remove());
  findAll(".facts", find("#large-side")).forEach((node, index) => { node.textContent = factsOf(all[index]); });

  const broken = all.find((facts) => facts.problems);
  if (broken) return largeState(broken.problems.join("\n"), true);
  if (!viewer.ok) return fallback();
  try {
    await viewer.show(all.map(modelOf));
  } catch (error) {
    largeState(error.message, true);
  }
}

function largeState(text, bad = false) {
  findAll("#large-slot > :not(canvas)").forEach((node) => node.remove());
  big.canvas.hidden = true;
  find("#large-slot").append(make("p", { class: bad ? "state bad" : "state" }, text));
  if (!bad) big.canvas.hidden = false;
}

function fallback() {
  big.canvas.hidden = !bigViewer().ok;
  if (bigViewer().ok || !state.large) return;
  const view = state.large.view || VIEWS[state.picture];
  const ending = view.part === "head" ? "-face" : view.yaw === VIEWS.back.yaw ? "-back" : "";
  findAll("#large-slot > :not(canvas)").forEach((node) => node.remove());
  find("#large-slot").append(...state.large.ids.filter((id) => renders.get(id)?.key)
    .map((id) => make("img", { src: fileOf(renders.get(id), ending), alt: variantOf(id).name })));
}

export function closeLarge(focus = true) {
  if (!state.large) return;
  const id = state.large.ids[0];
  state.large = null;
  find("#large").hidden = true;
  find("#main").inert = false;
  bigViewer().play("pose", false);
  bigViewer().clear();
  bigViewer().set("spin", false);
  if (focus) find(".picture", state.cards.get(id)?.node || document.createElement("div"))?.focus({ preventScroll: true });
}

function step(by) {
  if (!state.large || state.large.ids.length !== 1) return;
  const list = shown().map((variant) => variant.id), here = list.indexOf(state.large.ids[0]);
  openLarge([list[(here + by + list.length) % list.length]], true);
}

/* Editor */

async function edit(id) {
  const variant = variantOf(id), back = state.large?.ids;
  if (!variant || variant.problems) {
    find("#saved").textContent = "This file has mistakes and cannot be edited here.";
    return;
  }
  detach();
  closeLarge(false);
  find("#rail").inert = find("#stage").inert = true;
  const done = () => {
    find("#rail").inert = find("#stage").inert = false;
    bigViewer().play("pose", false);
    bigViewer().clear();
  };
  await openEditor(variant, {
    onclosed: () => {
      done();
      if (back) openLarge(back);
      else find(".picture", state.cards.get(id)?.node)?.focus({ preventScroll: true });
    },
    onsaved: async (created) => {
      done();
      const feedback = state.feedback, item = decisionOf(id), place = decisions().indexOf(item);
      state.board = { ...await ask("/api/board"), feedback: undefined };
      state.feedback = feedback;
      if (!state.board.gallery) {
        const answer = answerOf(decisions()[place]);
        answer.chosen = [...answer.chosen.filter((other) => other !== id && other !== created.id), created.id].slice(-Math.max(1, decisions()[place].pick));
        answer.more = false;
      }
      show(place, true);
      save();
      const card = state.cards.get(created.id);
      card?.node.scrollIntoView({ block: "nearest" });
      find(".picture", card?.node)?.focus({ preventScroll: true });
    },
  });
}

/* Keys */

function onKey(event) {
  if (event.defaultPrevented || editorOpen() || !find("#done").hidden) return;
  const typing = event.target.closest("textarea, input:not([type=checkbox]), select");
  if (event.key === "Escape") return escape(event, typing);
  if (typing || event.ctrlKey || event.metaKey || event.altKey) return;

  const list = shown(), id = state.large ? state.large.ids[0] : state.current, digit = Number(event.key);
  const onPicture = event.target.matches(".picture");
  if (digit >= 1 && list[digit - 1]) {
    event.preventDefault();
    return focusVariant(list[digit - 1].id);
  }
  const known = id && decisionOf(id);
  const move = (by) => state.large ? (event.key === "ArrowLeft" || event.key === "ArrowRight") && step(by)
    : (find("#search").value = "", show(state.place + by));
  const actions = {
    Enter: known && (onPicture || !event.target.closest("button")) && !state.comparing ? () => choose(id) : null,
    l: known ? () => rate(id, 1) : null, d: known ? () => rate(id, -1) : null, e: known ? () => edit(id) : null, n: known ? () => openNote(id) : null,
    ArrowDown: () => move(1), ArrowRight: () => move(1), ArrowUp: () => move(-1), ArrowLeft: () => move(-1),
  };
  const action = actions[event.key.length === 1 ? event.key.toLowerCase() : event.key];
  if (!action) return;
  event.preventDefault();
  action();
}

function focusVariant(id) {
  if (state.large) return openLarge([id], true);
  const card = state.cards.get(id), open = find(".picture", card.node);
  if (document.activeElement === open) return activate(id);
  open.focus({ focusVisible: true });
  card.node.scrollIntoView({ block: "nearest" });
  enter(card);
}

function openNote(id) {
  const note = find("textarea.note", state.large ? find("#large-side") : state.cards.get(id).node);
  note.hidden = false;
  note.focus();
}

function escape(event, typing) {
  const open = find(".warnings:not([hidden])");
  if (typing) {
    event.preventDefault();
    if (typing.matches("textarea.note") && !typing.value) typing.hidden = true;
    typing.blur();
  } else if (open) {
    open.hidden = true;
    open.previousElementSibling.setAttribute("aria-expanded", "false");
  } else if (state.large) closeLarge();
  else if (state.comparing) setComparing(false);
}

/* Start */

async function finish() {
  const left = state.board.gallery ? [] : decisions().filter((item) => {
    const answer = state.feedback.decisions[item.id];
    return !answer || (!answer.chosen?.length && !answer.more && !answer.note);
  });
  if (left.length && !state.warned) {
    state.warned = true;
    find("#finish").textContent = "Send anyway";
    find("#saved").textContent = `Still open: ${left.map((item) => item.title).join(", ")}`;
    return;
  }
  clearTimeout(saving);
  try {
    await ask("/api/finish", state.feedback);
    detach();
    closeLarge(false);
    find("#done").hidden = false;
  } catch (error) {
    find("#saved").textContent = `Not sent: ${error.message}`;
  }
}

function setUpGallery() {
  find("#search").hidden = false;
  find("#more-label").hidden = true;
  find("#decision-label").textContent = "Note for this folder";
  find("#decision-note").placeholder = "What should be different here?";
}

async function start() {
  state.board = await ask("/api/board");
  state.feedback = { note: "", ...state.board.feedback };
  state.feedback.decisions ??= {};
  document.title = state.board.title;
  find("#board-title").textContent = state.board.title;
  find("#board-note").value = state.feedback.note || "";
  if (state.board.gallery) setUpGallery();
  find("#keys").textContent = state.board.gallery ? "Keys: 1 to 9 open, L like, D dislike, N note, E edit, arrows next folder"
    : "Keys: 1 to 9 open, Enter choose, L like, D dislike, N note, E edit, arrows next decision";
  big.canvas = find("#big");

  find("#board-note").addEventListener("input", (event) => { state.feedback.note = event.target.value; save(); });
  find("#decision-note").addEventListener("input", (event) => { answerOf().note = event.target.value; save(); });
  find("#more").addEventListener("change", (event) => {
    answerOf().more = event.target.checked;
    if (event.target.checked) answerOf().chosen = [];
    refresh();
    save();
  });
  find("#search").addEventListener("input", () => show(state.place));
  findAll("#pictures button").forEach((button) => button.addEventListener("click", () => setPicture(button.dataset.picture)));
  find("#compare").addEventListener("click", () => setComparing(!state.comparing));
  find("#compare-show").addEventListener("click", () => openLarge([...state.comparing]));
  find("#large-close").addEventListener("click", () => closeLarge());
  find("#large-previous").addEventListener("click", () => step(-1));
  find("#large-next").addEventListener("click", () => step(1));
  find("#finish").addEventListener("click", finish);
  addEventListener("keydown", onKey);
  show(0);
}

start().catch((error) => { find("#main").textContent = `The board could not be loaded: ${error.message}`; });
