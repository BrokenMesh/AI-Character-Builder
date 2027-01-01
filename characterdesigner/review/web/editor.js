import { ask, find, make, renderOf, modelOf, fileOf, big, bigViewer, controlBar, VIEWS } from "/app.js";

const TABS = ["Clothes", "Hair", "Face", "Body", "Text"];
const FACE = ["head", "eyes", "brows", "nose", "mouth", "ears"];
const BODY = ["body", "skin"];
const WHOLE = ["count", "locks", "buttons", "seed", "pouches"];
const HAIR_KEYS = ["style", "color", "tip_color", "add"];

const work = { variant: null, character: null, original: "", history: [], place: 0, tab: "Clothes",
  open: new Set(), handlers: null, facts: null, probes: new Map() };
const builder = { timer: 0, dirty: false, running: false, session: 0 };
let catalogue = null, typing = 0;

export const editorOpen = () => work.variant?.id ?? null;

const copy = (value) => structuredClone(value);
const named = (list) => Object.fromEntries(list.map((item) => [item.name, item]));
const isMap = (value) => value !== null && typeof value === "object" && !Array.isArray(value);
const pretty = (name) => String(name).replace(/_/g, " ");
const tidy = (value) => Number(Number(value).toFixed(3));
const isDirty = () => JSON.stringify(work.character) !== work.original;

async function loadCatalogue() {
  const data = await ask("/api/tools");
  const tools = Object.fromEntries(Object.entries(data.tools).map(([group, list]) => [group, named(list)]));
  return { ...data, tools, styles: named(data.presets.styles), hair: named(data.presets.hair),
    clothes: named(data.presets.clothes), outfits: named(data.presets.outfits) };
}

export async function openEditor(variant, handlers) {
  const panel = find("#editor");
  Object.assign(work, { variant, handlers, character: null, facts: null, open: new Set(), tab: "Clothes" });
  builder.session++;
  panel.hidden = false;
  panel.replaceChildren(make("p", { class: "state" }, "Opening"));
  try {
    catalogue ??= await loadCatalogue();
    work.character = (await ask(`/api/character?id=${encodeURIComponent(variant.id)}`)).character;
  } catch (error) {
    panel.replaceChildren(make("p", { class: "state bad" }, error.message), make("button", { onclick: close }, "Close"));
    return;
  }
  work.original = JSON.stringify(work.character);
  work.history = [work.original];
  work.place = 0;
  build();
  showFirst(variant);
}

function close() {
  clearTimeout(builder.timer);
  builder.session++;
  Object.assign(builder, { dirty: false, running: false });
  work.variant = null;
  const panel = find("#editor");
  panel.hidden = true;
  find("#large-slot").append(big.canvas);
  panel.replaceChildren();
  closeColors();
  work.handlers.onclosed();
}

function askClose() {
  if (!isDirty()) return close();
  confirmClose(true);
  find("#edit-keep").focus();
}

function confirmClose(on) {
  find("#edit-confirm").hidden = !on;
  find("#edit-status").hidden = on;
}

function build() {
  const viewer = bigViewer();
  big.canvas.hidden = !viewer.ok;
  viewer.view(VIEWS.front);
  viewer.play("pose", false);

  const name = make("input", { type: "text", id: "edit-name", value: `${work.variant.name.replace(/ \(edit\)$/, "")} (edit)` });
  const confirm = make("div", { class: "confirm", id: "edit-confirm", hidden: true, role: "alertdialog", "aria-label": "Unsaved changes" },
    make("span", {}, "Unsaved changes."), make("button", { onclick: close }, "Discard"),
    make("button", { id: "edit-keep", onclick: () => confirmClose(false) }, "Keep editing"));
  const tabs = make("div", { class: "tabs", role: "tablist", "aria-label": "Parts", onkeydown: tabKeys }, ...TABS.map((tab) =>
    make("button", { role: "tab", id: `tab-${tab}`, "aria-controls": "edit-body", onclick: () => openTab(tab) }, tab)));

  find("#editor").replaceChildren(
    make("div", { class: "stage" },
      make("div", { class: "slot", id: "edit-slot" }, viewer.ok ? big.canvas : null,
        make("p", { class: "building", id: "edit-building", role: "status", hidden: true }, "Building")),
      viewer.ok ? make("div", { class: "bar" }, ...controlBar()) : null),
    make("div", { class: "controls" },
      make("header", {},
        make("label", { for: "edit-name" }, "Save as new variant"),
        make("div", { class: "row" }, name, make("button", { class: "primary", onclick: store }, "Save"), make("button", { onclick: askClose }, "Close")),
        make("div", { class: "row" },
          make("button", { class: "quiet", id: "edit-undo", title: "Undo (Ctrl+Z)", onclick: () => travel(-1) }, "↶ Undo"),
          make("button", { class: "quiet", id: "edit-redo", title: "Redo (Ctrl+Y)", onclick: () => travel(1) }, "↷ Redo"),
          make("button", { class: "quiet", onclick: resetAll }, "Undo all")),
        confirm,
        make("p", { class: "status", id: "edit-status", role: "status" }), tabs),
      make("div", { class: "body", id: "edit-body", role: "tabpanel" })));
  openTab("Clothes");
  marks();
}

async function showFirst(variant) {
  const session = builder.session;
  building(true);
  const facts = await renderOf(variant);
  if (session !== builder.session || isDirty()) return;
  building(false);
  await showModel(facts);
}

function building(on) {
  const sign = find("#edit-building");
  if (sign) sign.hidden = !on;
}

function tell(text, bad = false) {
  const status = find("#edit-status");
  if (!status) return;
  status.textContent = text;
  status.classList.toggle("bad", bad);
}

async function showModel(facts) {
  if (facts.problems) return tell(facts.problems.join("\n"), true);
  work.facts = facts;
  tell([`${facts.height} m`, `${facts.triangles.toLocaleString("en")} triangles`, ...facts.warnings].join(" · "));
  if (bigViewer().ok) await bigViewer().show([modelOf(facts)]);
  else find("#edit-slot").prepend(make("img", { src: fileOf(facts), alt: work.variant.name }));
}

/* Building: debounced, one request at a time, the newest state wins. */

function schedule() {
  builder.dirty = true;
  building(true);
  clearTimeout(builder.timer);
  builder.timer = setTimeout(rebuild, 400);
}

async function rebuild() {
  if (builder.running) return;
  const session = builder.session;
  builder.running = true;
  while (builder.dirty && session === builder.session) {
    builder.dirty = false;
    try {
      const facts = await ask("/api/render", { id: work.variant?.id, character: work.character });
      if (session === builder.session) await showModel(facts);
    } catch (error) {
      if (session === builder.session) tell(error.message, true);
    }
  }
  if (session !== builder.session) return;
  builder.running = false;
  building(false);
}

/* History */

let lastKey = null, lastAt = 0;

function record(key = null) {
  const now = JSON.stringify(work.character);
  if (now === work.history[work.place]) return;
  const merge = key && key === lastKey && Date.now() - lastAt < 900 && work.place > 0 && work.place === work.history.length - 1;
  if (!merge) work.history = [...work.history.slice(0, work.place + 1), now];
  else work.history[work.place] = now;
  work.place = work.history.length - 1;
  lastKey = key;
  lastAt = Date.now();
  marks();
  schedule();
}

function travel(by) {
  const place = work.place + by;
  if (place < 0 || place >= work.history.length) return;
  work.place = place;
  work.character = JSON.parse(work.history[place]);
  lastKey = null;
  fill();
  marks();
  schedule();
}

function resetAll() {
  work.character = JSON.parse(work.original);
  record();
  fill();
}

function marks() {
  const undo = find("#edit-undo");
  if (!undo) return;
  undo.disabled = work.place === 0;
  find("#edit-redo").disabled = work.place >= work.history.length - 1;
}

function structure(change) {
  change();
  record();
  fill();
}

/* Tabs */

async function openTab(tab) {
  if (work.tab === "Text" && tab !== "Text" && find("#edit-text") && !await readText()) return;
  work.tab = tab;
  for (const name of TABS) {
    const button = find(`#tab-${name}`);
    button.setAttribute("aria-selected", name === tab);
    button.tabIndex = name === tab ? 0 : -1;
  }
  find("#edit-body").setAttribute("aria-labelledby", `tab-${tab}`);
  find("#edit-body").scrollTop = 0;
  await fill();
}

function tabKeys(event) {
  const by = { ArrowRight: 1, ArrowLeft: -1 }[event.key];
  if (!by) return;
  event.preventDefault();
  const tab = TABS[(TABS.indexOf(work.tab) + by + TABS.length) % TABS.length];
  openTab(tab);
  find(`#tab-${tab}`).focus();
}

async function fill() {
  const body = find("#edit-body"), top = body.scrollTop, focused = document.activeElement?.dataset?.focus;
  closeColors();
  if (work.tab === "Text") return fillText(body);
  const parts = { Clothes: clothesTab, Hair: hairTab, Face: () => sections(FACE), Body: bodyTab }[work.tab]();
  body.replaceChildren(...parts.filter(Boolean));
  body.scrollTop = top;
  if (focused) find(`[data-focus="${focused}"]`, body)?.focus({ preventScroll: true });
}

async function fillText(body) {
  const { text } = await ask("/api/text", { character: work.character });
  const field = make("textarea", { class: "source", id: "edit-text", value: text, spellcheck: false, "aria-label": "Character as text", oninput: () => {
    clearTimeout(typing);
    typing = setTimeout(readText, 400);
  } });
  body.replaceChildren(field);
}

async function readText() {
  clearTimeout(typing);
  const field = find("#edit-text");
  if (!field) return true;
  try {
    const { character } = await ask("/api/parse", { text: field.value });
    if (!field.isConnected) return true;
    character.clothes ??= [];
    work.character = character;
    if (find("#edit-status").classList.contains("bad")) tell("");
    record("text");
    return true;
  } catch (error) {
    tell(error.message, true);
    return false;
  }
}

/* Controls */

function control(name, spec, { get, set, fallback, id, inherited = false }) {
  const own = get(), value = own ?? fallback, label = pretty(name), title = spec.text || label, key = `${id}.${name}`;
  const undo = make("button", { class: "reset", title: `Back to default`, "aria-label": `Reset ${label}`, onclick: () => {
    set(undefined);
    record();
    fill();
  } }, "↺");
  const row = make("div", { class: "control", title });
  const mark = () => {
    undo.classList.toggle("off", get() === undefined);
    row.classList.toggle("unset", inherited && get() === undefined);
  };
  const write = (next) => {
    set(next);
    mark();
    record(key);
  };

  const inputs = {
    number: () => numberInputs(spec, label, value, key, write),
    choice: () => {
      const menu = make("select", { "aria-label": label, onchange: () => write(menu.value) },
        ...spec.options.map((option) => make("option", { value: option, selected: option === value }, pretty(option))));
      menu.dataset.focus = key;
      return [menu];
    },
    flag: () => {
      const box = make("input", { type: "checkbox", "aria-label": label, checked: Boolean(value), onchange: () => write(box.checked) });
      box.dataset.focus = key;
      return [box];
    },
    color: () => [colorField({ label, key, context: name === "color" && id.startsWith("skin") ? "skin" : id.startsWith("hair") ? "hair" : "",
      get: () => get() ?? fallback, set: write })],
    text: () => [textInput(label, key, value, write)],
    list: () => [textInput(label, key, value, write)],
  }[spec.kind]();

  row.append(make("span", {}, label), make("div", { class: `value ${spec.kind}` }, ...inputs), undo);
  mark();
  return row;
}

function numberInputs(spec, label, value, key, write) {
  const whole = WHOLE.includes(key.split(".").at(-1)), reach = spec.high - spec.low;
  const step = whole ? 1 : reach <= 2 ? 0.01 : reach <= 12 ? 0.05 : 1;
  const bar = make("input", { type: "range", min: spec.low, max: spec.high, step, value: value ?? spec.low, "aria-label": label });
  const field = make("input", { type: "number", min: spec.low, max: spec.high, step: "any",
    value: tidy(value ?? spec.low), "aria-label": `${label} as number` });
  bar.addEventListener("input", () => { field.value = tidy(bar.value); write(tidy(bar.value)); });
  field.addEventListener("change", () => {
    const number = Math.min(spec.high, Math.max(spec.low, Number(field.value) || 0));
    field.value = bar.value = number;
    write(tidy(number));
  });
  bar.dataset.focus = key;
  field.dataset.focus = `${key}.number`;
  return [bar, field];
}

function textInput(label, key, value, write) {
  const shown = Array.isArray(value) ? value.join(", ") : value ?? "";
  const field = make("input", { type: "text", value: shown, "aria-label": label, onchange: () => write(field.value || undefined) });
  field.dataset.focus = key;
  return field;
}

/* Colours */

const CHANGES = { dark: ["#000000", 0.3], darker: ["#000000", 0.52], light: ["#ffffff", 0.28], lighter: ["#ffffff", 0.52], pale: ["#ffffff", 0.4] };

function cssColor(value) {
  if (Array.isArray(value)) return `rgb(${value.map((part) => Math.round(Math.max(...value) > 1 ? part : part * 255)).join()})`;
  if (!value) return "";
  const [first, ...changes] = String(value).trim().split(/\s+/);
  let result = first.startsWith("#") ? first : catalogue.colors[first] || "";
  for (const change of changes) if (CHANGES[change] && result) result = `color-mix(in srgb, ${CHANGES[change][0]} ${CHANGES[change][1] * 100}%, ${result})`;
  return result;
}

function hexOf(value) {
  if (typeof value === "string" && /^#[0-9a-f]{6}$/i.test(value)) return value;
  return catalogue.colors[String(value || "").split(" ")[0]] || "#888888";
}

function colorField({ label, key, context, get, set }) {
  const chip = make("span", { class: "chip" }), text = make("span", { class: "name" });
  const paint = () => {
    const value = get();
    chip.style.background = cssColor(value);
    chip.classList.toggle("none", !value);
    text.textContent = value ? pretty(Array.isArray(value) ? "own colour" : value) : "auto";
    button.setAttribute("aria-label", `${label}: ${text.textContent}. Change colour`);
  };
  const button = make("button", { class: "swatch", "aria-haspopup": "dialog", title: label,
    onclick: () => openColors(button, { context, value: get(), pick: (value) => { set(value); paint(); } }) }, chip, text);
  button.dataset.focus = key;
  paint();
  return button;
}

let popover = null;

function closeColors(focus = false) {
  if (!popover) return;
  const { node, anchor } = popover;
  popover = null;
  node.remove();
  if (focus) anchor.focus();
}

function namesFor(context) {
  const names = Object.keys(catalogue.colors);
  const skin = names.filter((name) => name.startsWith("skin_")), hair = names.filter((name) => name.startsWith("hair_"));
  const others = names.filter((name) => !name.startsWith("skin_") && !name.startsWith("hair_"));
  if (context === "skin") return [skin];
  return context === "hair" ? [hair, others] : [others, hair];
}

function openColors(anchor, { context, value, pick }) {
  closeColors();
  const groups = namesFor(context).map((names) => make("div", { class: "swatches" }, ...names.map((name) => make("button", {
    title: pretty(name), "aria-label": pretty(name), "aria-pressed": String(name === value), style: `background:${catalogue.colors[name]}`,
    onclick: () => { pick(name); closeColors(true); } }))));
  const free = make("input", { type: "color", value: hexOf(value), oninput: () => pick(free.value) });
  const node = make("div", { class: "colors", role: "dialog", "aria-label": "Colours" }, ...groups, make("label", {}, free, "Own colour"));
  find("#editor").append(node);
  const box = anchor.getBoundingClientRect();
  node.style.left = `${Math.min(box.left, innerWidth - node.offsetWidth - 12)}px`;
  node.style.top = `${box.bottom + node.offsetHeight + 8 < innerHeight ? box.bottom + 4 : Math.max(8, box.top - node.offsetHeight - 4)}px`;
  popover = { node, anchor };
  find("button", node).focus();
}

/* Collapsible rows */

function fold(id, title, extra, content) {
  const open = work.open.has(id);
  const body = make("div", { class: "fold-body", hidden: !open });
  const fillBody = () => { if (!body.childElementCount) body.append(...content().filter(Boolean)); };
  if (open) fillBody();
  const toggle = make("button", { class: "fold-title", "aria-expanded": String(open), onclick: () => {
    const now = body.hidden;
    if (now) fillBody();
    body.hidden = !now;
    toggle.setAttribute("aria-expanded", now);
    if (now) work.open.add(id);
    else work.open.delete(id);
  } }, title);
  toggle.dataset.focus = id;
  return make("div", { class: "fold" }, make("div", { class: "fold-head" }, toggle, ...extra), body);
}

const removeButton = (label, action) => make("button", { class: "quiet", title: `Remove ${label}`, "aria-label": `Remove ${label}`,
  onclick: () => structure(action) }, "✕");

function settingsOf(tool, item, defaults, id, skip = []) {
  return Object.entries(tool.settings).filter(([name, spec]) => !skip.includes(name) && spec.kind !== "list").map(([name, spec]) => control(name, spec, {
    id, fallback: defaults[name] ?? spec.default, get: () => item[name], set: (value) => {
      if (value === undefined) delete item[name]; else item[name] = value; },
  }));
}

/* Clothes */

function clothesTab() {
  const clothes = work.character.clothes ??= [];
  const adder = make("div", { class: "adder", hidden: !work.open.has("adder") });
  const toggle = make("button", { "aria-expanded": String(!adder.hidden), onclick: () => {
    adder.hidden = !adder.hidden;
    toggle.setAttribute("aria-expanded", !adder.hidden);
    if (adder.hidden) return work.open.delete("adder");
    work.open.add("adder");
    fillAdder(adder);
  } }, "Add clothes");
  toggle.dataset.focus = "add-clothes";
  if (!adder.hidden) fillAdder(adder);

  const outfit = make("select", { "aria-label": "Replace all clothes by an outfit", onchange: () => structure(() => {
    work.character.clothes = copy(catalogue.outfits[outfit.value].clothes).map((item) => typeof item === "string" ? { type: item } : item);
    work.open.clear();
  }) }, make("option", { value: "" }, "Outfit"), ...Object.values(catalogue.outfits)
    .map((item) => make("option", { value: item.name }, `${pretty(item.name)}: ${item.text}`)));
  outfit.dataset.focus = "outfit";

  return [make("div", { class: "row top" }, toggle, outfit), adder,
    ...clothes.map(garment), clothes.length ? null : make("p", { class: "soft" }, "No clothes.")];
}

function fillAdder(adder) {
  const list = make("div", { class: "found" });
  const search = () => {
    const words = field.value.trim().toLowerCase(), groups = new Map();
    for (const item of Object.values(catalogue.clothes)) {
      if (words && !`${pretty(item.name)} ${item.text} ${item.group}`.toLowerCase().includes(words)) continue;
      groups.set(item.group, [...(groups.get(item.group) || []), item]);
    }
    list.replaceChildren(...[...groups].flatMap(([group, items]) => [make("h4", {}, group), ...items.map((item) =>
      make("button", { onclick: () => structure(() => {
      work.character.clothes.push({ type: item.name });
      work.open.delete("adder");
    }) }, make("b", {}, pretty(item.name)), make("span", {}, item.text)))]));
    if (!groups.size) list.replaceChildren(make("p", { class: "soft" }, "Nothing found."));
  };
  const field = make("input", { type: "search", placeholder: "Search clothes, for example: boots", "aria-label": "Search clothes", oninput: search });
  adder.replaceChildren(field, list);
  search();
  requestAnimationFrame(() => field.focus({ preventScroll: true }));
}

function garment(item, index) {
  const preset = catalogue.clothes[item.type], tool = catalogue.tools.clothes[preset?.type ?? item.type], name = pretty(item.type);
  const id = `clothes${index}`;
  const remove = removeButton(name, () => { work.character.clothes.splice(index, 1); work.open.clear(); });
  if (!tool) return fold(id, name, [remove], () => [make("p", { class: "status bad" }, `Unknown type ${item.type}. Change it in the Text tab.`)]);

  const defaults = preset || {};
  const color = tool.settings.color && colorField({ label: `${name} colour`, key: `${id}.color`, context: "",
    get: () => item.color ?? defaults.color ?? tool.settings.color.default, set: (value) => { item.color = value; record(`${id}.color`); } });
  return fold(id, name, [color, remove].filter(Boolean), () =>
    [...settingsOf(tool, item, defaults, id, ["color"]), tool.settings.paint ? patterns(item, defaults, id) : null]);
}

function patterns(item, defaults, id) {
  const asMap = (entry) => typeof entry === "string" ? { type: entry } : entry;
  const effective = () => [...(item.paint ?? defaults.paint ?? []), ...[item.add_paint ?? []].flat()].map((entry) => copy(asMap(entry)));
  const write = (list) => {
    item.paint = list;
    delete item.add_paint;
  };

  const rows = effective().map((entry, index) => {
    const tool = catalogue.tools.paint[entry.type], key = `${id}.paint${index}`;
    const change = (name, value) => {
      const list = effective();
      if (value === undefined) delete list[index][name];
      else list[index][name] = value;
      write(list);
    };
    const remove = removeButton(pretty(entry.type), () => write(effective().filter((_, place) => place !== index)));
    return fold(key, pretty(entry.type), [remove], () => Object.entries(tool?.settings || {}).map(([name, spec]) => control(name, spec, {
      id: key, fallback: spec.default, get: () => effective()[index][name], set: (value) => change(name, value) })));
  });

  const menu = make("select", { "aria-label": "Add pattern", onchange: () => structure(() => {
    write([...effective(), { type: menu.value }]);
    work.open.add(`${id}.paint${effective().length - 1}`);
  }) }, make("option", { value: "" }, "Add pattern"), ...Object.values(catalogue.tools.paint)
    .map((tool) => make("option", { value: tool.name }, `${tool.name}: ${tool.text}`)));
  menu.dataset.focus = `${id}.add-paint`;
  const changed = item.paint || item.add_paint;
  const reset = changed ? make("button", { class: "quiet", onclick: () => structure(() => { delete item.paint; delete item.add_paint; }) },
    "↺ Default patterns") : null;
  return make("div", { class: "paint" }, make("h4", {}, "Patterns"), ...rows, make("div", { class: "row" }, menu, reset));
}

/* Hair */

function hair() {
  const given = work.character.hair;
  if (Array.isArray(given)) return given;
  if (isMap(given)) return given;
  return { style: given || "none" };
}

/** A style written out as single parts, needed to change a part the style brought along. */
function asParts(given) {
  const style = catalogue.hair[given.style], pieces = copy(style.pieces);
  Object.assign(pieces[0], Object.fromEntries(Object.entries(given).filter(([name]) => !HAIR_KEYS.includes(name))));
  pieces.push(...copy(given.add || []));
  for (const piece of pieces) {
    piece.color ??= given.color ?? "hair_brown";
    if (given.tip_color) piece.tip_color ??= given.tip_color;
  }
  return pieces;
}

function hairColor(name, label) {
  const tool = catalogue.tools.hair.shell;
  return control(name, { ...tool.settings[name], text: label }, {
    id: "hair", fallback: name === "color" ? "hair_brown" : undefined,
    get: () => Array.isArray(work.character.hair) ? work.character.hair[0]?.[name] : hair()[name],
    set: (value) => {
      const target = Array.isArray(work.character.hair) ? work.character.hair : [work.character.hair = hair()];
      for (const item of target) if (value === undefined) delete item[name]; else item[name] = value;
    },
  });
}

function stylePicker() {
  const given = work.character.hair, list = Array.isArray(given), current = list ? "own" : hair().style || "short_messy";
  const groups = new Map();
  for (const style of Object.values(catalogue.hair)) groups.set(style.group, [...(groups.get(style.group) || []), style]);
  const menu = make("select", { "aria-label": "Hairstyle", onchange: () => structure(() => {
    const keep = list ? { color: given[0]?.color } : hair();
    work.character.hair = { style: menu.value,
      ...Object.fromEntries(["color", "tip_color", "add"].filter((name) => keep[name]).map((name) => [name, keep[name]])) };
  }) }, list ? make("option", { value: "own", selected: true, disabled: true }, "Own combination") : null,
  make("option", { value: "none", selected: current === "none" || current === "bald" }, "No hair"),
  ...[...groups].map(([label, styles]) => make("optgroup", { label }, ...styles.map((style) =>
    make("option", { value: style.name, selected: style.name === current }, `${pretty(style.name)}: ${style.text}`)))));
  menu.dataset.focus = "hairstyle";
  return make("div", { class: "row top" }, menu);
}

/** Without the parts of a style in the catalogue, the builder's own error message names the first one. */
async function probeMainPart(style) {
  if (work.probes.has(style)) return;
  work.probes.set(style, null);
  try {
    const reply = await ask("/api/render", { character: { hair: { style, probe__: 1 } } });
    const found = /^hair\[1\] (\w+): unknown setting/.exec(reply.problems?.[0] || "");
    if (found) work.probes.set(style, found[1]);
  } catch {
    work.probes.delete(style);
    return;
  }
  if (work.variant && work.tab === "Hair") fill();
}

function partRows(piece, index, { id, defaults = {}, remove, skip = [], inherited = false, holder = piece, change }) {
  const tool = catalogue.tools.hair[piece.type];
  if (!tool) return null;
  return fold(id, pretty(piece.type), remove ? [remove] : [],
    () => Object.entries(tool.settings).filter(([name]) => !skip.includes(name)).map(([name, spec]) => control(name, spec, {
    id, inherited, fallback: defaults[name] ?? spec.default, get: () => holder[name],
    set: (value) => {
      if (change) return change(name, value);
      if (value === undefined) delete holder[name];
      else holder[name] = value;
    },
  })));
}

function styleParts(given) {
  const style = catalogue.hair[given.style];
  if (!style) return [];
  if (!style.pieces) probeMainPart(given.style);
  const pieces = style.pieces || (work.probes.get(given.style) ? [{ type: work.probes.get(given.style) }] : []);
  work.character.hair = given;

  return pieces.map((piece, index) => {
    const id = `hair.style${index}`;
    if (index === 0) return partRows(piece, index, { id, defaults: piece, holder: given, skip: ["color", "tip_color"], inherited: !style.pieces });
    return partRows(piece, index, { id, defaults: piece, holder: piece, skip: ["color", "tip_color"], change: (name, value) => {
      if (value === undefined) return;
      work.character.hair = asParts(given);
      work.character.hair[index][name] = value;
      work.open = new Set([`hair.part${index}`]);
      queueMicrotask(fill);
    } });
  });
}

function hairTab() {
  const given = hair(), list = Array.isArray(given);
  const added = list ? given : given.add || [];
  const rows = added.map((piece, index) => {
    const id = list ? `hair.part${index}` : `hair.add${index}`;
    const remove = removeButton(pretty(piece.type), () => {
      added.splice(index, 1);
      if (!added.length && !list) delete work.character.hair.add;
      work.open.clear();
    });
    return partRows(piece, index, { id, remove });
  });

  const menu = make("select", { "aria-label": "Add a part", onchange: () => structure(() => {
    if (list) given.push({ type: menu.value, color: given[0]?.color ?? "hair_brown" });
    else work.character.hair = { ...given, add: [...(given.add || []), { type: menu.value }] };
    work.open.add(list ? `hair.part${given.length - 1}` : `hair.add${work.character.hair.add.length - 1}`);
  }) }, make("option", { value: "" }, "Add a part"), ...Object.values(catalogue.tools.hair)
    .map((tool) => make("option", { value: tool.name }, `${tool.name}: ${tool.text}`)));
  menu.dataset.focus = "add-hair";

  return [stylePicker(), hairColor("color", "Colour of the hair"), hairColor("tip_color", "Colour of the tips"),
    ...(list ? [] : styleParts(given)), ...rows, make("div", { class: "row" }, menu)];
}

/* Face and body */

function styleOf() { return catalogue.styles[work.character.style || "cartoon"] || {}; }

function usual(section, name, spec, style) {
  const built = work.character[section]?.[name] === undefined ? work.facts?.figure?.[section]?.[name] : undefined;
  return built ?? style[section]?.[name] ?? spec.default;
}

function sections(names) {
  const style = styleOf();
  return names.map((section) => {
    const tool = catalogue.tools.figure[section];
    if (!tool) return null;
    return fold(section, section, [], () => Object.entries(tool.settings).map(([name, spec]) => control(name, spec, {
      id: section, fallback: usual(section, name, spec, style), get: () => work.character[section]?.[name],
      set: (value) => {
        if (value !== undefined) return (work.character[section] ??= {})[name] = value;
        delete work.character[section]?.[name];
        if (work.character[section] && !Object.keys(work.character[section]).length) delete work.character[section];
      },
    })));
  });
}

function bodyTab() {
  const style = styleOf();
  const top = (name, options, fallback, text) => control(name, { kind: "choice", options, text }, {
    id: "character", fallback, get: () => work.character[name], set: (value) => {
      if (value === undefined) delete work.character[name];
      else work.character[name] = value;
      queueMicrotask(fill);
    },
  });
  if (!work.open.has("body-seen")) work.open.add("body-seen").add("body");
  return [top("style", Object.keys(catalogue.styles), "cartoon", "The complete look"),
    top("detail", ["low", "medium", "high"], style.detail || "medium", "How many polygons"), ...sections(BODY)];
}

/* Saving and keys */

async function store() {
  if (work.tab === "Text" && !await readText()) return;
  if (!isDirty()) return tell("Nothing changed yet.", true);
  try {
    const name = find("#edit-name").value.trim() || work.variant.name;
    const created = await ask("/api/save", { id: work.variant.id, character: work.character, name });
    const handlers = work.handlers;
    clearTimeout(builder.timer);
    builder.session++;
    Object.assign(builder, { dirty: false, running: false });
    work.variant = null;
    find("#editor").hidden = true;
    find("#large-slot").append(big.canvas);
    find("#editor").replaceChildren();
    await handlers.onsaved(created);
  } catch (error) {
    tell(error.message, true);
  }
}

addEventListener("pointerdown", (event) => {
  if (popover && !popover.node.contains(event.target) && !popover.anchor.contains(event.target)) closeColors();
});

addEventListener("keydown", (event) => {
  if (!work.variant || !work.character) return;
  const own = event.target.matches("textarea, input[type=text], input[type=search]"), key = event.key.toLowerCase();
  if (event.key === "Escape") {
    event.preventDefault();
    if (popover) closeColors(true);
    else if (!find("#edit-confirm").hidden) confirmClose(false);
    else askClose();
  } else if ((event.ctrlKey || event.metaKey) && !own && (key === "z" || key === "y")) {
    event.preventDefault();
    travel(key === "y" || event.shiftKey ? 1 : -1);
  }
});
