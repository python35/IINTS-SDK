import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {createRemoteCompute} from "../frontend/remote-compute.js";

const html = readFileSync(new URL("../frontend/index.html", import.meta.url), "utf8");
function el(tag = "div") {
  return {tagName: tag.toUpperCase(), value: "", textContent: "", hidden: false, checked: false,
    disabled: false, attributes: {}, children: [], listeners: {}, dataset: {},
    append(...children) {this.children.push(...children);},
    replaceChildren(...children) {this.children = children;},
    setAttribute(key, value) {this.attributes[key] = String(value);},
    addEventListener(key, fn) {(this.listeners[key] ||= []).push(fn);},
  };
}
const elements = new Map([...html.matchAll(/id="(remote-[^"]+)"/g)].map((m) => [m[1], el()]));
const get = (id) => {assert.ok(elements.has(id), id); return elements.get(id);};
globalThis.document = {getElementById: get, createElement: el};
get("remote-seed").value = "42";
get("remote-subjects").value = "6";
get("remote-epochs").value = "5";
get("remote-preset").value = "synthetic_baselines";
get("remote-output").value = "/local/imports";

const running = {job_id: "active-1", experiment_name: "Own job", status: "running", progress_pct: 25};
const finished = {job_id: "done-1", experiment_name: "<script>never HTML</script>", status: "succeeded",
  progress_pct: 100, artifact_manifest_sha256: "abc"};
const calls = [], opened = [];
let verified = false, offline = false, pendingRefresh = null;
async function call(command, {request}) {
  assert.equal(command, "remote_compute");
  calls.push(request);
  if (request.action === "nodes") return {default_node: "jetson-a", nodes: [
    {node_id: "jetson-a", transport: "ssh"}, {node_id: "jetson-b", transport: "ssh"}]};
  if (request.action === "refresh") {
    if (pendingRefresh) return await new Promise((resolve) => {pendingRefresh = resolve;});
    if (offline) throw new Error("SSH unreachable");
    return {probe: {reachable: true, transport: "ssh", capabilities: {
      pytorch: {cuda_available: true, device_name: "Orin test GPU"},
      worker: {security_policy: {registered_dataset_aliases: ["ohiot1dm"]}}}}, jobs: [running, finished]};
  }
  if (request.action === "job") return {job: request.job_id === finished.job_id ? finished : running,
    logs: {stdout: "real worker output", stderr: ""}};
  if (request.action === "submit") return {job: running};
  if (request.action === "download") return {study_dir: "/verified/artifacts", download_dir: "/verified",
    integrity: {verified, checked_files: 31}};
  if (request.action === "cancel") return {job: {...running, status: "cancelled"}};
  throw new Error(`Unexpected ${request.action}`);
}
async function fire(id, event = "click") {for (const fn of get(id).listeners[event] || []) await fn();}
async function select(index) {for (const fn of get("remote-jobs").children[index].listeners.click) await fn();}
const controller = createRemoteCompute({call, openStudy: async (path) => opened.push(path), pickFolder: async () => {}});
await controller.load();
assert.equal(get("remote-submit-btn").disabled, false);
assert.match(get("remote-connection-state").textContent, /Connected/);
assert.equal(get("remote-jobs").children.length, 2);
assert.equal(get("remote-jobs").children[1].children[0].children[0].textContent, finished.experiment_name);

get("remote-seed").value = "";
await fire("remote-submit-btn");
assert.ok(!calls.some((c) => c.action === "submit"), "Blank seed must not become zero");
get("remote-seed").value = "0";
await fire("remote-submit-btn");
assert.equal(calls.find((c) => c.action === "submit").seed, 0);
await select(0);
assert.equal(get("remote-cancel-btn").disabled, false);
assert.equal(get("remote-download-btn").disabled, true);
await fire("remote-cancel-btn");
assert.equal(calls.find((c) => c.action === "cancel").job_id, running.job_id);

await select(1);
assert.equal(get("remote-cancel-btn").disabled, true);
assert.equal(get("remote-download-btn").disabled, false);
assert.match(get("remote-logs").textContent, /real worker output/);
await fire("remote-download-btn");
assert.equal(opened.length, 0, "Unverified downloads must never reach the forecasting viewer");
assert.equal(get("remote-open-study-btn").hidden, true);
verified = true;
await fire("remote-download-btn");
assert.deepEqual(opened, ["/verified/artifacts"]);
assert.equal(get("remote-open-study-btn").hidden, false);

// A reply from the old node cannot attach hardware or jobs to the new selection.
pendingRefresh = true;
const refresh = fire("remote-refresh-btn");
get("remote-node").value = "jetson-b";
await fire("remote-node", "change");
assert.equal(get("remote-open-study-btn").hidden, true);
assert.equal(get("remote-job-refresh-btn").disabled, true);
const resolveRefresh = pendingRefresh;
pendingRefresh = null;
resolveRefresh({probe: {reachable: true}, jobs: [finished]});
await refresh;
assert.equal(get("remote-connection-state").textContent, "Not checked");
assert.equal(get("remote-submit-btn").disabled, true);
assert.equal(get("remote-jobs").children.length, 1);

offline = true;
await fire("remote-connect-btn");
assert.match(get("remote-connection-state").textContent, /unavailable/);
assert.match(get("remote-status").textContent, /SSH unreachable/);
assert.equal(get("remote-submit-btn").disabled, true);
assert.equal(get("remote-cancel-btn").disabled, true);
assert.equal(get("remote-download-btn").disabled, true);
assert.equal(get("remote-hardware").children.length, 1, "Offline mode must clear old GPU readings");
controller.setVisible(false);
console.log("Remote compute navigation, job actions, stale-node protection and verified imports passed");
